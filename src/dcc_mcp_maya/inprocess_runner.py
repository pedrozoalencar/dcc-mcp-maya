"""In-process skill tool runner for interactive Maya sessions.

The default dcc-mcp-core execution model spawns a ``mayapy`` subprocess
worker for every skill tool call.  The worker initialises an isolated
``maya.standalone`` session and executes the tool script there, then
returns the JSON result to the parent.

For batch/CI use that model is correct.  For **interactive** Maya GUI
sessions it is actively wrong: the tool really does execute, but in an
invisible standalone session — the cube the user asked for is created
in a throwaway process, not in their viewport.

This module overrides the default "auto" handler for each skill tool
with an **in-process** handler that runs the tool's Python function
directly on Maya's main thread via :class:`MayaUiDispatcher` and the
idle-event :class:`MayaUiPump`.  Side effects land in the live Maya
session — exactly what an interactive user expects.

Usage (from the plugin's ``_start``)::

    from dcc_mcp_maya.inprocess_runner import install_inprocess_dispatch

    dispatcher, pump = install_inprocess_dispatch(
        maya_server=_server_instance,
        skills_dir=Path(dcc_mcp_maya.__file__).parent / "skills",
    )

After this, every ``server.load_skill(name)`` call automatically
re-registers the loaded skill's tools with in-process handlers.
"""

# Import future modules
from __future__ import annotations

# Import built-in modules
import importlib.util
import logging
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# Import local modules
from dcc_mcp_maya.dispatcher import MayaUiDispatcher, MayaUiPump

logger = logging.getLogger(__name__)


# ── Tool-name conventions ────────────────────────────────────────────────────
#
# A skill like ``maya-primitives`` registers each of its tools with a
# name of the form ``maya_primitives__<tool_stem>``.  The on-disk script
# lives at ``skills/maya-primitives/scripts/<tool_stem>.py`` and exposes
# a ``main(**kwargs)`` callable via ``@skill_entry``.
#
# The helper :func:`_resolve_tool_script` reverses that mapping.


def _resolve_tool_script(skills_dir: Path, tool_name: str) -> Optional[Tuple[Path, str]]:
    """Return ``(script_path, tool_stem)`` for a registered tool name.

    The registered tool name is ``<skill_underscored>__<tool_stem>``.
    Skill dir names use dashes, not underscores, but we don't know the
    original skill name from the tool name alone — so we scan the
    skills directory for a ``scripts/<tool_stem>.py`` that matches.

    Returns ``None`` when no matching script is found (e.g. built-in
    ``dcc-mcp-core`` skills that ship inside the core wheel).
    """
    if "__" not in tool_name:
        return None
    skill_part, _, tool_stem = tool_name.partition("__")
    if not skill_part or not tool_stem:
        return None

    # The skill dir name might be `maya-primitives` (dashes) while the
    # tool name has it as `maya_primitives` (underscores).  Convert.
    skill_dir_name = skill_part.replace("_", "-")
    script_path = skills_dir / skill_dir_name / "scripts" / f"{tool_stem}.py"
    if script_path.is_file():
        return script_path, tool_stem

    # Fallback: some skills use underscores in the dir name too.
    script_path = skills_dir / skill_part / "scripts" / f"{tool_stem}.py"
    if script_path.is_file():
        return script_path, tool_stem

    return None


# ── Lazy module loader ───────────────────────────────────────────────────────


class _LazyScriptModule:
    """Lazy-load a skill script module the first time its ``main`` is needed.

    Each skill script is its own file with no package structure, so we
    load it via :func:`importlib.util.spec_from_file_location`.  The
    result is cached so subsequent tool invocations are cheap.
    """

    __slots__ = ("_script_path", "_unique_name", "_main", "_lock")

    def __init__(self, script_path: Path, unique_name: str) -> None:
        self._script_path = script_path
        self._unique_name = unique_name
        self._main: Optional[Callable[..., Any]] = None
        self._lock = threading.Lock()

    def get_main(self) -> Callable[..., Any]:
        if self._main is not None:
            return self._main
        with self._lock:
            if self._main is not None:
                return self._main
            spec = importlib.util.spec_from_file_location(
                self._unique_name, str(self._script_path)
            )
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load spec for {self._script_path}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)  # type: ignore[union-attr]
            if not hasattr(module, "main"):
                raise AttributeError(
                    f"{self._script_path} does not expose a 'main' callable"
                )
            self._main = module.main  # type: ignore[assignment]
            return self._main


# ── Handler factory ──────────────────────────────────────────────────────────


def _make_handler(
    dispatcher: MayaUiDispatcher,
    tool_name: str,
    script_module: _LazyScriptModule,
) -> Callable[[Any], Any]:
    """Build an MCP handler that runs the tool on Maya's main thread.

    The returned callable is what :meth:`McpHttpServer.register_handler`
    expects: takes a single ``params`` dict and returns a
    JSON-serialisable value.
    """

    def handler(params: Any) -> Any:
        kwargs: Dict[str, Any]
        if params is None:
            kwargs = {}
        elif isinstance(params, dict):
            kwargs = params
        else:
            # The underlying MCP tool schemas all use object payloads;
            # anything else is a client bug — surface it cleanly.
            return {
                "success": False,
                "message": f"Expected object params, got {type(params).__name__}",
            }

        try:
            main_fn = script_module.get_main()
        except Exception as exc:
            logger.exception("Failed to load script for %s", tool_name)
            return {"success": False, "message": f"Script load failed: {exc}"}

        def task() -> Any:
            return main_fn(**kwargs)

        result = dispatcher.submit_callable(
            request_id=tool_name,
            task=task,
            affinity="main",
            timeout_ms=30_000,
        )
        if result.get("success"):
            return result.get("output")
        return {
            "success": False,
            "message": result.get("error", "Unknown main-thread dispatch error"),
        }

    handler.__name__ = f"inproc_handler_{tool_name}"
    return handler


# ── Public API ───────────────────────────────────────────────────────────────


def install_inprocess_dispatch(
    maya_server: Any,
    skills_dir: Path,
    budget_ms: float = 8.0,
) -> Tuple[MayaUiDispatcher, MayaUiPump]:
    """Override subprocess-worker dispatch with in-process main-thread dispatch.

    Wraps ``maya_server.load_skill`` so that every skill load is followed
    by a pass that re-registers each tool with an in-process handler
    driven by :class:`MayaUiDispatcher` + :class:`MayaUiPump`.  Skills
    whose scripts are NOT locally resolvable (e.g. bundled ``dcc-mcp-core``
    skills) are left with their default handlers untouched.

    Parameters
    ----------
    maya_server:
        The :class:`MayaMcpServer` returned by ``dcc_mcp_maya.start_server``.
        The underlying :class:`McpHttpServer` is reached via ``._server``.
    skills_dir:
        Root directory for Maya skill packages
        (``<this package>/skills/``).  Each subdirectory is a skill.
    budget_ms:
        Pump time slice per Maya idle tick.  8 ms keeps the UI at 60 fps
        when the queue is deep.

    Returns
    -------
    tuple
        ``(dispatcher, pump)`` — kept alive by the plugin so GC does not
        uninstall the ``scriptJob``.
    """
    try:
        http_server = maya_server._server  # noqa: SLF001  — public shim pending
    except AttributeError as exc:
        raise RuntimeError(
            "install_inprocess_dispatch: maya_server has no underlying "
            "._server McpHttpServer instance"
        ) from exc

    dispatcher = MayaUiDispatcher()
    pump = MayaUiPump(dispatcher, budget_ms=budget_ms)
    pump.install()

    # ── register handlers for skills already loaded at install time ──────
    already_loaded = _currently_loaded_tool_names(http_server)
    if already_loaded:
        _register_inprocess_handlers(http_server, dispatcher, skills_dir, already_loaded)

    # ── wrap load_skill so future loads also get in-process handlers ─────
    original_load = maya_server.load_skill

    def wrapped_load(skill_name: str, *args: Any, **kwargs: Any) -> List[str]:
        tool_names = original_load(skill_name, *args, **kwargs)
        if isinstance(tool_names, list):
            _register_inprocess_handlers(http_server, dispatcher, skills_dir, tool_names)
        return tool_names

    try:
        # MayaMcpServer subclasses DccServerBase; load_skill is a bound method.
        setattr(maya_server, "load_skill", wrapped_load)
    except Exception:
        logger.exception(
            "install_inprocess_dispatch: could not wrap load_skill; "
            "only tools already loaded at install time will dispatch in-process"
        )

    return dispatcher, pump


# ── internals ────────────────────────────────────────────────────────────────


def _currently_loaded_tool_names(http_server: Any) -> List[str]:
    """Best-effort list of tool names already registered on the server."""
    try:
        registry = http_server.registry
        # ToolRegistry exposes list_actions / list_actions_for_dcc
        if hasattr(registry, "list_actions_for_dcc"):
            actions = registry.list_actions_for_dcc("maya")
            return [a.get("name") if isinstance(a, dict) else getattr(a, "name", None)
                    for a in actions if a is not None]
        if hasattr(registry, "list_actions"):
            actions = registry.list_actions()
            return [a.get("name") if isinstance(a, dict) else getattr(a, "name", None)
                    for a in actions if a is not None]
    except Exception:
        logger.debug("Could not enumerate pre-loaded tools", exc_info=True)
    return []


def _register_inprocess_handlers(
    http_server: Any,
    dispatcher: MayaUiDispatcher,
    skills_dir: Path,
    tool_names: List[str],
) -> None:
    """Register in-process handlers for the given tool names."""
    for tool_name in tool_names:
        if not tool_name:
            continue
        resolved = _resolve_tool_script(skills_dir, tool_name)
        if resolved is None:
            logger.debug(
                "No script found for tool %s under %s; leaving default handler",
                tool_name,
                skills_dir,
            )
            continue
        script_path, tool_stem = resolved
        unique_mod_name = f"_dcc_mcp_maya_inproc__{tool_name}"
        lazy = _LazyScriptModule(script_path, unique_mod_name)
        handler = _make_handler(dispatcher, tool_name, lazy)
        try:
            http_server.register_handler(tool_name, handler)
            logger.info("In-process handler registered for %s", tool_name)
        except Exception:
            logger.exception(
                "register_handler(%s) failed; falling back to default dispatch",
                tool_name,
            )
