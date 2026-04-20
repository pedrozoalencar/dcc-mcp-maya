"""In-process skill tool runner for interactive Maya sessions.

The default dcc-mcp-core execution model spawns a ``mayapy`` subprocess
worker for every skill tool call.  That subprocess initialises an
isolated ``maya.standalone`` session and runs the tool there.  Correct
for batch/CI — wrong for **interactive** Maya GUI use: the cube the
user asked for ends up in an invisible standalone process, never
landing in the viewport they're staring at.

This module proactively overrides the default handler for every skill
tool that ships inside this package with an in-process handler that
runs the tool's ``main(**kwargs)`` on **Maya's UI thread** via
``maya.utils.executeDeferred`` + a ``threading.Event`` hand-off.

Design constraints (hard-learned):

- **No ``scriptJob(event=['idle', …])``**: installing an idle-event
  script job during plugin init can hang Maya's boot indefinitely.
  Earlier revisions used :class:`MayaUiPump` for efficient draining;
  that was removed.  ``executeDeferred`` is slightly less efficient
  but always safe.
- **No monkey-patching of ``MayaMcpServer.load_skill``**: the Python
  override is not reached by the Rust-side MCP ``load_skill`` tool
  handler.  Instead we pre-load each local skill once at install time
  and register the override handler for every tool it exposes.
- **Double ``executeDeferred``**: the plugin itself is loaded via
  ``executeDeferred`` from ``userSetup.py``; we chain a second deferred
  here so the actual registration runs after Maya is fully idle and
  all stock plugins have finished loading.
- **All exceptions swallowed and logged**: nothing in this module may
  propagate far enough to block Maya startup.

Usage (from the plugin's ``_start``)::

    from dcc_mcp_maya.inprocess_runner import install_inprocess_dispatch_deferred

    install_inprocess_dispatch_deferred()
"""

# Import future modules
from __future__ import annotations

# Import built-in modules
import importlib.util
import logging
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)

# Soft timeout for a single tool invocation on the main thread.
_MAIN_THREAD_TIMEOUT_S = 30.0


# ── Public API ───────────────────────────────────────────────────────────────


def install_inprocess_dispatch_deferred() -> None:
    """Schedule the install for the next Maya idle tick.

    Must be called from Maya's main thread.  The work itself runs via
    :func:`maya.utils.executeDeferred` so nothing blocks the caller's
    thread — critical during plugin ``initializePlugin``.

    Safe to call in ``mayapy`` batch mode: it becomes a no-op because
    ``maya.utils.executeDeferred`` is not meaningful there.
    """
    try:
        import maya.utils  # noqa: PLC0415

        maya.utils.executeDeferred(_install_inprocess_dispatch_now)
    except ImportError:
        # Not inside Maya — skip silently.
        pass
    except Exception:
        # Deliberately broad: this function is called from plugin init
        # and MUST NOT raise.  Logging only.
        logger.exception("install_inprocess_dispatch_deferred failed")


# ── Implementation ───────────────────────────────────────────────────────────


def _install_inprocess_dispatch_now() -> None:
    """Actually register the in-process handlers.

    Called on Maya's main thread via ``executeDeferred``.  Iterates
    every local skill shipped with this package, loads it, then
    registers an in-process handler for every tool it exposes.
    """
    try:
        import dcc_mcp_maya  # noqa: PLC0415
        import dcc_mcp_maya.server as _srv_mod  # noqa: PLC0415
    except Exception:
        logger.exception("In-process dispatch: cannot import dcc_mcp_maya")
        return

    maya_server = getattr(_srv_mod, "_server_instance", None)
    if maya_server is None:
        logger.warning(
            "In-process dispatch: server instance not ready; skipping. "
            "Tool calls will use the default subprocess worker."
        )
        return

    http_server = getattr(maya_server, "_server", None)
    if http_server is None:
        logger.warning("In-process dispatch: underlying McpHttpServer not available")
        return

    skills_dir = Path(dcc_mcp_maya.__file__).resolve().parent / "skills"
    if not skills_dir.is_dir():
        logger.warning("In-process dispatch: skills dir not found at %s", skills_dir)
        return

    installed = 0
    skipped = 0
    for skill_dir in _iter_local_skills(skills_dir):
        count = _register_skill_handlers(http_server, skill_dir)
        if count > 0:
            installed += count
        else:
            skipped += 1

    logger.info(
        "In-process dispatch: %d handler(s) registered, %d skill(s) skipped",
        installed,
        skipped,
    )


def _iter_local_skills(skills_dir: Path) -> Iterable[Path]:
    """Yield every subdirectory of ``skills_dir`` that contains a SKILL.md."""
    try:
        entries = list(skills_dir.iterdir())
    except Exception:
        logger.exception("Cannot list %s", skills_dir)
        return

    for entry in entries:
        if not entry.is_dir():
            continue
        if not (entry / "SKILL.md").is_file():
            continue
        yield entry


def _register_skill_handlers(http_server: Any, skill_dir: Path) -> int:
    """Load ``skill_dir`` and register an in-process handler for each tool.

    Returns the number of handlers registered.
    """
    skill_name = skill_dir.name

    try:
        tool_names = http_server.load_skill(skill_name)
    except Exception as exc:
        logger.debug("load_skill(%s) failed: %s", skill_name, exc)
        return 0

    if not isinstance(tool_names, list):
        return 0

    count = 0
    for tool_name in tool_names:
        if not tool_name:
            continue
        _, _, tool_stem = tool_name.partition("__")
        if not tool_stem:
            continue
        script_path = skill_dir / "scripts" / f"{tool_stem}.py"
        if not script_path.is_file():
            continue
        handler = _make_inproc_handler(tool_name, script_path)
        try:
            http_server.register_handler(tool_name, handler)
            count += 1
        except Exception:
            logger.debug("register_handler(%s) failed", tool_name, exc_info=True)
    if count:
        logger.info("In-process: registered %d handler(s) for skill %s", count, skill_name)
    return count


# ── Handler factory ──────────────────────────────────────────────────────────


def _make_inproc_handler(tool_name: str, script_path: Path) -> Callable[[Any], Any]:
    """Build an MCP handler that runs ``script_path``'s ``main`` on Maya's UI thread.

    The handler lazily imports the script module on first use and
    caches the resulting ``main`` callable, so subsequent invocations
    are cheap.
    """
    _main_ref: List[Optional[Callable[..., Any]]] = [None]
    _import_lock = threading.Lock()

    def _get_main() -> Callable[..., Any]:
        if _main_ref[0] is not None:
            return _main_ref[0]
        with _import_lock:
            if _main_ref[0] is not None:
                return _main_ref[0]
            unique_mod_name = f"_dcc_mcp_maya_inproc__{tool_name}"
            spec = importlib.util.spec_from_file_location(unique_mod_name, str(script_path))
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot build import spec for {script_path}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)  # type: ignore[union-attr]
            main = getattr(module, "main", None)
            if main is None or not callable(main):
                raise AttributeError(f"{script_path} exposes no callable 'main'")
            _main_ref[0] = main
            return main

    def handler(params: Any) -> Any:
        kwargs: Dict[str, Any]
        if params is None:
            kwargs = {}
        elif isinstance(params, dict):
            kwargs = params
        else:
            return {
                "success": False,
                "message": f"Expected object params, got {type(params).__name__}",
            }

        def _run_in_maya() -> Any:
            main = _get_main()
            return main(**kwargs)

        # If we happen to already be on Maya's main thread, skip the
        # executeDeferred round-trip.  dcc-mcp-core typically invokes
        # handlers on a Tokio worker, but guarding this costs nothing.
        current = threading.current_thread()
        if current is threading.main_thread():
            try:
                return _run_in_maya()
            except Exception as exc:
                logger.exception("In-process handler %s raised", tool_name)
                return {"success": False, "message": str(exc)}

        try:
            import maya.utils  # noqa: PLC0415
        except ImportError:
            # Not inside Maya — execute synchronously, same as batch.
            try:
                return _run_in_maya()
            except Exception as exc:
                return {"success": False, "message": str(exc)}

        holder: Dict[str, Any] = {}
        done = threading.Event()

        def _on_main() -> None:
            try:
                holder["v"] = _run_in_maya()
            except Exception as exc:
                logger.exception("In-process handler %s raised on main thread", tool_name)
                holder["v"] = {"success": False, "message": str(exc)}
            finally:
                done.set()

        try:
            maya.utils.executeDeferred(_on_main)
        except Exception as exc:
            return {"success": False, "message": f"executeDeferred failed: {exc}"}

        if not done.wait(timeout=_MAIN_THREAD_TIMEOUT_S):
            return {
                "success": False,
                "message": f"Timed out waiting for Maya main thread ({_MAIN_THREAD_TIMEOUT_S}s)",
            }
        return holder.get("v", {"success": False, "message": "No result captured"})

    handler.__name__ = f"inproc_handler_{tool_name}"
    return handler
