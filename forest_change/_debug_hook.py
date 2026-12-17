"""Optional debugpy attach hook for the QGIS plugin and its worker.

Inactive unless the environment variable FC_QGIS_DEBUG=1 (the launch script
scripts/qgis_debug/launch_qgis_debug.ps1 sets it).  Ports and wait flags:

  FC_QGIS_DEBUG_GUI_PORT     default 5678  - QGIS GUI process (plugin.py)
  FC_QGIS_DEBUG_WORKER_PORT  default 5679  - worker subprocess (worker.py)
  FC_QGIS_DEBUG_WAIT_WORKER  default 1     - worker blocks until a debugger attaches
  FC_QGIS_DEBUG_WAIT_GUI     default 0     - QGIS GUI does not block on startup
  FC_QGIS_DEBUG_LOG          default %TEMP%/fc_qgis_debug.log

The hook never raises: a missing debugpy or a busy port is only logged, so the
plugin keeps working in production.
"""
import os
import sys
import time

_LOG = os.environ.get("FC_QGIS_DEBUG_LOG") or os.path.join(
    os.environ.get("TEMP") or os.environ.get("TMP") or ".", "fc_qgis_debug.log")


def _log(msg):
    try:
        with open(_LOG, "a", encoding="utf-8") as f:
            f.write("%s %s pid=%s python=%s\n"
                    % (time.strftime("%Y-%m-%d %H:%M:%S"), msg, os.getpid(), sys.executable))
    except Exception:
        pass


def maybe_start(role, port=None, wait=None):
    """Start debugpy for ``role`` ("gui" or "worker") if FC_QGIS_DEBUG=1."""
    if os.environ.get("FC_QGIS_DEBUG") != "1":
        return False
    try:
        import debugpy
    except Exception as exc:  # debugpy not on sys.path -> just log
        _log("%s: debugpy import failed: %r" % (role, exc))
        return False
    if role == "worker":
        port = int(port or os.environ.get("FC_QGIS_DEBUG_WORKER_PORT", "5679"))
        if wait is None:
            wait = os.environ.get("FC_QGIS_DEBUG_WAIT_WORKER", "1") == "1"
    else:
        port = int(port or os.environ.get("FC_QGIS_DEBUG_GUI_PORT", "5678"))
        if wait is None:
            wait = os.environ.get("FC_QGIS_DEBUG_WAIT_GUI", "0") == "1"
    try:
        debugpy.listen(("127.0.0.1", port))
        _log("%s: debugpy listening on 127.0.0.1:%d wait=%s" % (role, port, wait))
        if wait:
            _log("%s: waiting for debugger client on port %d ..." % (role, port))
            debugpy.wait_for_client()
            _log("%s: debugger attached" % role)
        return True
    except Exception as exc:
        _log("%s: debugpy start failed on port %d: %r" % (role, port, exc))
        return False
