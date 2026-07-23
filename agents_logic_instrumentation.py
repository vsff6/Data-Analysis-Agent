"""
Central tool-dispatch instrumentation for agents_logic.py.

Wraps every registered @tool's .run() method to capture:
  - run_id, tool_name, call_id, timestamp
  - raw args and kwargs (before they reach the function)
  - return value (truncated)
  - wall-clock duration
  - whether the call raised an exception

Provides get_tool_log() to retrieve the ordered call list.
Must be imported and activated before run_analysis() is called.
"""
from __future__ import annotations
import time, uuid, json, threading
from typing import Any

_log: list[dict] = []
_log_lock = threading.Lock()
_active_run_id: str = ""


def set_run_id(run_id: str) -> None:
    global _active_run_id
    _active_run_id = run_id


def get_tool_log() -> list[dict]:
    with _log_lock:
        return list(_log)


def clear_tool_log() -> None:
    with _log_lock:
        _log.clear()


def _safe_repr(val: Any, max_len: int = 300) -> str:
    try:
        s = json.dumps(val, default=str)
    except Exception:
        s = repr(val)
    return s[:max_len] + ("…" if len(s) > max_len else "")


def _make_instrumented_run(tool):
    """Return a replacement run() function that logs and then delegates."""
    original_run = tool.run  # already a bound method on the Tool instance

    def instrumented(*args, **kwargs):
        call_id = str(uuid.uuid4())[:8]
        ts = time.time()
        entry = {
            "run_id":     _active_run_id,
            "tool_name":  tool.name,
            "call_id":    call_id,
            "timestamp":  ts,
            "args":       [_safe_repr(a) for a in args],
            "kwargs":     {k: _safe_repr(v) for k, v in kwargs.items()},
            "status":     "started",
            "result":     None,
            "error":      None,
            "duration_s": None,
        }
        with _log_lock:
            _log.append(entry)
        try:
            result = original_run(*args, **kwargs)
            entry["status"]     = "completed"
            entry["result"]     = _safe_repr(result, max_len=600)
            entry["duration_s"] = round(time.time() - ts, 3)
            return result
        except Exception as exc:
            entry["status"]     = "error"
            entry["error"]      = str(exc)[:400]
            entry["duration_s"] = round(time.time() - ts, 3)
            raise

    return instrumented


# Track which tools have already been wrapped (idempotent)
_wrapped_tool_names: set[str] = set()


def _wrap_tool(tool) -> bool:
    if tool.name in _wrapped_tool_names:
        return False
    # Pydantic v2 blocks direct attribute assignment on BaseModel instances;
    # bypass validation with object.__setattr__.
    object.__setattr__(tool, 'run', _make_instrumented_run(tool))
    _wrapped_tool_names.add(tool.name)
    return True


def instrument_all_tools() -> list[str]:
    """
    Import agents_logic, wrap every registered tool's .run() with instrumentation.
    Returns the list of tool names that were wrapped.
    Idempotent — safe to call multiple times.
    """
    import agents_logic as al

    _all_tools = [
        al.python_repl_tool,
        al.file_inspector_tool,
        al.data_profiler_tool,
        al.bias_audit_tool,
        al.save_plot_tool,
        al.shap_explainer_tool,
        al.leakage_detector_tool,
        al.timeseries_feature_extractor_tool,
        al.wide_array_feature_extractor_tool,
        al.sequence_resampler_tool,
        al.benchmark_models_tool,
        al.run_hpo_tool,
        al.mlflow_log_tool,
        al.model_export_tool,
        al.uncertainty_tool,
        al.segmented_performance_evaluator_tool,
        al.pretrained_backbone_tool,
        al.panel_inspector_tool,
    ]

    wrapped = []
    for t in _all_tools:
        try:
            if _wrap_tool(t):
                wrapped.append(t.name)
        except Exception as e:
            print(f"[instrumentation] Could not wrap {getattr(t,'name','?')}: {e}")
    return wrapped
