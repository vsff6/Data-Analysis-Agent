"""
hmi_dashboard.py  v3.0
-----------------------
Analyst-grade Gradio HMI — 5 tabs + gallery + download report
Run: python hmi_dashboard.py [--port 7860] [--share] [--debug]

New in v3:
  - target_col / datetime_col inputs (deterministic label/target handling)
  - gr.Gallery for visual artifacts (plots, SHAP, Grad-CAM)
  - Download Report button → ZIP with all artifacts
  - BiasDetective status panel
  - Streaming fully generator-based (live agent thoughts)
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import tempfile
import threading
from pathlib import Path

import gradio as gr

from agents_logic import (
    TEMP_EXPORTS_DIR,
    _REPL_NS,
    create_report_zip,
    detect_pipeline,
    run_analysis,
)

# Wrap every registered tool's .run() so the evidence-contract validator
# can see which tools were called during each agent task.
try:
    import agents_logic_instrumentation as _instr
    _instr.instrument_all_tools()
except Exception as _e:
    import warnings
    warnings.warn(f"[HMI] Could not instrument tools (evidence contracts will fail): {_e}")

# ═════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═════════════════════════════════════════════════════════════════════════════

ACCEPTED_EXTENSIONS = [
    ".csv", ".xlsx", ".xls",
    ".png", ".jpg", ".jpeg", ".bmp", ".tiff",
    ".txt", ".dat", ".sp", ".spc", ".dx",
    ".zip",
]

SAMPLE_TASKS = [
    "Classify the NIR spectra into product quality grades.",
    "Forecast the next 30 time steps using sensor readings.",
    "Predict the target column using all available features (regression).",
    "Classify images into their defect categories.",
    "Compare linear and non-linear models for binary classification.",
    "Classify each cycle as OK/NOK using the multiple sensor streams recorded during that cycle, with automatic feature extraction.",
    "Classify each cycle as OK/NOK from the raw signal streams, and report performance per machine in addition to the overall test accuracy.",
]

_CSS = """
.thoughts-pane textarea, .thoughts-pane .prose {
    font-family: 'Courier New', monospace !important;
    font-size: 0.82rem !important;
}
.bias-panel .prose { background: #1a1a2e; color: #e0e0ff; border-radius: 8px; padding: 12px; }
"""

# ═════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def _path(file_obj) -> str | None:
    if file_obj is None:
        return None
    if isinstance(file_obj, str):
        return file_obj
    return getattr(file_obj, "name", str(file_obj))


def _set_llm_env(provider: str, model: str, api_key: str, base_url: str) -> None:
    os.environ["LLM_PROVIDER"] = provider.lower()
    if provider.lower() == "openai":
        if api_key.strip():
            os.environ["OPENAI_API_KEY"] = api_key.strip()
        os.environ["OPENAI_MODEL"] = model.strip() or "gpt-4o"
    elif provider.lower() == "anthropic":
        if api_key.strip():
            os.environ["ANTHROPIC_API_KEY"] = api_key.strip()
        os.environ["ANTHROPIC_MODEL"] = model.strip() or "claude-sonnet-4-6"
    elif provider.lower() == "groq":
        if api_key.strip():
            os.environ["GROQ_API_KEY"] = api_key.strip()
        os.environ["GROQ_MODEL"] = model.strip() or "llama-3.3-70b-versatile"
    elif provider.lower() == "gemini":
        if api_key.strip():
            os.environ["GEMINI_API_KEY"] = api_key.strip()
        os.environ["GEMINI_MODEL"] = model.strip() or "gemini-2.0-flash"
    elif provider.lower() == "ollama":
        os.environ["OLLAMA_BASE_URL"] = base_url.strip() or "http://localhost:11434"
        os.environ["OLLAMA_MODEL"] = model.strip() or "llama3"


def _load_log() -> str:
    p = Path("log.json")
    if not p.exists():
        return "log.json not found. Run an analysis first."
    try:
        return json.dumps(json.loads(p.read_text(encoding="utf-8")), indent=2)
    except Exception as e:
        return f"Error: {e}"


def _get_mlflow_runs() -> list:
    try:
        import mlflow
        mlflow.set_tracking_uri("./mlruns")
        runs = mlflow.search_runs(experiment_names=["agent_pipeline"])
        if runs.empty:
            return []
        cols = [c for c in ["run_id", "tags.mlflow.runName",
                             "metrics.auc", "metrics.accuracy",
                             "metrics.f1", "metrics.rmse", "start_time"]
                if c in runs.columns]
        return runs[cols].fillna("").values.tolist()
    except Exception as e:
        return [[str(e)]]


def _get_leaderboard() -> list:
    try:
        lb = _REPL_NS.get("RESULTS", {}).get("benchmark_leaderboard", [])
        return [[r.get("model", ""), r.get("score_mean", ""), r.get("score_std", "")]
                for r in lb]
    except Exception:
        return []


def _get_uncertainty() -> dict:
    try:
        return _REPL_NS.get("RESULTS", {}).get("uncertainty", {})
    except Exception:
        return {}


def _get_hpo() -> dict:
    try:
        r = _REPL_NS.get("RESULTS", {})
        return {"best_params": r.get("hpo_best_params", {}),
                "best_cv_score": r.get("hpo_best_value"),
                "n_trials": r.get("hpo_n_trials")}
    except Exception:
        return {}


def _get_export_path() -> str | None:
    for p in ("model_export.onnx", "model_export.pt", "model_export.pkl"):
        if Path(p).exists():
            return p
    return None


def _scan_artifacts() -> list[str]:
    """Return sorted list of PNG paths from temp_exports/."""
    return sorted(str(p) for p in TEMP_EXPORTS_DIR.glob("*.png") if p.exists())


def _norm_ts_mode(ts_task_mode: str) -> str:
    return (ts_task_mode or "").strip().lower() if ts_task_mode not in (None, "Auto") else ""


def _detect_pipeline_label(file_obj, task: str, group_id_col: str = "",
                           ts_task_mode: str = "", pipeline_override: str = "",
                           target_col: str = "") -> str:
    p = _path(file_obj)
    if not p:
        return "Upload a file to detect pipeline"
    labels = {"image": "IMAGE (ResNet + Grad-CAM)",
               "spectral": "SPECTRAL (1D-CNN + Hotelling T²)",
               "timeseries_forecast": "TIME-SERIES FORECAST (LSTM + Conformal)",
               "timeseries_classify": "TIME-SERIES CLASSIFY (panel/multi-stream → engineered features or multichannel CNN)",
               "tabular": "TABULAR (6-model benchmark + HPO + SHAP)"}
    override = "" if pipeline_override in (None, "Auto-detect") else pipeline_override
    detected = detect_pipeline(p, task or "", group_id_col or "",
                               _norm_ts_mode(ts_task_mode), override or "",
                               target_col or "")
    return f"Detected: {labels.get(detected, detected)}"


# ═════════════════════════════════════════════════════════════════════════════
# STREAMING RUNNER (generator — Gradio streams each yield live)
# ═════════════════════════════════════════════════════════════════════════════

def _format_verified_results(result: dict) -> str:
    """
    Renders a 'Verified Results' block from values run_analysis() extracted
    directly from the Python RESULTS dict — NOT from the agent's own JSON
    Final Answer text. This exists because the audit's own JSON narration has
    repeatedly fabricated plausible-but-wrong values for exactly these fields
    (e.g. segment_performance with machine numbers that don't exist in the
    dataset), on multiple model sizes, despite explicit anti-fabrication
    instructions. These values cannot be fabricated the same way, because
    they're read straight from what the tools actually wrote to RESULTS —
    they're either genuinely present, or genuinely absent (never invented).
    """
    lines = ["\n---\n### ✅ Verified Results (read directly from pipeline state — not agent narration)\n"]

    prov = result.get("data_provenance", "unknown")
    prov_icon = "✅" if prov == "real" else "❌"
    lines.append(f"**Data provenance:** {prov_icon} `{prov}`\n")

    leaderboard = result.get("leaderboard") or []
    if leaderboard:
        lines.append("**Benchmark leaderboard:**\n")
        for row in leaderboard[:6]:
            lines.append(f"- {row}\n")
    else:
        lines.append("**Benchmark leaderboard:** _(empty — BenchmarkModels did not run or was refused)_\n")

    unc = result.get("uncertainty") or {}
    if unc:
        lines.append(f"\n**Uncertainty (bootstrap CIs):** `{unc}`\n")
    else:
        lines.append("\n**Uncertainty:** _(empty — UncertaintyQuantifier did not run)_\n")

    hpo_params = result.get("hpo_params") or {}
    hpo_value = result.get("hpo_value")
    if hpo_params:
        lines.append(f"\n**HPO best params:** `{hpo_params}`" +
                     (f" | best CV score: `{hpo_value}`" if hpo_value is not None else "") + "\n")
    else:
        lines.append("\n**HPO best params:** _(empty — RunHPO did not run)_\n")

    seg_perf = result.get("segment_performance") or {}
    if seg_perf:
        lines.append("\n**Per-segment performance (ground truth):**\n")
        for seg_col, seg_vals in seg_perf.items():
            lines.append(f"- `{seg_col}`:\n")
            for seg_key, metrics in seg_vals.items():
                lines.append(f"  - `{seg_key}`: {metrics}\n")
    else:
        lines.append("\n**Per-segment performance:** _(empty — SegmentedPerformanceEvaluator did not "
                     "run, or SEGMENT_EVAL_COLS was not set. If the audit's own text above shows "
                     "per-segment numbers but this section is empty, the audit's numbers were NOT "
                     "verified against real tool output — treat them as unreliable.)_\n")

    export_path = result.get("export_path", "")
    lines.append(f"\n**Model export path:** {'`' + export_path + '`' if export_path else '_(none found)_'}\n")

    n_groups = result.get("n_groups")
    if n_groups is not None:
        lines.append(f"\n**Rows/groups processed:** `{n_groups}`\n")

    return "".join(lines)


def _stream(file_obj, task, target_col, datetime_col,
            group_id_col, signal_cols, ts_task_mode, pipeline_override,
            segment_eval_cols,
            provider, model, api_key, base_url,
            progress=gr.Progress()):
    """
    Generator yielding:
      (thoughts_md, status, run_btn, stop_btn, gallery, download_file, bias_md)
    on every agent step — Gradio renders each yield immediately.
    """
    src = _path(file_obj)
    if not src:
        yield ("**Error:** Upload a data file first.", "Error",
               gr.update(interactive=True), gr.update(interactive=False),
               [], None, "")
        return

    if not task.strip():
        yield ("**Error:** Provide a task description.", "Error",
               gr.update(interactive=True), gr.update(interactive=False),
               [], None, "")
        return

    _set_llm_env(provider, model, api_key, base_url)

    # Stable file copy
    suffix = Path(src).suffix or ".dat"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.close()
    shutil.copy2(src, tmp.name)

    override = "" if pipeline_override in (None, "Auto-detect") else pipeline_override
    ts_mode_norm = _norm_ts_mode(ts_task_mode)
    pipeline = detect_pipeline(tmp.name, task, group_id_col or "",
                               ts_mode_norm, override or "", target_col or "")
    q: queue.Queue = queue.Queue()
    panel_line = (f"> Group ID col: `{group_id_col}` | Signal cols: `{signal_cols or 'auto'}` | "
                  f"TS task mode: `{ts_task_mode or '(auto)'}`\n\n" if group_id_col else "")
    segment_line = (f"> Segment evaluation: `{segment_eval_cols}`\n\n" if segment_eval_cols else "")
    parts: list[str] = [
        f"# Run started | Pipeline: **{pipeline.upper()}**\n\n"
        f"> 5 agents: BiasDetective → DataArchitect → DLScientist → HPOSpecialist → ModelAuditor\n\n"
        f"> Target col: `{target_col or '(not set)'}` | "
        f"DateTime col: `{datetime_col or '(not set)'}`\n\n"
        f"{panel_line}{segment_line}---\n\n"
    ]

    progress(0, desc="Initialising agents…")

    def _cb(text: str) -> None:
        q.put(("update", text))

    def _worker() -> None:
        try:
            result = run_analysis(
                tmp.name, task,
                target_col=target_col or "",
                datetime_col=datetime_col or "",
                group_id_col=group_id_col or "",
                signal_cols=signal_cols or "auto",
                ts_task_mode=ts_mode_norm,
                pipeline_override=override or "",
                segment_eval_cols=segment_eval_cols or "",
                step_callback=_cb,
            )
            q.put(("done", result))
        except Exception:
            import traceback
            q.put(("error", traceback.format_exc()))

    t = threading.Thread(target=_worker, daemon=True)
    t.start()

    _stage_pct = {"BiasDetective": 0.10, "DataArchitect": 0.30,
                  "DLScientist": 0.55, "HPOSpecialist": 0.80,
                  "ModelAuditor": 0.95}
    bias_md = ""

    yield ("".join(parts), f"Running | {pipeline.upper()}",
           gr.update(interactive=False), gr.update(interactive=True),
           [], None, bias_md)

    while True:
        try:
            mtype, content = q.get(timeout=0.4)
        except queue.Empty:
            if not t.is_alive():
                break
            yield ("".join(parts), f"Running | {pipeline.upper()}",
                   gr.update(interactive=False), gr.update(interactive=True),
                   [], None, bias_md)
            continue

        if mtype == "update":
            for agent_name, pct in _stage_pct.items():
                if agent_name.lower() in content.lower():
                    progress(pct, desc=f"{agent_name} working…")
                    break
            parts.append(f"\n{content}\n")
            # Update bias panel if skepticism report just appeared
            try:
                sr = _REPL_NS.get("RESULTS", {}).get("skepticism_report", {})
                if sr:
                    verdict = sr.get("verdict", "")
                    warns = sr.get("warnings", [])
                    crits = sr.get("critical", [])
                    bias_md = (
                        f"**BiasDetective Verdict:** `{verdict}`\n\n"
                        + ("\n".join(f"- ⚠ {w}" for w in warns) if warns else "- No warnings")
                        + ("\n\n**CRITICAL:**\n" + "\n".join(f"- 🔴 {c}" for c in crits) if crits else "")
                    )
            except Exception:
                pass
            yield ("".join(parts), f"Running | {pipeline.upper()}",
                   gr.update(interactive=False), gr.update(interactive=True),
                   [], None, bias_md)

        elif mtype == "done":
            progress(1.0, desc="Complete!")
            result: dict = content
            parts.append(
                f"\n\n---\n\n**Analysis complete.** "
                f"Run `{result['run_id']}` | Log → `{result['log_file']}`\n"
            )
            parts.append(_format_verified_results(result))
            artifacts = _scan_artifacts()
            zip_path = result.get("zip_path", "")
            yield ("".join(parts),
                   f"Done | Run ID: {result['run_id']}",
                   gr.update(interactive=True), gr.update(interactive=False),
                   artifacts,
                   zip_path if zip_path and Path(zip_path).exists() else None,
                   bias_md)
            break

        elif mtype == "error":
            parts.append(f"\n\n**[ERROR]**\n```\n{content}\n```\n")
            yield ("".join(parts), "Error",
                   gr.update(interactive=True), gr.update(interactive=False),
                   [], None, bias_md)
            break

    try:
        os.unlink(tmp.name)
    except OSError:
        pass


# ═════════════════════════════════════════════════════════════════════════════
# UI BUILDER
# ═════════════════════════════════════════════════════════════════════════════

def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Multi-Agent Data Science System v3") as demo:

        gr.Markdown("""
# Multi-Agent Data Science System — Analyst Grade v3
**BiasDetective → DataArchitect → DLScientist → HPOSpecialist → ModelAuditor**

> Deterministic target handling · Pre-flight bias audit · SHAP/Grad-CAM interpretability ·
  6-model benchmark · Optuna HPO · MLflow tracking · ONNX export · Visual artifact gallery
        """)

        with gr.Tabs():

            # ══════════════════════════════════════════════════════════════════
            # TAB 1 — PIPELINE RUNNER
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("Pipeline Runner"):
                with gr.Row(equal_height=False):

                    # Left column — config
                    with gr.Column(scale=1, min_width=310):

                        with gr.Group():
                            gr.Markdown("### LLM Provider")
                            llm_provider = gr.Dropdown(
                                choices=["OpenAI", "Anthropic", "Groq", "Gemini", "Ollama"],
                                value="OpenAI", label="Provider")
                            llm_model = gr.Textbox(
                                label="Model", value="gpt-4o",
                                placeholder="gpt-4o / claude-sonnet-4-6 / llama-3.3-70b-versatile / gemini-2.0-flash / llama3")
                            api_key_in = gr.Textbox(
                                label="API Key",
                                placeholder="sk-…  (blank for Ollama)", type="password")
                            base_url_in = gr.Textbox(
                                label="Base URL (Ollama only)",
                                placeholder="http://localhost:11434", value="")

                        with gr.Group():
                            gr.Markdown("### Data & Task")
                            file_in = gr.File(
                                label="Upload data file",
                                file_types=ACCEPTED_EXTENSIONS, type="filepath")
                            pipeline_lbl = gr.Textbox(
                                label="Auto-detected pipeline",
                                value="Upload a file to detect pipeline",
                                interactive=False)
                            task_in = gr.Textbox(
                                label="Task description",
                                placeholder="Describe the analysis goal…",
                                lines=4, max_lines=10)
                            gr.Examples(
                                examples=[[t] for t in SAMPLE_TASKS],
                                inputs=[task_in], label="Example tasks")

                        with gr.Group():
                            gr.Markdown("### Column Configuration")
                            target_col_in = gr.Textbox(
                                label="Target column name",
                                placeholder="e.g. quality, label, price, class",
                                info="Required for tabular/spectral/time-series. "
                                     "Leave blank for image pipelines.")
                            datetime_col_in = gr.Textbox(
                                label="Datetime column name (time-series only)",
                                placeholder="e.g. timestamp, date, time",
                                info="Optional. Used to sort and parse time index.")

                        with gr.Group():
                            gr.Markdown("### Multi-Stream / Panel Time-Series")
                            gr.Markdown(
                                "_Fill Group ID in only if your file is LONG format "
                                "(group_id | time | signal_1..signal_n | target), "
                                "many rows per cycle. Files where each row already "
                                "IS one cycle with signals packed into array-string "
                                "cells (e.g. '{1.2,3.4,...}') are auto-detected — "
                                "leave Group ID blank for those._")
                            group_id_col_in = gr.Textbox(
                                label="Group ID column (cycle / sample / batch)",
                                placeholder="e.g. cycle_id, batch_id, machine_run_id")
                            signal_cols_in = gr.Textbox(
                                label="Signal columns",
                                value="auto",
                                placeholder="auto, or comma-separated: temp_global,temp_hot_air,steam_temp,steam_pressure",
                                info="'auto' detects all numeric non-id/time/target columns.")
                            ts_task_mode_in = gr.Radio(
                                choices=["Auto", "Forecast", "Classify"],
                                value="Auto", label="Time-series task mode",
                                info="Forecast = predict future values. "
                                     "Classify = one label per group (e.g. OK/NOK per cycle).")
                            pipeline_override_in = gr.Dropdown(
                                choices=["Auto-detect", "tabular", "spectral",
                                        "timeseries_forecast", "timeseries_classify", "image"],
                                value="Auto-detect", label="Pipeline override",
                                info="Force a specific pipeline instead of relying on auto-detection.")
                            segment_eval_cols_in = gr.Textbox(
                                label="Segment evaluation column(s)",
                                placeholder="e.g. machine_number",
                                info="Also break down final test performance by these "
                                     "column(s) (e.g. per-machine), on top of the "
                                     "global metric. Never used as a training feature. "
                                     "Comma-separate for multiple columns.")

                        with gr.Row():
                            run_btn = gr.Button("Run Analysis", variant="primary", scale=3)
                            stop_btn = gr.Button("Stop", variant="stop", scale=1,
                                                 interactive=False)
                        status_box = gr.Textbox(label="Status", value="Idle",
                                                interactive=False)

                        # BiasDetective summary panel
                        gr.Markdown("### BiasDetective Pre-Flight")
                        bias_panel = gr.Markdown(
                            value="_BiasDetective output will appear here during run._",
                            elem_classes=["bias-panel"])

                    # Right column — live thoughts
                    with gr.Column(scale=2):
                        gr.Markdown("### Agent Thoughts (live stream)")
                        thoughts_md = gr.Markdown(
                            value="_Start a run to see live agent output._",
                            elem_classes=["thoughts-pane"])

                # Wire pipeline detector
                _detect_inputs = [file_in, task_in, group_id_col_in,
                                  ts_task_mode_in, pipeline_override_in, target_col_in]
                file_in.change(_detect_pipeline_label, _detect_inputs, pipeline_lbl)
                task_in.change(_detect_pipeline_label, _detect_inputs, pipeline_lbl)
                group_id_col_in.change(_detect_pipeline_label, _detect_inputs, pipeline_lbl)
                ts_task_mode_in.change(_detect_pipeline_label, _detect_inputs, pipeline_lbl)
                pipeline_override_in.change(_detect_pipeline_label, _detect_inputs, pipeline_lbl)
                target_col_in.change(_detect_pipeline_label, _detect_inputs, pipeline_lbl)

                # Wire run
                run_btn.click(
                    fn=_stream,
                    inputs=[file_in, task_in, target_col_in, datetime_col_in,
                            group_id_col_in, signal_cols_in, ts_task_mode_in, pipeline_override_in,
                            segment_eval_cols_in,
                            llm_provider, llm_model, api_key_in, base_url_in],
                    outputs=[thoughts_md, status_box, run_btn, stop_btn,
                             # gallery and download on tab 2 and 5 updated via state
                             gr.State(), gr.State(), bias_panel])

                # Wire stop
                stop_btn.click(
                    fn=lambda: (gr.update(interactive=True),
                                gr.update(interactive=False), "Stopped"),
                    outputs=[run_btn, stop_btn, status_box])

            # ══════════════════════════════════════════════════════════════════
            # TAB 2 — VISUAL ARTIFACTS GALLERY
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("Visual Artifacts"):
                gr.Markdown(
                    "All plots generated during the run: preprocessing comparisons, "
                    "SHAP summaries, loss curves, confusion matrices, Grad-CAM. "
                    "Refresh after run completes.")
                refresh_gallery_btn = gr.Button("Refresh Gallery", variant="secondary")
                artifact_gallery = gr.Gallery(
                    label="Run Artifacts",
                    columns=3,
                    height="auto",
                    object_fit="contain",
                    show_label=True)
                refresh_gallery_btn.click(
                    fn=_scan_artifacts,
                    outputs=[artifact_gallery])

            # ══════════════════════════════════════════════════════════════════
            # TAB 3 — BENCHMARK LEADERBOARD
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("Benchmark Leaderboard"):
                gr.Markdown("6-model CV sweep by DataArchitect. Refresh after run.")
                with gr.Row():
                    refresh_lb = gr.Button("Refresh", variant="secondary")
                    top_model_box = gr.Textbox(
                        label="Top-1 model selected for HPO", interactive=False)
                lb_table = gr.Dataframe(
                    headers=["Model", "CV Score (mean)", "CV Score (std)"],
                    label="Benchmark Results", interactive=False)
                with gr.Row():
                    hpo_box = gr.JSON(label="HPO Best Params")
                    hpo_gain = gr.Number(label="HPO gain vs baseline",
                                         precision=4, interactive=False)

                def _refresh_lb():
                    rows = _get_leaderboard()
                    top = rows[0][0] if rows else "None"
                    hpo = _get_hpo()
                    baseline = rows[0][1] if rows else 0
                    gain = round((hpo.get("best_cv_score") or baseline) - (baseline or 0), 4)
                    return rows, top, hpo, gain

                refresh_lb.click(_refresh_lb,
                                 outputs=[lb_table, top_model_box, hpo_box, hpo_gain])

            # ══════════════════════════════════════════════════════════════════
            # TAB 4 — EXPERIMENT TRACKER (MLflow)
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("Experiment Tracker"):
                gr.Markdown(
                    "MLflow local store at `./mlruns`. "
                    "Start the UI: `mlflow ui --backend-store-uri ./mlruns` → http://localhost:5000")
                with gr.Row():
                    refresh_mlf = gr.Button("Refresh Runs", variant="secondary")
                    mlflow_uri = gr.Textbox(
                        label="Tracking URI",
                        value=str(Path("./mlruns").resolve()),
                        interactive=False)
                mlf_table = gr.Dataframe(
                    headers=["run_id", "run_name", "AUC", "Accuracy",
                             "F1", "RMSE", "start_time"],
                    label="MLflow Runs", interactive=False)
                unc_display = gr.JSON(label="Uncertainty (Bootstrap 95% CIs)")

                def _refresh_mlf():
                    return _get_mlflow_runs(), _get_uncertainty()

                refresh_mlf.click(_refresh_mlf, outputs=[mlf_table, unc_display])

            # ══════════════════════════════════════════════════════════════════
            # TAB 5 — AUDIT REPORT + DOWNLOAD
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("Audit Report & Download"):
                gr.Markdown(
                    "Model Auditor structured verdict with 7 deterministic checks, "
                    "Scientific Brief, and one-click report download.")

                with gr.Row():
                    refresh_audit_btn = gr.Button("Refresh Audit", variant="secondary")
                    verdict_box = gr.Textbox(label="Overall Verdict", interactive=False)

                with gr.Row():
                    leakage_box = gr.JSON(label="Leakage Detector Result")
                    unc_audit_box = gr.JSON(label="Uncertainty CIs")
                    bias_json_box = gr.JSON(label="BiasDetective Report")

                audit_md = gr.Markdown(
                    value="_Run a pipeline to see the audit report._")

                gr.Markdown("---")
                gr.Markdown("### Download Full Report Package")
                gr.Markdown(
                    "ZIP contains: `log.json`, all plots, model export "
                    "(`model_export.onnx/.pt/.pkl`), `README.md`, `executive_summary.md`, "
                    "`audit_report.txt`.")

                with gr.Row():
                    create_zip_btn = gr.Button("Create & Download Report ZIP",
                                               variant="primary")
                    download_file = gr.File(label="Report ZIP", interactive=False)

                def _refresh_audit():
                    ns = _REPL_NS.get("RESULTS", {})
                    unc = ns.get("uncertainty", {})
                    bias_report = ns.get("skepticism_report", {})
                    verdict = "UNKNOWN"
                    audit_text = "_No audit report yet._"
                    leakage = {}
                    try:
                        log_data = json.loads(Path("log.json").read_text())
                        if log_data:
                            last = log_data[-1]
                            fo = last.get("final_output", "")
                            audit_text = fo
                            if "CONDITIONAL_PASS" in fo:
                                verdict = "CONDITIONAL_PASS"
                            elif "PASS" in fo:
                                verdict = "PASS"
                            elif "FAIL" in fo:
                                verdict = "FAIL"
                    except Exception:
                        pass
                    # Try to extract leakage JSON from REPL namespace
                    try:
                        leakage_code = """
import json as _j
_lr = {}
try:
    _tr = X_train; _te = X_test
    import numpy as np
    _tr2d = np.array(_tr).reshape(len(_tr),-1).astype(float)
    _te2d = np.array(_te).reshape(len(_te),-1).astype(float)
    _overlap = len(set(map(tuple,np.round(_tr2d,6))) & set(map(tuple,np.round(_te2d,6))))
    _lr = {"exact_row_overlap": _overlap, "leakage_critical": _overlap>0}
except: pass
print(_j.dumps(_lr))
"""
                        from agents_logic import _run_code
                        raw = _run_code(leakage_code)
                        if raw and not raw.startswith("["):
                            leakage = json.loads(raw)
                    except Exception:
                        pass
                    return verdict, leakage, unc, bias_report, audit_text

                def _create_zip():
                    try:
                        log_data = json.loads(Path("log.json").read_text())
                        run_id = log_data[-1].get("run_id", "manual") if log_data else "manual"
                        final_output = log_data[-1].get("final_output", "") if log_data else ""
                    except Exception:
                        run_id = "manual"
                        final_output = ""
                    zip_path = create_report_zip(run_id, final_output)
                    return zip_path if Path(zip_path).exists() else None

                refresh_audit_btn.click(
                    _refresh_audit,
                    outputs=[verdict_box, leakage_box, unc_audit_box,
                             bias_json_box, audit_md])
                create_zip_btn.click(_create_zip, outputs=[download_file])

                gr.Markdown("---")
                gr.Markdown("### log.json (full history)")
                refresh_log_btn = gr.Button("Refresh log.json", variant="secondary")
                log_code = gr.Code(language="json", label="log.json",
                                   interactive=False, lines=20)
                refresh_log_btn.click(_load_log, outputs=[log_code])

            # ══════════════════════════════════════════════════════════════════
            # TAB 6 — MODEL EXPORT
            # ══════════════════════════════════════════════════════════════════
            with gr.Tab("Model Export"):
                gr.Markdown("Export is triggered automatically by DLScientist. "
                            "Use this panel to verify or re-export.")
                with gr.Row():
                    export_fmt = gr.Dropdown(
                        choices=["onnx_sklearn", "torchscript", "pickle"],
                        value="onnx_sklearn", label="Format")
                    export_var = gr.Textbox(
                        label="Model variable", value="RESULTS['model']")
                with gr.Row():
                    export_btn = gr.Button("Re-export Model", variant="primary")
                    check_btn = gr.Button("Check Existing Export", variant="secondary")
                export_status = gr.Textbox(label="Export status", interactive=False)
                export_dl = gr.File(label="Download export", interactive=False)

                def _trigger_export(fmt, var):
                    from agents_logic import model_export_tool
                    result = model_export_tool(model_var=var,
                                               export_format=fmt,
                                               sample_input_var="X_test")
                    p = _get_export_path()
                    return result, p

                def _check_export():
                    p = _get_export_path()
                    if p:
                        size = Path(p).stat().st_size / 1024
                        return f"Found: {p} ({size:.1f} KB)", p
                    return "No export file found.", None

                export_btn.click(_trigger_export, [export_fmt, export_var],
                                 [export_status, export_dl])
                check_btn.click(_check_export, outputs=[export_status, export_dl])

    return demo


# ═════════════════════════════════════════════════════════════════════════════
# ENTRYPOINT
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Multi-Agent Data Science System v3")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    print("=" * 65)
    print("  Multi-Agent Data Science System — Analyst Grade v3")
    print(f"  URL   : http://localhost:{args.port}")
    print(f"  MLflow: mlflow ui --backend-store-uri ./mlruns")
    print("=" * 65)

    demo = build_ui()
    demo.queue(default_concurrency_limit=4)
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
        debug=args.debug,
        show_error=True,
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="slate"),
        css=_CSS,
    )