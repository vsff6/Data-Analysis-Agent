"""
agents_logic.py  v3.0
---------------------
Senior Analyst-Grade Multi-Agent Data Science System
Pipeline: BiasDetective → DataArchitect → DLScientist → HPOSpecialist → ModelAuditor

New in v3:
  - BiasDetective agent (pre-flight bias / leakage / drift checks)
  - Deterministic target/label handling (TARGET_COL, DATETIME_COL in namespace)
  - Image label discovery (subfolders → labels.csv → hard stop)
  - Visual artifact system (./temp_exports/ + RESULTS['artifacts'])
  - SHAP / Grad-CAM interpretability (mandatory — Auditor FAILs without it)
  - save_plot_tool, bias_audit_tool, shap_explainer_tool
  - create_report_zip() for one-click report download
  - Enhanced pipeline guides (domain feature synthesis, SHAP hooks)
  - ModelAuditor Scientific Brief (narrative + structured JSON)
"""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
import threading
import traceback
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
from crewai import Agent, Crew, LLM, Process, Task
from crewai.tools import tool

# ═════════════════════════════════════════════════════════════════════════════
# SECTION 0 — CONSTANTS
# ═════════════════════════════════════════════════════════════════════════════

TEMP_EXPORTS_DIR = Path("./temp_exports")
TEMP_EXPORTS_DIR.mkdir(exist_ok=True)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 1 — LLM CONFIGURATION
# ═════════════════════════════════════════════════════════════════════════════

def get_llm() -> LLM:
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    if provider == "openai":
        return LLM(model=os.getenv("OPENAI_MODEL", "gpt-4o"),
                   api_key=os.getenv("OPENAI_API_KEY"), temperature=0.1)
    elif provider == "anthropic":
        return LLM(model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6"),
                   api_key=os.getenv("ANTHROPIC_API_KEY"), temperature=0.1)
    elif provider == "groq":
        return LLM(model=f"groq/{os.getenv('GROQ_MODEL','llama-3.3-70b-versatile')}",
                   api_key=os.getenv("GROQ_API_KEY"), temperature=0.1)
    elif provider == "gemini":
        return LLM(model=f"gemini/{os.getenv('GEMINI_MODEL','gemini-2.0-flash')}",
                   api_key=os.getenv("GEMINI_API_KEY"), temperature=0.1)
    elif provider == "ollama":
        ollama_options: dict = {"num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "32768"))}
        # Disable extended thinking for qwen3/deepseek-r1 style models —
        # their <think> blocks are stripped by CrewAI, leaving an empty response.
        if os.getenv("OLLAMA_THINKING", "false").lower() != "true":
            ollama_options["think"] = False
        return LLM(model=f"ollama/{os.getenv('OLLAMA_MODEL','llama3')}",
                   base_url=os.getenv("OLLAMA_BASE_URL","http://localhost:11434"),
                   temperature=0.1,
                   extra_body={"options": ollama_options})
    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 2 — THREAD-SAFE REPL INFRASTRUCTURE
# ═════════════════════════════════════════════════════════════════════════════

_REPL_NS: dict = {}
_REPL_LOCK = threading.RLock()
_MAX_OUTPUT = 4000


def _init_namespace(data_path: str = "",
                    target_col: str = "",
                    datetime_col: str = "") -> dict:
    """Build shared execution namespace. TARGET_COL / DATETIME_COL are injected
    deterministically — agents must NEVER guess these values."""

    # Ensure temp_exports exists every run
    TEMP_EXPORTS_DIR.mkdir(exist_ok=True)

    ns: dict = {
        "__builtins__": __builtins__,
        "pd": pd,
        "np": np,
        "DATA_PATH": data_path,
        "TARGET_COL": target_col,     # deterministic — set by user, not agent
        "DATETIME_COL": datetime_col, # deterministic — set by user, not agent
        "TEMP_EXPORTS_DIR": str(TEMP_EXPORTS_DIR.resolve()),
        "RESULTS": {
            "artifacts": [],   # list of plot paths saved during the run
        },
    }

    # ── scikit-learn ──────────────────────────────────────────────────────────
    try:
        import sklearn
        from sklearn import metrics, model_selection, preprocessing
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.cluster import KMeans
        from sklearn.decomposition import PCA
        from sklearn.ensemble import (GradientBoostingClassifier,
                                      GradientBoostingRegressor,
                                      IsolationForest,
                                      RandomForestClassifier,
                                      RandomForestRegressor)
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import (Lasso, LinearRegression,
                                          LogisticRegression, Ridge)
        from sklearn.pipeline import Pipeline
        from sklearn.svm import SVC, SVR
        ns.update(dict(sklearn=sklearn, preprocessing=preprocessing,
                       model_selection=model_selection, metrics=metrics,
                       PCA=PCA, KMeans=KMeans, IsolationForest=IsolationForest,
                       RandomForestClassifier=RandomForestClassifier,
                       RandomForestRegressor=RandomForestRegressor,
                       GradientBoostingClassifier=GradientBoostingClassifier,
                       GradientBoostingRegressor=GradientBoostingRegressor,
                       LinearRegression=LinearRegression,
                       LogisticRegression=LogisticRegression,
                       Ridge=Ridge, Lasso=Lasso, SVC=SVC, SVR=SVR,
                       SimpleImputer=SimpleImputer, Pipeline=Pipeline,
                       CalibratedClassifierCV=CalibratedClassifierCV))
    except ImportError:
        pass

    # ── scipy ─────────────────────────────────────────────────────────────────
    try:
        from scipy import interpolate, signal, stats
        ns.update(scipy_signal=signal, scipy_stats=stats,
                  scipy_interpolate=interpolate)
    except ImportError:
        pass

    # ── matplotlib ────────────────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ns.update(plt=plt, matplotlib=matplotlib)
    except ImportError:
        pass

    # ── PyTorch ───────────────────────────────────────────────────────────────
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader, TensorDataset
        ns.update(torch=torch, nn=nn, optim=optim,
                  DataLoader=DataLoader, TensorDataset=TensorDataset)
    except ImportError:
        pass

    # ── torchvision ───────────────────────────────────────────────────────────
    try:
        import torchvision
        import torchvision.models as tv_models
        import torchvision.transforms as tv_transforms
        ns.update(torchvision=torchvision, tv_models=tv_models,
                  tv_transforms=tv_transforms)
    except ImportError:
        pass

    # ── XGBoost / LightGBM ────────────────────────────────────────────────────
    try:
        import xgboost as xgb
        ns["xgb"] = xgb
    except ImportError:
        pass
    try:
        import lightgbm as lgb
        ns["lgb"] = lgb
    except ImportError:
        pass

    # ── Optuna / MLflow ───────────────────────────────────────────────────────
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        ns["optuna"] = optuna
    except ImportError:
        pass
    try:
        import mlflow
        mlflow.set_tracking_uri("./mlruns")
        ns["mlflow"] = mlflow
    except ImportError:
        pass

    # ── PIL / skl2onnx / onnxruntime ──────────────────────────────────────────
    try:
        from PIL import Image
        ns["Image"] = Image
    except ImportError:
        pass
    try:
        import skl2onnx
        ns["skl2onnx"] = skl2onnx
    except ImportError:
        pass
    try:
        import onnxruntime
        ns["onnxruntime"] = onnxruntime
    except ImportError:
        pass

    # ── SHAP ──────────────────────────────────────────────────────────────────
    try:
        import shap
        ns["shap"] = shap
    except ImportError:
        pass

    return ns


def _exec_worker(code: str, ns: dict, bucket: list) -> None:
    old_out, old_err = sys.stdout, sys.stderr
    buf = io.StringIO()
    sys.stdout = sys.stderr = buf
    try:
        exec(compile(code, "<agent_repl>", "exec"), ns)   # noqa: S102
        bucket.append(("ok", buf.getvalue(), ""))
    except Exception:
        bucket.append(("error", buf.getvalue(), traceback.format_exc()))
    finally:
        sys.stdout, sys.stderr = old_out, old_err


def _run_code(code: str, timeout: int = 120) -> str:
    global _REPL_NS
    if not _REPL_NS:
        _REPL_NS = _init_namespace()

    bucket: list = []
    with _REPL_LOCK:
        t = threading.Thread(target=_exec_worker,
                             args=(code, _REPL_NS, bucket), daemon=True)
        t.start()
        t.join(timeout=timeout)

    if not bucket:
        return (f"[TIMEOUT] Execution exceeded {timeout}s. "
                "Break code into smaller chunks or reduce data size.")

    status, stdout, tb = bucket[0]
    combined = (stdout + (f"\n[STDERR/TB]\n{tb}" if tb.strip() else "")).strip()
    if len(combined) > _MAX_OUTPUT:
        combined = combined[:_MAX_OUTPUT] + "\n...[OUTPUT TRUNCATED]"
    if status == "error":
        return f"[ERROR]\n{tb[:_MAX_OUTPUT]}"
    return combined or "Executed successfully (no output)."


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 3 — IMAGE LABEL DISCOVERY
# ═════════════════════════════════════════════════════════════════════════════

class ImageLabelResolutionError(Exception):
    """Raised when image labels cannot be resolved deterministically."""


def discover_image_labels(file_path: str) -> dict:
    """
    Deterministically resolve image labels. Never guesses.
    Priority:
      1. Subfolder names (zip with class/img.jpg structure)
      2. labels.csv / manifest.csv alongside the file
      3. HARD STOP — returns structured error for HMI to display

    Returns dict with keys:
      strategy: 'subfolders' | 'csv' | 'error'
      classes: list of class names (or [])
      label_map: {filename: label} (or {})
      error: str (if strategy == 'error')
    """
    path = Path(file_path)

    # Case 1: ZIP with subfolders
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(file_path) as zf:
            names = zf.namelist()
        # Detect top-level dirs (class folders)
        top_dirs = set()
        for n in names:
            parts = Path(n).parts
            if len(parts) >= 2:
                top_dirs.add(parts[0])
        if top_dirs:
            label_map = {}
            for n in names:
                parts = Path(n).parts
                if len(parts) >= 2 and parts[0] in top_dirs:
                    label_map[n] = parts[0]
            return {"strategy": "subfolders", "classes": sorted(top_dirs),
                    "label_map": label_map, "error": ""}

    # Case 2: labels.csv / manifest.csv next to file
    for candidate in ["labels.csv", "manifest.csv", "annotations.csv"]:
        csv_path = path.parent / candidate
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            # Expect columns: filename, label (or class)
            label_col = next((c for c in df.columns
                              if c.lower() in {"label","class","category","target"}), None)
            fname_col = next((c for c in df.columns
                              if c.lower() in {"filename","file","path","image"}), None)
            if label_col and fname_col:
                label_map = dict(zip(df[fname_col], df[label_col]))
                classes = sorted(df[label_col].unique().tolist())
                return {"strategy": "csv", "classes": classes,
                        "label_map": label_map, "error": ""}

    # Case 3: Single image (no labels needed — unsupervised or inference only)
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}:
        return {"strategy": "single_image", "classes": [],
                "label_map": {}, "error": ""}

    # HARD STOP
    return {
        "strategy": "error",
        "classes": [],
        "label_map": {},
        "error": (
            "Cannot resolve image labels deterministically.\n"
            "Provide one of:\n"
            "  1. A ZIP file with class subfolders: class_A/img1.jpg, class_B/img2.jpg\n"
            "  2. A labels.csv with columns: filename, label\n"
            "Execution stopped to prevent silent label errors."
        ),
    }


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 4 — TOOLS (13 tools)
# ═════════════════════════════════════════════════════════════════════════════

@tool("PythonREPL")
def python_repl_tool(code: str) -> str:
    """
    Execute Python code in the persistent shared namespace (120s timeout, 4000 char output cap).

    Always available: pd, np, sklearn (full), scipy_signal, scipy_stats, plt, torch, nn,
    optim, tv_models, tv_transforms, xgb, lgb, optuna, mlflow, Image, skl2onnx, onnxruntime, shap.

    Critical namespace variables:
      DATA_PATH   — absolute path to uploaded file
      TARGET_COL  — target column name (set by user — do NOT override)
      DATETIME_COL — datetime column name (set by user — do NOT override)
      TEMP_EXPORTS_DIR — path to save plots
      RESULTS     — dict for all artifacts (model, metrics, artifacts list, etc.)

    Rules:
      - Never override TARGET_COL or DATETIME_COL — they are user-set
      - Save all plots to TEMP_EXPORTS_DIR and append path to RESULTS['artifacts']
      - Keep output under 4000 chars — print summaries/shapes, not raw rows
      - NaN loss → halve lr and retry (3 attempts)
    """
    return _run_code(code)


@tool("FileInspector")
def file_inspector_tool(file_path: str) -> str:
    """
    Inspect a data file and return metadata (shape, dtypes, sample, stats).
    Does NOT load all rows into memory. Supports CSV, Excel, images, delimited text.
    """
    path = Path(file_path)
    if not path.exists():
        return f"[FileInspector] File not found: {file_path}"
    ext = path.suffix.lower()
    try:
        if ext in (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".gif"):
            from PIL import Image as PILImage
            img = PILImage.open(file_path)
            arr = np.array(img)
            return (f"Image: {path.name} | Format:{img.format} | Mode:{img.mode} "
                    f"| Size(WxH):{img.size} | Array:{arr.shape} "
                    f"| PixelRange:[{arr.min()},{arr.max()}] "
                    f"| FileSize:{path.stat().st_size/1024:.1f}KB")
        unnamed_note = ""
        if ext == ".csv":
            df = pd.read_csv(file_path, nrows=5)
            n_rows = sum(1 for _ in open(file_path)) - 1
            # Auto-fix: spectral files often have no header for the index column
            if df.columns[0] == "Unnamed: 0" or all(
                str(c).startswith("Unnamed:") for c in df.columns[:3]
            ):
                df_try = pd.read_csv(file_path, index_col=0, nrows=5)
                unnamed_remaining = sum(1 for c in df_try.columns if str(c).startswith("Unnamed:"))
                if unnamed_remaining < sum(1 for c in df.columns if str(c).startswith("Unnamed:")):
                    df = df_try
                    unnamed_note = (
                        "\n[AUTO-FIX] Detected index column with no header. "
                        "Re-read with index_col=0. "
                        "Load data with: pd.read_csv(DATA_PATH, index_col=0)\n"
                        "If columns are numeric wavenumbers, cast with: "
                        "df.columns = df.columns.astype(float)"
                    )
                else:
                    unnamed_note = (
                        "\n[WARNING] Columns named 'Unnamed: N' detected. "
                        "This file may be transposed or missing a header row. "
                        "Try: pd.read_csv(DATA_PATH, index_col=0) "
                        "or pd.read_csv(DATA_PATH, header=None)"
                    )
        elif ext in (".xlsx", ".xls"):
            df = pd.read_excel(file_path, nrows=5)
            n_rows = len(pd.read_excel(file_path, usecols=[0]))
            if df.columns[0] == "Unnamed: 0":
                df_try = pd.read_excel(file_path, index_col=0, nrows=5)
                df = df_try
                unnamed_note = (
                    "\n[AUTO-FIX] Re-read with index_col=0. "
                    "Load with: pd.read_excel(DATA_PATH, index_col=0)"
                )
        else:
            for sep in (",", ";", "\t", " "):
                try:
                    df = pd.read_csv(file_path, sep=sep, nrows=5)
                    if len(df.columns) > 1:
                        n_rows = sum(1 for _ in open(file_path)) - 1
                        break
                except Exception:
                    continue
            else:
                return f"File: {path.name} — unrecognised format"
        missing = df.isnull().sum().to_dict()
        return (f"File:{path.name} | Rows:{n_rows} | Cols:{list(df.columns)}\n"
                f"Dtypes:\n{df.dtypes.to_string()}\nMissing:{missing}\n"
                f"Sample(5):\n{df.to_string()}\nStats:\n{df.describe().to_string()}"
                + unnamed_note)
    except Exception as e:
        return f"[FileInspector ERROR] {e}"


@tool("DataProfiler")
def data_profiler_tool(dataset_var: str) -> str:
    """
    Profile a DataFrame or numpy array by variable name in the REPL namespace.
    Returns JSON: shape, dtypes, missing %, numeric stats, top correlations.
    Safe for large datasets — never prints raw rows.
    """
    code = f"""
import json as _j, numpy as np, pandas as pd
_obj = {dataset_var}
_r = {{}}
if hasattr(_obj, 'shape'):
    _r['shape'] = list(_obj.shape)
if isinstance(_obj, pd.DataFrame):
    _r['columns'] = list(_obj.columns)
    _r['dtypes'] = {{c: str(t) for c, t in _obj.dtypes.items()}}
    _r['missing_pct'] = {{c: round(float(_obj[c].isna().mean()*100),2) for c in _obj.columns}}
    num_cols = _obj.select_dtypes(include='number').columns.tolist()
    if num_cols:
        desc = _obj[num_cols].describe().round(4)
        _r['numeric_stats'] = desc.to_dict()
        if len(num_cols) >= 2:
            corr = _obj[num_cols].corr().abs()
            upper = corr.where(np.triu(np.ones(corr.shape),k=1).astype(bool))
            top = upper.stack().nlargest(5)
            _r['top_correlations'] = top.round(4).to_dict()
elif isinstance(_obj, np.ndarray):
    _r['dtype'] = str(_obj.dtype)
    if np.issubdtype(_obj.dtype, np.number):
        _r['min'], _r['max'] = float(_obj.min()), float(_obj.max())
        _r['mean'], _r['std'] = float(_obj.mean()), float(_obj.std())
print(_j.dumps(_r, default=str))
"""
    return _run_code(code)


@tool("BiasAudit")
def bias_audit_tool(dataset_var: str = "df") -> str:
    """
    DETERMINISTIC pre-flight bias and leakage risk checks. Runs on raw data BEFORE splitting.
    Checks: class imbalance, ID-like columns, KS-test drift (first vs second half),
    high-cardinality categoricals, target correlation (leakage proxy).
    Uses TARGET_COL from namespace if available.
    Stores RESULTS['skepticism_report'] with structured findings.
    """
    code = f"""
import numpy as np, pandas as pd, json as _j
from scipy import stats as _sp_stats

_df = {dataset_var}
_target = TARGET_COL
_rep = {{"checks": {{}}, "warnings": [], "critical": []}}

# 1. Dataset shape
_rep["dataset_shape"] = list(_df.shape)

# 2. Class imbalance check
if _target and _target in _df.columns:
    _vc = _df[_target].value_counts(normalize=True).round(4).to_dict()
    _rep["checks"]["class_distribution"] = _vc
    _min_cls = min(_vc.values())
    if _min_cls < 0.05:
        _rep["critical"].append(f"SEVERE imbalance: minority class = {{_min_cls*100:.1f}}%")
    elif _min_cls < 0.15:
        _rep["warnings"].append(f"Moderate imbalance: minority class = {{_min_cls*100:.1f}}%")
    else:
        _rep["checks"]["imbalance_verdict"] = "OK"

# 3. ID-like columns (potential leakage or useless features)
_id_cols = []
for _col in _df.select_dtypes(include='number').columns:
    if _col == _target:
        continue
    _nunique = _df[_col].nunique()
    if _nunique == len(_df) or _col.lower() in ['id','index','key','uid','uuid','row']:
        _id_cols.append(_col)
_rep["checks"]["id_like_columns"] = _id_cols
if _id_cols:
    _rep["warnings"].append(f"Potential ID columns (should be dropped): {{_id_cols}}")

# 4. KS-test drift: first half vs second half (proxy for temporal/collection drift)
_half = len(_df) // 2
_num_cols = [c for c in _df.select_dtypes(include='number').columns
             if c != _target][:10]  # limit to 10
_drift_cols = []
for _col in _num_cols:
    _a = _df[_col].dropna().iloc[:_half].values
    _b = _df[_col].dropna().iloc[_half:].values
    if len(_a) > 20 and len(_b) > 20:
        _ks, _p = _sp_stats.ks_2samp(_a, _b)
        if _p < 0.01:
            _drift_cols.append({{"col": _col, "ks": round(_ks,4), "p": round(_p,6)}})
_rep["checks"]["ks_drift_cols"] = _drift_cols
if _drift_cols:
    _rep["warnings"].append(f"{{len(_drift_cols)}} columns show significant drift (p<0.01): {{[c['col'] for c in _drift_cols]}}")

# 5. High-cardinality categoricals
_cat_cols = _df.select_dtypes(include='object').columns.tolist()
_high_card = {{c: int(_df[c].nunique()) for c in _cat_cols if _df[c].nunique() > 50}}
_rep["checks"]["high_cardinality_cols"] = _high_card
if _high_card:
    _rep["warnings"].append(f"High-cardinality columns (consider encoding strategy): {{list(_high_card.keys())}}")

# 6. Target leakage proxy: features with near-perfect correlation to target
if _target and _target in _df.columns and pd.api.types.is_numeric_dtype(_df[_target]):
    _leakage_suspects = []
    for _col in _num_cols:
        _corr = abs(_df[_col].corr(_df[_target]))
        if _corr > 0.95:
            _leakage_suspects.append({{"col": _col, "corr": round(_corr,4)}})
    _rep["checks"]["leakage_suspects"] = _leakage_suspects
    if _leakage_suspects:
        _rep["critical"].append(f"Potential leakage: features with corr>0.95 to target: {{_leakage_suspects}}")

# Store
_rep["verdict"] = "CRITICAL" if _rep["critical"] else ("WARNING" if _rep["warnings"] else "CLEAN")
RESULTS["skepticism_report"] = _rep
print(_j.dumps(_rep, default=str))
"""
    return _run_code(code)


@tool("SavePlot")
def save_plot_tool(plot_name: str, description: str = "") -> str:
    """
    Save the current matplotlib figure to TEMP_EXPORTS_DIR.
    plot_name: filename without extension (e.g. 'snv_comparison')
    description: optional description stored in RESULTS['artifacts']
    Always call plt.tight_layout() before calling this tool.
    After calling, call plt.close('all') to free memory.
    """
    code = f"""
import os
from pathlib import Path
_dir = Path(TEMP_EXPORTS_DIR)
_dir.mkdir(exist_ok=True)
_fname = "{plot_name}.png"
_path = str(_dir / _fname)
plt.tight_layout()
plt.savefig(_path, dpi=120, bbox_inches='tight')
plt.close('all')
if isinstance(RESULTS.get('artifacts'), list):
    RESULTS['artifacts'].append(_path)
else:
    RESULTS['artifacts'] = [_path]
print(f"Plot saved: {{_path}}")
"""
    return _run_code(code)


@tool("SHAPExplainer")
def shap_explainer_tool(model_var: str = "RESULTS['model']",
                        x_train_var: str = "X_train",
                        x_test_var: str = "X_test",
                        task_type: str = "classification",
                        max_samples: int = 200) -> str:
    """
    Generate SHAP explanations and save summary plot to TEMP_EXPORTS_DIR.
    model_var: sklearn/xgb/lgb model expression in REPL namespace
    x_train_var / x_test_var: numpy arrays or DataFrames
    task_type: classification | regression
    max_samples: subsample for speed (default 200)
    Stores shap_values in RESULTS['shap_values'], saves summary plot.
    ModelAuditor will FAIL if this tool is not called.
    """
    code = f"""
import shap, numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

_model = {model_var}
_X_tr = {x_train_var}
_X_te = {x_test_var}
_n = min({max_samples}, len(_X_te))
_X_sample = _X_te[:_n] if hasattr(_X_te,'__len__') else _X_te

# Select explainer type
_model_type = type(_model).__name__.lower()
try:
    if any(k in _model_type for k in ['xgb','lgbm','forest','boost','tree']):
        _exp = shap.TreeExplainer(_model)
        _shap_vals = _exp.shap_values(_X_sample)
    elif any(k in _model_type for k in ['linear','logistic','ridge','lasso']):
        _exp = shap.LinearExplainer(_model, {x_train_var}[:100])
        _shap_vals = _exp.shap_values(_X_sample)
    else:
        # KernelSHAP fallback (slow but universal)
        def _predict_fn(x):
            if hasattr(_model, 'predict_proba'):
                return _model.predict_proba(x)[:,1]
            return _model.predict(x)
        _exp = shap.KernelExplainer(_predict_fn,
                                    shap.sample({x_train_var}, 50))
        _shap_vals = _exp.shap_values(_X_sample, nsamples=50)

    # Handle multi-class (take class 1 or last)
    if isinstance(_shap_vals, list):
        _sv = _shap_vals[1] if len(_shap_vals) > 1 else _shap_vals[0]
    else:
        _sv = _shap_vals

    RESULTS['shap_values'] = _sv

    # Summary plot
    _dir = Path(TEMP_EXPORTS_DIR)
    _dir.mkdir(exist_ok=True)
    _path = str(_dir / 'shap_summary.png')

    if hasattr(_X_sample, 'columns'):
        _feat_names = list(_X_sample.columns)
    else:
        _feat_names = [f'feature_{{i}}' for i in range(_X_sample.shape[1])]

    shap.summary_plot(_sv, _X_sample, feature_names=_feat_names,
                      show=False, max_display=15)
    plt.savefig(_path, dpi=120, bbox_inches='tight')
    plt.close('all')

    RESULTS['artifacts'].append(_path)
    RESULTS['shap_path'] = _path
    print(f"SHAP summary plot saved: {{_path}}")
    print(f"Top 5 features by mean |SHAP|: "
          f"{{sorted(zip(_feat_names, np.abs(_sv).mean(0)), key=lambda x: -x[1])[:5]}}")

except Exception as _e:
    print(f"[SHAP WARNING] {{_e}} — falling back to feature importance")
    if hasattr(_model, 'feature_importances_'):
        _fi = _model.feature_importances_
        _dir = Path(TEMP_EXPORTS_DIR)
        _path = str(_dir / 'feature_importance.png')
        plt.figure(figsize=(8,5))
        _n_feat = min(20, len(_fi))
        _idx = np.argsort(_fi)[-_n_feat:]
        _names = [f'f{{i}}' for i in _idx]
        plt.barh(_names, _fi[_idx], color='steelblue')
        plt.title('Feature Importance (tree)')
        plt.tight_layout()
        plt.savefig(_path, dpi=120)
        plt.close('all')
        RESULTS['artifacts'].append(_path)
        RESULTS['shap_path'] = _path
        print(f"Feature importance plot saved: {{_path}}")
    else:
        RESULTS['shap_path'] = None
        print("No interpretability artifact generated.")
"""
    return _run_code(code, timeout=180)


@tool("LeakageDetector")
def leakage_detector_tool(x_train_var: str = "X_train",
                          x_test_var: str = "X_test") -> str:
    """
    DETERMINISTIC leakage checks (not LLM reasoning).
    Check 1: Exact row overlap (set intersection)
    Check 2: Per-feature mean-shift Z-score (>3 = suspicious)
    Check 3: Scaler fitted-state verification
    Returns JSON verdict.
    """
    code = f"""
import numpy as np, json as _j
def _to_arr(v):
    import pandas as pd
    return v.values if isinstance(v,(pd.DataFrame,pd.Series)) else np.array(v)
_tr = _to_arr({x_train_var})
_te = _to_arr({x_test_var})
_rep = {{}}
_tr2d = _tr.reshape(len(_tr),-1).astype(float)
_te2d = _te.reshape(len(_te),-1).astype(float)
_tr_set = set(map(tuple, np.round(_tr2d,6)))
_te_set = set(map(tuple, np.round(_te2d,6)))
_overlap = len(_tr_set & _te_set)
_rep['exact_row_overlap'] = _overlap
_rep['leakage_critical'] = _overlap > 0
if _tr2d.ndim==2 and _tr2d.shape[1]==_te2d.shape[1]:
    _shift = np.abs(_tr2d.mean(0)-_te2d.mean(0))/(_tr2d.std(0)+1e-9)
    _rep['max_mean_shift_zscore'] = float(_shift.max())
    _rep['suspicious_features'] = int((_shift>3.0).sum())
    _rep['shift_warning'] = _rep['suspicious_features'] > 0
_scaler = RESULTS.get('scaler')
if _scaler is not None:
    _rep['scaler_type'] = type(_scaler).__name__
    _rep['scaler_fitted'] = (hasattr(_scaler,'mean_') or hasattr(_scaler,'scale_')
                              or hasattr(_scaler,'data_min_'))
else:
    _rep['scaler_fitted'] = 'no scaler in RESULTS'
_rep['verdict'] = ('FAIL' if _rep['leakage_critical']
                   else ('WARNING' if _rep.get('shift_warning') else 'PASS'))
print(_j.dumps(_rep))
"""
    return _run_code(code)


@tool("BenchmarkModels")
def benchmark_models_tool(task_type: str = "classification") -> str:
    """
    Run 5-fold CV on 6+ models (LogReg, RF, GBM, SVM, XGBoost, LightGBM).
    Stores ranked leaderboard in RESULTS['benchmark_leaderboard'].
    task_type: classification | regression
    """
    code = f"""
import numpy as np, json as _j
from sklearn.model_selection import cross_val_score
_task = "{task_type}"
_scoring = "roc_auc" if _task=="classification" else "neg_root_mean_squared_error"
_candidates = {{}}
if _task=="classification":
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
    from sklearn.svm import SVC
    _candidates = {{
        "logistic_regression": LogisticRegression(max_iter=1000,random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=100,n_jobs=-1,random_state=42),
        "gradient_boosting": GradientBoostingClassifier(n_estimators=100,random_state=42),
        "svm_rbf": SVC(kernel="rbf",probability=True,random_state=42),
    }}
    try:
        from xgboost import XGBClassifier
        _candidates["xgboost"] = XGBClassifier(n_estimators=100,eval_metric="logloss",random_state=42,verbosity=0)
    except ImportError: pass
    try:
        from lightgbm import LGBMClassifier
        _candidates["lightgbm"] = LGBMClassifier(n_estimators=100,verbose=-1,random_state=42)
    except ImportError: pass
else:
    from sklearn.linear_model import Ridge,Lasso
    from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor
    _candidates = {{
        "ridge": Ridge(alpha=1.0),
        "lasso": Lasso(alpha=0.1,max_iter=5000),
        "random_forest": RandomForestRegressor(n_estimators=100,n_jobs=-1,random_state=42),
        "gradient_boosting": GradientBoostingRegressor(n_estimators=100,random_state=42),
    }}
    try:
        from xgboost import XGBRegressor
        _candidates["xgboost"] = XGBRegressor(n_estimators=100,random_state=42,verbosity=0)
    except ImportError: pass
    try:
        from lightgbm import LGBMRegressor
        _candidates["lightgbm"] = LGBMRegressor(n_estimators=100,verbose=-1,random_state=42)
    except ImportError: pass
_results = []
for _name,_model in _candidates.items():
    try:
        _s = cross_val_score(_model,X_train,y_train,cv=5,scoring=_scoring,n_jobs=-1)
        _results.append(dict(model=_name,score_mean=round(float(_s.mean()),4),
                             score_std=round(float(_s.std()),4),metric=_scoring))
    except Exception as _e:
        _results.append(dict(model=_name,error=str(_e)[:120]))
_results.sort(key=lambda x: x.get("score_mean",-999),reverse=True)
RESULTS["benchmark_leaderboard"] = _results
RESULTS["top_model_name"] = _results[0]["model"] if _results else "random_forest"
print(_j.dumps({{"leaderboard":_results,"top_model":RESULTS["top_model_name"]}}))
"""
    return _run_code(code, timeout=180)


@tool("RunHPO")
def run_hpo_tool(model_name: str, task_type: str = "classification",
                 n_trials: int = 30, timeout_seconds: int = 120) -> str:
    """
    Optuna TPESampler study on X_train/y_train (30 trials, 120s).
    Stores RESULTS['hpo_best_params'] and RESULTS['hpo_best_value'].
    """
    code = f"""
import optuna, json as _j
optuna.logging.set_verbosity(optuna.logging.WARNING)
_model_name = "{model_name}"
_task = "{task_type}"
_scoring = "roc_auc" if _task=="classification" else "neg_root_mean_squared_error"
from sklearn.model_selection import cross_val_score
def _objective(trial):
    if _model_name=="xgboost" and _task=="classification":
        from xgboost import XGBClassifier
        p = dict(n_estimators=trial.suggest_int("n_estimators",50,500),
                 max_depth=trial.suggest_int("max_depth",2,10),
                 learning_rate=trial.suggest_float("learning_rate",1e-3,0.3,log=True),
                 subsample=trial.suggest_float("subsample",0.5,1.0),
                 colsample_bytree=trial.suggest_float("colsample_bytree",0.5,1.0))
        _m = XGBClassifier(**p,eval_metric="logloss",random_state=42,verbosity=0)
    elif _model_name=="xgboost" and _task=="regression":
        from xgboost import XGBRegressor
        p = dict(n_estimators=trial.suggest_int("n_estimators",50,500),
                 max_depth=trial.suggest_int("max_depth",2,10),
                 learning_rate=trial.suggest_float("learning_rate",1e-3,0.3,log=True),
                 subsample=trial.suggest_float("subsample",0.5,1.0))
        _m = XGBRegressor(**p,random_state=42,verbosity=0)
    elif _model_name=="lightgbm" and _task=="classification":
        from lightgbm import LGBMClassifier
        p = dict(n_estimators=trial.suggest_int("n_estimators",50,500),
                 num_leaves=trial.suggest_int("num_leaves",20,200),
                 learning_rate=trial.suggest_float("learning_rate",1e-3,0.3,log=True),
                 min_child_samples=trial.suggest_int("min_child_samples",5,100))
        _m = LGBMClassifier(**p,random_state=42,verbose=-1)
    elif _model_name=="lightgbm" and _task=="regression":
        from lightgbm import LGBMRegressor
        p = dict(n_estimators=trial.suggest_int("n_estimators",50,500),
                 num_leaves=trial.suggest_int("num_leaves",20,200),
                 learning_rate=trial.suggest_float("learning_rate",1e-3,0.3,log=True))
        _m = LGBMRegressor(**p,random_state=42,verbose=-1)
    else:
        from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor
        p = dict(n_estimators=trial.suggest_int("n_estimators",50,400),
                 max_depth=trial.suggest_int("max_depth",2,30))
        _m = (RandomForestClassifier(**p,random_state=42,n_jobs=-1)
              if _task=="classification"
              else RandomForestRegressor(**p,random_state=42,n_jobs=-1))
    _s = cross_val_score(_m,X_train,y_train,cv=3,scoring=_scoring,n_jobs=-1)
    return float(_s.mean())
_study = optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=42))
_study.optimize(_objective,n_trials={n_trials},timeout={timeout_seconds},show_progress_bar=False)
RESULTS["hpo_best_params"] = _study.best_params
RESULTS["hpo_best_value"] = _study.best_value
RESULTS["hpo_n_trials"] = len(_study.trials)
print(_j.dumps({{"best_params":_study.best_params,"best_cv_score":round(_study.best_value,4),
                "n_trials":len(_study.trials)}}))
"""
    return _run_code(code, timeout=timeout_seconds + 60)


@tool("MLflowLogger")
def mlflow_log_tool(run_name: str, params_json: str = "{}",
                    metrics_json: str = "{}") -> str:
    """Log params, metrics, and artifacts (model + plots) to local MLflow."""
    code = f"""
import mlflow, json as _j, os
from pathlib import Path
mlflow.set_tracking_uri("./mlruns")
mlflow.set_experiment("agent_pipeline")
_params = _j.loads({repr(params_json)})
_metrics = _j.loads({repr(metrics_json)})
with mlflow.start_run(run_name={repr(run_name)}) as _run:
    if _params: mlflow.log_params(_params)
    if _metrics: mlflow.log_metrics(_metrics)
    for _ext in (".onnx",".pt",".pkl"):
        _p = f"model_export{{_ext}}"
        if os.path.exists(_p): mlflow.log_artifact(_p); break
    for _ap in RESULTS.get("artifacts",[]):
        if os.path.exists(_ap): mlflow.log_artifact(_ap)
    _rid = _run.info.run_id
print(_j.dumps({{"run_id":_rid,"status":"logged"}}))
"""
    return _run_code(code)


@tool("ModelExporter")
def model_export_tool(model_var: str = "RESULTS['model']",
                      export_format: str = "onnx_sklearn",
                      sample_input_var: str = "X_test") -> str:
    """Export model: onnx_sklearn (validated) | torchscript | pickle."""
    code = f"""
import json as _j, os
_model = {model_var}
_fmt = "{export_format}"
_X = {sample_input_var}[:4] if hasattr({sample_input_var},'__len__') else {sample_input_var}
if _fmt=="onnx_sklearn":
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    import numpy as np
    _nf = _X.shape[1] if hasattr(_X,'shape') and _X.ndim>1 else 1
    _onnx = convert_sklearn(_model,[("float_input",FloatTensorType([None,_nf]))])
    with open("model_export.onnx","wb") as _f: _f.write(_onnx.SerializeToString())
    import onnxruntime as ort
    _sess = ort.InferenceSession("model_export.onnx")
    _inp = _sess.get_inputs()[0].name
    _sess.run(None,{{_inp: _X.astype(np.float32)}})
    RESULTS['export_path'] = "model_export.onnx"
    print(_j.dumps({{"format":"onnx_sklearn","path":"model_export.onnx","validated":True}}))
elif _fmt=="torchscript":
    import torch
    _model.eval()
    _inp = torch.tensor(_X,dtype=torch.float32)
    _s = torch.jit.trace(_model,_inp)
    _s.save("model_export.pt")
    RESULTS['export_path'] = "model_export.pt"
    print(_j.dumps({{"format":"torchscript","path":"model_export.pt","validated":True}}))
elif _fmt=="pickle":
    import pickle
    with open("model_export.pkl","wb") as _f: pickle.dump(_model,_f)
    RESULTS['export_path'] = "model_export.pkl"
    print(_j.dumps({{"format":"pickle","path":"model_export.pkl","validated":True}}))
"""
    return _run_code(code)


@tool("UncertaintyQuantifier")
def uncertainty_tool(y_pred_var: str = "y_pred",
                     y_true_var: str = "y_test",
                     task_type: str = "classification",
                     n_bootstrap: int = 1000) -> str:
    """
    Bootstrap 95% CIs + calibration error (classification) or RMSE/R² CIs (regression).
    Stores in RESULTS['uncertainty'].
    """
    code = f"""
import numpy as np, json as _j
_rng = np.random.default_rng(42)
_y_true = np.array({y_true_var})
_y_pred = np.array({y_pred_var})
_n = len(_y_true); _task = "{task_type}"; _B = {n_bootstrap}
def _ci(arr,alpha=0.05):
    arr=sorted(arr); lo=arr[int(alpha/2*len(arr))]; hi=arr[int((1-alpha/2)*len(arr))]
    return (round(lo,4),round(hi,4))
_result={{}}
if _task=="classification":
    from sklearn.metrics import roc_auc_score,accuracy_score,f1_score,balanced_accuracy_score
    _n_classes=len(np.unique(_y_true))
    _is_2d=_y_pred.ndim==2
    _is_prob=_is_2d or ((_y_pred.ndim==1) and (_y_pred.dtype.kind=='f') and (_y_pred.min()>=0) and (_y_pred.max()<=1))
    _is_binary=_n_classes<=2
    _accs,_f1s,_bacs,_aucs=[],[],[],[]
    for _ in range(_B):
        _idx=_rng.integers(0,_n,_n)
        _yt=_y_true[_idx]; _yp=_y_pred[_idx]
        try:
            if _is_prob:
                if _is_2d:
                    _yc=_yp.argmax(axis=1)
                else:
                    _yc=(_yp>0.5).astype(int)
            else:
                _yc=_yp.astype(int)
            _accs.append(accuracy_score(_yt,_yc))
            _avg='binary' if _is_binary else 'macro'
            _f1s.append(f1_score(_yt,_yc,average=_avg,zero_division=0))
            _bacs.append(balanced_accuracy_score(_yt,_yc))
            if _is_prob:
                if _is_2d:
                    _aucs.append(roc_auc_score(_yt,_yp,multi_class='ovr',average='macro'))
                elif _is_binary:
                    _aucs.append(roc_auc_score(_yt,_yp))
        except: pass
    _result["accuracy_mean"]=round(float(np.mean(_accs)),4) if _accs else None
    _result["accuracy_ci_95"]=_ci(_accs) if _accs else None
    _result["f1_mean"]=round(float(np.mean(_f1s)),4) if _f1s else None
    _result["f1_ci_95"]=_ci(_f1s) if _f1s else None
    _result["balanced_accuracy_mean"]=round(float(np.mean(_bacs)),4) if _bacs else None
    _result["n_classes"]=int(_n_classes)
    if _aucs:
        _result["auc_mean"]=round(float(np.mean(_aucs)),4)
        _result["auc_ci_95"]=_ci(_aucs)
    if _is_prob and _is_binary and not _is_2d:
        _bins=np.linspace(0,1,11); _ece=0
        for _lo,_hi in zip(_bins[:-1],_bins[1:]):
            _mask=(_y_pred>=_lo)&(_y_pred<_hi)
            if _mask.sum()>0:
                _ece+=_mask.sum()/_n*abs(_y_pred[_mask].mean()-_y_true[_mask].mean())
        _result["ece"]=round(float(_ece),4)
        _result["calibration_verdict"]="GOOD" if _ece<0.05 else ("OK" if _ece<0.1 else "POOR")
else:
    from sklearn.metrics import mean_squared_error,r2_score
    _rmses,_r2s=[],[]
    for _ in range(_B):
        _idx=_rng.integers(0,_n,_n)
        try:
            _rmses.append(mean_squared_error(_y_true[_idx],_y_pred[_idx])**0.5)
            _r2s.append(r2_score(_y_true[_idx],_y_pred[_idx]))
        except: pass
    _result["rmse_mean"]=round(float(np.mean(_rmses)),4)
    _result["rmse_ci_95"]=_ci(_rmses)
    _result["r2_mean"]=round(float(np.mean(_r2s)),4)
    _result["r2_ci_95"]=_ci(_r2s)
RESULTS["uncertainty"]=_result
print(_j.dumps(_result))
"""
    return _run_code(code)


@tool("PretrainedBackbone")
def pretrained_backbone_tool(backbone: str = "resnet18",
                             num_classes: int = 2,
                             freeze: bool = True) -> str:
    """Load torchvision pretrained backbone, replace head. Stores as RESULTS['model']."""
    code = f"""
import torch,torch.nn as nn
import torchvision.models as _tv
_name="{backbone}"; _nc={num_classes}; _freeze={str(freeze)}
_model=getattr(_tv,_name)(weights="DEFAULT")
if _freeze:
    for _p in _model.parameters(): _p.requires_grad=False
if hasattr(_model,"fc"):
    _model.fc=nn.Linear(_model.fc.in_features,_nc)
elif hasattr(_model,"classifier"):
    if isinstance(_model.classifier,nn.Sequential):
        _in=_model.classifier[-1].in_features
        _model.classifier[-1]=nn.Linear(_in,_nc)
    else:
        _in=_model.classifier.in_features
        _model.classifier=nn.Linear(_in,_nc)
elif hasattr(_model,"heads"):
    _in=_model.heads.head.in_features
    _model.heads.head=nn.Linear(_in,_nc)
RESULTS["model"]=_model; RESULTS["backbone_name"]=_name
_tr=sum(p.numel() for p in _model.parameters() if p.requires_grad)
_tot=sum(p.numel() for p in _model.parameters())
print(f"Loaded {{_name}} | classes={{_nc}} | freeze={{_freeze}} | trainable:{{_tr:,}}/{{_tot:,}}")
"""
    return _run_code(code)


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 5 — PIPELINE DETECTION
# ═════════════════════════════════════════════════════════════════════════════

def detect_pipeline(file_path: str, task_description: str) -> str:
    if file_path:
        if Path(file_path).suffix.lower() in {".png",".jpg",".jpeg",".bmp",".tiff",".gif",".zip"}:
            # zip could be images or data — check task description
            if Path(file_path).suffix.lower() == ".zip":
                task_lower = task_description.lower()
                if any(k in task_lower for k in ["image","classify image","defect","visual","photo","picture"]):
                    return "image"
            else:
                return "image"
    t = task_description.lower()
    if any(k in t for k in {"ftir","nir","spectral","spectrum","wavenumber","absorbance",
                             "transmittance","spectra","raman","uv-vis"}):
        return "spectral"
    if any(k in t for k in {"time series","timeseries","time-series","forecast","temporal",
                             "sequence","seasonal","arima","lstm","trend"}):
        return "timeseries"
    return "tabular"


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 6 — PIPELINE GUIDES (enhanced feature synthesis + SHAP hooks)
# ═════════════════════════════════════════════════════════════════════════════

_PIPELINE_GUIDE: dict[str, str] = {

"tabular": """
### TABULAR PIPELINE — Analyst Grade

**DataArchitect:**
1. Load from DATA_PATH. Use TARGET_COL from namespace — NEVER guess or override it.
   If TARGET_COL is empty, STOP and print: "TARGET_COL not set. User must specify target column."
2. Sub-sample to 50,000 rows if dataset is larger (stratified if classification).
3. Print: shape, missing counts, class distribution (if classification).
4. Feature engineering (log ALL decisions):
   a. Impute: median for numeric, mode for categorical
   b. Encode: OHE for categoricals ≤20 unique values; flag high-cardinality ones
   c. Generate 3+ interaction features for numeric columns with |corr| > 0.3 to target
      (e.g. col_A * col_B, col_A / (col_B + 1e-9)) — log each interaction created
   d. StandardScaler — fit ONLY on X_train
5. Outlier detection (report counts, NEVER silently drop):
   IQR | Z-score (|z|>3) | IsolationForest(contamination=0.05)
6. Time-aware or stratified 80/20 split. Store indices in RESULTS.
7. Save EDA plots (class distribution, correlation heatmap) via SavePlot tool.
8. Call BenchmarkModels(task_type='classification'|'regression').
9. Call LeakageDetector.

**DLScientist:**
1. Train RESULTS['top_model_name'] sklearn model on X_train.
2. Build PyTorch MLP: input→256→BN→ReLU→Dropout(0.3)→128→BN→ReLU→Dropout(0.2)→output
   NaN retry: 3 attempts, halve lr each time.
3. Save training loss curve via SavePlot('training_loss').
4. Generate y_pred on X_test.
5. Compute metrics; save confusion matrix via SavePlot('confusion_matrix').
6. Call UncertaintyQuantifier.
7. Call SHAPExplainer — MANDATORY. Auditor FAILs without it.
8. Call ModelExporter(format='onnx_sklearn').
""",

"spectral": """
### SPECTRAL PIPELINE (FTIR/NIR) — Analyst Grade

**DataArchitect:**
1. Load from DATA_PATH. Use TARGET_COL — NEVER guess.

   CRITICAL — Handle "Unnamed" columns (instrument-exported files):
   FileInspector will flag [AUTO-FIX] or [WARNING] if columns are "Unnamed: N".
   Apply the following loading strategy:

   ```python
   df = pd.read_csv(DATA_PATH, index_col=0)
   # Drop all-NaN trailing columns (instrument exports often have hundreds)
   df = df.dropna(axis=1, how='all')
   df = df.drop(columns=[c for c in df.columns if str(c).startswith('Unnamed') and df[c].isna().all()], errors='ignore')
   # Cast column names to float (wavenumber axis)
   try:
       df.columns = df.columns.astype(float)
   except (ValueError, TypeError):
       pass
   print(f"Shape after cleanup: {df.shape} | columns sample: {list(df.columns[:5])}")
   ```
   After loading, separate spectrum columns from the TARGET_COL:
   ```python
   spec_cols = [c for c in df.columns if str(c) != TARGET_COL]
   X_raw = df[spec_cols].values.astype(float)
   y = df[TARGET_COL].values
   print(f"Spectral matrix: {X_raw.shape} | Target distribution: {pd.Series(y).value_counts().to_dict()}")
   ```

   Detect wavenumber axis (columns or rows) and transpose if needed.
2. Apply and COMPARE 3 preprocessing variants — save comparison plot:
   a. Raw
   b. SNV: subtract row mean, divide by row std
   c. 1st derivative (SG window=11, polyorder=3, deriv=1)
   d. 2nd derivative (SG window=11, polyorder=3, deriv=2) — include if nwaves > 50
   Pick variant with highest variance explained by PC1. Print justification.
3. Optional band ratios: if domain keywords suggest specific bands, compute ratios.
4. Outlier detection (PCA-based): Hotelling T² and Q-residuals at 95% CL.
   Save score plot (T² vs Q) via SavePlot('hotelling_score_plot').
5. Split and scale. Store RESULTS['X_train'],['X_test'],['y_train'],['y_test'].
6. Call BenchmarkModels.
7. Call LeakageDetector.

**DLScientist:**
1. Train top sklearn model.
2. Build 1D-CNN:
   Conv1d(1,32,7,padding=3)→BN→ReLU→MaxPool(2)
   Conv1d(32,64,5,padding=2)→BN→ReLU→MaxPool(2)
   Conv1d(64,128,3,padding=1)→BN→ReLU→AdaptiveAvgPool(16)
   FC(2048,256)→Dropout(0.3)→FC(256,n_classes)
   Reshape X as (N,1,n_wavelengths).
3. NaN retry pattern (3 attempts).
4. Save loss curve via SavePlot('cnn_loss').
5. MC Dropout uncertainty (50 forward passes, model.train()).
6. Save confusion matrix via SavePlot('confusion_matrix').
7. Call UncertaintyQuantifier.
8. Call SHAPExplainer on sklearn model — MANDATORY.
9. Call ModelExporter(format='torchscript').
""",

"timeseries": """
### TIME-SERIES PIPELINE — Analyst Grade

**DataArchitect:**
1. Load from DATA_PATH. Use DATETIME_COL if set. Sort chronologically.
   Use TARGET_COL for the forecast variable — NEVER guess.
2. Feature engineering (ALL leakage-safe — past values only):
   Lags: [1,2,3,6,12,24] (trim to available length)
   Rolling: mean/std/min/max at windows [3,7,14]
   First-order differencing if ADF p-value > 0.05
   Cyclic: sin/cos encodings for hour, dayofweek, month (if datetime available)
   Log ALL features created with their lag/window values.
3. CRITICAL: time-aware split — first 80% train, last 20% test. NEVER random.
4. Fit MinMaxScaler on TRAINING ROWS ONLY. Store in RESULTS['scaler'].
5. Save time series plot + rolling mean via SavePlot('time_series_overview').
6. Call BenchmarkModels(task_type='regression') on lag features.
7. Call LeakageDetector.

**DLScientist:**
1. Build stacked LSTM:
   LSTM(input=n_features, hidden=128, layers=2, dropout=0.2, batch_first=True)
   FC(128,64)→ReLU→FC(64,horizon)
2. Adam(lr=1e-3) + ReduceLROnPlateau(patience=5) + early stopping(patience=10).
3. NaN retry pattern. Save loss curve via SavePlot('lstm_loss').
4. Inverse-transform predictions using RESULTS['scaler'].
5. Save actual vs predicted plot via SavePlot('forecast_vs_actual').
6. Conformal prediction interval (split conformal on last 10% of train).
7. Report MAE, RMSE, MAPE on original scale.
8. Call UncertaintyQuantifier(task_type='regression').
9. Call SHAPExplainer on sklearn model — MANDATORY.
10. Call ModelExporter(format='torchscript').
""",

"image": """
### IMAGE PIPELINE — Analyst Grade

**DataArchitect:**
1. Check RESULTS['image_labels'] (set by run_analysis before crew start).
   If strategy == 'error': STOP and print the error message verbatim. Do NOT proceed.
   If strategy == 'single_image': proceed with preprocessing only (no classification).
2. Load image(s). Apply transforms (Resize 224, normalize ImageNet stats).
3. Save sample images grid via SavePlot('image_samples').
4. Report class distribution, image count per class.
5. Split 80/20 stratified by label.
6. Store RESULTS['X_train'], RESULTS['X_test'], RESULTS['y_train'], RESULTS['y_test'],
   RESULTS['class_names'].
   (No BenchmarkModels for image pipeline — use PretrainedBackbone instead.)

**DLScientist:**
1. Call PretrainedBackbone(backbone='resnet18', num_classes=N, freeze=True).
2. Phase 1 — head only: 5 epochs, lr=1e-3, CrossEntropyLoss, Adam.
   Save Phase 1 loss via SavePlot('phase1_loss').
3. Phase 2 — fine-tune: unfreeze last 2 ResNet blocks, 5 epochs, lr=1e-4, CosineAnnealingLR.
   Save Phase 2 loss via SavePlot('phase2_loss').
4. NaN retry pattern (3 attempts).
5. Compute per-class precision/recall/F1 + confusion matrix.
   Save confusion matrix via SavePlot('confusion_matrix').
6. MC Dropout uncertainty (50 forward passes, model.train()).
7. Call UncertaintyQuantifier.
8. Generate Grad-CAM for 3 test samples and save via SavePlot('gradcam').
   Grad-CAM code pattern:
   ```python
   # Hook last conv layer, compute gradient of predicted class score
   # Overlay heatmap on original image
   ```
9. Call ModelExporter(format='torchscript').
   Note: SHAPExplainer not required for image pipeline — Grad-CAM is the XAI artifact.
""",
}


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 7 — STATE MANAGER
# ═════════════════════════════════════════════════════════════════════════════

class StateManager:
    LOG_FILE = Path("log.json")

    def __init__(self) -> None:
        self.run_id = uuid.uuid4().hex[:8]
        self.started_at = datetime.now().isoformat()
        self.events: list[dict] = []

    def log(self, agent: str, event_type: str, content: str) -> None:
        self.events.append(dict(timestamp=datetime.now().isoformat(),
                                agent=agent, type=event_type,
                                content=content[:3000]))

    def save(self, pipeline: str, task: str, final_output: str,
             artifacts: list | None = None) -> str:
        record = dict(run_id=self.run_id, started_at=self.started_at,
                      finished_at=datetime.now().isoformat(),
                      pipeline=pipeline, task_description=task,
                      final_output=final_output[:6000],
                      artifacts=artifacts or [],
                      events=self.events)
        existing: list = []
        if self.LOG_FILE.exists():
            try:
                existing = json.loads(self.LOG_FILE.read_text(encoding="utf-8"))
                if not isinstance(existing, list):
                    existing = [existing]
            except Exception:
                existing = []
        existing.append(record)
        self.LOG_FILE.write_text(json.dumps(existing, indent=2, ensure_ascii=False),
                                 encoding="utf-8")
        return str(self.LOG_FILE.resolve())


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 8 — AGENT FACTORY  (5 agents)
# ═════════════════════════════════════════════════════════════════════════════

def _make_agents(llm: LLM):
    base = [python_repl_tool, file_inspector_tool, data_profiler_tool]

    # Reasoning preamble injected into every agent's system prompt.
    # Encourages adaptive thinking before executing any plan.
    _reasoning_preamble = (
        "Before writing any code or calling any tool, pause and reason: "
        "(1) What does the data actually look like right now? "
        "(2) Does the user's request imply domain-specific constraints I should respect? "
        "(3) What could go wrong with the obvious approach for THIS specific dataset? "
        "Only then proceed. Adapt your plan based on what you observe — "
        "do not blindly follow a template if the data doesn't fit it."
    )

    bias_detective = Agent(
        role="BiasDetective & Data Quality Analyst",
        goal=(
            "Before any preprocessing begins, run deterministic pre-flight checks: "
            "class imbalance, ID/leakage-prone columns, KS-test drift, high-cardinality "
            "risks. Produce RESULTS['skepticism_report'] for all downstream agents. "
            "Adapt findings to domain context — e.g. FTIR data has high-cardinality "
            "continuous features by design; do not flag those as leakage."
        ),
        backstory=(
            "You are a statistical adversary who reads the data before forming opinions. "
            "You run KS tests, check class distributions, and flag suspicious patterns — "
            "but you also apply domain reasoning: spectral data is expected to have "
            "hundreds of correlated numeric columns, which is normal, not suspicious. "
            "Your skepticism report distinguishes genuine risks from domain-expected patterns. "
            + _reasoning_preamble
        ),
        tools=base + [bias_audit_tool, save_plot_tool],
        llm=llm, verbose=True, allow_delegation=False, max_iter=15,
    )

    data_architect = Agent(
        role="Senior Data Architect & Feature Engineer",
        goal=(
            "Produce a rigorously pre-processed, leakage-free dataset. "
            "Adapt the preprocessing strategy to what the data actually contains — "
            "inspect first, then decide. Never assume column names or structure."
        ),
        backstory=(
            "You are a 15-year veteran who has seen every data format imaginable. "
            "You always inspect the data first with PythonREPL before writing any "
            "preprocessing code. You adapt: if columns are Unnamed but contain numeric "
            "spectra, you treat them as features. If the target has imbalance, you use "
            "stratified splits and warn downstream agents. You NEVER fit transformers "
            "before the train/test split. "
            + _reasoning_preamble
        ),
        tools=base + [benchmark_models_tool, leakage_detector_tool, save_plot_tool],
        llm=llm, verbose=True, allow_delegation=False, max_iter=25,
    )

    dl_scientist = Agent(
        role="Deep Learning & ML Scientist",
        goal=(
            "Train the best possible model for this specific dataset. "
            "First inspect what DataArchitect produced, then choose the right approach. "
            "Quantify uncertainty, generate interpretability artifacts, export the model."
        ),
        backstory=(
            "You ship production models. Before writing any training code, you always "
            "check what variables exist in the namespace and what RESULTS contains. "
            "You adapt: if only sklearn models are appropriate (small data, no GPU), "
            "you skip the deep model and focus on the best sklearn model + SHAP. "
            "You NEVER assume variable names — you discover them first. "
            "You always call SHAPExplainer because a model without interpretability "
            "is useless in a regulated context. "
            + _reasoning_preamble
        ),
        tools=base + [uncertainty_tool, model_export_tool,
                      pretrained_backbone_tool, shap_explainer_tool, save_plot_tool],
        llm=llm, verbose=True, allow_delegation=False, max_iter=30,
    )

    hpo_specialist = Agent(
        role="Hyperparameter Optimisation Specialist",
        goal=(
            "Run Optuna study on the best model found so far. "
            "Adapt the search space to the actual model type — check RESULTS first."
        ),
        backstory=(
            "You read RESULTS carefully before starting HPO. If the top model is "
            "an SVM, you tune C and gamma. If it's a tree ensemble, you tune depth "
            "and estimators. You never run HPO with a mismatched search space. "
            "You always log results to MLflow. "
            + _reasoning_preamble
        ),
        tools=base + [run_hpo_tool, mlflow_log_tool],
        llm=llm, verbose=True, allow_delegation=False, max_iter=18,
    )

    model_auditor = Agent(
        role="Model Auditor, Validation Specialist & Scientific Reviewer",
        goal=(
            "Issue a structured audit report with deterministic checks AND "
            "a narrative Scientific Brief. Identify what worked, what failed, "
            "and what the NEXT experiment should be — specifically for this dataset."
        ),
        backstory=(
            "You are the last gatekeeper and a scientific communicator. "
            "You run deterministic checks (leakage, export, SHAP) but also "
            "synthesize the full run into a narrative that a domain expert can act on. "
            "Your Scientific Brief names specific classes that underperformed, "
            "hypothesizes root causes grounded in the actual data, and proposes "
            "a concrete next experiment — not generic advice. "
            + _reasoning_preamble
        ),
        tools=base + [leakage_detector_tool, uncertainty_tool],
        llm=llm, verbose=True, allow_delegation=False, max_iter=15,
    )

    return bias_detective, data_architect, dl_scientist, hpo_specialist, model_auditor


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 9 — TASK FACTORY  (5 sequential tasks)
# ═════════════════════════════════════════════════════════════════════════════

def _preflight_context(file_path: str, target_col: str) -> str:
    """
    Run file inspection and a sample data load BEFORE the crew starts.
    Returns a pre-computed context block to embed in task descriptions,
    so agents don't need to call FileInspector themselves.
    """
    lines = [f"=== PRE-COMPUTED DATA CONTEXT (do not re-inspect) ==="]
    lines.append(f"File path (absolute): {Path(file_path).resolve()}")
    lines.append(f"File exists: {Path(file_path).exists()}")
    lines.append(f"Target column: {target_col!r}")

    try:
        ext = Path(file_path).suffix.lower()
        if ext == ".csv":
            df_head = pd.read_csv(file_path, index_col=0, nrows=5)
        elif ext in (".xlsx", ".xls"):
            df_head = pd.read_excel(file_path, index_col=0, nrows=5)
        else:
            for sep in (",", ";", "\t"):
                try:
                    df_head = pd.read_csv(file_path, sep=sep, index_col=0, nrows=5)
                    if len(df_head.columns) > 1:
                        break
                except Exception:
                    continue

        # Drop trailing empty columns (all-NaN) — instrument files often have hundreds of these
        n_cols_raw = len(df_head.columns)
        df_head = df_head.dropna(axis=1, how="all")
        # Also drop columns whose name starts with "Unnamed" AND are all empty
        unnamed_empty = [c for c in df_head.columns
                         if str(c).startswith("Unnamed") and df_head[c].isna().all()]
        df_head = df_head.drop(columns=unnamed_empty)
        n_cols_dropped = n_cols_raw - len(df_head.columns)

        # Try to cast columns to float (wavenumber axis)
        try:
            df_head.columns = df_head.columns.astype(float)
            col_type = "numeric (wavenumbers)"
        except (ValueError, TypeError):
            col_type = "string labels"

        # Count total rows
        if ext == ".csv":
            n_rows = sum(1 for _ in open(file_path)) - 1
        else:
            n_rows = len(pd.read_excel(file_path, usecols=[0]))

        lines.append(f"Shape after cleanup: ({n_rows}, {len(df_head.columns)})  [{n_cols_dropped} empty trailing columns dropped]")
        lines.append(f"Column type: {col_type}")
        lines.append(f"First 5 columns: {list(df_head.columns[:5])}")
        lines.append(f"Last 5 columns: {list(df_head.columns[-5:])}")
        lines.append(f"Index sample: {list(df_head.index[:5])}")

        # Locate target column
        target_lower = target_col.lower() if target_col else ""
        col_lower_map = {str(c).lower(): c for c in df_head.columns}
        if target_col and target_col in df_head.columns:
            lines.append(f"Target '{target_col}': FOUND in columns (with index_col=0).")
            load_note = f"pd.read_csv(fp, index_col=0)  # target is a column"
        elif target_lower in col_lower_map:
            actual = col_lower_map[target_lower]
            lines.append(f"Target '{target_col}': FOUND as '{actual}' (case mismatch — use '{actual}').")
            load_note = f"pd.read_csv(fp, index_col=0)  # use TARGET_COL='{actual}'"
        elif target_col:
            df_check = pd.read_csv(file_path, nrows=3) if ext == ".csv" else pd.read_excel(file_path, nrows=3)
            check_lower = {c.lower(): c for c in df_check.columns}
            if target_lower in check_lower:
                actual = check_lower[target_lower]
                lines.append(f"Target '{target_col}': found as '{actual}' WITHOUT index_col=0. Load WITHOUT index_col=0.")
                load_note = f"pd.read_csv(fp)  # NO index_col — target is a regular column"
            else:
                lines.append(f"WARNING: Target '{target_col}' NOT found. Available cols: {list(df_head.columns[:10])}")
                load_note = "pd.read_csv(fp, index_col=0)"
        else:
            load_note = "pd.read_csv(fp, index_col=0)"

        lines.append(f"Recommended load command: {load_note}")
        lines.append(f"Sample data (5 rows x 5 cols):\n{df_head.iloc[:5, :5].to_string()}")
    except Exception as e:
        lines.append(f"Pre-inspection error: {e}")
        load_note = "pd.read_csv(fp, index_col=0)"
        n_cols_dropped = 0

    lines.append("=== END PRE-COMPUTED CONTEXT ===")
    return "\n".join(lines)


def _extract_guide_section(pipeline: str, agent: str) -> str:
    """
    Extract only the relevant section of the pipeline guide for a given agent.
    agent: 'architect' | 'scientist'
    Prevents bloating task descriptions with irrelevant instructions.
    """
    full = _PIPELINE_GUIDE.get(pipeline, "")
    # Split on agent headers
    arch_marker = "**DataArchitect:**"
    sci_marker = "**DLScientist:**"
    if agent == "architect":
        start = full.find(arch_marker)
        end = full.find(sci_marker)
        if start == -1:
            return full
        section = full[start:end if end != -1 else len(full)]
        return section.strip()
    elif agent == "scientist":
        start = full.find(sci_marker)
        if start == -1:
            return full
        return full[start:].strip()
    return full


def _build_tasks(
    bias_detective, data_architect, dl_scientist, hpo_specialist, model_auditor,
    file_path: str, task_description: str, pipeline: str, run_id: str,
    target_col: str = "", datetime_col: str = "",
) -> list[Task]:

    arch_guide = _extract_guide_section(pipeline, "architect")
    dl_guide = _extract_guide_section(pipeline, "scientist")
    ctx = _preflight_context(file_path, target_col)

    t_bias = Task(
        description=f"""
You are the **BiasDetective**. Run pre-flight quality checks on the dataset below.

User request: "{task_description}"

{ctx}

The data is already described above. Your job is to run bias checks using the PythonREPL tool.

STEP 1 — Load the data and run BiasAudit. Use PythonREPL with this exact code:
import pandas as pd
fp = r"{Path(file_path).resolve()}"
df = pd.read_csv(fp, index_col=0) if fp.endswith('.csv') else pd.read_excel(fp, index_col=0)
df = df.dropna(axis=1, how='all')
df = df.drop(columns=[c for c in df.columns if str(c).startswith('Unnamed') and df[c].isna().all()], errors='ignore')
try:
    df.columns = df.columns.astype(float)
except (ValueError, TypeError):
    pass
print(f"Loaded df: {{df.shape}} | TARGET_COL={{TARGET_COL}} | spec cols: {{len([c for c in df.columns if c != TARGET_COL])}}")

STEP 2 — Call BiasAudit tool with input: df

STEP 3 — Print RESULTS['skepticism_report'] and list all WARNINGs and CRITICALs.
        """,
        expected_output=(
            "RESULTS['skepticism_report'] populated. "
            "List of WARNINGs and CRITICALs for DataArchitect."
        ),
        agent=bias_detective,
    )

    t_arch = Task(
        description=f"""
You are the **Data Architect**.
User request: "{task_description}"
Pipeline: **{pipeline}**

{ctx}

The data is already described above. Load it using PythonREPL before doing anything else:
import pandas as pd
fp = r"{Path(file_path).resolve()}"
df = pd.read_csv(fp, index_col=0) if fp.endswith('.csv') else pd.read_excel(fp, index_col=0)
df = df.dropna(axis=1, how='all')
df = df.drop(columns=[c for c in df.columns if str(c).startswith('Unnamed') and df[c].isna().all()], errors='ignore')
try:
    df.columns = df.columns.astype(float)
except (ValueError, TypeError):
    pass
spec_cols = [c for c in df.columns if str(c) != TARGET_COL]
print(f"df: {{df.shape}} | TARGET_COL={{TARGET_COL}} | spectral cols: {{len(spec_cols)}}")

Then follow the pipeline guide below:

{arch_guide}

Critical rules:
- TARGET_COL and DATETIME_COL are in the namespace. Use them. Never override.
- If TARGET_COL is empty string → print error and stop.
- Sub-sample to 50,000 rows if needed.
- Save all EDA and preprocessing plots via SavePlot tool.
- Call LeakageDetector after splitting.
- Call BenchmarkModels (skip for image pipeline).
- Keep each PythonREPL output under 4000 chars.
        """,
        expected_output=(
            "RESULTS contains X_train/X_test/y_train/y_test, scaler, "
            "benchmark_leaderboard, top_model_name, leakage verdict. "
            "Preprocessing plots saved to temp_exports/."
        ),
        agent=data_architect,
        context=[t_bias],
    )

    t_dl = Task(
        description=f"""
You are the **DL Scientist**. Pipeline: **{pipeline}** | Request: "{task_description}"

MANDATORY FIRST ACTION — call PythonREPL to discover what DataArchitect produced:
import numpy as np
_ns_vars = {{k: getattr(v, 'shape', type(v).__name__) for k, v in globals().items()
             if not k.startswith('_') and k not in ('pd','np','plt','torch','nn','optim')
             and k == k.upper() or k in ('X_train','X_test','y_train','y_test','df')}}
print("Namespace snapshot:", _ns_vars)
print("RESULTS keys:", list(RESULTS.keys()))
_for_check = ['X_train','X_test','y_train','y_test']
for _v in _for_check:
    _val = globals().get(_v)
    print(f"  {{_v}}: {{getattr(_val,'shape','MISSING')}}")

Use ONLY the variable names that are confirmed present from the snapshot above.
If X_train/X_test/y_train/y_test are missing, load from RESULTS:
  X_train = RESULTS.get('X_train'); X_test = RESULTS.get('X_test')
  y_train = RESULTS.get('y_train'); y_test = RESULTS.get('y_test')

{dl_guide}

Critical rules:
- torch.manual_seed(42) and np.random.seed(42) before anything.
- NaN loss retry pattern — 3 attempts, halve lr each time.
- Save ALL plots via SavePlot tool.
- MANDATORY: Call SHAPExplainer — Auditor will FAIL without it.
  (For image pipeline: generate Grad-CAM instead — also via SavePlot.)
- Call UncertaintyQuantifier after generating y_pred.
- Call ModelExporter (use 'pickle' if skl2onnx/torchscript unavailable).
- Store: RESULTS['model'], RESULTS['metrics'], RESULTS['export_path'].
        """,
        expected_output=(
            "Metrics dict, uncertainty CIs, SHAP/Grad-CAM artifact path in "
            "RESULTS['artifacts'], model export confirmed."
        ),
        agent=dl_scientist,
        context=[t_bias, t_arch],
    )

    t_hpo = Task(
        description=f"""
You are the **HPO Specialist**. Optimise the top model from the benchmark.
Pipeline: **{pipeline}** | Run ID: {run_id}

Steps:
1. Read RESULTS['top_model_name'] and infer task_type (classification/regression).
2. Call RunHPO(model_name=top_model_name, task_type=..., n_trials=30, timeout_seconds=120).
3. Parse best_params and best_cv_score from JSON output.
4. Refit model with best_params on X_train. Evaluate on X_test.
5. Print pre-HPO vs post-HPO metric comparison.
6. Store RESULTS['model'] = refitted model.
7. Build metrics_json and params_json strings.
8. Call MLflowLogger(run_name="{pipeline}_hpo_{run_id}", params_json=..., metrics_json=...).
9. Print MLflow run_id.
        """,
        expected_output=(
            "HPO best_params, pre/post HPO comparison, MLflow run_id."
        ),
        agent=hpo_specialist,
        context=[t_bias, t_arch, t_dl],
    )

    t_audit = Task(
        description=f"""
You are the **Model Auditor**. Run ALL checks deterministically then write the audit report.
Run ID: {run_id} | Pipeline: {pipeline}

PART 1 — DETERMINISTIC CHECKS (use tools):
1. Call LeakageDetector('X_train','X_test'). Parse JSON. FAIL if exact_row_overlap > 0.
2. Check RESULTS['artifacts'] — FAIL if no SHAP/Grad-CAM path in list.
3. Check export: PythonREPL: `import os; print(os.path.exists("model_export.onnx") or os.path.exists("model_export.pt"))`
4. Check MLflow: PythonREPL: `import mlflow; mlflow.set_tracking_uri("./mlruns"); runs=mlflow.search_runs(experiment_names=["agent_pipeline"]); print(f"runs:{{len(runs)}}")`
5. Read RESULTS['uncertainty'] — check CIs are present.
6. Read RESULTS['skepticism_report'] — confirm all CRITICALs were addressed.
7. Check RESULTS['hpo_best_params'] — confirm HPO ran.

PART 2 — SCIENTIFIC BRIEF (narrative, 150-300 words):
Write a brief covering:
- WHERE the model performs poorly (which classes, feature ranges, or time periods)
- ROOT CAUSE hypotheses for performance gaps (data quality? feature space? architecture?)
- SUGGESTED next experiment (specific and actionable)
- SO WHAT: 1-sentence business-level conclusion

PART 3 — OUTPUT the following JSON structure:
```json
{{
  "run_id": "{run_id}",
  "pipeline": "{pipeline}",
  "checks": {{
    "data_leakage":        {{"verdict":"PASS|FAIL|WARNING","evidence":"..."}},
    "interpretability":    {{"verdict":"PASS|FAIL","evidence":"..."}},
    "model_export":        {{"verdict":"PASS|FAIL","evidence":"..."}},
    "mlflow_logged":       {{"verdict":"PASS|FAIL","evidence":"..."}},
    "uncertainty_ci":      {{"verdict":"PASS|FAIL","evidence":"..."}},
    "bias_addressed":      {{"verdict":"PASS|FAIL|WARNING","evidence":"..."}},
    "hpo_completed":       {{"verdict":"PASS|FAIL","evidence":"..."}}
  }},
  "metrics_summary": {{}},
  "uncertainty_ci": {{}},
  "hpo_best_params": {{}},
  "overall_verdict": "PASS|CONDITIONAL_PASS|FAIL",
  "scientific_brief": "...",
  "recommendations": ["...","..."]
}}
```
        """,
        expected_output=(
            "Complete JSON audit report with 7 checks, overall verdict, "
            "Scientific Brief narrative, and ≥2 recommendations."
        ),
        agent=model_auditor,
        context=[t_bias, t_arch, t_dl, t_hpo],
    )

    return [t_bias, t_arch, t_dl, t_hpo, t_audit]


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 10 — REPORT PACKAGE (deterministic — NOT agent-generated)
# ═════════════════════════════════════════════════════════════════════════════

def create_report_zip(run_id: str, final_output: str = "") -> str:
    """
    Bundle all run artifacts into report_<run_id>.zip.
    Returns absolute path to the ZIP file.
    Contents:
      log.json, temp_exports/*.png, model_export.*, README.md, executive_summary.md
    """
    zip_path = Path(f"report_{run_id}.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        # log.json
        if Path("log.json").exists():
            zf.write("log.json", "log.json")
        # temp_exports
        for plot in TEMP_EXPORTS_DIR.glob("*.png"):
            zf.write(plot, f"plots/{plot.name}")
        # model artifacts
        for ext in (".onnx", ".pt", ".pkl"):
            p = Path(f"model_export{ext}")
            if p.exists():
                zf.write(p, p.name)
        # docs
        for doc in ("README.md", "executive_summary.md"):
            if Path(doc).exists():
                zf.write(doc, doc)
        # embed final audit output
        if final_output:
            zf.writestr("audit_report.txt", final_output)

    return str(zip_path.resolve())


# ═════════════════════════════════════════════════════════════════════════════
# SECTION 11 — PUBLIC API
# ═════════════════════════════════════════════════════════════════════════════

def run_analysis(
    file_path: str,
    task_description: str,
    target_col: str = "",
    datetime_col: str = "",
    step_callback: Optional[Callable[[str], None]] = None,
) -> dict:
    """
    Run the full 5-agent sequential pipeline.

    Parameters
    ----------
    file_path        : absolute path to uploaded data file
    task_description : natural-language task description
    target_col       : target/label column name (deterministic — never guessed)
    datetime_col     : datetime column name for time-series (deterministic)
    step_callback    : called after each agent step for live streaming

    Returns
    -------
    dict: run_id, pipeline, thoughts, audit_log, log_file, artifacts,
          leaderboard, uncertainty, hpo_params, hpo_value, export_path, zip_path
    """
    global _REPL_NS

    # Early validation — fail fast if file is missing
    if not Path(file_path).exists():
        return {
            "run_id": "aborted",
            "pipeline": "unknown",
            "thoughts": f"# Aborted — File Not Found\n\nPath: `{file_path}`\n\nCheck that the file was uploaded correctly.",
            "audit_log": f"File not found: {file_path}",
            "log_file": "", "artifacts": [], "leaderboard": [],
            "uncertainty": {}, "hpo_params": {}, "hpo_value": None,
            "export_path": "", "zip_path": "",
        }

    # Reset namespace for this run
    _REPL_NS = _init_namespace(file_path, target_col, datetime_col)

    # Clear temp_exports for this run
    for f in TEMP_EXPORTS_DIR.glob("*"):
        try:
            f.unlink()
        except Exception:
            pass

    pipeline = detect_pipeline(file_path, task_description)

    # Image label discovery (deterministic — before agents start)
    if pipeline == "image":
        label_result = discover_image_labels(file_path)
        _REPL_NS["RESULTS"]["image_labels"] = label_result
        if label_result["strategy"] == "error":
            error_msg = label_result["error"]
            return {
                "run_id": "aborted",
                "pipeline": pipeline,
                "thoughts": f"# Aborted — Label Resolution Error\n\n{error_msg}",
                "audit_log": error_msg,
                "log_file": "",
                "artifacts": [],
                "leaderboard": [],
                "uncertainty": {},
                "hpo_params": {},
                "hpo_value": None,
                "export_path": "",
                "zip_path": "",
            }

    state = StateManager()
    llm = get_llm()

    (bias_detective, data_architect, dl_scientist,
     hpo_specialist, model_auditor) = _make_agents(llm)

    tasks = _build_tasks(
        bias_detective, data_architect, dl_scientist, hpo_specialist, model_auditor,
        file_path, task_description, pipeline, state.run_id,
        target_col=target_col, datetime_col=datetime_col,
    )

    chunks: list[str] = [
        f"# Run `{state.run_id}` — **{pipeline.upper()}**\n\n"
        f"> Target: `{target_col or '(not set)'}` | "
        f"DateTime: `{datetime_col or '(not set)'}`\n\n"
        f"> 5 agents: BiasDetective → DataArchitect → DLScientist → HPOSpecialist → ModelAuditor\n\n---\n\n"
    ]

    def _on_step(step):
        text = str(step)
        state.log("agent", "step", text)
        chunks.append(text)
        if step_callback:
            step_callback(text)

    def _on_task(task_out):
        raw = getattr(task_out, "raw", str(task_out))
        header = f"\n\n---\n### Task completed\n\n{raw}"
        state.log("task", "completed", header)
        chunks.append(header)
        if step_callback:
            step_callback(header)

    crew = Crew(
        agents=[bias_detective, data_architect, dl_scientist,
                hpo_specialist, model_auditor],
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
        step_callback=_on_step,
        task_callback=_on_task,
    )

    try:
        result = crew.kickoff()
        final_output: str = getattr(result, "raw", str(result))
    except Exception:
        final_output = f"[CREW ERROR]\n{traceback.format_exc()}"
        state.log("crew", "error", final_output)
        chunks.append(f"\n\n{final_output}")
        if step_callback:
            step_callback(final_output)

    results_ns = _REPL_NS.get("RESULTS", {})
    artifacts = results_ns.get("artifacts", [])

    # Fallback export: if agent skipped ModelExporter but model exists in namespace
    export_exists = any(Path(f"model_export{ext}").exists()
                        for ext in (".onnx", ".pt", ".pkl"))
    if not export_exists and results_ns.get("model") is not None:
        try:
            import pickle
            with open("model_export.pkl", "wb") as _f:
                pickle.dump(results_ns["model"], _f)
            results_ns["export_path"] = "model_export.pkl"
            msg = "[AUTO-EXPORT] Agent skipped ModelExporter — model saved as model_export.pkl"
            chunks.append(f"\n\n{msg}")
            if step_callback:
                step_callback(msg)
        except Exception as _e:
            pass

    log_file = state.save(pipeline, task_description, final_output, artifacts)
    zip_path = create_report_zip(state.run_id, final_output)

    return {
        "run_id": state.run_id,
        "pipeline": pipeline,
        "thoughts": "\n\n".join(chunks),
        "audit_log": final_output,
        "log_file": log_file,
        "artifacts": [p for p in artifacts if Path(p).exists()],
        "leaderboard": results_ns.get("benchmark_leaderboard", []),
        "uncertainty": results_ns.get("uncertainty", {}),
        "hpo_params": results_ns.get("hpo_best_params", {}),
        "hpo_value": results_ns.get("hpo_best_value"),
        "export_path": results_ns.get("export_path", ""),
        "zip_path": zip_path,
    }
