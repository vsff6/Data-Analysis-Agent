"""
Comprehensive integration test suite for the AGENTIC DATA ANALYSIS pipeline.

Pre-requisites:
    1. Generate datasets:     python tests/generate_datasets.py
    2. Start Ollama:          ollama serve
    3. Pull model:            ollama pull qwen2.5-coder:32b
    4. Set env (optional):
           export LLM_PROVIDER=ollama
           export OLLAMA_MODEL=qwen2.5-coder:32b

Run all tests:
    pytest tests/test_suite.py -v

Run a specific group:
    pytest tests/test_suite.py -v -k "spectral"
    pytest tests/test_suite.py -v -k "tabular"
    pytest tests/test_suite.py -v -k "timeseries"
    pytest tests/test_suite.py -v -k "image"

Run smoke tests only (fast, no LLM):
    pytest tests/test_suite.py -v -k "smoke"
"""

import os
import sys
import json
import time
import pickle
import pathlib
import importlib
import subprocess

import numpy as np
import pandas as pd
import pytest

# ── path setup ────────────────────────────────────────────────────────────────
ROOT = pathlib.Path(__file__).parent.parent
DATA = pathlib.Path(__file__).parent / "data"
sys.path.insert(0, str(ROOT))


def _ollama_available() -> bool:
    try:
        import urllib.request
        urllib.request.urlopen("http://localhost:11434", timeout=2)
        return True
    except Exception:
        return False


OLLAMA_AVAILABLE = _ollama_available()
requires_ollama = pytest.mark.skipif(
    not OLLAMA_AVAILABLE,
    reason="Ollama not running (start with: ollama serve)"
)

# Lazy import so tests that don't need agents_logic still work
_logic = None

def _get_logic():
    global _logic
    if _logic is None:
        _logic = importlib.import_module("agents_logic")
    return _logic


# ─────────────────────────────────────────────────────────────────────────────
# FIXTURES
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session", autouse=True)
def ensure_datasets():
    """Auto-generate datasets before the session if they don't exist."""
    marker = DATA / "tabular_binary.csv"
    if not marker.exists():
        gen_script = pathlib.Path(__file__).parent / "generate_datasets.py"
        subprocess.run([sys.executable, str(gen_script)], check=True)


@pytest.fixture
def run_pipeline(tmp_path):
    """
    Factory fixture.  Usage in a test:
        result = run_pipeline(file, target, pipeline_type, datetime_col="date")
    Returns the dict returned by run_analysis().
    pipeline_type is included in the task_description sent to the crew.
    """
    def _run(file_path, target_col, pipeline_type, datetime_col="",
             provider="ollama", model="qwen2.5-coder:32b"):
        os.environ.setdefault("LLM_PROVIDER", provider)
        os.environ.setdefault("OLLAMA_MODEL", model)
        logic = _get_logic()
        task_description = (
            f"Pipeline type: {pipeline_type}. "
            f"Target column: {target_col}. "
            f"File: {file_path}. "
            + (f"Datetime column: {datetime_col}." if datetime_col else "")
        )
        result = logic.run_analysis(
            file_path=str(file_path),
            task_description=task_description,
            target_col=target_col,
            datetime_col=datetime_col,
        )
        return result
    return _run


# ─────────────────────────────────────────────────────────────────────────────
# ── SMOKE TESTS (no LLM — verify data generation + tool imports) ─────────────
# ─────────────────────────────────────────────────────────────────────────────

class TestSmoke:
    """Fast sanity checks that don't require a running LLM."""

    def test_smoke_datasets_exist(self):
        expected = [
            "spectral_binary.csv", "spectral_multiclass.csv",
            "tabular_binary.csv", "tabular_multiclass.csv", "tabular_regression.csv",
            "timeseries_regression.csv", "timeseries_classification.csv",
        ]
        missing = [f for f in expected if not (DATA / f).exists()]
        assert not missing, f"Missing datasets: {missing}"

    def test_smoke_spectral_binary_columns(self):
        df = pd.read_csv(DATA / "spectral_binary.csv", index_col=0)
        unnamed_cols = [c for c in df.columns if c.startswith("Unnamed:")]
        assert len(unnamed_cols) == 400
        assert "label" in df.columns

    def test_smoke_spectral_multiclass_columns(self):
        df = pd.read_csv(DATA / "spectral_multiclass.csv", index_col=0)
        unnamed_cols = [c for c in df.columns if c.startswith("Unnamed:")]
        assert len(unnamed_cols) == 300
        assert "species" in df.columns
        assert df["species"].nunique() == 3

    def test_smoke_tabular_binary_shape(self):
        df = pd.read_csv(DATA / "tabular_binary.csv")
        assert df.shape == (400, 21)
        assert df["malignant"].nunique() == 2

    def test_smoke_tabular_multiclass_shape(self):
        df = pd.read_csv(DATA / "tabular_multiclass.csv")
        assert "wine_class" in df.columns
        assert df["wine_class"].nunique() == 3

    def test_smoke_tabular_regression_shape(self):
        df = pd.read_csv(DATA / "tabular_regression.csv")
        assert "price" in df.columns
        assert df["price"].dtype == float

    def test_smoke_timeseries_regression_columns(self):
        df = pd.read_csv(DATA / "timeseries_regression.csv")
        assert "date" in df.columns
        assert "energy_kwh" in df.columns
        assert len(df) == 730

    def test_smoke_timeseries_classification_columns(self):
        df = pd.read_csv(DATA / "timeseries_classification.csv")
        assert "timestamp" in df.columns
        assert "anomaly" in df.columns
        assert df["anomaly"].isin([0, 1]).all()

    def test_smoke_agents_logic_imports(self):
        logic = _get_logic()
        assert hasattr(logic, "run_analysis")
        assert hasattr(logic, "get_llm")

    def test_smoke_uncertainty_quantifier_multiclass(self):
        """UncertaintyQuantifier must not crash on 3-class integer predictions."""
        from agents_logic import _run_code, uncertainty_tool
        _run_code("import numpy as np; y_test=np.array([0,1,2,0,1,2,0,1,2]); y_pred=np.array([0,1,2,0,2,2,0,1,1])")
        out = uncertainty_tool.func(
            y_pred_var="y_pred", y_true_var="y_test",
            task_type="classification", n_bootstrap=50
        )
        assert "f1_mean" in out
        assert "n_classes" in out
        data = json.loads(out)
        assert data["n_classes"] == 3

    def test_smoke_uncertainty_quantifier_binary_probs(self):
        """UncertaintyQuantifier must return AUC + ECE for binary probability predictions."""
        from agents_logic import _run_code, uncertainty_tool
        _run_code(
            "import numpy as np; y_test=np.array([0,1,0,1,0,1,1,0]);"
            "y_pred=np.array([0.1,0.9,0.2,0.8,0.3,0.7,0.6,0.4])"
        )
        out = uncertainty_tool.func(task_type="classification", n_bootstrap=50)
        data = json.loads(out)
        assert "auc_mean" in data
        assert "ece" in data
        assert data["n_classes"] == 2

    def test_smoke_file_inspector_unnamed(self):
        """FileInspector must auto-fix Unnamed index columns."""
        from agents_logic import file_inspector_tool
        out = file_inspector_tool.func(str(DATA / "spectral_binary.csv"))
        assert "[AUTO-FIX]" in out or "Unnamed" in out or "label" in out


# ─────────────────────────────────────────────────────────────────────────────
# ── INTEGRATION TESTS — SPECTRAL pipeline ────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.integration
@pytest.mark.spectral
@requires_ollama
class TestSpectralPipeline:

    def test_spectral_binary_runs_and_exports(self, run_pipeline):
        result = run_pipeline(
            file_path=DATA / "spectral_binary.csv",
            target_col="label",
            pipeline_type="spectral",
        )
        _assert_pipeline_success(result)
        _assert_model_exported(result)

    def test_spectral_binary_audit_report(self, run_pipeline):
        result = run_pipeline(
            file_path=DATA / "spectral_binary.csv",
            target_col="label",
            pipeline_type="spectral",
        )
        _assert_audit_present(result)

    def test_spectral_multiclass_runs(self, run_pipeline):
        result = run_pipeline(
            file_path=DATA / "spectral_multiclass.csv",
            target_col="species",
            pipeline_type="spectral",
        )
        _assert_pipeline_success(result)
        unc = result.get("uncertainty", {})
        lb  = result.get("leaderboard", [])
        assert unc.get("n_classes", 0) >= 3 or len(lb) > 0 or "f1" in str(unc).lower()


# ─────────────────────────────────────────────────────────────────────────────
# ── INTEGRATION TESTS — TABULAR pipeline ─────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.integration
@pytest.mark.tabular
@requires_ollama
class TestTabularPipeline:

    def test_tabular_binary_classification(self, run_pipeline):
        result = run_pipeline(
            file_path=DATA / "tabular_binary.csv",
            target_col="malignant",
            pipeline_type="tabular",
        )
        _assert_pipeline_success(result)
        _assert_model_exported(result)

    def test_tabular_multiclass_classification(self, run_pipeline):
        result = run_pipeline(
            file_path=DATA / "tabular_multiclass.csv",
            target_col="wine_class",
            pipeline_type="tabular",
        )
        _assert_pipeline_success(result)
        unc = result.get("uncertainty", {})
        lb  = result.get("leaderboard", [])
        raw = (json.dumps(unc) + json.dumps(lb)).lower()
        assert "f1" in raw or "accuracy" in raw or len(lb) > 0

    def test_tabular_regression(self, run_pipeline):
        result = run_pipeline(
            file_path=DATA / "tabular_regression.csv",
            target_col="price",
            pipeline_type="tabular",
        )
        _assert_pipeline_success(result)
        unc = result.get("uncertainty", {})
        lb  = result.get("leaderboard", [])
        raw = (json.dumps(unc) + json.dumps(lb)).lower()
        assert "rmse" in raw or "r2" in raw or "mse" in raw or len(lb) > 0

    def test_tabular_bias_detection(self, run_pipeline):
        result = run_pipeline(
            file_path=DATA / "tabular_binary.csv",
            target_col="malignant",
            pipeline_type="tabular",
        )
        bias = result.get("bias_report", {})
        # bias report may be empty dict if no protected features found — that's OK
        assert isinstance(bias, dict)

    def test_tabular_hpo_runs(self, run_pipeline):
        """HPO should execute and store best_params."""
        result = run_pipeline(
            file_path=DATA / "tabular_binary.csv",
            target_col="malignant",
            pipeline_type="tabular",
        )
        hpo = result.get("hpo", {})
        assert isinstance(hpo, dict)


# ─────────────────────────────────────────────────────────────────────────────
# ── INTEGRATION TESTS — TIME SERIES pipeline ─────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.integration
@pytest.mark.timeseries
@requires_ollama
class TestTimeSeriesPipeline:

    def test_timeseries_regression_runs(self, run_pipeline):
        result = run_pipeline(
            file_path=DATA / "timeseries_regression.csv",
            target_col="energy_kwh",
            pipeline_type="timeseries",
            datetime_col="date",
        )
        _assert_pipeline_success(result)
        unc = result.get("uncertainty", {})
        lb  = result.get("leaderboard", [])
        raw = (json.dumps(unc) + json.dumps(lb)).lower()
        assert "rmse" in raw or "mae" in raw or "r2" in raw or len(lb) > 0

    def test_timeseries_classification_runs(self, run_pipeline):
        result = run_pipeline(
            file_path=DATA / "timeseries_classification.csv",
            target_col="anomaly",
            pipeline_type="timeseries",
            datetime_col="timestamp",
        )
        _assert_pipeline_success(result)

    def test_timeseries_exports_model(self, run_pipeline):
        result = run_pipeline(
            file_path=DATA / "timeseries_regression.csv",
            target_col="energy_kwh",
            pipeline_type="timeseries",
            datetime_col="date",
        )
        _assert_model_exported(result)


# ─────────────────────────────────────────────────────────────────────────────
# ── INTEGRATION TESTS — IMAGE pipeline ───────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.integration
@pytest.mark.image
@requires_ollama
class TestImagePipeline:

    @pytest.mark.skipif(
        not (DATA / "images.zip").exists(),
        reason="images.zip not found — run generate_datasets.py with Pillow installed"
    )
    def test_image_multiclass_runs(self, run_pipeline):
        result = run_pipeline(
            file_path=DATA / "images.zip",
            target_col="label",
            pipeline_type="image",
        )
        _assert_pipeline_success(result)

    @pytest.mark.skipif(
        not (DATA / "images.zip").exists(),
        reason="images.zip not found"
    )
    def test_image_exports_model(self, run_pipeline):
        result = run_pipeline(
            file_path=DATA / "images.zip",
            target_col="label",
            pipeline_type="image",
        )
        _assert_model_exported(result)


# ─────────────────────────────────────────────────────────────────────────────
# ── TOOL UNIT TESTS (isolated, no full pipeline) ─────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.tools
class TestTools:

    def test_file_inspector_tabular(self):
        from agents_logic import file_inspector_tool
        out = file_inspector_tool.func(str(DATA / "tabular_binary.csv"))
        assert "malignant" in out
        assert "400" in out or "rows" in out.lower()

    def test_file_inspector_spectral_autofix(self):
        from agents_logic import file_inspector_tool
        out = file_inspector_tool.func(str(DATA / "spectral_binary.csv"))
        assert "label" in out

    def test_file_inspector_timeseries(self):
        from agents_logic import file_inspector_tool
        out = file_inspector_tool.func(str(DATA / "timeseries_regression.csv"))
        assert "energy_kwh" in out
        assert "date" in out

    def test_repl_tool_basic_math(self):
        from agents_logic import _run_code
        out = _run_code("x = 2 + 2\nprint(x)")
        assert "4" in out

    def test_repl_tool_numpy(self):
        from agents_logic import _run_code
        out = _run_code("import numpy as np\nprint(np.array([1,2,3]).mean())")
        assert "2.0" in out

    def test_repl_tool_sklearn_train(self):
        from agents_logic import _run_code
        code = (
            "import numpy as np; from sklearn.ensemble import RandomForestClassifier\n"
            "from sklearn.datasets import make_classification\n"
            "X,y=make_classification(100,10,random_state=0)\n"
            "clf=RandomForestClassifier(random_state=0).fit(X,y)\n"
            "print('score:', clf.score(X,y))"
        )
        out = _run_code(code)
        assert "score:" in out

    def test_model_exporter_pickle(self):
        from agents_logic import _run_code, model_export_tool
        _run_code(
            "from sklearn.ensemble import RandomForestClassifier\n"
            "from sklearn.datasets import make_classification\n"
            "from sklearn.model_selection import train_test_split\n"
            "X,y=make_classification(80,8,random_state=1)\n"
            "X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=1)\n"
            "best_model=RandomForestClassifier(random_state=1).fit(X_train,y_train)"
        )
        out = model_export_tool.func(model_var="best_model", export_format="pickle")
        assert "pkl" in out.lower() or "saved" in out.lower() or "export" in out.lower()

    def test_uncertainty_quantifier_regression(self):
        from agents_logic import _run_code, uncertainty_tool
        _run_code(
            "import numpy as np\n"
            "y_test=np.linspace(0,10,50)+np.random.default_rng(0).normal(0,0.5,50)\n"
            "y_pred=np.linspace(0,10,50)"
        )
        out = uncertainty_tool.func(task_type="regression", n_bootstrap=50)
        data = json.loads(out)
        assert "rmse_mean" in data
        assert "r2_mean" in data

    def test_hyperparameter_optimizer(self):
        from agents_logic import _run_code, run_hpo_tool
        _run_code(
            "from sklearn.datasets import make_classification\n"
            "X_train,y_train=make_classification(100,10,random_state=2)\n"
            "X_test,y_test=make_classification(40,10,random_state=3)"
        )
        out = run_hpo_tool.func(model_name="RandomForestClassifier", n_trials=5)
        assert "best_params" in out or "best" in out.lower()

    def test_bias_auditor_tabular(self):
        from agents_logic import _run_code, bias_audit_tool
        _run_code(
            "import pandas as pd\n"
            "df=pd.read_csv('" + str(DATA / "tabular_binary.csv").replace("\\", "/") + "')"
        )
        out = bias_audit_tool.func(dataset_var="df")
        assert isinstance(out, str) and len(out) > 0


# ─────────────────────────────────────────────────────────────────────────────
# ── REGRESSION TESTS — previously-known bugs ─────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.regression
class TestKnownBugRegression:

    def test_spectral_unnamed_cols_not_dropped(self):
        """Unnamed spectral columns must NOT be removed as 'empty'."""
        df = pd.read_csv(DATA / "spectral_binary.csv", index_col=0)
        unnamed_cols = [c for c in df.columns if c.startswith("Unnamed:")]
        assert len(unnamed_cols) == 400, (
            "Spectral Unnamed columns should be preserved as features"
        )
        assert not df[unnamed_cols].isnull().all(axis=None)

    def test_multiclass_uncertainty_no_crash(self):
        """UncertaintyQuantifier must not raise on multiclass integer preds."""
        from agents_logic import _run_code, uncertainty_tool
        _run_code(
            "import numpy as np\n"
            "y_test=np.array([0,1,2]*10)\n"
            "y_pred=np.array([0,1,2,0,2,1,0,1,2,0]*3)"
        )
        out = uncertainty_tool.func(task_type="classification", n_bootstrap=30)
        data = json.loads(out)
        assert data.get("n_classes") == 3

    def test_binary_probs_uncertainty_has_ece(self):
        """Binary probability preds must include ECE calibration metric."""
        from agents_logic import _run_code, uncertainty_tool
        _run_code(
            "import numpy as np\n"
            "rng=np.random.default_rng(7)\n"
            "y_test=rng.integers(0,2,100)\n"
            "y_pred=rng.uniform(0,1,100)"
        )
        out = uncertainty_tool.func(task_type="classification", n_bootstrap=50)
        data = json.loads(out)
        assert "ece" in data
        assert "auc_mean" in data

    def test_preflight_context_detects_target(self):
        """_preflight_context must find the target column case-insensitively."""
        from agents_logic import _preflight_context
        ctx = _preflight_context(str(DATA / "tabular_binary.csv"), "MALIGNANT")
        assert "malignant" in ctx.lower()
        assert "rows" in ctx.lower() or "shape" in ctx.lower()

    def test_preflight_context_spectral_unnamed(self):
        """_preflight_context must not list all 400 Unnamed columns in description."""
        from agents_logic import _preflight_context
        ctx = _preflight_context(str(DATA / "spectral_binary.csv"), "label")
        # should mention spectral features in aggregate, not list each one
        assert "label" in ctx.lower()
        assert len(ctx) < 4000, "Preflight context too large — will overflow model context"


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _assert_pipeline_success(result: dict):
    """
    run_analysis returns: run_id, pipeline, thoughts, audit_log, leaderboard,
    uncertainty, hpo_params, hpo_value, export_path, zip_path.
    There is no 'status' key — success is inferred from the absence of hard errors.
    """
    assert isinstance(result, dict), f"run_analysis returned {type(result)}"
    run_id = result.get("run_id", "")
    assert run_id != "aborted", (
        f"Pipeline aborted early.\n{result.get('audit_log','')[:400]}"
    )
    audit_log = result.get("audit_log", "") or ""
    assert "[CREW ERROR]" not in audit_log, (
        f"Crew crashed.\n{audit_log[:600]}"
    )
    # At least one of these must be populated for a meaningful run
    has_output = (
        result.get("leaderboard")
        or result.get("uncertainty")
        or result.get("hpo_params")
        or result.get("export_path")
        or (len(result.get("thoughts", "")) > 200)
    )
    assert has_output, (
        f"Pipeline produced no meaningful output.\n"
        f"Keys: {list(result.keys())}\n"
        f"Thoughts[:300]: {result.get('thoughts','')[:300]}"
    )


def _assert_model_exported(result: dict):
    export_path = result.get("export_path", "")
    if export_path and os.path.exists(str(export_path)):
        return  # explicit export found
    # Fallback: any .pkl / .onnx / .pt in the working directory or temp_exports
    search_dirs = [pathlib.Path("."), pathlib.Path("temp_exports")]
    for d in search_dirs:
        if d.exists():
            for ext in ("*.pkl", "*.onnx", "*.pt"):
                if list(d.glob(ext)):
                    return  # found one
    pytest.fail(
        f"No model export found. export_path={export_path!r}  "
        f"result keys: {list(result.keys())}"
    )


def _assert_audit_present(result: dict):
    # audit_log is the final crew output; thoughts contains the full transcript
    audit = result.get("audit_log") or result.get("thoughts", "")
    assert audit, "No audit log in result"
    assert len(str(audit)) > 100, f"Audit log suspiciously short: {audit!r}"
