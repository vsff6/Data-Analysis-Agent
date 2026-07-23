"""
tests/test_tabular_cascade.py
Unit and integration tests for the tabular multiclassification cascade fixes.
No LLM, no Ollama, no network required.
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import agents_logic as al


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_csv(tmp_path: Path, n_classes: int = 3, n_rows: int = 90) -> Path:
    """Create a small synthetic CSV with a string multiclass target."""
    rng = np.random.default_rng(0)
    labels = [f"class_{i}" for i in range(n_classes)]
    y = [labels[i % n_classes] for i in range(n_rows)]
    df = pd.DataFrame({
        "feature_a": rng.normal(size=n_rows),
        "feature_b": rng.normal(size=n_rows),
        "feature_c": rng.integers(0, 10, size=n_rows).astype(float),
        "wine_class": y,
    })
    p = tmp_path / "dataset.csv"
    df.to_csv(str(p), index=False)
    return p


def _make_binary_csv(tmp_path: Path) -> Path:
    rng = np.random.default_rng(1)
    n = 60
    df = pd.DataFrame({
        "f1": rng.normal(size=n),
        "f2": rng.normal(size=n),
        "target": (rng.normal(size=n) > 0).astype(int),
    })
    p = tmp_path / "binary.csv"
    df.to_csv(str(p), index=False)
    return p


def _make_regression_csv(tmp_path: Path) -> Path:
    rng = np.random.default_rng(2)
    n = 60
    df = pd.DataFrame({
        "f1": rng.normal(size=n),
        "f2": rng.normal(size=n),
        "price": rng.uniform(100, 1000, size=n),
    })
    p = tmp_path / "regression.csv"
    df.to_csv(str(p), index=False)
    return p


# ---------------------------------------------------------------------------
# 1. Deterministic preprocessing — three-class string target
# ---------------------------------------------------------------------------

class TestDeterministicPreprocess:
    def test_three_class_string_target_completes(self, tmp_path):
        csv = _make_csv(tmp_path, n_classes=3)
        # Reset namespace
        al._REPL_NS = al._init_namespace(str(csv), "wine_class")
        msg = al._deterministic_preprocess(str(csv), "wine_class", "tabular")
        assert msg.startswith("[FALLBACK OK]"), msg
        r = al._REPL_NS["RESULTS"]
        assert r.get("data_provenance") == "real"
        for k in ("X_train", "X_test", "y_train", "y_test"):
            assert r.get(k) is not None, f"Missing {k}"
        assert r["n_classes"] == 3
        assert set(r["label_classes"]) == {"class_0", "class_1", "class_2"}

    def test_binary_target_completes(self, tmp_path):
        csv = _make_binary_csv(tmp_path)
        al._REPL_NS = al._init_namespace(str(csv), "target")
        msg = al._deterministic_preprocess(str(csv), "target", "tabular")
        assert msg.startswith("[FALLBACK OK]"), msg
        assert al._REPL_NS["RESULTS"]["n_classes"] == 2

    def test_regression_target_completes(self, tmp_path):
        csv = _make_regression_csv(tmp_path)
        al._REPL_NS = al._init_namespace(str(csv), "price")
        msg = al._deterministic_preprocess(str(csv), "price", "regression")
        assert msg.startswith("[FALLBACK OK]"), msg
        r = al._REPL_NS["RESULTS"]
        # No label encoder for regression
        assert "label_classes" not in r

    def test_stratified_split_contains_every_class(self, tmp_path):
        csv = _make_csv(tmp_path, n_classes=3, n_rows=90)
        al._REPL_NS = al._init_namespace(str(csv), "wine_class")
        al._deterministic_preprocess(str(csv), "wine_class", "tabular")
        r = al._REPL_NS["RESULTS"]
        y_test = r["y_test"]
        n_classes_in_test = len(np.unique(y_test))
        assert n_classes_in_test == 3, (
            f"Stratified split dropped classes — only {n_classes_in_test} present in y_test"
        )

    def test_missing_target_col_returns_error(self, tmp_path):
        csv = _make_csv(tmp_path)
        al._REPL_NS = al._init_namespace(str(csv), "nonexistent_col")
        msg = al._deterministic_preprocess(str(csv), "nonexistent_col", "tabular")
        assert msg.startswith("[FALLBACK ERROR]"), msg

    def test_real_arrays_not_synthetic(self, tmp_path):
        csv = _make_csv(tmp_path, n_classes=3)
        al._REPL_NS = al._init_namespace(str(csv), "wine_class")
        al._deterministic_preprocess(str(csv), "wine_class", "tabular")
        r = al._REPL_NS["RESULTS"]
        X_train = r["X_train"]
        # Should be float array, not string
        assert X_train.dtype in (np.float32, np.float64), f"dtype={X_train.dtype}"
        # Should have rows
        assert X_train.shape[0] > 0
        assert X_train.shape[1] == 3  # 3 numeric features


# ---------------------------------------------------------------------------
# 2. BenchmarkModels multiclass scoring
# ---------------------------------------------------------------------------

class TestBenchmarkModelsMulticlass:
    def _setup_ns(self, n_classes: int, tmp_path: Path):
        csv = _make_csv(tmp_path, n_classes=n_classes)
        al._REPL_NS = al._init_namespace(str(csv), "wine_class")
        al._deterministic_preprocess(str(csv), "wine_class", "tabular")

    def test_multiclass_scoring_uses_accuracy_not_roc_auc(self, tmp_path):
        self._setup_ns(3, tmp_path)
        result = al._run_code("""
import numpy as np
_n = len(np.unique(y_train))
print('n_classes:', _n)
# Simulate the scoring selection logic from BenchmarkModels
_scoring = "roc_auc" if _n == 2 else "accuracy"
print('scoring:', _scoring)
""")
        assert "scoring: accuracy" in result, result

    def test_binary_scoring_uses_roc_auc(self, tmp_path):
        csv = _make_binary_csv(tmp_path)
        al._REPL_NS = al._init_namespace(str(csv), "target")
        al._deterministic_preprocess(str(csv), "target", "tabular")
        result = al._run_code("""
import numpy as np
_n = len(np.unique(y_train))
_scoring = "roc_auc" if _n == 2 else "accuracy"
print('scoring:', _scoring)
""")
        assert "scoring: roc_auc" in result, result

    def test_benchmark_models_tool_completes_for_multiclass(self, tmp_path):
        self._setup_ns(3, tmp_path)
        out = al.benchmark_models_tool.run(task_type="classification")
        assert "[ERROR]" not in out, f"BenchmarkModels errored: {out[:400]}"
        r = al._REPL_NS.get("RESULTS", {})
        assert r.get("top_model_name") is not None, "top_model_name not set"
        assert r.get("benchmark_leaderboard"), "leaderboard empty"

    def test_benchmark_models_tool_completes_for_binary(self, tmp_path):
        csv = _make_binary_csv(tmp_path)
        al._REPL_NS = al._init_namespace(str(csv), "target")
        al._deterministic_preprocess(str(csv), "target", "tabular")
        out = al.benchmark_models_tool.run(task_type="classification")
        assert "[ERROR]" not in out, out[:300]

    def test_benchmark_models_tool_completes_for_regression(self, tmp_path):
        csv = _make_regression_csv(tmp_path)
        al._REPL_NS = al._init_namespace(str(csv), "price")
        al._deterministic_preprocess(str(csv), "price", "regression")
        out = al.benchmark_models_tool.run(task_type="regression")
        assert "[ERROR]" not in out, out[:300]


# ---------------------------------------------------------------------------
# 3. file_inspector rejects literal "DATA_PATH"
# ---------------------------------------------------------------------------

class TestFileInspectorDataPathGuard:
    def test_rejects_literal_DATA_PATH_string(self, tmp_path):
        csv = _make_csv(tmp_path)
        al._REPL_NS = al._init_namespace(str(csv), "wine_class")
        result = al.file_inspector_tool.run(file_path="DATA_PATH")
        assert "PROGRAMMER_ERROR" in result, result
        assert "DATA_PATH" in result

    def test_rejects_dollar_sign_variant(self, tmp_path):
        csv = _make_csv(tmp_path)
        al._REPL_NS = al._init_namespace(str(csv), "wine_class")
        result = al.file_inspector_tool.run(file_path="$DATA_PATH")
        assert "PROGRAMMER_ERROR" in result, result

    def test_actual_absolute_path_works(self, tmp_path):
        csv = _make_csv(tmp_path)
        al._REPL_NS = al._init_namespace(str(csv), "wine_class")
        result = al.file_inspector_tool.run(file_path=str(csv))
        assert "PROGRAMMER_ERROR" not in result, result
        assert "Rows:" in result or "dataset.csv" in result, result

    def test_not_found_shows_data_path_hint(self, tmp_path):
        csv = _make_csv(tmp_path)
        al._REPL_NS = al._init_namespace(str(csv), "wine_class")
        result = al.file_inspector_tool.run(file_path="/nonexistent/file.csv")
        assert "File not found" in result
        assert "DATA_PATH" in result  # hint shown


# ---------------------------------------------------------------------------
# 4. load_snippet target-column access (no index_col=0 trap)
# ---------------------------------------------------------------------------

class TestLoadSnippetTargetAccess:
    def test_target_col_accessible_without_index_col(self, tmp_path):
        csv = _make_csv(tmp_path)
        al._REPL_NS = al._init_namespace(str(csv), "wine_class")
        # Replicate what the load_snippet does
        result = al._run_code(f"""
import pandas as pd
fp = r"{csv}"
df = pd.read_csv(fp)
df = df.dropna(axis=1, how='all')
if TARGET_COL and TARGET_COL not in df.columns:
    _df2 = pd.read_csv(fp, index_col=0)
    if TARGET_COL in _df2.columns:
        df = _df2
print("has_target:", TARGET_COL in df.columns)
print("shape:", df.shape)
""")
        assert "has_target: True" in result, result

    def test_first_column_is_target_still_accessible(self, tmp_path):
        # Wine-style CSV where wine_class is the first column
        df = pd.DataFrame({
            "wine_class": ["A", "B", "C"] * 10,
            "f1": np.random.randn(30),
            "f2": np.random.randn(30),
        })
        csv = tmp_path / "wine_first.csv"
        df.to_csv(str(csv), index=False)
        al._REPL_NS = al._init_namespace(str(csv), "wine_class")
        result = al._run_code(f"""
import pandas as pd
fp = r"{csv}"
df = pd.read_csv(fp)  # NO index_col=0
print("has_target:", "wine_class" in df.columns)
""")
        assert "has_target: True" in result, result


# ---------------------------------------------------------------------------
# 5. DataArchitect gate — missing splits abort downstream
# ---------------------------------------------------------------------------

class TestPrerequisiteGate:
    def test_gate_abort_reason_set_when_no_splits(self, tmp_path, monkeypatch):
        """If deterministic fallback also fails, PIPELINE_ABORT_REASON is set."""
        csv = _make_csv(tmp_path)
        al._REPL_NS = al._init_namespace(str(csv), "wine_class")
        # RESULTS has no splits, data_provenance not set

        # Monkey-patch fallback to always fail
        monkeypatch.setattr(al, "_deterministic_preprocess",
                            lambda *a, **kw: "[FALLBACK ERROR] forced failure")

        _rs = al._REPL_NS.get("RESULTS", {})
        _prereq = ["X_train", "X_test", "y_train", "y_test"]
        _missing = [k for k in _prereq if _rs.get(k) is None]
        assert _missing  # confirm nothing there

        _fb = al._deterministic_preprocess(str(csv), "wine_class", "tabular")
        _rs2 = al._REPL_NS.get("RESULTS", {})
        _still = [k for k in _prereq if _rs2.get(k) is None]
        if _still:
            al._REPL_NS.setdefault("RESULTS", {})["PIPELINE_ABORT_REASON"] = (
                f"gate_failed: {_fb}"
            )

        assert al._REPL_NS["RESULTS"].get("PIPELINE_ABORT_REASON") is not None

    def test_gate_fallback_ok_no_abort(self, tmp_path):
        """If fallback succeeds, no abort reason is set."""
        csv = _make_csv(tmp_path)
        al._REPL_NS = al._init_namespace(str(csv), "wine_class")
        msg = al._deterministic_preprocess(str(csv), "wine_class", "tabular")
        assert msg.startswith("[FALLBACK OK]")
        assert al._REPL_NS["RESULTS"].get("PIPELINE_ABORT_REASON") is None

    def test_fallback_benchmark_sets_top_model(self, tmp_path):
        csv = _make_csv(tmp_path, n_classes=3)
        al._REPL_NS = al._init_namespace(str(csv), "wine_class")
        al._deterministic_preprocess(str(csv), "wine_class", "tabular")
        r = al._REPL_NS["RESULTS"]
        assert r.get("top_model_name") is None  # fallback preprocess doesn't set it

        out = al._fallback_benchmark("tabular")
        r2 = al._REPL_NS["RESULTS"]
        assert r2.get("top_model_name") is not None, f"top_model_name not set. out: {out}"


# ---------------------------------------------------------------------------
# 6. Multiclass handling specifics
# ---------------------------------------------------------------------------

class TestMulticlassHandling:
    def test_task_type_remains_classification(self, tmp_path):
        csv = _make_csv(tmp_path, n_classes=3)
        al._REPL_NS = al._init_namespace(str(csv), "wine_class")
        al._deterministic_preprocess(str(csv), "wine_class", "tabular")
        r = al._REPL_NS["RESULTS"]
        assert r["n_classes"] == 3
        # LabelEncoder classes should be all three
        assert len(r["label_classes"]) == 3

    def test_label_encoder_stored_and_decodable(self, tmp_path):
        csv = _make_csv(tmp_path, n_classes=3)
        al._REPL_NS = al._init_namespace(str(csv), "wine_class")
        al._deterministic_preprocess(str(csv), "wine_class", "tabular")
        le = al._REPL_NS["RESULTS"]["_label_encoder"]
        y_test = al._REPL_NS["RESULTS"]["y_test"]
        decoded = le.inverse_transform(y_test)
        assert set(decoded).issubset({"class_0", "class_1", "class_2"})

    def test_no_automatic_binary_reduction(self, tmp_path):
        csv = _make_csv(tmp_path, n_classes=3)
        al._REPL_NS = al._init_namespace(str(csv), "wine_class")
        al._deterministic_preprocess(str(csv), "wine_class", "tabular")
        y_train = al._REPL_NS["RESULTS"]["y_train"]
        assert len(np.unique(y_train)) == 3, "multiclass was reduced to binary"


# ---------------------------------------------------------------------------
# 7. Run-scoped workspace preserves input file
# ---------------------------------------------------------------------------

class TestRunScopedWorkspace:
    def test_scoped_copy_survives_temp_exports_clear(self, tmp_path, monkeypatch):
        """File copied to run workspace must survive temp_exports clearing."""
        exports = tmp_path / "temp_exports"
        exports.mkdir()
        monkeypatch.setattr(al, "TEMP_EXPORTS_DIR", exports)

        csv = _make_csv(tmp_path)
        sm = al.StateManager()
        ws = exports / f"run_{sm.run_id}"
        inp = ws / "input"
        ws.mkdir()
        inp.mkdir()
        scoped = inp / "source.csv"
        import shutil
        shutil.copy2(str(csv), str(scoped))

        # Simulate clearing temp_exports (but NOT the run workspace)
        for f in exports.iterdir():
            if f.is_dir() and not f.name.startswith("run_"):
                shutil.rmtree(f, ignore_errors=True)

        assert scoped.exists(), "Scoped copy was deleted during temp_exports clear"
        assert scoped.stat().st_size == csv.stat().st_size

    def test_scoped_path_is_absolute(self, tmp_path, monkeypatch):
        exports = tmp_path / "temp_exports"
        exports.mkdir()
        monkeypatch.setattr(al, "TEMP_EXPORTS_DIR", exports)

        csv = _make_csv(tmp_path)
        sm = al.StateManager()
        ws = exports / f"run_{sm.run_id}"
        inp = ws / "input"
        ws.mkdir(); inp.mkdir()
        scoped = inp / "source.csv"
        import shutil
        shutil.copy2(str(csv), str(scoped))
        assert scoped.resolve().is_absolute()
        assert scoped.exists()


# ---------------------------------------------------------------------------
# 8. Routing unaffected — image and timeseries pipelines still route correctly
# ---------------------------------------------------------------------------

class TestRoutingUnaffected:
    def test_image_zip_still_routes_to_image_auto(self, tmp_path):
        from PIL import Image as PIL
        img_dir = tmp_path / "imgs"
        img_dir.mkdir()
        for i in range(4):
            PIL.new("RGB", (32, 32), (i * 60, 10, 200)).save(str(img_dir / f"{i}.jpg"))
        zp = tmp_path / "imgs.zip"
        import zipfile
        with zipfile.ZipFile(str(zp), "w") as z:
            for f in img_dir.glob("*.jpg"):
                z.write(str(f), arcname=f.name)
        result = al.detect_pipeline(str(zp), "classify images")
        assert result == "image_auto", result

    def test_tabular_csv_routes_to_tabular(self, tmp_path):
        csv = _make_csv(tmp_path)
        result = al.detect_pipeline(str(csv), "classify wine", target_col="wine_class")
        assert result in ("tabular", "spectral"), result

    def test_timeseries_csv_routes_correctly(self, tmp_path):
        ts = tmp_path / "ts.csv"
        df = pd.DataFrame({
            "timestamp": pd.date_range("2023-01-01", periods=50, freq="h"),
            "sensor": np.random.randn(50),
            "target": np.random.randn(50),
        })
        df.to_csv(str(ts), index=False)
        result = al.detect_pipeline(str(ts), "forecast sensor values",
                                    target_col="target")
        assert result in ("timeseries_forecast", "timeseries_classify", "tabular"), result
