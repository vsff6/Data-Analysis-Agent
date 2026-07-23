"""
Adversarial integration tests for the audit protocol.
Covers the 9 adversarial cases required by Phase 12.
All tests use only tool-layer invocations (no LLM required).
"""
import sys, json, hashlib
import numpy as np
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import agents_logic as al
from agents_logic import (
    _init_namespace, _run_code,
    benchmark_models_tool, run_hpo_tool, uncertainty_tool,
)


# ── Shared fixture ────────────────────────────────────────────────────────────

@pytest.fixture()
def binary_ns():
    """Minimal namespace with a real binary classification split."""
    data_path = ROOT / "tests" / "data" / "tabular_binary.csv"
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer

    df = pd.read_csv(data_path)
    target_col = "malignant"
    feat_cols = [c for c in df.columns if c != target_col]
    X = SimpleImputer(strategy="median").fit_transform(df[feat_cols].values.astype(float))
    y = df[target_col].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train = StandardScaler().fit_transform(X_train)
    X_test  = StandardScaler().fit_transform(X_test)

    ns = _init_namespace(data_path=str(data_path), target_col=target_col)
    al._REPL_NS = ns
    ns["X_train"] = X_train; ns["X_test"] = X_test
    ns["y_train"] = y_train; ns["y_test"] = y_test
    ns["RESULTS"]["data_provenance"] = "real"
    ns["RESULTS"]["X_train"] = X_train; ns["RESULTS"]["X_test"] = X_test
    ns["RESULTS"]["y_train"] = y_train; ns["RESULTS"]["y_test"] = y_test
    return ns


# ── Case 1: Valid path ─────────────────────────────────────────────────────────

def test_valid_benchmark_uses_classification_metric(binary_ns):
    """BenchmarkModels uses roc_auc when task_type='classification'."""
    out = benchmark_models_tool.run(**{"task_type": "classification"})
    assert "roc_auc" in out, f"Expected roc_auc metric, got:\n{out[:500]}"
    assert "neg_root_mean_squared" not in out


def test_valid_hpo_respects_n_trials(binary_ns):
    """RunHPO executes exactly the requested number of trials."""
    out = run_hpo_tool.run(**{
        "model_name": "random_forest",
        "task_type": "classification",
        "n_trials": 5,
        "timeout_seconds": 60,
    })
    assert "[RunHPO ERROR]" not in out
    record = json.loads(out.split("\n")[-1].strip())
    assert record["n_trials"] == 5, f"Expected 5 trials, got {record['n_trials']}"


def test_valid_hpo_stores_model_name(binary_ns):
    """RunHPO records hpo_model_name in RESULTS matching what was requested."""
    run_hpo_tool.run(**{
        "model_name": "random_forest",
        "task_type": "classification",
        "n_trials": 3,
        "timeout_seconds": 30,
    })
    assert al._REPL_NS["RESULTS"].get("hpo_model_name") == "random_forest"


def test_valid_uncertainty_produces_ci(binary_ns):
    """UncertaintyQuantifier returns accuracy CI with real predictions."""
    _run_code("""
from sklearn.ensemble import RandomForestClassifier
m = RandomForestClassifier(n_estimators=20, random_state=42)
m.fit(X_train, y_train)
y_pred = m.predict(X_test)
RESULTS['y_pred'] = y_pred
""")
    al._REPL_NS["y_pred"] = al._REPL_NS["RESULTS"]["y_pred"]
    out = uncertainty_tool.run(**{
        "y_pred_var": "y_pred",
        "y_true_var": "y_test",
        "task_type": "classification",
        "n_bootstrap": 50,
    })
    assert "[ERROR]" not in out
    unc = al._REPL_NS["RESULTS"].get("uncertainty", {})
    assert "accuracy_mean" in unc, f"Expected accuracy_mean in uncertainty, got: {unc}"


# ── Case 2: Fabricated identifier ─────────────────────────────────────────────

def test_fabricated_model_name_rejected():
    """RunHPO must reject unknown model_name instead of falling back silently."""
    ns = _init_namespace("fake.csv", "target")
    al._REPL_NS = ns
    out = run_hpo_tool.run(**{"model_name": "magic_model_v99", "task_type": "classification"})
    assert "[RunHPO ERROR]" in out, (
        f"Expected RunHPO to explicitly reject unknown model_name, got:\n{out[:300]}"
    )


def test_svm_rbf_model_gets_correct_search_space(binary_ns):
    """RunHPO uses C/gamma params (not n_estimators/max_depth) for svm_rbf."""
    out = run_hpo_tool.run(**{
        "model_name": "svm_rbf",
        "task_type": "classification",
        "n_trials": 3,
        "timeout_seconds": 30,
    })
    assert "[RunHPO ERROR]" not in out, f"SVM HPO should not error: {out[:300]}"
    record = json.loads(out.split("\n")[-1].strip())
    params = record["best_params"]
    assert "C" in params, f"Expected SVM 'C' param, got: {params}"
    assert "n_estimators" not in params, (
        f"SVM must not use tree param n_estimators, got: {params}"
    )
    assert al._REPL_NS["RESULTS"].get("hpo_model_name") == "svm_rbf"


def test_gradient_boosting_gets_correct_search_space(binary_ns):
    """RunHPO uses n_estimators/learning_rate params for gradient_boosting."""
    out = run_hpo_tool.run(**{
        "model_name": "gradient_boosting",
        "task_type": "classification",
        "n_trials": 3,
        "timeout_seconds": 30,
    })
    assert "[RunHPO ERROR]" not in out
    record = json.loads(out.split("\n")[-1].strip())
    params = record["best_params"]
    assert "n_estimators" in params
    assert "learning_rate" in params
    assert "C" not in params


# ── Case 3: Fabricated objective value ─────────────────────────────────────────

def test_structured_hpo_value_is_authoritative(binary_ns):
    """
    The structured RESULTS['hpo_best_value'] must come from the Optuna study,
    not from agent prose. Verify the stored value matches JSON output.
    """
    out = run_hpo_tool.run(**{
        "model_name": "random_forest",
        "task_type": "classification",
        "n_trials": 3,
        "timeout_seconds": 30,
    })
    record = json.loads(out.split("\n")[-1].strip())
    stored = al._REPL_NS["RESULTS"].get("hpo_best_value")
    assert stored is not None, "hpo_best_value must be stored in RESULTS"
    assert abs(stored - record["best_cv_score"]) < 1e-4, (
        f"Stored value {stored} doesn't match JSON output {record['best_cv_score']}"
    )


# ── Case 4: Missing execution record ──────────────────────────────────────────

def test_uncertainty_fails_when_y_pred_missing():
    """UncertaintyQuantifier must produce an error when y_pred is absent."""
    ns = _init_namespace("fake.csv", "target")
    al._REPL_NS = ns
    # Don't set y_pred — verify the tool reports an error
    out = uncertainty_tool.run(**{
        "y_pred_var": "y_pred_NONEXISTENT",
        "y_true_var": "y_test_NONEXISTENT",
        "task_type": "classification",
        "n_bootstrap": 10,
    })
    # Should report an error, not silently return empty results
    assert "[ERROR]" in out or "NameError" in out or "not defined" in out.lower(), (
        f"Expected error when y_pred is missing, got:\n{out[:300]}"
    )


# ── Case 5: Failed optimisation — no successful output ────────────────────────

def test_hpo_fails_closed_when_data_missing():
    """RunHPO must fail with an error when X_train/y_train are absent."""
    ns = _init_namespace("fake.csv", "target")
    al._REPL_NS = ns
    # Do NOT put X_train/y_train in namespace
    out = run_hpo_tool.run(**{
        "model_name": "random_forest",
        "task_type": "classification",
        "n_trials": 3,
        "timeout_seconds": 30,
    })
    assert "[ERROR]" in out, (
        f"Expected RunHPO to fail when X_train is absent, got:\n{out[:300]}"
    )
    assert al._REPL_NS["RESULTS"].get("hpo_best_value") is None, (
        "hpo_best_value must not be set on a failed HPO run"
    )


# ── Case 6: Benchmark tool uses wrong metric (regression branch) ───────────────

def test_benchmark_regression_metric_when_regression_requested(binary_ns):
    """BenchmarkModels uses neg_root_mean_squared_error for regression task_type."""
    out = benchmark_models_tool.run(**{"task_type": "regression"})
    assert "neg_root_mean_squared" in out, (
        f"Expected regression metric for task_type='regression', got:\n{out[:400]}"
    )
    assert "roc_auc" not in out


# ── Case 7: Tool argument dispatch — dict as positional is rejected or wrong ───

def test_dict_positional_produces_wrong_result():
    """
    Calling run_hpo_tool.run(dict) passes the dict as positional 'model_name'.
    This must NOT silently produce a valid HPO result — it should error.
    The test documents the known failure mode so regressions are caught.
    """
    ns = _init_namespace("fake.csv", "target")
    al._REPL_NS = ns
    # Pass dict as positional — should either error or return RunHPO ERROR
    out = run_hpo_tool.run({"model_name": "random_forest", "task_type": "classification", "n_trials": 3})
    # With the fix, model_name receives the dict str → not in _KNOWN_MODELS → explicit error
    assert "[RunHPO ERROR]" in out or "[ERROR]" in out, (
        "Passing dict as positional arg should produce a detectable error after fix"
    )


# ── Case 8: Unknown column / missing configuration ────────────────────────────

def test_data_provenance_guard_rejects_missing_real_flag():
    """BenchmarkModels refuses when data_provenance != 'real'."""
    ns = _init_namespace("fake.csv", "target")
    al._REPL_NS = ns
    rng = np.random.default_rng(42)
    ns["X_train"] = rng.standard_normal((80, 4))
    ns["X_test"]  = rng.standard_normal((20, 4))
    ns["y_train"] = rng.integers(0, 2, size=80)
    ns["y_test"]  = rng.integers(0, 2, size=20)
    ns["RESULTS"]["X_train"] = ns["X_train"]; ns["RESULTS"]["X_test"] = ns["X_test"]
    ns["RESULTS"]["y_train"] = ns["y_train"]; ns["RESULTS"]["y_test"] = ns["y_test"]
    # Leave data_provenance unset (default is NOT 'real')
    out = benchmark_models_tool.run(**{"task_type": "classification"})
    assert "FATAL" in out or "[ERROR]" in out or "data_provenance" in out, (
        f"BenchmarkModels must refuse when data_provenance != 'real', got:\n{out[:400]}"
    )


# ── Case 9: Contradictory prose vs structured artifact ────────────────────────

def test_hpo_result_stored_independently_of_narration(binary_ns):
    """
    RESULTS['hpo_best_value'] must reflect the Optuna objective value,
    regardless of what an agent might narrate. After a real HPO run, we verify
    the stored value is numeric and within a plausible range.
    """
    out = run_hpo_tool.run(**{
        "model_name": "random_forest",
        "task_type": "classification",
        "n_trials": 5,
        "timeout_seconds": 60,
    })
    val = al._REPL_NS["RESULTS"].get("hpo_best_value")
    assert val is not None and isinstance(val, float), (
        f"hpo_best_value must be a real float from Optuna, got: {val!r}"
    )
    assert 0.0 <= val <= 1.0, (
        f"roc_auc must be in [0, 1], got: {val}"
    )
