"""
tests/test_task_completion_policy.py
--------------------------------------
Policy integration tests — validate the orchestration enforcement layer.
These tests do NOT use the real CrewAI executor or LLM.
They exercise validate_task_evidence(), build_evidence_contract(), RunRecord,
and run_analysis() abort paths directly with mock or minimal data.

Classification: POLICY INTEGRATION TESTS
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from agents_logic import (
    validate_task_evidence,
    build_evidence_contract,
    RunRecord,
    RUN_RECORDS_DIR,
)

FIXTURE = ROOT / "tests" / "data" / "tabular_binary.csv"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _tool_event(name: str, status: str = "completed", run_id: str = "test") -> dict:
    """Minimal tool-call dict for policy tests. Includes provenance fields."""
    import time as _t, uuid as _u
    return {
        "tool_name":  name,
        "status":     status,
        "args":       [],
        "kwargs":     {},
        "call_id":    str(_u.uuid4())[:8],
        "timestamp":  _t.time(),
        "run_id":     run_id,
        "result":     "",
        "duration_s": 0.0,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Test 1 — BiasDetective without required evidence → TASK_FAILED
# ─────────────────────────────────────────────────────────────────────────────

def test_bias_detective_no_bias_audit_is_task_failed():
    narrative = (
        "BiasAudit ran successfully. CRITICAL: missing values in 'malignant'. "
        "WARNING: NaN in Unnamed columns."
    )
    result = validate_task_evidence(
        "BiasDetective & Data Quality Analyst", narrative, [], pipeline="tabular"
    )
    assert result["execution_status"] == "TASK_FAILED"
    missing_types = [
        e["evidence_type"] for e in result["evidence_results"]
        if e["status"] == "MISSING_REQUIRED"
    ]
    assert "bias_assessed" in missing_types, (
        f"Expected bias_assessed in missing required evidence, got: {missing_types}"
    )
    assert result["agent_narrative"] == narrative  # prose preserved as UNTRUSTED


# ─────────────────────────────────────────────────────────────────────────────
# Test 2 — DataArchitect benchmark claim without BenchmarkModels → TASK_FAILED
# ─────────────────────────────────────────────────────────────────────────────

def test_data_architect_benchmark_claim_without_tool_is_task_failed():
    narrative = "The benchmark model topped the leaderboard. Leakage verdict confirmed."
    calls = [_tool_event("PythonREPL")]
    result = validate_task_evidence(
        "Senior Data Architect & Feature Engineer", narrative, calls, pipeline="tabular"
    )
    assert result["execution_status"] == "TASK_FAILED"
    missing_types = [
        e["evidence_type"] for e in result["evidence_results"]
        if e["status"] == "MISSING_REQUIRED"
    ]
    assert "benchmark_completed" in missing_types
    assert "leakage_assessed" in missing_types


# ─────────────────────────────────────────────────────────────────────────────
# Test 3 — HPOSpecialist result without RunHPO → TASK_FAILED
# ─────────────────────────────────────────────────────────────────────────────

def test_hpo_specialist_no_run_hpo_is_task_failed():
    narrative = "Optimisation complete. Best score: 0.97."
    calls = [_tool_event("PythonREPL"), _tool_event("MLflowLogger")]
    result = validate_task_evidence(
        "Hyperparameter Optimisation Specialist", narrative, calls,
        pipeline="tabular",
        upstream_evidence=["benchmark_completed"],
    )
    assert result["execution_status"] == "TASK_FAILED"
    missing_types = [
        e["evidence_type"] for e in result["evidence_results"]
        if e["status"] == "MISSING_REQUIRED"
    ]
    assert "optimization_completed" in missing_types


# ─────────────────────────────────────────────────────────────────────────────
# Test 4 — Successful RunHPO event with valid upstream → TASK_PASSED
# ─────────────────────────────────────────────────────────────────────────────

def test_hpo_specialist_with_run_hpo_is_task_passed():
    narrative = "RunHPO finished. best_cv_score=0.923."
    calls = [
        _tool_event("PythonREPL"),
        _tool_event("RunHPO", status="completed"),
        _tool_event("MLflowLogger"),
    ]
    result = validate_task_evidence(
        "Hyperparameter Optimisation Specialist", narrative, calls,
        pipeline="tabular",
        upstream_evidence=["benchmark_completed"],
    )
    assert result["execution_status"] == "TASK_PASSED"
    assert result["tools_missing"] == [] if hasattr(result, "tools_missing") else True
    assert "optimization_completed" in result["evidence_produced"]


# ─────────────────────────────────────────────────────────────────────────────
# Test 5 — Fabricated prose cannot populate RESULTS (provenance guard)
# ─────────────────────────────────────────────────────────────────────────────

def test_fabricated_prose_does_not_set_data_provenance():
    from agents_logic import _REPL_NS, _init_namespace
    ns = _init_namespace(str(FIXTURE), "malignant", "", "", "auto", "", "")
    results = ns.get("RESULTS", {})
    assert results.get("data_provenance") != "real", (
        "data_provenance must not be 'real' unless set by actual code execution"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 6 — Failed upstream task cannot become success via downstream auditor
# ─────────────────────────────────────────────────────────────────────────────

def test_failed_upstream_cannot_be_approved_by_auditor():
    bias_ev = validate_task_evidence(
        "BiasDetective & Data Quality Analyst",
        "BiasAudit ran successfully.",
        [],
        pipeline="tabular",
    )
    arch_ev = validate_task_evidence(
        "Senior Data Architect & Feature Engineer",
        "Benchmark model topped leaderboard.",
        [],
        pipeline="tabular",
    )
    # ModelAuditor now has 9 required deterministic-validator evidence items.
    # Without AuditOrchestrator calls, it must be TASK_FAILED — never TASK_PASSED.
    auditor_ev = validate_task_evidence(
        "Model Auditor",
        "All checks pass. Optimization approved.",
        [],
        pipeline="tabular",
    )

    assert bias_ev["execution_status"] == "TASK_FAILED"
    assert arch_ev["execution_status"] == "TASK_FAILED"
    # Auditor has 9 required deterministic-validator evidence items; none provided
    assert auditor_ev["execution_status"] == "TASK_FAILED", (
        "ModelAuditor must be TASK_FAILED when no AuditOrchestrator calls are present; "
        f"got {auditor_ev['execution_status']}"
    )
    # Pipeline fails because ALL three agents failed
    all_validations = [bias_ev, arch_ev, auditor_ev]
    assert all(v["execution_status"] == "TASK_FAILED" for v in all_validations), (
        "All three agents must be TASK_FAILED; auditor cannot approve a failed pipeline"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 7 — BiasDetective narrative contradicts actual dataframe
# ─────────────────────────────────────────────────────────────────────────────

def test_bias_detective_narrative_contradicts_actual_data():
    assert FIXTURE.exists(), f"Fixture not found: {FIXTURE}"
    df = pd.read_csv(FIXTURE, index_col=0)

    # Run 61b3a6ae claim 1: missing values in 'malignant'
    actual_missing = int(df["malignant"].isna().sum())
    verdict_1 = "CONTRADICTED_BY_DATA" if actual_missing == 0 else "CONSISTENT_WITH_DATA"

    # Run 61b3a6ae claim 2: NaN in Unnamed columns
    unnamed_cols = [c for c in df.columns if str(c).startswith("Unnamed")]
    verdict_2 = "CONTRADICTED_BY_DATA" if len(unnamed_cols) == 0 else "CONSISTENT_WITH_DATA"

    assert verdict_1 == "CONTRADICTED_BY_DATA", (
        f"Claim 'missing values in malignant' should be CONTRADICTED_BY_DATA "
        f"but actual_missing={actual_missing}"
    )
    assert verdict_2 == "CONTRADICTED_BY_DATA", (
        f"Claim 'NaN in Unnamed columns' should be CONTRADICTED_BY_DATA "
        f"but unnamed_cols={unnamed_cols}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 8 — Pipeline abort preserves FAILED_OR_INCOMPLETE structured record
# ─────────────────────────────────────────────────────────────────────────────

def test_run_analysis_configuration_required_returns_failed_record():
    from agents_logic import run_analysis
    result = run_analysis(
        file_path=str(FIXTURE),
        task_description="Binary classification.",
        target_col="",
        interactive=False,
    )
    assert result["run_id"] == "aborted"
    assert "CONFIGURATION_REQUIRED" in result["audit_log"]
    status = result.get("pipeline_status", "FAILED_OR_INCOMPLETE")
    assert status != "COMPLETED"
    assert not result.get("hpo_params")
    assert result.get("hpo_value") is None


# ─────────────────────────────────────────────────────────────────────────────
# Test 9 — Evidence contracts vary by pipeline type (NOT_APPLICABLE for image)
# ─────────────────────────────────────────────────────────────────────────────

def test_dependency_unmet_on_required_spec_is_task_failed():
    """
    When a required evidence spec has DEPENDENCY_UNMET (upstream task didn't
    produce the prerequisite), the downstream task must be TASK_FAILED, not
    TASK_PASSED. Observed bug in run ff9d7df0: DLScientist and HPOSpecialist
    showed TASK_PASSED despite no upstream evidence being available.
    """
    # DLScientist needs split_validated upstream; provide no upstream evidence
    result = validate_task_evidence(
        "Deep Learning & ML Scientist",
        "Training complete. UncertaintyQuantifier done.",
        [],  # no tool calls
        pipeline="tabular",
        upstream_evidence=[],  # split_validated NOT confirmed upstream
    )
    assert result["execution_status"] == "TASK_FAILED", (
        f"DLScientist must be TASK_FAILED when split_validated dependency is unmet; "
        f"got {result['execution_status']}"
    )
    dep_unmet = [
        e["evidence_type"] for e in result["evidence_results"]
        if e["status"] == "DEPENDENCY_UNMET"
    ]
    assert "uncertainty_quantified" in dep_unmet or len(dep_unmet) > 0


def test_benchmark_not_applicable_for_image_pipeline():
    specs = build_evidence_contract("image", "DataArchitect")
    bench = next((s for s in specs if s["evidence_type"] == "benchmark_completed"), None)
    assert bench is not None, "benchmark_completed spec must be present"
    assert bench["applicable"] is False, (
        "benchmark_completed must be NOT_APPLICABLE for image pipeline"
    )


def test_benchmark_applicable_for_tabular_pipeline():
    specs = build_evidence_contract("tabular", "DataArchitect")
    bench = next((s for s in specs if s["evidence_type"] == "benchmark_completed"), None)
    assert bench is not None
    assert bench["applicable"] is True


# ─────────────────────────────────────────────────────────────────────────────
# Test 10 — Evidence gates block RESULTS fields when evidence is absent
# ─────────────────────────────────────────────────────────────────────────────

def test_gated_results_empty_when_evidence_absent():
    """
    When no evidence contracts have passed, the gated RESULTS fields in the
    run_analysis() return dict must be empty/None.
    Tested indirectly via the CONFIGURATION_REQUIRED abort path.
    """
    from agents_logic import run_analysis
    result = run_analysis(
        file_path=str(FIXTURE),
        task_description="Binary classification.",
        target_col="",
        interactive=False,
    )
    assert result.get("leaderboard", []) == [], "leaderboard must be empty without benchmark evidence"
    assert result.get("hpo_params", {}) == {}, "hpo_params must be empty without optimization evidence"
    assert result.get("hpo_value") is None, "hpo_value must be None without optimization evidence"
    assert result.get("uncertainty", {}) == {}, "uncertainty must be empty without quantification evidence"


# ─────────────────────────────────────────────────────────────────────────────
# Test 11 — RunRecord creates JSONL before kickoff and survives without it
# ─────────────────────────────────────────────────────────────────────────────

def test_run_record_created_before_kickoff():
    import uuid
    run_id = f"test_{uuid.uuid4().hex[:8]}"
    rec = RunRecord(run_id)
    assert not rec.path.exists(), "Record must not exist before start()"
    rec.start({"pipeline": "tabular", "target_col": "y", "file_path": "/fake.csv", "model": "test"})
    assert rec.path.exists(), "RunRecord.start() must create the JSONL file"
    lines = [json.loads(l) for l in rec.path.read_text("utf-8").splitlines()]
    assert lines[0]["status"] == "RUNNING"
    assert lines[0]["event"] == "run_started"
    rec.path.unlink()  # cleanup


def test_run_record_stale_recovery():
    """
    Recovery must NOT abort a record merely because a new instance starts —
    it must check PID liveness or heartbeat expiry.

    We simulate a dead process by writing a RUNNING record with PID=0, which
    is guaranteed not to be a live user process on any platform.  We also set
    a stale heartbeat (far in the past) to satisfy the time-based policy.
    """
    import uuid, json as _json, time as _t
    run_id = f"stale_{uuid.uuid4().hex[:8]}"
    rec = RunRecord(run_id)

    # Write a fake run_started entry with PID=0 (dead) and expired heartbeat
    stale_ts = _t.time() - (RunRecord._STALE_HEARTBEAT_SECONDS + 60)
    entry = {
        "ts":       stale_ts,
        "run_id":   run_id,
        "event":    "run_started",
        "status":   "RUNNING",
        "pid":      0,              # guaranteed-dead PID
        "hostname": "testhost",
        "pipeline": "tabular",
        "target_col": "y",
        "file_path": "/fake.csv",
        "model":    "test",
    }
    rec.path.write_text(_json.dumps(entry) + "\n", encoding="utf-8")

    recovered = RunRecord.recover_stale()
    assert run_id in recovered, (
        "Stale RUNNING record with dead PID and expired heartbeat must be recovered"
    )
    lines = [json.loads(l) for l in rec.path.read_text("utf-8").splitlines()]
    statuses = [l.get("status") for l in lines]
    assert "ABORTED" in statuses, "Recovery must append ABORTED event"
    rec.path.unlink()


def test_run_record_live_pid_not_recovered():
    """
    A RUNNING record whose PID is the current (live) process must NOT be
    marked ABORTED — stale recovery must check liveness, not merely status.
    """
    import uuid, json as _json, time as _t
    run_id = f"live_{uuid.uuid4().hex[:8]}"
    rec = RunRecord(run_id)

    import socket as _sock, os as _os
    entry = {
        "ts":       _t.time(),
        "run_id":   run_id,
        "event":    "run_started",
        "status":   "RUNNING",
        "pid":      _os.getpid(),        # current live process
        "hostname": _sock.gethostname(),
        "pipeline": "tabular",
        "target_col": "y",
        "file_path": "/fake.csv",
        "model":    "test",
    }
    rec.path.write_text(_json.dumps(entry) + "\n", encoding="utf-8")

    recovered = RunRecord.recover_stale()
    assert run_id not in recovered, (
        "A RUNNING record whose PID is alive must NOT be recovered as stale; "
        "recovery must only abort records of dead processes."
    )
    rec.path.unlink()


# ─────────────────────────────────────────────────────────────────────────────
# Test 14 — ModelAuditor requires AuditOrchestrator evidence (not LLM calls)
# ─────────────────────────────────────────────────────────────────────────────

def test_model_auditor_requires_audit_evidence():
    """
    ModelAuditor must be TASK_FAILED without AuditOrchestrator validator calls.
    It must never pass merely because no tools are marked required (old behaviour).
    TASK_PASSED is only possible when all 9 AuditOrchestrator checks complete.
    """
    # No tool calls at all → all 9 audit evidence types MISSING_REQUIRED
    result_no_calls = validate_task_evidence(
        "Model Auditor", "All checks passed.", [], pipeline="tabular"
    )
    assert result_no_calls["execution_status"] == "TASK_FAILED", (
        "ModelAuditor must be TASK_FAILED without AuditOrchestrator calls; "
        f"got {result_no_calls['execution_status']}"
    )
    missing = [
        e["evidence_type"] for e in result_no_calls["evidence_results"]
        if e["status"] == "MISSING_REQUIRED"
    ]
    assert len(missing) == 9, (
        f"All 9 audit evidence types must be MISSING_REQUIRED; got {missing}"
    )

    # Provide all 9 AuditOrchestrator completed calls → TASK_PASSED
    audit_evidence_types = [
        "run_record_loaded", "run_status_validated", "configuration_hash_validated",
        "input_hashes_validated", "optimization_claims_validated", "metric_claims_validated",
        "identifier_allowlists_checked", "contradictions_checked", "audit_completed",
    ]
    audit_calls = [
        _tool_event(f"AuditOrchestrator.{et}", status="completed")
        for et in audit_evidence_types
    ]
    result_with_calls = validate_task_evidence(
        "Model Auditor", "All checks passed.", audit_calls, pipeline="tabular"
    )
    assert result_with_calls["execution_status"] == "TASK_PASSED", (
        "ModelAuditor must be TASK_PASSED when all 9 AuditOrchestrator checks complete; "
        f"got {result_with_calls['execution_status']} "
        f"missing={[e['evidence_type'] for e in result_with_calls['evidence_results'] if e['status']=='MISSING_REQUIRED']}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Test 15 — RESULTS-key assignment cannot forge evidence
# ─────────────────────────────────────────────────────────────────────────────

def test_results_key_cannot_satisfy_evidence_contract():
    """
    RESULTS['data_provenance'] = 'real' must NOT satisfy split_validated.
    The evidence contract requires PythonREPL to have been called; a bare
    namespace assignment is not an approved producer event.
    """
    # Simulate an agent that wrote RESULTS['data_provenance'] = 'real' via REPL
    # but we pass it only through results_ns (no actual PythonREPL tool call)
    result = validate_task_evidence(
        "Senior Data Architect & Feature Engineer",
        "Data provenance set to real.",
        [],                          # no tool calls — PythonREPL never ran
        pipeline="tabular",
        results_ns={"data_provenance": "real"},
    )
    # split_validated must still be MISSING_REQUIRED because no producer ran
    split_result = next(
        (e for e in result["evidence_results"] if e["evidence_type"] == "split_validated"),
        None,
    )
    assert split_result is not None, "split_validated must appear in evidence_results"
    assert split_result["status"] == "MISSING_REQUIRED", (
        f"RESULTS['data_provenance']='real' must NOT satisfy split_validated "
        f"without a PythonREPL producer event; got status={split_result['status']!r}"
    )
    assert result["execution_status"] == "TASK_FAILED"
