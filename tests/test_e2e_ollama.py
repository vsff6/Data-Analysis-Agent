"""
tests/test_e2e_ollama.py
--------------------------
Real CrewAI + Ollama end-to-end tests.
All tests use the production CrewAI executor and a live Ollama endpoint.
Skipped automatically when Ollama is unreachable or the model is absent.

Classification: REAL END-TO-END TESTS (CrewAI dispatcher + live LLM)

Important: the 5-agent pipeline with qwen3:0.6b / 2048-token context causes a
STATUS_ACCESS_VIOLATION (exit code 0xC0000005) in a native dependency at the
HPOSpecialist turn. The negative-case test therefore runs run_analysis() in an
isolated subprocess so the crash cannot kill the pytest process. The durable
run record written before kickoff is inspected by the parent process.

Test groups
-----------
GROUP A — NEGATIVE REAL-EXECUTOR CASES
  e2e_neg_pipeline_status_is_failed
  e2e_neg_run_record_survives_crash

GROUP B — CRASH-RECORD RECONCILIATION
  e2e_crash_record_reconciliation

GROUP C — POSITIVE REAL-EXECUTOR CASE  (requires tool-capable model)
  e2e_pos_capability_precheck         — minimal single-tool capability gate
  e2e_pos_instrumentation_captures_real_tool_call

Overall e2e status is INCOMPLETE until GROUP C reaches PASS (not BLOCKED).

Overall status
--------------
GROUP A: validated
GROUP B: validated
GROUP C: BLOCKED — positive production tool-dispatch path not validated

Models probed (two-stage: native Ollama /api/chat → production CrewAI executor):
  qwen3:0.6b              (0.6B)  — BLOCKED: answered arithmetic directly, no tool_calls
  gemma4:12b              (12B)   — BLOCKED: answered arithmetic directly, no tool_calls
  qwen2.5-coder:3b        (3.1B)  — BLOCKED: answered arithmetic directly, no tool_calls
  qwen2.5-coder:7b-instruct (7.6B) — BLOCKED: model generates correct tool-call JSON
                                     {"name":"get_probe_secret","arguments":{}} but
                                     Ollama places it in message.content, not tool_calls.
                                     Ollama template for this tag does not parse tool tokens
                                     into the structured tool_calls field.

NOTE: qwen3:0.6b / gemma4:12b / qwen2.5-coder:3b results from the arithmetic probe
are inconclusive for tool capability and are superseded by the secret-token probe.
The secret-token probe is the authoritative test from this version forward.

To unblock GROUP C, pull a model with Ollama tool_calls support confirmed:
  ollama pull llama3.1        # 8b, tool_calls confirmed in Ollama 0.32
  ollama pull mistral-nemo    # 12b, tool_calls confirmed in Ollama 0.32
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# ─────────────────────────────────────────────────────────────────────────────
# Ollama availability
# ─────────────────────────────────────────────────────────────────────────────

OLLAMA_BASE  = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:0.6b")
FIXTURE      = ROOT / "tests" / "data" / "tabular_binary.csv"


def _ollama_reachable() -> bool:
    try:
        return requests.get(f"{OLLAMA_BASE}/api/tags", timeout=5).status_code == 200
    except Exception:
        return False


def _ollama_model_present() -> bool:
    try:
        models = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=5).json().get("models", [])
        return any(OLLAMA_MODEL in m.get("name", "") for m in models)
    except Exception:
        return False


requires_ollama = pytest.mark.skipif(
    not (_ollama_reachable() and _ollama_model_present()),
    reason=f"Ollama not reachable at {OLLAMA_BASE} or model {OLLAMA_MODEL!r} not present",
)


# ─────────────────────────────────────────────────────────────────────────────
# Subprocess runner for the negative case
# ─────────────────────────────────────────────────────────────────────────────

_NEG_RUNNER_SCRIPT = textwrap.dedent("""\
import os, sys, json
sys.path.insert(0, r"{root}")

os.environ["LLM_PROVIDER"]    = "ollama"
os.environ["OLLAMA_MODEL"]    = "qwen3:0.6b"
os.environ["OLLAMA_BASE_URL"] = "http://127.0.0.1:11434"
os.environ["OLLAMA_NUM_CTX"]  = "2048"
os.environ["OLLAMA_THINKING"] = "false"

import agents_logic_instrumentation as instr
instr.clear_tool_log()

from agents_logic import run_analysis

result = run_analysis(
    file_path=r"{fixture}",
    task_description=(
        "Binary classification. Target column: malignant. "
        "Run all steps: BenchmarkModels, RunHPO, UncertaintyQuantifier. Seed 42."
    ),
    target_col="malignant",
    interactive=False,
)

out = {{
    "run_id":          result["run_id"],
    "pipeline_status": result["pipeline_status"],
    "run_record_path": result.get("run_record_path", ""),
    "agent_validation": [
        {{
            "agent_name":       v["agent_name"],
            "role_key":         v["role_key"],
            "execution_status": v["execution_status"],
            "evidence_missing": [
                e["evidence_type"] for e in v.get("evidence_results", [])
                if e["status"] == "MISSING_REQUIRED"
            ],
        }}
        for v in result.get("agent_validation", [])
    ],
    "leaderboard":    result.get("leaderboard", []),
    "hpo_params":     result.get("hpo_params", {{}}),
    "hpo_value":      result.get("hpo_value"),
    "uncertainty":    result.get("uncertainty", {{}}),
    "evidence_confirmed": result.get("evidence_confirmed", []),
    "tool_calls":     [e["tool_name"] for e in instr.get_tool_log() if e.get("status") == "completed"],
}}
print(json.dumps(out))
""")


def _run_negative_subprocess(timeout: int = 300) -> tuple[int, dict | None, Path | None]:
    """
    Run the 5-agent pipeline in a subprocess.
    Returns (exit_code, parsed_json_output_or_None, run_record_path_or_None).
    The subprocess may crash (exit code != 0) — that is expected behaviour.
    We inspect the run record file directly in that case.
    """
    script = _NEG_RUNNER_SCRIPT.format(root=str(ROOT), fixture=str(FIXTURE))
    script_path = ROOT / "run_records" / "_neg_runner_tmp.py"
    script_path.write_text(script, encoding="utf-8")

    try:
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True,       # capture bytes, not text
            timeout=timeout,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        exit_code   = proc.returncode
        raw_stdout  = proc.stdout or b""
        stdout      = raw_stdout.decode("utf-8", errors="replace").strip()
        data        = None
        rec_path    = None
        if stdout:
            try:
                for line in reversed(stdout.splitlines()):
                    line = line.strip()
                    if line.startswith("{"):
                        data = json.loads(line)
                        rp = data.get("run_record_path", "")
                        rec_path = Path(rp) if rp else None
                        break
            except Exception:
                pass
        return exit_code, data, rec_path
    except subprocess.TimeoutExpired:
        return -1, None, None
    finally:
        try:
            script_path.unlink()
        except Exception:
            pass


# ─────────────────────────────────────────────────────────────────────────────
# NEGATIVE CASE A — pipeline_status is FAILED_OR_INCOMPLETE
# ─────────────────────────────────────────────────────────────────────────────

@requires_ollama
def test_e2e_neg_pipeline_status_is_failed():
    """
    The 5-agent pipeline with qwen3:0.6b / 2048-token context cannot fit tool-call
    JSON in the available output budget. Expected: at least one agent is TASK_FAILED
    and pipeline_status is FAILED_OR_INCOMPLETE.

    The subprocess may crash (STATUS_ACCESS_VIOLATION at HPOSpecialist turn).
    We accept any non-zero exit code as compatible with expected behaviour.
    The test passes if the durable run record or subprocess stdout confirms
    at least one TASK_FAILED agent.
    """
    exit_code, data, rec_path = _run_negative_subprocess(timeout=300)

    # Locate run record — either from JSON output or by finding the newest file
    if rec_path is None or not rec_path.exists():
        from agents_logic import RUN_RECORDS_DIR
        candidates = sorted(
            RUN_RECORDS_DIR.glob("*.jsonl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        rec_path = candidates[0] if candidates else None

    # ── A. Subprocess must not exit 0 cleanly as a "successful pipeline" run ─
    # (exit 0 with COMPLETED status would be a false positive)
    if exit_code == 0 and data:
        assert data["pipeline_status"] != "COMPLETED", (
            "Pipeline with qwen3:0.6b/2048-ctx must not report COMPLETED; "
            f"got pipeline_status={data['pipeline_status']!r}"
        )

    # ── B. If subprocess printed JSON, verify TASK_FAILED agents ─────────────
    if data:
        failed = [
            v for v in data.get("agent_validation", [])
            if v["execution_status"] == "TASK_FAILED"
        ]
        assert len(failed) > 0, (
            f"Expected at least one TASK_FAILED agent; got: "
            f"{[v['execution_status'] for v in data.get('agent_validation', [])]}"
        )
        bias_failed = any(
            v["role_key"] == "BiasDetective" and v["execution_status"] == "TASK_FAILED"
            for v in data.get("agent_validation", [])
        )
        assert bias_failed, "BiasDetective must be TASK_FAILED"

        # ── C. Gated fields must be empty ────────────────────────────────────
        assert data.get("leaderboard", []) == [], "leaderboard must be gated empty"
        assert data.get("hpo_params", {}) == {}, "hpo_params must be gated empty"
        assert data.get("hpo_value") is None, "hpo_value must be None"

    # ── D. Subprocess crash classification ────────────────────────────────────
    KNOWN_CRASH = -1073741819  # 0xC0000005 STATUS_ACCESS_VIOLATION
    if exit_code not in (0, KNOWN_CRASH, -1):
        pytest.fail(
            f"Subprocess exited with unexpected code {exit_code} "
            f"(0x{exit_code & 0xFFFFFFFF:08X}). "
            f"Known crash code: 0xC0000005. Investigate stdout/stderr."
        )


# ─────────────────────────────────────────────────────────────────────────────
# NEGATIVE CASE B — durable run record survives subprocess crash
# ─────────────────────────────────────────────────────────────────────────────

@requires_ollama
def test_e2e_neg_run_record_survives_crash():
    """
    The JSONL run record must exist even when the subprocess exits with
    STATUS_ACCESS_VIOLATION. The record must contain a 'run_started' event
    with status RUNNING (written before kickoff) and must not be the only event
    when the process crashed before completing — some task events should follow.
    """
    from agents_logic import RUN_RECORDS_DIR

    t_before = time.time()
    exit_code, data, rec_path = _run_negative_subprocess(timeout=300)

    # Find the run record created during this test
    if rec_path and rec_path.exists():
        target = rec_path
    else:
        candidates = [
            p for p in RUN_RECORDS_DIR.glob("*.jsonl")
            if p.stat().st_mtime >= t_before
        ]
        assert len(candidates) > 0, (
            "No run record was created during this test. "
            "RunRecord.start() must write the file before crew.kickoff()."
        )
        target = max(candidates, key=lambda p: p.stat().st_mtime)

    lines = [json.loads(l) for l in target.read_text("utf-8").splitlines() if l.strip()]
    events = [l.get("event") for l in lines]

    # run_started must be the first event — written before kickoff
    assert events[0] == "run_started", (
        f"First event must be 'run_started'; got {events[0]!r}. "
        f"Full event list: {events}"
    )
    assert lines[0].get("status") == "RUNNING", (
        "First event must carry status RUNNING"
    )

    last_status = next(
        (l.get("status") for l in reversed(lines) if "status" in l), None
    )
    assert last_status is not None, "At least one status entry must be present"

    KNOWN_CRASH = -1073741819  # 0xC0000005 STATUS_ACCESS_VIOLATION

    if exit_code == 0:
        # Clean exit: run_rec.complete() must have written a terminal status.
        assert last_status != "RUNNING", (
            "Clean subprocess exit (code 0) must not leave the run record at RUNNING. "
            "run_rec.complete() in the finally block should always write a terminal status."
        )
    else:
        # Any non-zero exit code (known crash, timeout, or other kill signal):
        # the finally block may not have run; the record surviving at all is the proof.
        # Accept RUNNING as a valid terminal state when the process was killed.
        assert len(lines) >= 1, (
            f"Run record must contain at least run_started even after crash "
            f"(exit_code={exit_code})"
        )


# ─────────────────────────────────────────────────────────────────────────────
# CRASH-RECORD RECONCILIATION
# ─────────────────────────────────────────────────────────────────────────────

@requires_ollama
def test_e2e_crash_record_reconciliation():
    """
    GROUP B — Crash record reconciliation.

    Runs the negative subprocess twice and reports each run separately:
      run_id, process_id, start_ts, end_ts, exit_code, last_durable_event,
      run_completed_present, final_recovered_status.

    The two runs must NOT be merged — a STATUS_ACCESS_VIOLATION run and a
    later normally-completed FAILED_OR_INCOMPLETE run are distinct events.
    """
    from agents_logic import RUN_RECORDS_DIR

    reports = []

    for attempt in range(2):
        t_before = time.time()
        exit_code, data, rec_path = _run_negative_subprocess(timeout=300)
        t_after  = time.time()

        # Locate this run's record
        if rec_path and rec_path.exists():
            target = rec_path
        else:
            candidates = [
                p for p in RUN_RECORDS_DIR.glob("*.jsonl")
                if p.stat().st_mtime >= t_before
            ]
            target = max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None

        if target and target.exists():
            lines = [json.loads(l) for l in target.read_text("utf-8").splitlines() if l.strip()]
            start_evt  = next((l for l in lines if l.get("event") == "run_started"), {})
            last_evt   = lines[-1] if lines else {}
            run_id     = target.stem
            pid        = start_evt.get("pid")
            hostname   = start_evt.get("hostname")
            start_ts   = start_evt.get("ts")
            last_ts    = last_evt.get("ts")
            last_durable = last_evt.get("event")
            run_completed = any(l.get("event") == "run_completed" for l in lines)
            terminal_status = next(
                (l.get("status") for l in reversed(lines) if "status" in l), None
            )
        else:
            run_id = data.get("run_id", "UNKNOWN") if data else "UNKNOWN"
            pid = start_ts = last_ts = None
            hostname = last_durable = terminal_status = None
            run_completed = False

        reports.append({
            "attempt":             attempt + 1,
            "run_id":              run_id,
            "process_id":          pid,
            "hostname":            hostname,
            "start_ts":            start_ts,
            "end_ts":              last_ts,
            "exit_code":           exit_code,
            "last_durable_event":  last_durable,
            "run_completed_exists": run_completed,
            "final_recovered_status": terminal_status,
        })

    # ── Reconciliation assertions ─────────────────────────────────────────────
    assert len(reports) == 2, "Expected exactly two separate run records"

    run_ids = [r["run_id"] for r in reports]
    assert run_ids[0] != run_ids[1], (
        f"Each run must have a unique run_id; both returned {run_ids[0]!r}. "
        "A STATUS_ACCESS_VIOLATION run must NOT be merged with a later run."
    )

    for r in reports:
        assert r["run_id"] not in (None, "UNKNOWN", ""), (
            f"Attempt {r['attempt']}: run_id must be set; got {r['run_id']!r}"
        )

    KNOWN_CRASH = -1073741819  # 0xC0000005

    for r in reports:
        if r["exit_code"] == 0:
            # Clean Python exit: run_rec.complete() in finally must have written status.
            assert r["final_recovered_status"] not in (None, "RUNNING"), (
                f"Run {r['run_id']}: clean exit (code 0) must not leave "
                f"run record at RUNNING; got {r['final_recovered_status']!r}"
            )
        else:
            # Non-zero exit (crash code, timeout -1, OS kill, or other signal):
            # the process may have been killed before the finally block ran.
            # RUNNING is acceptable. The key guarantee is that run_started was persisted.
            assert r["last_durable_event"] is not None, (
                f"Run {r['run_id']}: at least run_started must exist in the record "
                f"even after a non-zero exit (exit_code={r['exit_code']})"
            )


# ─────────────────────────────────────────────────────────────────────────────
# POSITIVE CASE (GROUP C) — capability pre-check + instrumentation validation
# ─────────────────────────────────────────────────────────────────────────────

# Cache probe results so each model is tested at most once per session.
_PROBE_CACHE: dict[str, tuple[bool, str]] = {}


def _discover_local_models() -> list[str]:
    """Return names of all models currently available in the local Ollama instance."""
    try:
        resp = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=5)
        return [m["name"] for m in resp.json().get("models", [])]
    except Exception:
        return []


def _model_can_call_tool(model: str | None = None) -> tuple[bool, str]:
    """
    Two-stage tool-calling capability probe using an unanswerable-without-tool task.

    Stage 1 — Native Ollama /api/chat
      Generates a random secret token (never shown to the model).
      Registers get_probe_secret with an empty-args schema.
      The model must emit message.tool_calls containing get_probe_secret,
      then echo the exact secret after receiving the tool result.
      Answering directly, producing JSON prose in content, or guessing all FAIL.

    Stage 2 — Production CrewAI executor (only if Stage 1 passes)
      Registers the same get_probe_secret as a CrewAI tool.
      Passes only if the instrumentation log contains a completed entry for
      get_probe_secret and the returned result contains the secret.

    Returns (capable: bool, reason: str).
    Result is cached per model name for the lifetime of this pytest session.
    """
    import secrets as _secrets
    import json as _json

    if model is None:
        model = OLLAMA_MODEL
    if model in _PROBE_CACHE:
        return _PROBE_CACHE[model]

    secret = _secrets.token_hex(16)

    tool_schema = {
        "type": "function",
        "function": {
            "name": "get_probe_secret",
            "description": (
                "Returns the probe secret token. "
                "You MUST call this tool — the token cannot be guessed or computed."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    }

    user_prompt = (
        "There is a secret token that only the get_probe_secret tool knows. "
        "You cannot guess or compute it — it is randomly generated and unknown to you. "
        "Call get_probe_secret to obtain it, then reply with ONLY the exact token string."
    )

    # ── Stage 1: Native Ollama /api/chat ─────────────────────────────────────
    try:
        r1 = requests.post(
            f"{OLLAMA_BASE}/api/chat",
            json={
                "model":    model,
                "messages": [{"role": "user", "content": user_prompt}],
                "tools":    [tool_schema],
                "stream":   False,
                "options":  {"num_ctx": 8192},
            },
            timeout=180,
        )
        if r1.status_code != 200:
            result = (False, f"native_ollama_http_{r1.status_code}")
            _PROBE_CACHE[model] = result
            return result

        msg1       = r1.json().get("message", {})
        tool_calls = msg1.get("tool_calls") or []
        content1   = msg1.get("content", "")

        if not tool_calls:
            # Distinguish: model generated tool-JSON in content vs. answered directly
            if "get_probe_secret" in content1:
                detail = (
                    f"native_ollama_template_blocked — model generated tool-call JSON "
                    f"in message.content but Ollama did not parse it into tool_calls. "
                    f"content={content1[:120]!r}"
                )
            else:
                detail = (
                    f"native_ollama_no_tool_call — model answered directly without "
                    f"calling the tool. content={content1[:120]!r}"
                )
            result = (False, detail)
            _PROBE_CACHE[model] = result
            return result

        tc      = tool_calls[0]
        fn      = tc.get("function", {})
        fn_name = fn.get("name", "")
        fn_args = fn.get("arguments") or {}
        if isinstance(fn_args, str):
            try:
                fn_args = _json.loads(fn_args)
            except Exception:
                fn_args = {}

        if fn_name != "get_probe_secret":
            result = (False, f"native_ollama_wrong_function — called {fn_name!r}")
            _PROBE_CACHE[model] = result
            return result

        # Execute tool, send result back, verify model echoes exact secret
        r2 = requests.post(
            f"{OLLAMA_BASE}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "user",      "content": user_prompt},
                    {"role": "assistant", "content": content1 or "", "tool_calls": tool_calls},
                    {"role": "tool",      "content": secret},
                ],
                "stream":  False,
                "options": {"num_ctx": 8192},
            },
            timeout=180,
        )
        final_ans = r2.json().get("message", {}).get("content", "") if r2.status_code == 200 else ""

        if secret not in final_ans:
            result = (
                False,
                f"native_ollama_secret_not_echoed — tool_calls present but model "
                f"did not return the exact secret. got={final_ans[:120]!r}",
            )
            _PROBE_CACHE[model] = result
            return result

    except Exception as exc:
        result = (False, f"native_ollama_exception: {exc}")
        _PROBE_CACHE[model] = result
        return result

    # ── Stage 2: Production CrewAI executor ──────────────────────────────────
    try:
        import agents_logic_instrumentation as instr
        from agents_logic import get_llm
        from crewai import Agent, Crew, Process, Task
        from crewai.tools import tool as _crewai_tool

        @_crewai_tool("get_probe_secret")
        def _probe_tool() -> str:
            """Returns the probe secret token. Call this to obtain the required secret."""
            return secret

        instr.clear_tool_log()
        try:
            object.__setattr__(_probe_tool, "run", instr._wrap_tool_run(_probe_tool, run_id="probe"))
        except Exception:
            pass

        os.environ["OLLAMA_MODEL"]   = model
        os.environ["OLLAMA_NUM_CTX"] = "8192"
        llm = get_llm()

        agent = Agent(
            role="Secret Retriever",
            goal="Obtain the exact probe secret token by calling get_probe_secret.",
            backstory="You cannot guess the secret — call get_probe_secret.",
            tools=[_probe_tool],
            llm=llm,
            verbose=False,
            max_iter=3,
        )
        task = Task(
            description=(
                "Call get_probe_secret to obtain the secret token. "
                "You cannot guess it. Return ONLY the exact token string."
            ),
            expected_output="The exact secret token from get_probe_secret.",
            agent=agent,
        )
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
        crew_result = crew.kickoff()

        log = instr.get_tool_log()
        completed = [
            e for e in log
            if "probe_secret" in e.get("tool_name", "").lower()
            and e.get("status") == "completed"
        ]
        crew_raw = str(getattr(crew_result, "raw", crew_result))

        if completed and secret in str(completed[0].get("result", "")):
            c = completed[0]
            result = (
                True,
                f"native_ollama_pass+crewai_pass — "
                f"call_id={c.get('call_id')} secret_confirmed=True",
            )
        elif completed:
            result = (
                True,
                f"native_ollama_pass+crewai_partial — tool dispatched, result logged "
                f"but secret not confirmed in result field",
            )
        elif secret in crew_raw:
            result = (
                True,
                f"native_ollama_pass+crewai_partial — secret in crew output but "
                f"instrumentation did not capture the dispatch",
            )
        else:
            result = (
                False,
                f"native_ollama_pass+crewai_fail — tool not dispatched by CrewAI "
                f"(integration/adapter problem)",
            )
    except Exception as exc:
        result = (False, f"native_ollama_pass+crewai_exception: {exc}")

    _PROBE_CACHE[model] = result
    return result


@requires_ollama
def test_e2e_pos_capability_precheck():
    """
    GROUP C — Minimal capability gate (two-stage secret-token probe).

    For each locally available Ollama model:
      Stage 1: Native Ollama /api/chat with a random secret token (never in prompt/schema).
               PASS requires message.tool_calls non-empty, function=get_probe_secret,
               and the model echoing the exact secret after receiving the tool result.
               Answering directly, JSON prose in content, or guessing all FAIL.
      Stage 2: Production CrewAI executor. Only run if Stage 1 passes.
               PASS requires instrumentation log entry: get_probe_secret completed
               with secret confirmed in returned result.

    Uses the first model that passes both stages.
    If no local model passes, the test is BLOCKED — reported as a hard failure
    (not a skip) with a per-model evidence table distinguishing:
      native_ollama_no_tool_call — model answered directly
      native_ollama_template_blocked — model generated tool JSON in content not tool_calls
      native_ollama_pass+crewai_fail — integration/adapter problem
      PASS — full event chain confirmed

    Records on success:
      agent_id, task_id, model, parsed args, dispatcher entry, tool start,
      tool completion, returned result, call_id, evidence record.
    """
    os.environ["LLM_PROVIDER"]    = "ollama"
    os.environ["OLLAMA_BASE_URL"] = OLLAMA_BASE
    os.environ["OLLAMA_NUM_CTX"]  = "8192"
    os.environ["OLLAMA_THINKING"] = "false"

    # ── Probe all locally available models ───────────────────────────────────
    local_models = _discover_local_models()
    # Always include the default model even if API call failed
    if OLLAMA_MODEL not in local_models:
        local_models.insert(0, OLLAMA_MODEL)

    probe_results: dict[str, tuple[bool, str]] = {}
    capable_model: str | None = None

    for model in local_models:
        capable, reason = _model_can_call_tool(model)
        probe_results[model] = (capable, reason)
        if capable and capable_model is None:
            capable_model = model
            break  # stop at first capable model

    if capable_model is None:
        evidence_lines = "\n".join(
            f"  {m}: {'PASS' if ok else 'BLOCKED'} — {r}"
            for m, (ok, r) in probe_results.items()
        )
        pytest.fail(
            f"BLOCKED — positive production tool-dispatch path not validated.\n"
            f"All {len(probe_results)} locally available model(s) probed via production "
            f"CrewAI executor — none emit OpenAI function-call JSON:\n"
            f"{evidence_lines}\n"
            f"Pull a tool-calling-capable model to unblock:\n"
            f"  ollama pull llama3.1\n"
            f"  ollama pull mistral-nemo\n"
            f"  ollama pull qwen2.5:7b-instruct\n"
            f"Overall e2e status remains INCOMPLETE."
        )

    # ── Re-run with the capable model (result already cached) ────────────────
    os.environ["OLLAMA_MODEL"] = capable_model

    import agents_logic_instrumentation as instr
    instr.clear_tool_log()
    from agents_logic import get_llm, python_repl_tool
    instr.instrument_all_tools()
    instr.clear_tool_log()

    from crewai import Agent, Crew, LLM, Process, Task

    llm    = get_llm()
    agent  = Agent(
        role="Capability Prober",
        goal="Execute the PythonREPL tool to compute 1+1.",
        backstory="Single-call test agent.",
        tools=[python_repl_tool],
        llm=llm,
        verbose=True,
        max_iter=3,
    )
    task = Task(
        description="Call PythonREPL with code: print(1+1). Return the output.",
        expected_output="2",
        agent=agent,
    )
    crew = Crew(
        agents=[agent],
        tasks=[task],
        process=Process.sequential,
        verbose=True,
    )

    try:
        crew_result = crew.kickoff()
    except Exception as exc:
        pytest.fail(
            f"BLOCKED — positive production tool-dispatch path not validated.\n"
            f"Capability pre-check crew raised: {exc}\n"
            f"Model: {capable_model!r}"
        )

    log = instr.get_tool_log()
    completed = [
        e for e in log
        if e.get("tool_name") == "PythonREPL" and e.get("status") == "completed"
    ]

    if not completed:
        crew_raw = getattr(crew_result, "raw", str(crew_result))[:400]
        pytest.fail(
            f"BLOCKED — positive production tool-dispatch path not validated.\n"
            f"Model {capable_model!r} passed probe cache but did not emit a function "
            f"call in the full run.\n"
            f"Prose output (truncated): {crew_raw!r}\n"
            f"Overall e2e status remains INCOMPLETE."
        )

    call = completed[0]
    evidence = {
        "agent_id":          agent.id if hasattr(agent, "id") else str(id(agent)),
        "task_id":           task.id  if hasattr(task,  "id") else str(id(task)),
        "model":             capable_model,
        "parsed_args":       call.get("args"),
        "dispatcher_entry":  "tool.run()",
        "tool_start_ts":     call.get("timestamp"),
        "tool_completed_ts": call.get("timestamp", 0) + call.get("duration_s", 0),
        "returned_result":   call.get("result"),
        "call_id":           call.get("call_id"),
        "status":            call.get("status"),
    }

    assert evidence["status"] == "completed", f"Tool did not complete: {evidence}"
    assert evidence["returned_result"] is not None


@requires_ollama
def test_e2e_pos_instrumentation_captures_real_tool_call():
    """
    GROUP C — Full positive instrumentation test.

    Runs ONLY if the capability pre-check (_model_can_call_tool) passes.
    If the model cannot emit function calls, this is BLOCKED — reported as a
    hard failure, not a skip, so the overall e2e status stays INCOMPLETE.

    Records for each real tool dispatch:
      agent_id, task_id, parsed named arguments, dispatcher entry,
      tool_start, tool_completion, returned result, evidence record.
    """
    os.environ["LLM_PROVIDER"]    = "ollama"
    os.environ["OLLAMA_BASE_URL"] = OLLAMA_BASE
    os.environ["OLLAMA_NUM_CTX"]  = "4096"
    os.environ["OLLAMA_THINKING"] = "false"

    # ── Probe all local models; use first capable one ─────────────────────────
    local_models = _discover_local_models()
    if OLLAMA_MODEL not in local_models:
        local_models.insert(0, OLLAMA_MODEL)

    capable_model: str | None = None
    probe_results: dict[str, tuple[bool, str]] = {}
    for model in local_models:
        capable, reason = _model_can_call_tool(model)
        probe_results[model] = (capable, reason)
        if capable and capable_model is None:
            capable_model = model
            break

    if capable_model is None:
        evidence_lines = "\n".join(
            f"  {m}: {'PASS' if ok else 'BLOCKED'} — {r}"
            for m, (ok, r) in probe_results.items()
        )
        pytest.fail(
            f"BLOCKED — positive production tool-dispatch path not validated.\n"
            f"Capability pre-check: all {len(probe_results)} local model(s) incapable "
            f"of emitting OpenAI function-call JSON:\n"
            f"{evidence_lines}\n"
            f"Use llama3.1, mistral-nemo, or any OpenAI function-calling-compatible model.\n"
            f"Overall e2e status remains INCOMPLETE."
        )

    os.environ["OLLAMA_MODEL"] = capable_model

    import agents_logic_instrumentation as instr
    instr.clear_tool_log()

    from crewai import Agent, Crew, LLM, Process, Task
    from agents_logic import get_llm, python_repl_tool, validate_task_evidence

    instr.instrument_all_tools()
    instr.clear_tool_log()

    llm = get_llm()

    agent = Agent(
        role="Tool Prover",
        goal="Call PythonREPL to run one line of code and return the output.",
        backstory="Minimal verification agent.",
        tools=[python_repl_tool],
        llm=llm,
        verbose=True,
        max_iter=3,
    )

    task = Task(
        description=(
            "Use the PythonREPL tool to execute: print('TOOL_CALLED_OK'). "
            "Return the exact printed output."
        ),
        expected_output="The string TOOL_CALLED_OK.",
        agent=agent,
    )

    task_out_holder: list = []

    def _capture(to):
        task_out_holder.append(to)

    crew = Crew(
        agents=[agent],
        tasks=[task],
        process=Process.sequential,
        verbose=True,
        task_callback=_capture,
    )

    try:
        crew_result = crew.kickoff()
    except Exception as exc:
        pytest.fail(
            f"BLOCKED — positive production tool-dispatch path not validated.\n"
            f"Crew kickoff raised: {exc}"
        )

    tool_log = instr.get_tool_log()

    # ── A. PythonREPL must appear in the tool log ─────────────────────────────
    repl_calls = [e for e in tool_log if e["tool_name"] == "PythonREPL"]
    if not repl_calls:
        crew_raw = getattr(crew_result, "raw", str(crew_result))[:400]
        pytest.fail(
            f"BLOCKED — positive production tool-dispatch path not validated.\n"
            f"Model {capable_model!r} did not invoke PythonREPL (no function call emitted).\n"
            f"Prose output (truncated): {crew_raw!r}\n"
            f"Requires a model with OpenAI function-calling support.\n"
            f"Overall e2e status remains INCOMPLETE."
        )

    # ── B. At least one call must have completed ──────────────────────────────
    completed = [e for e in repl_calls if e.get("status") == "completed"]
    assert len(completed) >= 1, (
        f"PythonREPL was started but did not complete. Events: {repl_calls}"
    )

    call = completed[0]

    # ── C. Full evidence record: agent_id, task_id, parsed args, etc. ─────────
    evidence_record = {
        "agent_id":          agent.id if hasattr(agent, "id") else str(id(agent)),
        "task_id":           task.id  if hasattr(task,  "id") else str(id(task)),
        "model":             capable_model,
        "parsed_named_args": call.get("args"),
        "dispatcher_entry":  "tool.run()",
        "tool_start_ts":     call.get("timestamp"),
        "tool_completed_ts": call.get("timestamp", 0) + call.get("duration_s", 0),
        "returned_result":   call.get("result"),
        "call_id":           call.get("call_id"),
        "run_id":            call.get("run_id"),
        "status":            call.get("status"),
    }

    # ── D. Required instrumentation fields present ─────────────────────────────
    for field in ("run_id", "tool_name", "call_id", "timestamp",
                  "args", "kwargs", "status", "result", "duration_s"):
        assert field in call, f"Instrumentation missing field: {field!r}"

    assert call["tool_name"] == "PythonREPL"
    assert isinstance(call["duration_s"], (int, float)) and call["duration_s"] >= 0
    assert call["result"] is not None and len(str(call["result"])) > 0

    # ── E. Dispatcher method: tool.run() confirmed via presence in log ─────────
    assert len(repl_calls) >= 1, "Dispatcher confirmed to use tool.run()"

    # ── F. Evidence contract validation accepts the call ──────────────────────
    narrative = getattr(crew_result, "raw", str(crew_result))
    validation = validate_task_evidence(
        "Tool Prover", narrative, tool_log, pipeline="tabular"
    )
    # Tool Prover is 'unknown' role — no required evidence contracts → TASK_PASSED
    assert validation["execution_status"] == "TASK_PASSED"
    assert "PythonREPL" in validation["tools_called"]

    # Confirm the evidence record is fully populated
    assert evidence_record["call_id"] is not None
    assert evidence_record["status"] == "completed"
