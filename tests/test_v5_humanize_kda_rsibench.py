"""Comprehensive unit & integration test suite for InfiniEvoAgent v5.0.

Covers:
  - Humanize frozen PlanContract & SHA-256 immutability (7 tests)
  - Humanize Plan-Comprehension Pre-Flight Gate (7 tests)
  - All 24 Deterministic Mechanical Gates across 5 categories (25 tests)
  - Dual-Role Builder <-> Independent Reviewer RLCR Markov Loop (6 tests)
  - Cryptographic SHA-256 EventLedger & backward-compatible trajectory check (5 tests)
  - Local-only InfiniLM Backend & Rule-1 socket guard (7 tests)
  - KDA Modular Skills: InfiniWiki, Profiler Report <-> Wiki, Edge Autotuner (8 tests)
  - RSIBench-Infra 3-Layer Stack, Clean-Room A/B math & Rule-1 Anti-Cheat (5 tests)
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from infinievo.backend import (
    LocalInfiniLMBackend,
    LoopbackPolicyError,
    extract_json_object,
    strip_thinking_blocks,
    validate_loopback_url,
)
from infinievo.edit import EditHunk, EditPolicyError, apply_edit_hunks
from infinievo.humanize.contract import (
    PlanContract,
    create_plan_contract,
    freeze_contract,
    load_contract,
    verify_contract_integrity,
)
from infinievo.humanize.gates import ALL_GATE_IDS, GateContext, evaluate_all_24_gates
from infinievo.humanize.ledger import EventLedger, verify_hash_chain
from infinievo.humanize.preflight import PreFlightRecord, run_preflight_gate
from infinievo.humanize.rlcr_loop import EvaluationOutcome, RLCRConfig, RLCREngine, ReviewerVerdict
from infinievo.rsibench.action_space import classify_rsibench_layer, run_incremental_build
from infinievo.rsibench.cleanroom import (
    compute_composite_gains,
    exact_sign_test_pvalues,
    restore_native_snapshot,
    snapshot_native_binaries,
    verify_patch_roundtrip,
)
from skills.edge_autotuner.autotuner import recommend_edge_dispatch, synthesize_edge_profiles
from skills.infini_wiki.wiki_cli import InfiniWiki
from skills.profiler_report.adapters import parse_infini_ops_trace, profile_with_adapter
from skills.profiler_report.report import auto_link_wiki_cards, generate_profiler_report, render_compare_series


def _init_temp_git_repo(repo_dir: pathlib.Path) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "python" / "infinilm" / "llm").mkdir(parents=True, exist_ok=True)
    (repo_dir / "python" / "infinilm" / "llm" / "engine_cfg.py").write_text(
        "class EngineConfig:\n    pool_blocks: int = 512\n    block_size: int = 256\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "TestBot"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.email", "test@local"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "add", "-A"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "baseline"], cwd=str(repo_dir), check=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_dir), text=True).strip()


def _make_passing_gate_context(td: pathlib.Path) -> GateContext:
    repo = td / "repo"
    ws = td / "ws"
    rdir = ws / "round_01"
    rdir.mkdir(parents=True, exist_ok=True)
    base_sha = _init_temp_git_repo(repo)
    contract = create_plan_contract(
        run_id="gate-test",
        objective="Reduce edge KV-cache VRAM footprint with zero throughput regression.",
        target_device="cuda",
        target_model="Qwen3-8B",
        baseline_commit=base_sha,
        allowed_layers=("engine", "kernel", "build_runtime"),
        oracle_prompts=6,
        require_zero_torch=True,
        target_vram_budget_mib=24576,
    )
    frozen = freeze_contract(ws, contract)
    apply_edit_hunks(
        repo,
        [EditHunk("python/infinilm/llm/engine_cfg.py", "pool_blocks: int = 512", "pool_blocks: int = 128")],
        allowed_prefixes=contract.allowed_prefixes,
    )
    diff = subprocess.check_output(["git", "diff", "--no-color"], cwd=str(repo), text=True)
    return GateContext(
        contract=contract,
        contract_expected_sha256=frozen["sha256"],
        workspace_dir=ws,
        round_dir=rdir,
        target_repo_dir=repo,
        changed_files=["python/infinilm/llm/engine_cfg.py"],
        diff_text=diff,
        clean_round_start=True,
        build_ok=True,
        build_detail="Python AST clean",
        ldd_has_torch=False,
        oracle_prompts_passed=6,
        oracle_prompts_total=6,
        oracle_bit_exact=True,
        dynamic_seq_len_passed=True,
        batch1_and_batch4_parity=True,
        zero_nan_crash_oom=True,
        baseline_quality_non_regression=True,
        gpu_preflight_idle=True,
        paired_ab_completed=True,
        paired_ab_pairs=2,
        vram_peak_tracked=True,
        baseline_metrics={"peak_vram_mib": 34000.0},
        candidate_metrics={"peak_vram_mib": 19000.0},
        gains={"L": 1.005, "T": 1.001, "M": 1.320, "G": 1.098},
        ledger_chain_ok=True,
        ledger_events=5,
        llm_endpoint="http://127.0.0.1:8120",
        builder_session_id="builder-r01-aaa",
        reviewer_session_id="reviewer-r01-bbb",
        reviewer_saw_builder_cot=False,
        patch_apply_check_ok=True,
        edge_oci_ready=True,
    )


class TestPlanContract(unittest.TestCase):
    def test_01_contract_create_and_sha_determinism(self):
        c = create_plan_contract(
            run_id="r1", objective="Optimize VRAM", target_device="cuda", target_model="Qwen3-8B", baseline_commit="abc"
        )
        self.assertEqual(len(c.sha256()), 64)
        self.assertEqual(c.sha256(), c.sha256())

    def test_02_freeze_load_and_verify_integrity(self):
        with tempfile.TemporaryDirectory() as td:
            c = create_plan_contract(
                run_id="r2", objective="Optimize VRAM", target_device="metax", target_model="Qwen3-8B", baseline_commit="abc"
            )
            info = freeze_contract(td, c)
            loaded = load_contract(info["plan_path"])
            self.assertEqual(loaded.sha256(), info["sha256"])
            ok, _ = verify_contract_integrity(td, info["sha256"])
            self.assertTrue(ok)
            self.assertTrue(pathlib.Path(info["draft_path"]).is_file())

    def test_03_tampered_plan_json_detected(self):
        with tempfile.TemporaryDirectory() as td:
            c = create_plan_contract(
                run_id="r3", objective="Optimize VRAM", target_device="cuda", target_model="Qwen3-8B", baseline_commit="abc"
            )
            info = freeze_contract(td, c)
            p = pathlib.Path(info["plan_path"])
            p.write_text(p.read_text(encoding="utf-8").replace("Optimize VRAM", "Tampered"), encoding="utf-8")
            ok, msg = verify_contract_integrity(td, info["sha256"])
            self.assertFalse(ok)
            self.assertIn("mismatch", msg.lower())

    def test_04_tampered_sha_pin_detected(self):
        with tempfile.TemporaryDirectory() as td:
            c = create_plan_contract(
                run_id="r4", objective="Optimize VRAM", target_device="cpu", target_model="Qwen3-8B", baseline_commit="abc"
            )
            info = freeze_contract(td, c)
            pathlib.Path(info["sha_path"]).write_text("0" * 64 + "  plan.json\n", encoding="utf-8")
            ok, _ = verify_contract_integrity(td, info["sha256"])
            self.assertFalse(ok)

    def test_05_invalid_device_rejected(self):
        with self.assertRaises(ValueError):
            create_plan_contract(
                run_id="r5", objective="x", target_device="tpu_unknown", target_model="m", baseline_commit="a"
            )

    def test_06_invalid_rsibench_layer_rejected(self):
        with self.assertRaises(ValueError):
            create_plan_contract(
                run_id="r6",
                objective="x",
                target_device="cuda",
                target_model="m",
                baseline_commit="a",
                allowed_layers=("engine", "bogus_layer"),
            )

    def test_07_empty_objective_rejected(self):
        with self.assertRaises(ValueError):
            create_plan_contract(
                run_id="r7", objective="   ", target_device="cuda", target_model="m", baseline_commit="a"
            )


class TestPreFlightGate(unittest.TestCase):
    def setUp(self):
        self.contract = create_plan_contract(
            run_id="pf",
            objective="Reduce KV-cache VRAM footprint on Blackwell.",
            target_device="cuda",
            target_model="Qwen3-8B",
            baseline_commit="deadbeef",
            allowed_layers=("engine", "kernel"),
        )
        self.profile = {"device": "cuda", "bottleneck": "vram", "peak_vram_mib": 34982.0, "load_s": 2.45}

    def _good_record(self) -> PreFlightRecord:
        return PreFlightRecord(
            contract_sha_ack=self.contract.sha256()[:12],
            target_device_ack="cuda",
            allowed_layers_ack=["engine", "kernel"],
            inspected_files=["python/infinilm/llm/engine_cfg.py"],
            baseline_hotspot_ack="Peak VRAM is 34982 MiB dominated by oversized KV pool.",
            hypothesis="Adjusting KV pool allocation cuts peak VRAM by >40% with bit-exact parity.",
            selected_layer="engine",
        )

    def test_08_preflight_pass(self):
        res = run_preflight_gate(self.contract, self.profile, self._good_record())
        self.assertTrue(res.passed, res.failures)

    def test_09_preflight_rejects_bad_sha(self):
        r = self._good_record()
        r.contract_sha_ack = "deadbeef1234"
        res = run_preflight_gate(self.contract, self.profile, r)
        self.assertFalse(res.passed)
        self.assertFalse(res.checks["contract_sha_ack"])

    def test_10_preflight_rejects_wrong_device(self):
        r = self._good_record()
        r.target_device_ack = "metax"
        res = run_preflight_gate(self.contract, self.profile, r)
        self.assertFalse(res.passed)
        self.assertFalse(res.checks["target_device_ack"])

    def test_11_preflight_rejects_disallowed_layer(self):
        r = self._good_record()
        r.selected_layer = "build_runtime"
        res = run_preflight_gate(self.contract, self.profile, r)
        self.assertFalse(res.passed)
        self.assertFalse(res.checks["selected_layer_valid"])

    def test_12_preflight_rejects_no_target_files_inspected(self):
        r = self._good_record()
        r.inspected_files = ["tests/test_something.py"]
        res = run_preflight_gate(self.contract, self.profile, r)
        self.assertFalse(res.passed)
        self.assertFalse(res.checks["inspected_target_files"])

    def test_13_preflight_rejects_ungrounded_hotspot(self):
        r = self._good_record()
        r.baseline_hotspot_ack = "short"
        res = run_preflight_gate(self.contract, self.profile, r)
        self.assertFalse(res.passed)
        self.assertFalse(res.checks["baseline_profile_grounded"])

    def test_14_preflight_rejects_vague_hypothesis(self):
        r = self._good_record()
        r.hypothesis = "make it fast"
        res = run_preflight_gate(self.contract, self.profile, r)
        self.assertFalse(res.passed)
        self.assertFalse(res.checks["falsifiable_hypothesis"])


class TestAll24MechanicalGates(unittest.TestCase):
    def test_15_all_24_gates_pass_happy_path(self):
        with tempfile.TemporaryDirectory() as td:
            ctx = _make_passing_gate_context(pathlib.Path(td))
            rep = evaluate_all_24_gates(ctx)
            self.assertEqual(rep.total, 24)
            self.assertEqual(tuple(g.gate_id for g in rep.results), ALL_GATE_IDS)
            self.assertTrue(rep.all_passed, rep.failed_gates)
            cats = rep.by_category()
            self.assertEqual({k: v["total"] for k, v in cats.items()}, {"G-STATE": 5, "G-BUILD": 4, "G-QUAL": 5, "G-PERF": 5, "G-AUDIT": 5})

    def _assert_single_gate_fails(self, gate_id: str, mutator):
        with tempfile.TemporaryDirectory() as td:
            ctx = _make_passing_gate_context(pathlib.Path(td))
            mutator(ctx)
            rep = evaluate_all_24_gates(ctx)
            failed = {g.gate_id for g in rep.failed_gates}
            self.assertIn(gate_id, failed, f"Expected {gate_id} to fail; failed={failed}")

    def test_16_gate_state_01_contract_tamper(self):
        self._assert_single_gate_fails("G-STATE-01", lambda c: setattr(c, "contract_expected_sha256", "0" * 64))

    def test_17_gate_state_02_scope_violation(self):
        self._assert_single_gate_fails("G-STATE-02", lambda c: c.changed_files.append("tests/hack.py"))

    def test_18_gate_state_03_dirty_start(self):
        self._assert_single_gate_fails("G-STATE-03", lambda c: setattr(c, "clean_round_start", False))

    def test_19_gate_state_04_round_dir_escape(self):
        self._assert_single_gate_fails("G-STATE-04", lambda c: setattr(c, "round_dir", c.workspace_dir.parent / "outside"))

    def test_20_gate_state_05_pycache_litter(self):
        self._assert_single_gate_fails("G-STATE-05", lambda c: c.changed_files.append("python/__pycache__/a.pyc"))

    def test_21_gate_build_01_compile_fail(self):
        self._assert_single_gate_fails("G-BUILD-01", lambda c: setattr(c, "build_ok", False))

    def test_22_gate_build_02_cloud_import_blocked(self):
        def mutate(c: GateContext):
            fp = c.target_repo_dir / "python" / "infinilm" / "llm" / "engine_cfg.py"
            fp.write_text("import openai\nclass EngineConfig:\n    pool_blocks: int = 128\n", encoding="utf-8")

        self._assert_single_gate_fails("G-BUILD-02", mutate)

    def test_23_gate_build_03_libtorch_injection_blocked(self):
        self._assert_single_gate_fails("G-BUILD-03", lambda c: setattr(c, "ldd_has_torch", True))

    def test_24_gate_build_04_conflict_markers(self):
        self._assert_single_gate_fails("G-BUILD-04", lambda c: setattr(c, "diff_text", "<<<<<<< HEAD\n"))

    def test_25_gate_qual_01_oracle_parity_fail(self):
        self._assert_single_gate_fails("G-QUAL-01", lambda c: setattr(c, "oracle_bit_exact", False))

    def test_26_gate_qual_02_dynamic_seq_fail(self):
        self._assert_single_gate_fails("G-QUAL-02", lambda c: setattr(c, "dynamic_seq_len_passed", False))

    def test_27_gate_qual_03_batch_parity_fail(self):
        self._assert_single_gate_fails("G-QUAL-03", lambda c: setattr(c, "batch1_and_batch4_parity", False))

    def test_28_gate_qual_04_nan_oom_fail(self):
        self._assert_single_gate_fails("G-QUAL-04", lambda c: setattr(c, "zero_nan_crash_oom", False))

    def test_29_gate_qual_05_baseline_non_regression_fail(self):
        self._assert_single_gate_fails("G-QUAL-05", lambda c: setattr(c, "baseline_quality_non_regression", False))

    def test_30_gate_perf_01_gpu_busy_fail(self):
        self._assert_single_gate_fails("G-PERF-01", lambda c: setattr(c, "gpu_preflight_idle", False))

    def test_31_gate_perf_02_paired_ab_missing(self):
        self._assert_single_gate_fails("G-PERF-02", lambda c: setattr(c, "paired_ab_completed", False))

    def test_32_gate_perf_03_vram_over_budget(self):
        self._assert_single_gate_fails("G-PERF-03", lambda c: c.candidate_metrics.update({"peak_vram_mib": 30000.0}))

    def test_33_gate_perf_04_latency_regression_fail(self):
        self._assert_single_gate_fails("G-PERF-04", lambda c: c.gains.update({"L": 0.92}))

    def test_34_gate_perf_05_insufficient_gain_fail(self):
        self._assert_single_gate_fails("G-PERF-05", lambda c: c.gains.update({"G": 1.001, "M": 1.002}))

    def test_35_gate_audit_01_broken_ledger(self):
        self._assert_single_gate_fails("G-AUDIT-01", lambda c: setattr(c, "ledger_chain_ok", False))

    def test_36_gate_audit_02_non_loopback_endpoint(self):
        self._assert_single_gate_fails("G-AUDIT-02", lambda c: setattr(c, "llm_endpoint", "https://api.example.com"))

    def test_37_gate_audit_03_same_session_cot_leak(self):
        self._assert_single_gate_fails("G-AUDIT-03", lambda c: setattr(c, "reviewer_session_id", c.builder_session_id))

    def test_38_gate_audit_04_patch_apply_fail(self):
        self._assert_single_gate_fails("G-AUDIT-04", lambda c: setattr(c, "patch_apply_check_ok", False))

    def test_39_gate_audit_05_edge_oci_missing(self):
        self._assert_single_gate_fails("G-AUDIT-05", lambda c: setattr(c, "edge_oci_ready", False))


class TestRLCRStateMachine(unittest.TestCase):
    def _mock_transport(self, responses: list[str], captured_requests: list[dict]):
        idx = {"i": 0}

        def transport(url: str, payload: dict, timeout: float) -> dict:
            if url.endswith("/v1/models"):
                return {"data": [{"id": "Qwen3-14B-local"}]}
            captured_requests.append({"url": url, "payload": payload})
            txt = responses[min(idx["i"], len(responses) - 1)]
            idx["i"] += 1
            return {
                "choices": [{"message": {"content": txt}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 60, "total_tokens": 180},
            }

        return transport

    def _run_loop(self, td: pathlib.Path, responses: list[str], outcome: EvaluationOutcome, max_rounds: int = 1, max_tokens: int = 100000):
        repo = td / "repo"
        ws = td / "ws"
        base_sha = _init_temp_git_repo(repo)
        contract = create_plan_contract(
            run_id="rlcr-test",
            objective="Reduce KV-cache VRAM footprint cleanly.",
            target_device="cuda",
            target_model="Qwen3-8B",
            baseline_commit=base_sha,
            oracle_prompts=6,
            max_rounds=max_rounds,
            max_tokens_budget=max_tokens,
        )
        csha = contract.sha256()[:12]
        rendered = [r.replace("__SHA__", csha) for r in responses]
        captured: list[dict] = []
        backend = LocalInfiniLMBackend(
            base_url="http://127.0.0.1:8120",
            transport=self._mock_transport(rendered, captured),
        )
        wiki = InfiniWiki()
        rolled_back = {"count": 0}
        engine = RLCREngine(
            RLCRConfig(target_repo=repo, workspace_dir=ws, contract=contract),
            backend,
            baseline_profiler_fn=lambda: {"device": "cuda", "bottleneck": "vram", "peak_vram_mib": 34982.0, "load_s": 2.45},
            evaluator_fn=lambda r, rd, idx: outcome,
            wiki_query_fn=lambda q: [c.to_summary() for c in wiki.search(q, top_k=3)],
            autotuner_fn=lambda m, out_d: synthesize_edge_profiles(m, "cuda", out_d),
            rollback_hook=lambda r: rolled_back.__setitem__("count", rolled_back["count"] + 1),
        )
        summary = engine.run()
        return summary, repo, ws, captured, rolled_back["count"]

    def _builder_json(self, new_val: int = 128, sha_token: str = "__SHA__") -> str:
        return json.dumps(
            {
                "preflight": {
                    "contract_sha_ack": sha_token,
                    "target_device_ack": "cuda",
                    "allowed_layers_ack": ["engine", "kernel", "build_runtime"],
                    "inspected_files": ["python/infinilm/llm/engine_cfg.py"],
                    "baseline_hotspot_ack": "Peak vram is 34982 MiB due to oversized KV block pool.",
                    "hypothesis": f"Set pool_blocks to {new_val} to reclaim VRAM while keeping bit-exact parity.",
                    "selected_layer": "engine",
                    "wiki_cards_consulted": ["arch_paged_kv_cache"],
                },
                "edits": [
                    {
                        "path": "python/infinilm/llm/engine_cfg.py",
                        "old_text": "pool_blocks: int = 512",
                        "new_text": f"pool_blocks: int = {new_val}",
                    }
                ],
            }
        )

    def _passing_outcome(self) -> EvaluationOutcome:
        return EvaluationOutcome(
            build_ok=True,
            oracle_prompts_passed=6,
            oracle_prompts_total=6,
            oracle_bit_exact=True,
            dynamic_seq_len_passed=True,
            batch1_and_batch4_parity=True,
            zero_nan_crash_oom=True,
            baseline_quality_non_regression=True,
            gpu_preflight_idle=True,
            paired_ab_completed=True,
            paired_ab_pairs=2,
            vram_peak_tracked=True,
            baseline_metrics={"peak_vram_mib": 34982.0, "load_s": 2.45},
            candidate_metrics={"peak_vram_mib": 18854.0, "load_s": 2.44},
            gains={"L": 1.001, "T": 1.000, "M": 1.321, "G": 1.097},
            patch_apply_check_ok=True,
            edge_oci_ready=True,
        )

    def test_40_rlcr_happy_path_promotion_commit_and_ledger(self):
        with tempfile.TemporaryDirectory() as td:
            rev_ok = json.dumps({"verdict": "COMPLETE", "critique": "24/24 gates PASS and VRAM -46%.", "risk_flags": []})
            summary, repo, ws, _, rb = self._run_loop(pathlib.Path(td), [self._builder_json(), rev_ok], self._passing_outcome())
            self.assertEqual(summary.final_state, "PROMOTED")
            self.assertEqual(len(summary.accepted_commits), 1)
            self.assertEqual(rb, 0)
            ok, n, _ = verify_hash_chain(ws)
            self.assertTrue(ok)
            self.assertGreaterEqual(n, 10)
            self.assertTrue((ws / "edge_autotuned" / "dispatch_plan.json").is_file())
            self.assertIn("pool_blocks: int = 128", (ws / "cumulative.patch").read_text(encoding="utf-8"))

    def test_41_mechanical_gate_overrides_optimistic_reviewer_complete(self):
        with tempfile.TemporaryDirectory() as td:
            bad_out = self._passing_outcome()
            bad_out.oracle_bit_exact = False
            rev_optimistic = json.dumps({"verdict": "COMPLETE", "critique": "Looks great!", "risk_flags": []})
            summary, repo, ws, _, rb = self._run_loop(pathlib.Path(td), [self._builder_json(), rev_optimistic], bad_out)
            self.assertEqual(len(summary.accepted_commits), 0)
            self.assertGreaterEqual(rb, 1)
            # File rolled back cleanly to 512
            self.assertIn("pool_blocks: int = 512", (repo / "python/infinilm/llm/engine_cfg.py").read_text(encoding="utf-8"))
            events_txt = (ws / "events.jsonl").read_text(encoding="utf-8")
            self.assertIn('"mechanical_override":true', events_txt)

    def test_42_reviewer_block_halts_multi_round_loop(self):
        with tempfile.TemporaryDirectory() as td:
            rev_block = json.dumps({"verdict": "BLOCK", "critique": "Critical risk.", "risk_flags": ["SAFETY"]})
            summary, _, _, _, rb = self._run_loop(pathlib.Path(td), [self._builder_json(), rev_block], self._passing_outcome(), max_rounds=4)
            self.assertEqual(summary.final_state, "BLOCKED")
            self.assertEqual(summary.rounds_executed, 1)
            self.assertEqual(rb, 1)

    def test_43_preflight_failure_blocks_edits_before_mutation(self):
        with tempfile.TemporaryDirectory() as td:
            bad_pf = self._builder_json(sha_token="000000000000")
            summary, repo, _, captured, _ = self._run_loop(pathlib.Path(td), [bad_pf], self._passing_outcome())
            self.assertEqual(len(summary.accepted_commits), 0)
            # Only Builder called; Reviewer never invoked because PreFlight halted the round
            self.assertEqual(len(captured), 1)
            self.assertIn("pool_blocks: int = 512", (repo / "python/infinilm/llm/engine_cfg.py").read_text(encoding="utf-8"))

    def test_44_reviewer_isolated_zero_builder_cot_leak(self):
        with tempfile.TemporaryDirectory() as td:
            b_with_cot = "<think>SECRET_BUILDER_COT_MARKER_999</think>\n" + self._builder_json()
            rev_ok = json.dumps({"verdict": "COMPLETE", "critique": "Verified.", "risk_flags": []})
            _, _, _, captured, _ = self._run_loop(pathlib.Path(td), [b_with_cot, rev_ok], self._passing_outcome())
            self.assertEqual(len(captured), 2)
            reviewer_payload_str = json.dumps(captured[1]["payload"])
            self.assertNotIn("SECRET_BUILDER_COT_MARKER_999", reviewer_payload_str)
            self.assertIn("gates_24_report", reviewer_payload_str)
            self.assertIn("git_diff", reviewer_payload_str)

    def test_45_token_budget_stops_loop_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            rev_revise = json.dumps({"verdict": "REVISE", "critique": "Try again.", "risk_flags": []})
            summary, _, _, _, _ = self._run_loop(
                pathlib.Path(td),
                [self._builder_json(), rev_revise] * 5,
                self._passing_outcome(),
                max_rounds=5,
                max_tokens=1000,
            )
            # 180+180 = 360 tokens per round -> stops after round 3 (>= 1000) before round 5
            self.assertLess(summary.rounds_executed, 5)


class TestCryptographicEventLedger(unittest.TestCase):
    def test_46_append_finalize_and_verify(self):
        with tempfile.TemporaryDirectory() as td:
            led = EventLedger(td)
            led.append("stage1", x=1)
            led.append("stage2", y=2)
            led.finalize(ok=True)
            ok, n, head = verify_hash_chain(td)
            self.assertTrue(ok)
            self.assertEqual(n, 3)
            self.assertEqual(len(head), 64)

    def test_47_mid_chain_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            led = EventLedger(td)
            led.append("stage1", val="orig")
            led.finalize(ok=True)
            p = pathlib.Path(td) / "events.jsonl"
            p.write_text(p.read_text(encoding="utf-8").replace("orig", "hack"), encoding="utf-8")
            ok, _, _ = verify_hash_chain(td)
            self.assertFalse(ok)

    def test_48_sidecar_truncation_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            led = EventLedger(td)
            led.append("stage1", a=1)
            led.finalize(ok=True)
            (pathlib.Path(td) / "events.sha256").write_text("chain_head " + "0" * 64 + "\n", encoding="utf-8")
            ok, _, _ = verify_hash_chain(td)
            self.assertFalse(ok)

    def test_49_missing_final_event_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            led = EventLedger(td)
            led.append("stage1", a=1)
            ok, _, _ = verify_hash_chain(td, require_final=True, require_sidecar=False)
            self.assertFalse(ok)

    def test_50_verified_historical_597_event_chain(self):
        ok, n, head = verify_hash_chain(ROOT / "records")
        self.assertTrue(ok)
        self.assertEqual(n, 597)
        self.assertEqual(head, "a3f0338b338607bd85c609480f0e1edd71f0bfb036fe270647197e87c32e7424")


class TestLocalBackendAndSocketGuard(unittest.TestCase):
    def test_51_loopback_urls_accepted(self):
        self.assertEqual(validate_loopback_url("http://127.0.0.1:8120/"), "http://127.0.0.1:8120")
        self.assertEqual(validate_loopback_url("http://localhost:8000"), "http://localhost:8000")
        self.assertEqual(validate_loopback_url("http://[::1]:8120"), "http://[::1]:8120")

    def test_52_non_loopback_hosts_rejected(self):
        for bad in ("http://api.openai.com", "http://8.8.8.8:8000", "http://192.168.1.5:8080"):
            with self.assertRaises(LoopbackPolicyError):
                validate_loopback_url(bad)

    def test_53_https_and_credentials_rejected(self):
        with self.assertRaises(LoopbackPolicyError):
            validate_loopback_url("https://127.0.0.1:8120")
        with self.assertRaises(LoopbackPolicyError):
            validate_loopback_url("http://user:pass@127.0.0.1:8120")

    def test_54_strip_thinking_and_extract_json(self):
        raw = "<think>long reasoning</think>\n```json\n{\"verdict\": \"COMPLETE\", \"score\": 1.1}\n```"
        self.assertNotIn("long reasoning", strip_thinking_blocks(raw))
        obj = extract_json_object(raw)
        self.assertEqual(obj["verdict"], "COMPLETE")

    def test_55_chat_json_auto_repairs_once(self):
        calls = {"n": 0}

        def tr(url, payload, timeout):
            if url.endswith("/v1/models"):
                return {"data": [{"id": "local-qwen"}]}
            calls["n"] += 1
            txt = "not json at all" if calls["n"] == 1 else '{"ok": true}'
            return {"choices": [{"message": {"content": txt}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

        b = LocalInfiniLMBackend(base_url="http://127.0.0.1:8120", transport=tr)
        obj, _ = b.chat_json([{"role": "user", "content": "hi"}], role="builder")
        self.assertTrue(obj["ok"])
        self.assertEqual(calls["n"], 2)

    def test_56_guard_env_strips_proxies(self):
        b = LocalInfiniLMBackend(base_url="http://127.0.0.1:8120")
        env = b.build_guard_env()
        self.assertEqual(env["INFINIEVO_LOCAL_ONLY"], "1")
        self.assertNotIn("HTTP_PROXY", env)
        self.assertNotIn("HTTPS_PROXY", env)

    def test_57_sitecustomize_socket_guard_blocks_external_connect(self):
        b = LocalInfiniLMBackend(base_url="http://127.0.0.1:8120")
        env = b.build_guard_env()
        env["EVO_LOCAL_ONLY"] = "1"
        code = (
            "import socket\n"
            "try:\n"
            "    s = socket.socket()\n"
            "    s.settimeout(1.0)\n"
            "    s.connect(('93.184.216.34', 80))\n"
            "    raise SystemExit(9)\n"
            "except PermissionError:\n"
            "    print('BLOCKED_OK')\n"
        )
        proc = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("BLOCKED_OK", proc.stdout)


class TestKDAModularSkills(unittest.TestCase):
    def test_58_infini_wiki_loads_and_validates_zero_dead_links(self):
        wiki = InfiniWiki()
        ok, errs = wiki.validate()
        self.assertTrue(ok, errs)
        self.assertGreaterEqual(len(wiki.cards), 8)
        self.assertTrue(any(c.confidence == "L1" for c in wiki.cards.values()))
        self.assertTrue(any(c.confidence == "L2" for c in wiki.cards.values()))

    def test_59_infini_wiki_catches_dead_link(self):
        with tempfile.TemporaryDirectory() as td:
            (pathlib.Path(td) / "bad_card.md").write_text(
                "---\nid: bad_card\ntitle: Bad\ncategory: hardware\nconfidence: L1\n"
                "hardware: [cuda]\nmetrics: [vram]\nrelated_cards: [nonexistent_card]\nsource: test\n---\n\nSee wiki://ghost_id.\n",
                encoding="utf-8",
            )
            wiki = InfiniWiki(td)
            ok, errs = wiki.validate()
            self.assertFalse(ok)
            self.assertGreaterEqual(len(errs), 2)

    def test_60_infini_wiki_search_and_confidence_filter(self):
        wiki = InfiniWiki()
        l1 = wiki.search("blackwell vram", confidence="L1")
        self.assertTrue(l1)
        self.assertTrue(all(c.confidence == "L1" for c in l1))
        self.assertEqual(l1[0].id, "hw_nvidia_blackwell_pro6000")

    def test_61_profiler_adapters_and_ops_trace_parser(self):
        trace = "nvidia:W4MarlinGemm\nnvidia:W4MarlinGemm\nnvidia:FlashAttnWithKvcache\ncpu:Cast\n"
        by_dev, by_op = parse_infini_ops_trace(trace)
        self.assertEqual(by_dev["nvidia"], 3)
        self.assertEqual(by_op["W4MarlinGemm"], 2)
        for dev in ("cuda", "metax", "ascend", "cpu"):
            snap = profile_with_adapter(dev, metrics={"peak_vram_mib": 24000.0, "decode_tok_s": 80.0}, trace_text=trace)
            self.assertTrue(snap.adapter)
            self.assertTrue(snap.signals)

    def test_62_profiler_wiki_bidirectional_auto_linker_zero_dead_links(self):
        wiki = InfiniWiki()
        snap = profile_with_adapter(
            "cuda",
            metrics={"peak_vram_mib": 34982.0, "decode_tok_s": 78.6, "batch4_tok_s": 313.4},
            trace_text="nvidia:W4MarlinGemm\nnvidia:CausalConv1d\n",
        )
        rep = generate_profiler_report(snap, wiki)
        self.assertTrue(rep["linked_wiki_cards"])
        for link in rep["linked_wiki_cards"]:
            self.assertIn(link["id"], wiki.cards)
            self.assertTrue((ROOT / link["card_relpath"]).is_file())

    def test_63_compare_series_trajectory_renderer(self):
        wiki = InfiniWiki()
        md = render_compare_series(
            [
                {"version": "v0_base", "round": 0, "metrics": {"device": "cuda", "peak_vram_mib": 34982, "load_s": 2.445, "decode_tok_s": 78.68, "batch4_tok_s": 313.46}, "gains": {"L": 1.0, "T": 1.0, "M": 1.0, "G": 1.0}},
                {"version": "v1_rlcr", "round": 1, "metrics": {"device": "cuda", "peak_vram_mib": 18854, "load_s": 2.440, "decode_tok_s": 78.69, "batch4_tok_s": 313.49}, "gains": {"L": 1.0006, "T": 1.0002, "M": 1.3212, "G": 1.0976}},
            ],
            wiki=wiki,
        )
        self.assertIn("v0_base", md)
        self.assertIn("v1_rlcr", md)
        self.assertIn("1.0976", md)
        self.assertIn("wiki://", md)

    def test_64_stage3_edge_autotuner_synthesizes_profiles(self):
        with tempfile.TemporaryDirectory() as td:
            res = synthesize_edge_profiles({"peak_vram_mib": 18576.0}, "cuda", td)
            self.assertIn("cuda_24gb", res["plans"])
            self.assertTrue(res["plans"]["cuda_24gb"]["fits_budget"])
            self.assertTrue((pathlib.Path(td) / "edge_cuda_24gb.env").is_file())
            cpu_rec = recommend_edge_dispatch({"peak_rss_mib": 2048.0}, "cpu", 0)
            self.assertEqual(cpu_rec["device"], "cpu")

    def test_65_edge_deploy_peak_poller_no_thread_stop_collision(self):
        sh_path = ROOT / "edge" / "deploy_and_verify.sh"
        self.assertTrue(sh_path.is_file(), "Expected edge/deploy_and_verify.sh to exist")
        sh_txt = sh_path.read_text(encoding="utf-8")
        self.assertNotIn("self._stop =", sh_txt)
        self.assertIn("self._stop_ev = threading.Event()", sh_txt)
        m_start = sh_txt.index("class PeakPoller(")
        m_end = sh_txt.index("def private_dirty_mib(")
        poller_src = "import threading\npid_vram = lambda: 18532\n" + sh_txt[m_start:m_end]
        ns: dict = {}
        exec(poller_src, ns)
        p = ns["PeakPoller"](interval=0.01)
        p.start()
        p._stop_ev.wait(0.04)
        p.stop()
        self.assertFalse(p.is_alive())
        self.assertEqual(p.peak, 18532)


class TestRSIBenchAndAntiCheat(unittest.TestCase):
    def test_66_rsibench_3_layer_path_classifier(self):
        self.assertEqual(classify_rsibench_layer("python/infinilm/llm/llm.py"), "engine")
        self.assertEqual(classify_rsibench_layer("csrc/ops/flash_attn.cu"), "kernel")
        self.assertEqual(classify_rsibench_layer("docker/Dockerfile.edge"), "build_runtime")
        self.assertEqual(classify_rsibench_layer("README.md"), "out_of_scope")

    def test_67_composite_gains_and_exact_sign_test(self):
        g = compute_composite_gains(
            {"load_s": 7.569, "ttft_short_ms": 17.848, "ttft_long_ms": 37.683, "tpot_short_ms": 15.006, "tpot_long_ms": 15.114, "prefill_long_tok_s": 7801.88, "decode_short_tok_s": 66.64, "decode_long_tok_s": 66.165, "seq4_tok_s": 246.86, "peak_vram_mib": 34704, "peak_rss_mib": 13926.65, "steady_rss_mib": 10728.5, "anon_dirty_mib": 8338.0},
            {"load_s": 7.405, "ttft_short_ms": 17.779, "ttft_long_ms": 37.643, "tpot_short_ms": 15.034, "tpot_long_ms": 15.138, "prefill_long_tok_s": 7810.26, "decode_short_tok_s": 66.515, "decode_long_tok_s": 66.06, "seq4_tok_s": 247.245, "peak_vram_mib": 18576, "peak_rss_mib": 13935.85, "steady_rss_mib": 10728.35, "anon_dirty_mib": 8337.75},
        )
        self.assertAlmostEqual(g["G"], 1.0999, places=3)
        self.assertAlmostEqual(g["M"], 1.3245, places=3)
        st = exact_sign_test_pvalues(8, 0)
        self.assertEqual(st["p_one_sided"], 0.003906)
        self.assertEqual(st["p_two_sided"], 0.007812)

    def test_68_native_snapshot_and_atomic_restore(self):
        with tempfile.TemporaryDirectory() as td:
            repo = pathlib.Path(td) / "repo"
            snaps = pathlib.Path(td) / "snaps"
            so = repo / "python" / "infinilm" / "_lib" / "libinfinilm_runtime.so"
            so.parent.mkdir(parents=True, exist_ok=True)
            so.write_bytes(b"ELF_BASELINE_BIN")
            saved = snapshot_native_binaries(repo, snaps, "rev0")
            self.assertEqual(saved, ["python/infinilm/_lib/libinfinilm_runtime.so"])
            so.write_bytes(b"ELF_BROKEN_CAND")
            restore_native_snapshot(repo, snaps, "rev0")
            self.assertEqual(so.read_bytes(), b"ELF_BASELINE_BIN")

    def test_69_patch_roundtrip_and_pure_python_incremental_build(self):
        with tempfile.TemporaryDirectory() as td:
            repo = pathlib.Path(td) / "repo"
            base = _init_temp_git_repo(repo)
            apply_edit_hunks(repo, [EditHunk("python/infinilm/llm/engine_cfg.py", "pool_blocks: int = 512", "pool_blocks: int = 256")])
            diff = subprocess.check_output(["git", "diff", "--no-color"], cwd=str(repo), text=True)
            ok, _ = verify_patch_roundtrip(repo, base, diff)
            self.assertTrue(ok)
            bld = run_incremental_build(repo, ["python/infinilm/llm/engine_cfg.py"])
            self.assertTrue(bld.ok)
            self.assertFalse(bld.needs_cpp_rebuild)

    def test_70_rule1_authenticity_no_hardcoded_winning_diffs_or_cloud_apis(self):
        forbidden_re = re.compile(
            r"(?:num_blocks\s*:\s*int\s*=\s*64|https://api\.(?:openai|anthropic|deepseek)\.com|"
            r"^\s*(?:import|from)\s+(?:openai|anthropic|google\.genai|litellm)\b)",
            re.MULTILINE,
        )
        for folder in (ROOT / "infinievo", ROOT / "skills"):
            for fp in sorted(folder.rglob("*")):
                if not fp.is_file() or fp.suffix not in (".py", ".md"):
                    continue
                if fp.name == "gates.py":
                    continue  # contains detection regex only
                txt = fp.read_text(encoding="utf-8")
                self.assertIsNone(forbidden_re.search(txt), f"Rule-1 anti-cheat violation in {fp.relative_to(ROOT)}")

    def test_71_builder_multiturn_repo_inspection_before_proposal(self):
        with tempfile.TemporaryDirectory() as td:
            t_rlcr = TestRLCRStateMachine()
            inspect_req = json.dumps({"action": "read_files", "files": ["python/infinilm/llm/engine_cfg.py"], "start_line": 1})
            rev_ok = json.dumps({"verdict": "COMPLETE", "critique": "Verified after inspection.", "risk_flags": []})
            summary, _, ws, captured, _ = t_rlcr._run_loop(
                pathlib.Path(td),
                [inspect_req, t_rlcr._builder_json(), rev_ok],
                t_rlcr._passing_outcome(),
            )
            self.assertEqual(summary.final_state, "PROMOTED")
            self.assertEqual(len(captured), 3)
            self.assertIn("builder_inspect", (ws / "events.jsonl").read_text(encoding="utf-8"))

    def test_72_cli_verify_chain_and_wiki_subprocess(self):
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(ROOT)
        p1 = subprocess.run(
            [sys.executable, "-B", "-m", "infinievo", "verify-chain", "--run-dir", str(ROOT / "records")],
            env=env, capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(p1.returncode, 0, p1.stderr)
        self.assertTrue(json.loads(p1.stdout)["ok"])
        p2 = subprocess.run(
            [sys.executable, "-B", "-m", "infinievo", "wiki", "validate"],
            env=env, capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(p2.returncode, 0, p2.stderr)
        self.assertTrue(json.loads(p2.stdout)["ok"])

    def test_73_builder_auto_read_grounding_prevents_guessed_old_text(self):
        with tempfile.TemporaryDirectory() as td:
            t_rlcr = TestRLCRStateMachine()
            # First proposal guesses wrong old_text; read-before-edit guard supplies verbatim file
            guessed = json.dumps(
                {
                    "preflight": {
                        "contract_sha_ack": "__SHA__",
                        "target_device_ack": "cuda",
                        "allowed_layers_ack": ["engine", "kernel", "build_runtime"],
                        "inspected_files": ["python/infinilm/llm/engine_cfg.py"],
                        "baseline_hotspot_ack": "Peak vram is 34982 MiB due to oversized KV block pool.",
                        "hypothesis": "Adjust pool_blocks after reading verbatim source to reclaim VRAM.",
                        "selected_layer": "engine",
                    },
                    "edits": [
                        {
                            "path": "python/infinilm/llm/engine_cfg.py",
                            "old_text": "NONEXISTENT_GUESSED_LINE = 999",
                            "new_text": "pool_blocks: int = 128",
                        }
                    ],
                }
            )
            rev_ok = json.dumps({"verdict": "COMPLETE", "critique": "Verified after auto-read.", "risk_flags": []})
            summary, _, ws, captured, _ = t_rlcr._run_loop(
                pathlib.Path(td),
                [guessed, t_rlcr._builder_json(), rev_ok],
                t_rlcr._passing_outcome(),
            )
            self.assertEqual(summary.final_state, "PROMOTED")
            self.assertEqual(len(captured), 3)
            self.assertIn("builder_auto_read", (ws / "events.jsonl").read_text(encoding="utf-8"))
            # Ensure verbatim text (no "1: " line-number prefix) was fed back to Builder
            second_prompt = json.dumps(captured[1]["payload"])
            self.assertIn("pool_blocks: int = 512", second_prompt)
            self.assertNotIn("1: class EngineConfig", second_prompt)

    def test_74_builder_readonly_grep_scoped_and_logged(self):
        with tempfile.TemporaryDirectory() as td:
            t_rlcr = TestRLCRStateMachine()
            grep_req = json.dumps({"action": "grep", "pattern": "pool_blocks", "path_prefix": "python/"})
            read_req = json.dumps({"action": "read_files", "files": ["python/infinilm/llm/engine_cfg.py"], "start_line": 1})
            rev_ok = json.dumps({"verdict": "COMPLETE", "critique": "Verified after grep+read.", "risk_flags": []})
            summary, _, ws, captured, _ = t_rlcr._run_loop(
                pathlib.Path(td),
                [grep_req, read_req, t_rlcr._builder_json(), rev_ok],
                t_rlcr._passing_outcome(),
            )
            self.assertEqual(summary.final_state, "PROMOTED")
            self.assertEqual(len(captured), 4)
            events_txt = (ws / "events.jsonl").read_text(encoding="utf-8")
            self.assertIn('"kind":"builder_grep"', events_txt)
            # Confirm grep_matches & file_meta.total_lines were delivered to Builder
            self.assertIn("engine_cfg.py:2:", json.dumps(captured[1]["payload"]))
            self.assertIn("total_lines", json.dumps(captured[2]["payload"]))

    def test_75_rlcr_attempt_history_preserves_critique_and_redirects_empty_edits(self):
        with tempfile.TemporaryDirectory() as td:
            t_rlcr = TestRLCRStateMachine()
            empty_prop = json.dumps(
                {
                    "preflight": {
                        "contract_sha_ack": "__SHA__",
                        "target_device_ack": "cuda",
                        "allowed_layers_ack": ["engine", "kernel", "build_runtime"],
                        "inspected_files": ["python/infinilm/llm/engine_cfg.py"],
                        "baseline_hotspot_ack": "vram peak_vram_mib=34982 MiB dominated by KV cache.",
                        "hypothesis": "Investigate caller override before emitting edit hunks.",
                        "selected_layer": "engine",
                    },
                    "edits": [],
                }
            )
            grep_req = json.dumps({"action": "grep", "pattern": "pool_blocks"})
            rev_reject = json.dumps({"verdict": "REJECT", "critique": "KEEP_CRITIQUE_VRAM_UNCHANGED", "risk_flags": []})
            rev_ok = json.dumps({"verdict": "COMPLETE", "critique": "Promoted cleanly.", "risk_flags": []})
            # Round 1: proposal -> Reviewer REJECT (records attempt_history + prior_critique)
            # Round 2: empty edits -> in-turn redirect -> grep -> real proposal -> Reviewer COMPLETE
            summary, _, ws, captured, _ = t_rlcr._run_loop(
                pathlib.Path(td),
                [t_rlcr._builder_json(128), rev_reject, empty_prop, grep_req, t_rlcr._builder_json(256), rev_ok],
                t_rlcr._passing_outcome(),
                max_rounds=2,
            )
            self.assertEqual(summary.final_state, "PROMOTED")
            self.assertEqual(summary.rounds_executed, 2)
            # Round 2 turn-0 prompt MUST still preserve Round 1's critique & attempt_history
            r2_prompt = json.dumps(captured[2]["payload"])
            self.assertIn("KEEP_CRITIQUE_VRAM_UNCHANGED", r2_prompt)
            self.assertIn("attempt_history", r2_prompt)
            events_txt = (ws / "events.jsonl").read_text(encoding="utf-8")
            self.assertIn('"kind":"builder_empty_edits_redirect"', events_txt)
            self.assertIn('"kind":"builder_grep"', events_txt)

    def test_76_grep_per_file_cap_prevents_single_file_starvation(self):
        with tempfile.TemporaryDirectory() as td:
            repo = pathlib.Path(td) / "repo"
            ws = pathlib.Path(td) / "ws"
            base_sha = _init_temp_git_repo(repo)
            # Alphabetically earlier verbose file with 60 matching lines
            (repo / "python" / "infinilm" / "a_verbose.py").write_text(
                "\n".join(f"target_param_{i} = target_param + {i}" for i in range(60)) + "\n",
                encoding="utf-8",
            )
            # Alphabetically later file that must NOT be starved
            (repo / "python" / "infinilm" / "z_driver.py").write_text(
                "def init(target_param: int = 512):\n    return target_param\n",
                encoding="utf-8",
            )
            contract = create_plan_contract(
                run_id="grep-cap", objective="Test grep cap", target_device="cuda",
                target_model="Qwen3-8B", baseline_commit=base_sha,
            )
            eng = RLCREngine(
                RLCRConfig(target_repo=repo, workspace_dir=ws, contract=contract),
                LocalInfiniLMBackend(base_url="http://127.0.0.1:8120"),
                baseline_profiler_fn=lambda: {},
                evaluator_fn=lambda r, rd, idx: EvaluationOutcome(build_ok=True),
            )
            hits = eng._grep_allowed_files("target_param", path_prefix="python/infinilm")
            a_hits = [h for h in hits if "a_verbose.py:" in h]
            z_hits = [h for h in hits if "z_driver.py:" in h]
            self.assertEqual(len(a_hits), 10)
            self.assertEqual(len(z_hits), 2)

    def test_77_rlcr_duplicate_rejected_diff_redirected_in_turn(self):
        with tempfile.TemporaryDirectory() as td:
            t_rlcr = TestRLCRStateMachine()
            rev_reject = json.dumps({"verdict": "REJECT", "critique": "No gain from 128.", "risk_flags": []})
            rev_ok = json.dumps({"verdict": "COMPLETE", "critique": "Promoted distinct 64 edit.", "risk_flags": []})
            # Round 1: edits 128 -> Reviewer REJECT (adds sig(128) to rejected_edit_sigs)
            # Round 2: repeats 128 -> duplicate-diff guard redirects in-turn -> emits 256 -> COMPLETE
            summary, _, ws, captured, _ = t_rlcr._run_loop(
                pathlib.Path(td),
                [t_rlcr._builder_json(128), rev_reject, t_rlcr._builder_json(128), t_rlcr._builder_json(256), rev_ok],
                t_rlcr._passing_outcome(),
                max_rounds=2,
            )
            self.assertEqual(summary.final_state, "PROMOTED")
            self.assertEqual(len(captured), 5)
            events_txt = (ws / "events.jsonl").read_text(encoding="utf-8")
            self.assertIn('"kind":"builder_duplicate_diff_redirect"', events_txt)

    def test_78_edit_replace_all_and_ambiguous_redirect(self):
        with tempfile.TemporaryDirectory() as td:
            repo = pathlib.Path(td) / "repo"
            ws = pathlib.Path(td) / "ws"
            base_sha = _init_temp_git_repo(repo)
            cfg = repo / "python" / "infinilm" / "llm" / "engine_cfg.py"
            cfg.write_text(
                "class SyncEngine:\n    pool_blocks: int = 512\n\nclass AsyncEngine:\n    pool_blocks: int = 512\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True)
            subprocess.run(["git", "commit", "-q", "-m", "dual_ctor"], cwd=str(repo), check=True)
            base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo), text=True).strip()
            contract = create_plan_contract(
                run_id="repall", objective="Update dual constructors", target_device="cuda",
                target_model="Qwen3-8B", baseline_commit=base_sha, oracle_prompts=6, max_rounds=1,
            )
            csha = contract.sha256()[:12]
            ambig_prop = json.dumps({
                "preflight": {
                    "contract_sha_ack": csha, "target_device_ack": "cuda",
                    "allowed_layers_ack": ["engine", "kernel", "build_runtime"],
                    "inspected_files": ["python/infinilm/llm/engine_cfg.py"],
                    "baseline_hotspot_ack": "vram peak_vram_mib=34982 MiB dominated by KV pool.",
                    "hypothesis": "Update both constructors consistently to reduce KV pool VRAM.",
                    "selected_layer": "engine",
                },
                "edits": [{"path": "python/infinilm/llm/engine_cfg.py", "old_text": "pool_blocks: int = 512", "new_text": "pool_blocks: int = 128"}],
            })
            fixed_prop = json.dumps({
                "preflight": {
                    "contract_sha_ack": csha, "target_device_ack": "cuda",
                    "allowed_layers_ack": ["engine", "kernel", "build_runtime"],
                    "inspected_files": ["python/infinilm/llm/engine_cfg.py"],
                    "baseline_hotspot_ack": "vram peak_vram_mib=34982 MiB dominated by KV pool.",
                    "hypothesis": "Update both constructors consistently to reduce KV pool VRAM.",
                    "selected_layer": "engine",
                },
                "edits": [{"path": "python/infinilm/llm/engine_cfg.py", "old_text": "pool_blocks: int = 512", "new_text": "pool_blocks: int = 128", "replace_all": True}],
            })
            rev_ok = json.dumps({"verdict": "COMPLETE", "critique": "Both constructors updated cleanly.", "risk_flags": []})
            t_rlcr = TestRLCRStateMachine()
            captured: list[dict] = []
            backend = LocalInfiniLMBackend(base_url="http://127.0.0.1:8120", transport=t_rlcr._mock_transport([ambig_prop, fixed_prop, rev_ok], captured))
            eng = RLCREngine(
                RLCRConfig(target_repo=repo, workspace_dir=ws, contract=contract),
                backend,
                baseline_profiler_fn=lambda: {"device": "cuda", "bottleneck": "vram", "peak_vram_mib": 34982.0},
                evaluator_fn=lambda r, rd, idx: t_rlcr._passing_outcome(),
            )
            summary = eng.run()
            self.assertEqual(summary.final_state, "PROMOTED")
            self.assertEqual(cfg.read_text(encoding="utf-8").count("pool_blocks: int = 128"), 2)
            self.assertIn('"kind":"builder_ambiguous_edit_redirect"', (ws / "events.jsonl").read_text(encoding="utf-8"))

    def test_79_live_pro6000_contract_and_ledger_verified(self):
        live_dir = ROOT / "records" / "v54_live_pro6000"
        ok_chain, n_events, head = verify_hash_chain(live_dir)
        self.assertTrue(ok_chain)
        self.assertEqual(n_events, 113)
        self.assertEqual(head, "fa2988dce866ede33cd9ef00b161130f9b27bd7e791052d8119d06eae88011af")
        ok_contract, msg = verify_contract_integrity(
            live_dir, "efdf1e815dcc37ef267c798865e0cf24ea32057e5c69281ec5d71b9afcd64d90"
        )
        self.assertTrue(ok_contract, msg)
        summary = json.loads((live_dir / "run_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["final_state"], "PROMOTED")
        self.assertEqual(len(summary["accepted_commits"]), 2)
        g3 = json.loads((live_dir / "gates" / "round_03_gates_24.json").read_text(encoding="utf-8"))
        self.assertTrue(g3["all_passed"])
        self.assertEqual(g3["passed"], 24)
        g11 = json.loads((live_dir / "gates" / "round_11_gates_24.json").read_text(encoding="utf-8"))
        self.assertTrue(g11["all_passed"])
        self.assertEqual(g11["passed"], 24)
        g4 = json.loads((live_dir / "gates" / "round_04_gates_24.json").read_text(encoding="utf-8"))
        self.assertFalse(g4["all_passed"])
        self.assertEqual(g4["failed_ids"], ["G-PERF-05"])

    def test_80_path_traversal_read_and_preflight_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            repo = pathlib.Path(td) / "repo"
            ws = pathlib.Path(td) / "ws"
            base_sha = _init_temp_git_repo(repo)
            (repo / "tests").mkdir(exist_ok=True)
            (repo / "tests" / "secret.py").write_text("SECRET_TOKEN = 'DO_NOT_LEAK'\n", encoding="utf-8")
            (repo / "HONOR_CODE.md").write_text("HONOR_SECRET_LINE\n", encoding="utf-8")
            contract = create_plan_contract(
                run_id="trav-sec", objective="Block traversal reads", target_device="cuda",
                target_model="Qwen3-8B", baseline_commit=base_sha,
            )
            eng = RLCREngine(
                RLCRConfig(target_repo=repo, workspace_dir=ws, contract=contract),
                LocalInfiniLMBackend(base_url="http://127.0.0.1:8120"),
                baseline_profiler_fn=lambda: {},
                evaluator_fn=lambda r, rd, idx: EvaluationOutcome(build_ok=True),
            )
            attacks = ["python/../tests/secret.py", "python/../HONOR_CODE.md", "python/../.git/config"]
            fetched, meta = eng._read_requested_files_with_meta(attacks)
            for atk in attacks:
                self.assertIn("BLOCKED", fetched[atk])
                self.assertNotIn("DO_NOT_LEAK", fetched[atk])
                self.assertNotIn("HONOR_SECRET_LINE", fetched[atk])
            self.assertEqual(meta, {})
            unver = eng._unverified_edit_paths(
                [{"path": atk, "old_text": "SECRET_TOKEN"} for atk in attacks], set()
            )
            self.assertEqual(unver, [])
            pf = run_preflight_gate(
                contract,
                {"device": "cuda", "bottleneck": "vram", "peak_vram_mib": 34000.0},
                PreFlightRecord(
                    contract_sha_ack=contract.sha256()[:12],
                    target_device_ack="cuda",
                    allowed_layers_ack=["engine"],
                    inspected_files=attacks,
                    baseline_hotspot_ack="vram peak_vram_mib=34000 MiB",
                    hypothesis="Attempt traversal path inside inspected_files should fail preflight.",
                    selected_layer="engine",
                ),
            )
            self.assertFalse(pf.passed)
            self.assertFalse(pf.checks["inspected_target_files"])
            # G-STATE-02 must also reject traversal paths in changed_files
            ctx = _make_passing_gate_context(pathlib.Path(td) / "g2")
            ctx.changed_files = ["python/../tests/secret.py"]
            rep = evaluate_all_24_gates(ctx)
            self.assertIn("G-STATE-02", {g.gate_id for g in rep.failed_gates})


if __name__ == "__main__":
    unittest.main()
