"""Unit & integration test suite for multi-mode kernel edits, RLCR hardening & live evidence (tests 119-162).

Covers:
  - Compact `line_range` edit mode (anchor guard, bounds check, max_hunk_lines cap, atomic rollback)
  - Strict pure-stdlib `unified_diff` edit mode (multi-hunk, pure insertion, context-mismatch rollback, path guard)
  - Lexer-aware C++/CUDA balanced delimiter guard (comments, strings, raw strings, C++14 digit separators)
  - Truncation-aware `LocalInfiniLMBackend.chat_json` recovery (1.5x max_tokens bump, JSONTruncationError, temperature diversity)
  - End-to-end Multi-Layer (`engine` + `kernel` C++) RLCR promotion with live ParetoArchive HV + SHA-256 ledger
  - CLI `--builder-max-tokens` / `--kernel-max-tokens` / `--max-hunk-lines` & campaign script checks
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from infinievo.backend import JSONTruncationError, LocalInfiniLMBackend
from infinievo.cli import build_parser
from infinievo.edit import (
    EditHunk,
    EditPolicyError,
    apply_edit_hunks,
    parse_edit_hunks_from_raw,
    validate_cpp_balanced_delimiters,
)
from infinievo.humanize.contract import create_plan_contract
from infinievo.humanize.ledger import verify_hash_chain
from infinievo.humanize.rlcr_loop import EvaluationOutcome, RLCRConfig, RLCREngine
from infinievo.rsibench.action_space import classify_rsibench_layer, run_incremental_build
from infinievo.rsibench.cleanroom import compute_composite_gains
from infinievo.rsibench.pareto_archive import ParetoArchive


SAMPLE_CPP = """#include <cstdint>
namespace infinilm {
// Block comment /* not opened here
/* Multi-line
   comment with { unbalanced ( [ */
int compute_blocks(int n) {
    int limit = 1'000'000;
    const char* s = "unbalanced { inside string";
    const char* raw = R"tag(raw { [ ( literal)tag";
    char c = '{';
    if (n > limit) {
        return limit;
    }
    return n * 2;
}
} // namespace infinilm
"""


class TestV53LineRangeAndUnifiedDiff(unittest.TestCase):
    def _make_repo(self, td: str) -> pathlib.Path:
        repo = pathlib.Path(td) / "repo"
        (repo / "csrc" / "cache").mkdir(parents=True)
        (repo / "python" / "infinilm").mkdir(parents=True)
        (repo / "csrc" / "cache" / "kv_cache.cpp").write_text(SAMPLE_CPP, encoding="utf-8", newline="\n")
        (repo / "python" / "infinilm" / "cfg.py").write_text(
            "class Cfg:\n    num_blocks: int = 512\n    block_size: int = 256\n",
            encoding="utf-8",
            newline="\n",
        )
        return repo

    def test_119_line_range_edit_with_anchor_and_cpp_validation(self):
        with tempfile.TemporaryDirectory() as td:
            repo = self._make_repo(td)
            hunks = parse_edit_hunks_from_raw(
                [
                    {
                        "mode": "line_range",
                        "path": "csrc/cache/kv_cache.cpp",
                        "start_line": 14,
                        "end_line": 14,
                        "expected_anchor": "return n * 2;",
                        "new_text": "    return n * 4;",
                    }
                ]
            )
            applied = apply_edit_hunks(repo, hunks, allowed_prefixes=("csrc/cache/", "python/"))
            self.assertEqual(len(applied), 1)
            self.assertEqual(applied[0].mode, "line_range")
            self.assertIn("return n * 4;", (repo / "csrc/cache/kv_cache.cpp").read_text(encoding="utf-8"))

    def test_120_line_range_anchor_mismatch_and_bounds_atomic_rollback(self):
        with tempfile.TemporaryDirectory() as td:
            repo = self._make_repo(td)
            orig_py = (repo / "python/infinilm/cfg.py").read_text(encoding="utf-8")
            orig_cpp = (repo / "csrc/cache/kv_cache.cpp").read_text(encoding="utf-8")
            # Second hunk has bad anchor -> first hunk MUST NOT be written to disk!
            hunks = [
                EditHunk(path="python/infinilm/cfg.py", old_text="num_blocks: int = 512", new_text="num_blocks: int = 128"),
                EditHunk(
                    path="csrc/cache/kv_cache.cpp",
                    mode="line_range",
                    start_line=14,
                    end_line=14,
                    expected_anchor="NON_EXISTENT_ANCHOR",
                    new_text="    return n * 4;",
                ),
            ]
            with self.assertRaises(EditPolicyError):
                apply_edit_hunks(repo, hunks, allowed_prefixes=("csrc/cache/", "python/"))
            self.assertEqual((repo / "python/infinilm/cfg.py").read_text(encoding="utf-8"), orig_py)
            self.assertEqual((repo / "csrc/cache/kv_cache.cpp").read_text(encoding="utf-8"), orig_cpp)
            # Out of bounds rejected
            with self.assertRaises(EditPolicyError):
                apply_edit_hunks(
                    repo,
                    [EditHunk(path="csrc/cache/kv_cache.cpp", mode="line_range", start_line=1, end_line=999, new_text="x")],
                )

    def test_121_line_range_blocks_whole_file_overwrite_cap(self):
        with tempfile.TemporaryDirectory() as td:
            repo = self._make_repo(td)
            huge_new = "\n".join(f"int v{i} = {i};" for i in range(200))
            with self.assertRaises(EditPolicyError):
                apply_edit_hunks(
                    repo,
                    [EditHunk(path="csrc/cache/kv_cache.cpp", mode="line_range", start_line=6, end_line=14, new_text=huge_new)],
                    max_hunk_lines=50,
                )

    def test_122_unified_diff_multi_hunk_and_pure_insertion(self):
        with tempfile.TemporaryDirectory() as td:
            repo = self._make_repo(td)
            patch = (
                "--- a/csrc/cache/kv_cache.cpp\n"
                "+++ b/csrc/cache/kv_cache.cpp\n"
                "@@ -6,3 +6,3 @@\n"
                " int compute_blocks(int n) {\n"
                "-    int limit = 1'000'000;\n"
                "+    int limit = 500'000;\n"
                "     const char* s = \"unbalanced { inside string\";\n"
                "@@ -13,3 +13,4 @@\n"
                "     }\n"
                "+    int extra = n;\n"
                "     return n * 2;\n"
                " }\n"
            )
            hunks = parse_edit_hunks_from_raw([{"path": "csrc/cache/kv_cache.cpp", "patch": patch}])
            self.assertEqual(hunks[0].mode, "unified_diff")
            applied = apply_edit_hunks(repo, hunks, allowed_prefixes=("csrc/cache/",))
            self.assertEqual(applied[0].mode, "unified_diff")
            updated = (repo / "csrc/cache/kv_cache.cpp").read_text(encoding="utf-8")
            self.assertIn("500'000", updated)
            self.assertIn("int extra = n;", updated)
            # Pure insertion @@ -2,0 +3,1 @@
            ins_patch = "@@ -2,0 +3,1 @@\n+// pure insert comment\n"
            apply_edit_hunks(
                repo,
                [EditHunk(path="csrc/cache/kv_cache.cpp", mode="unified_diff", patch=ins_patch)],
                allowed_prefixes=("csrc/cache/",),
            )
            self.assertEqual(
                (repo / "csrc/cache/kv_cache.cpp").read_text(encoding="utf-8").splitlines()[2],
                "// pure insert comment",
            )

    def test_123_unified_diff_context_mismatch_and_header_mismatch_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            repo = self._make_repo(td)
            orig = (repo / "csrc/cache/kv_cache.cpp").read_text(encoding="utf-8")
            bad_ctx = "@@ -6,2 +6,2 @@\n int wrong_sig() {\n-    int limit = 1'000'000;\n+    int limit = 1;\n"
            with self.assertRaises(EditPolicyError):
                apply_edit_hunks(repo, [EditHunk(path="csrc/cache/kv_cache.cpp", mode="unified_diff", patch=bad_ctx)])
            bad_hdr = "--- a/tests/hack.py\n+++ b/tests/hack.py\n@@ -1,1 +1,1 @@\n-a\n+b\n"
            with self.assertRaises(EditPolicyError):
                apply_edit_hunks(repo, [EditHunk(path="csrc/cache/kv_cache.cpp", mode="unified_diff", patch=bad_hdr)])
            self.assertEqual((repo / "csrc/cache/kv_cache.cpp").read_text(encoding="utf-8"), orig)

    def test_124_cpp_delimiter_validator_passes_complex_syntax_and_blocks_truncation(self):
        validate_cpp_balanced_delimiters(SAMPLE_CPP, "kv_cache.cpp")
        # Unclosed brace (simulated truncated edit)
        with self.assertRaises(EditPolicyError):
            validate_cpp_balanced_delimiters("int f() {\n  if (x) {\n    return 1;\n}\n", "trunc.cu")
        # Mismatched bracket
        with self.assertRaises(EditPolicyError):
            validate_cpp_balanced_delimiters("int f() { int a[4); return 0; }\n", "bad.cpp")
        # Unterminated block comment
        with self.assertRaises(EditPolicyError):
            validate_cpp_balanced_delimiters("int f() { /* unclosed\n return 0; }\n", "bad.hpp")
        # Unterminated string literal
        with self.assertRaises(EditPolicyError):
            validate_cpp_balanced_delimiters('int f() { const char* s = "oops\n; }\n', "bad.cc")

    def test_125_apply_edit_hunks_rejects_unbalanced_cpp_atomically(self):
        with tempfile.TemporaryDirectory() as td:
            repo = self._make_repo(td)
            orig = (repo / "csrc/cache/kv_cache.cpp").read_text(encoding="utf-8")
            with self.assertRaises(EditPolicyError):
                apply_edit_hunks(
                    repo,
                    [
                        EditHunk(
                            path="csrc/cache/kv_cache.cpp",
                            mode="line_range",
                            start_line=14,
                            end_line=15,
                            new_text="    return n * 4; // accidentally dropped closing brace",
                        )
                    ],
                )
            self.assertEqual((repo / "csrc/cache/kv_cache.cpp").read_text(encoding="utf-8"), orig)

    def test_126_incremental_build_catches_unbalanced_cpp_before_xmake(self):
        with tempfile.TemporaryDirectory() as td:
            repo = self._make_repo(td)
            (repo / "csrc/cache/kv_cache.cpp").write_text("int f() { return 1;\n", encoding="utf-8", newline="\n")
            res = run_incremental_build(repo, ["csrc/cache/kv_cache.cpp"])
            self.assertFalse(res.ok)
            self.assertIn("unclosed delimiter", res.detail)
            self.assertEqual(classify_rsibench_layer("csrc/cache/kv_cache.cpp"), "kernel")
            self.assertEqual(classify_rsibench_layer("csrc/layers/linear.cpp"), "kernel")


class TestV53TruncationRecoveryAndMultiLayerRLCR(unittest.TestCase):
    def test_127_chat_json_truncation_recovery_bumps_max_tokens_and_succeeds(self):
        calls: list[dict] = []

        def transport(url, payload, timeout):
            calls.append(dict(payload))
            if len(calls) == 1:
                return {
                    "choices": [{"message": {"content": '{"preflight": {"contract_sha_ack": "abc'}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 4096, "total_tokens": 4296},
                }
            return {
                "choices": [{"message": {"content": '{"ok": true, "mode": "line_range"}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 240, "completion_tokens": 40, "total_tokens": 280},
            }

        b = LocalInfiniLMBackend(base_url="http://127.0.0.1:8120", model="local-27b", transport=transport)
        obj, rec = b.chat_json([{"role": "user", "content": "emit json"}], role="builder", max_tokens=4096)
        self.assertEqual(obj, {"ok": True, "mode": "line_range"})
        self.assertTrue(rec.truncated_retry)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["max_tokens"], 4096)
        self.assertEqual(calls[1]["max_tokens"], 6144)  # 1.5x bump!
        self.assertGreater(calls[1]["temperature"], 0.0)
        self.assertIn("line_range", calls[1]["messages"][-1]["content"])

    def test_128_chat_json_double_truncation_raises_json_truncation_error(self):
        def transport(url, payload, timeout):
            return {
                "choices": [{"message": {"content": '{"preflight": {"truncated": '}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 200, "completion_tokens": payload["max_tokens"], "total_tokens": 200 + payload["max_tokens"]},
            }

        b = LocalInfiniLMBackend(base_url="http://127.0.0.1:8120", model="local-27b", transport=transport)
        with self.assertRaises(JSONTruncationError) as ctx:
            b.chat_json([{"role": "user", "content": "emit json"}], role="builder", max_tokens=4096)
        self.assertEqual(ctx.exception.finish_reason, "length")
        self.assertEqual(ctx.exception.max_tokens, 6144)

    def test_129_rlcr_truncation_recovers_and_varies_temperature_across_rounds(self):
        from tests.test_v5_humanize_kda_rsibench import TestRLCRStateMachine, _init_temp_git_repo

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            repo = root / "target"
            base_sha = _init_temp_git_repo(repo)
            ws = root / "ws"
            t_rlcr = TestRLCRStateMachine()
            contract = create_plan_contract(
                run_id="trunc_recovery_test",
                objective="Recover cleanly from truncation and promote compact edit",
                target_device="cuda",
                target_model="Qwen3-8B",
                baseline_commit=base_sha,
                oracle_prompts=6,
                max_rounds=2,
                max_tokens_budget=100000,
            )
            csha = contract.sha256()[:12]
            b_ok = t_rlcr._builder_json(new_val=128, sha_token=csha)
            rev_ok = json.dumps({"verdict": "COMPLETE", "critique": "Clean 24/24 pass.", "risk_flags": []})
            calls: list[dict] = []

            def transport(url, payload, timeout):
                if url.endswith("/v1/models"):
                    return {"data": [{"id": "local-27b"}]}
                calls.append(dict(payload))
                # Round 1: both initial + retry truncate -> triggers JSONTruncationError & temperature bump for R2
                if len(calls) in (1, 2):
                    return {
                        "choices": [{"message": {"content": '{"preflight": {"truncated": '}, "finish_reason": "length"}],
                        "usage": {"prompt_tokens": 100, "completion_tokens": payload["max_tokens"], "total_tokens": 100 + payload["max_tokens"]},
                    }
                # Round 2: Builder succeeds, then Reviewer returns COMPLETE
                txt = b_ok if len(calls) == 3 else rev_ok
                return {
                    "choices": [{"message": {"content": txt}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 80, "total_tokens": 200},
                }

            backend = LocalInfiniLMBackend(base_url="http://127.0.0.1:8120", transport=transport)
            eng = RLCREngine(
                RLCRConfig(target_repo=repo, workspace_dir=ws, contract=contract),
                backend,
                baseline_profiler_fn=lambda: {"device": "cuda", "bottleneck": "vram", "peak_vram_mib": 34982.0, "load_s": 2.45},
                evaluator_fn=lambda r, rd, idx: t_rlcr._passing_outcome(),
                wiki_query_fn=lambda q: [],
            )
            summary = eng.run()
            self.assertEqual(summary.final_state, "PROMOTED")
            self.assertEqual(len(summary.accepted_commits), 1)
            # Round 2 Builder temperature bumped above Round 1 (0.15 -> 0.25) and received truncation critique
            self.assertAlmostEqual(calls[0]["temperature"], 0.15, places=2)
            self.assertGreater(calls[2]["temperature"], calls[0]["temperature"])
            self.assertIn("truncated", json.dumps(calls[2]["messages"]).lower())
            events_txt = (ws / "events.jsonl").read_text(encoding="utf-8")
            self.assertIn('"kind":"builder_truncation_recovery"', events_txt)

    def test_130_rlcr_multilayer_engine_plus_kernel_cpp_promotion_e2e(self):
        """End-to-end 2-round promotion across BOTH Layer-1 `engine` (Python) and Layer-2 `kernel` (C++ line_range)."""
        from tests.test_v5_humanize_kda_rsibench import TestRLCRStateMachine, _init_temp_git_repo

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            repo = root / "target"
            _init_temp_git_repo(repo)
            # Add a real Layer-2 C++ kernel file into target repo and commit clean baseline
            (repo / "csrc" / "cache").mkdir(parents=True, exist_ok=True)
            (repo / "csrc" / "cache" / "kv_cache.cpp").write_text(SAMPLE_CPP, encoding="utf-8", newline="\n")
            subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True)
            subprocess.run(
                ["git", "-c", "user.name=t", "-c", "user.email=t@local", "commit", "-q", "-m", "add kernel"],
                cwd=str(repo),
                check=True,
            )
            base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo), text=True).strip()

            ws = root / "ws"
            t_rlcr = TestRLCRStateMachine()
            contract = create_plan_contract(
                run_id="multilayer_e2e",
                objective="Promote both Python engine and C++ kernel optimizations cleanly",
                target_device="cuda",
                target_model="Qwen3-8B",
                baseline_commit=base_sha,
                allowed_layers=("engine", "kernel", "build_runtime"),
                oracle_prompts=6,
                max_rounds=2,
                max_tokens_budget=200000,
            )
            csha = contract.sha256()[:12]
            m0 = {
                "load_s": 2.40, "ttft_short_ms": 13.0, "ttft_long_ms": 13.0,
                "tpot_short_ms": 13.0, "tpot_long_ms": 13.0, "prefill_long_tok_s": 300.0,
                "decode_short_tok_s": 77.0, "decode_long_tok_s": 77.0, "seq4_tok_s": 300.0,
                "peak_vram_mib": 34660.0, "peak_rss_mib": 4450.0, "steady_rss_mib": 1150.0,
                "device": "cuda", "bottleneck": "vram",
            }
            m1 = dict(m0, peak_vram_mib=20836.0, decode_short_tok_s=78.5, decode_long_tok_s=78.5, seq4_tok_s=310.0)
            m2 = dict(m1, decode_short_tok_s=86.0, decode_long_tok_s=86.0, seq4_tok_s=342.0, tpot_short_ms=11.6, tpot_long_ms=11.6)

            b1 = t_rlcr._builder_json(new_val=128, sha_token=csha)
            b2_read = json.dumps({"action": "read_files", "files": ["csrc/cache/kv_cache.cpp"], "start_line": 1, "numbered": True})
            b2_edit = json.dumps(
                {
                    "preflight": {
                        "contract_sha_ack": csha,
                        "target_device_ack": "cuda",
                        "allowed_layers_ack": ["engine", "kernel", "build_runtime"],
                        "inspected_files": ["csrc/cache/kv_cache.cpp"],
                        "baseline_hotspot_ack": "Measured vram 20836 MiB on cuda; optimizing C++ cache block compute.",
                        "hypothesis": "Vectorize compute_blocks stride multiplier via targeted C++ line_range kernel edit.",
                        "selected_layer": "kernel",
                        "wiki_cards_consulted": ["arch_paged_kv_cache"],
                    },
                    "edits": [
                        {
                            "mode": "line_range",
                            "path": "csrc/cache/kv_cache.cpp",
                            "start_line": 14,
                            "end_line": 14,
                            "expected_anchor": "return n * 2;",
                            "new_text": "    return n * 4;",
                        }
                    ],
                }
            )
            rev_ok = json.dumps({"verdict": "COMPLETE", "critique": "24/24 gates PASS.", "risk_flags": []})
            captured: list[dict] = []
            backend = LocalInfiniLMBackend(
                base_url="http://127.0.0.1:8120",
                transport=t_rlcr._mock_transport([b1, rev_ok, b2_read, b2_edit, rev_ok], captured),
            )
            calls = {"n": 0}

            def eval_fn(r, rd, idx):
                calls["n"] += 1
                parent = m0 if calls["n"] == 1 else m1
                cand = m1 if calls["n"] == 1 else m2
                inc = compute_composite_gains(parent, cand, device="cuda")
                return EvaluationOutcome(
                    build_ok=True, oracle_prompts_passed=6, oracle_prompts_total=6, oracle_bit_exact=True,
                    dynamic_seq_len_passed=True, batch1_and_batch4_parity=True, zero_nan_crash_oom=True,
                    baseline_quality_non_regression=True, gpu_preflight_idle=True, paired_ab_completed=True,
                    paired_ab_pairs=2, vram_peak_tracked=True, baseline_metrics=parent, candidate_metrics=cand,
                    gains=inc, patch_apply_check_ok=True, edge_oci_ready=True,
                )

            eng = RLCREngine(
                RLCRConfig(target_repo=repo, workspace_dir=ws, contract=contract),
                backend,
                baseline_profiler_fn=lambda: dict(m0),
                evaluator_fn=eval_fn,
                wiki_query_fn=lambda q: [],
            )
            summary = eng.run()
            self.assertEqual(summary.final_state, "PROMOTED")
            self.assertEqual(len(summary.accepted_commits), 2)
            # Round 2 received kernel_max_tokens=6144 and line_numbered_files on read_files!
            self.assertEqual(captured[2]["payload"]["max_tokens"], 6144)
            self.assertIn("line_numbered_files", json.dumps(captured[3]["payload"]))
            # ParetoArchive recorded BOTH engine AND kernel layers with monotonic HV growth
            pa = ParetoArchive.load(ws / "pareto_archive.json")
            self.assertEqual(pa.layer_visits["engine"], 1)
            self.assertEqual(pa.layer_visits["kernel"], 1)
            self.assertGreater(pa.layer_rewards["engine"], 0.0)
            self.assertGreater(pa.layer_rewards["kernel"], 0.0)
            self.assertEqual([e.entry_id for e in pa.pareto_frontier()], ["round_02"])
            # Cumulative patch contains BOTH Python engine edit AND C++ kernel edit
            cum = (ws / "cumulative.patch").read_text(encoding="utf-8")
            self.assertIn("pool_blocks: int = 128", cum)
            self.assertIn("return n * 4;", cum)
            ok, n_ev, _ = verify_hash_chain(ws)
            self.assertTrue(ok)
            self.assertGreaterEqual(n_ev, 15)

    def test_131_parse_edit_hunks_rejects_bad_types_and_modes(self):
        with self.assertRaises(EditPolicyError):
            parse_edit_hunks_from_raw(["not_a_dict"])
        with self.assertRaises(EditPolicyError):
            parse_edit_hunks_from_raw([{"path": "a.py", "mode": "magic_mode"}])
        with self.assertRaises(EditPolicyError):
            parse_edit_hunks_from_raw([{"path": "a.py", "mode": "line_range", "start_line": True, "end_line": 2}])
        with self.assertRaises(EditPolicyError):
            parse_edit_hunks_from_raw([{"path": "a.py", "mode": "line_range", "start_line": 5, "end_line": 2}])
        with self.assertRaises(EditPolicyError):
            parse_edit_hunks_from_raw([{"path": "a.py", "mode": "unified_diff", "patch": "   "}])

    def test_132_line_range_path_traversal_and_forbidden_prefix_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            repo = pathlib.Path(td) / "repo"
            (repo / "tests").mkdir(parents=True)
            (repo / "tests" / "t.py").write_text("x = 1\n", encoding="utf-8", newline="\n")
            with self.assertRaises(EditPolicyError):
                apply_edit_hunks(
                    repo,
                    [EditHunk(path="tests/t.py", mode="line_range", start_line=1, end_line=1, new_text="x = 2")],
                )
            with self.assertRaises(EditPolicyError):
                apply_edit_hunks(
                    repo,
                    [EditHunk(path="../escape.py", mode="line_range", start_line=1, end_line=1, new_text="x = 2")],
                )

    def test_133_cli_parser_supports_v53_token_and_hunk_flags(self):
        parser = build_parser()
        args = parser.parse_args(
            [
                "run",
                "--target-repo", "/tmp/t",
                "--deps-prefix", "/tmp/d",
                "--model-path", "/tmp/m",
                "--edge-profile", "/tmp/e.env",
                "--output-dir", "/tmp/o",
                "--builder-max-tokens", "5120",
                "--kernel-max-tokens", "7168",
                "--max-hunk-lines", "120",
            ]
        )
        self.assertEqual(args.builder_max_tokens, 5120)
        self.assertEqual(args.kernel_max_tokens, 7168)
        self.assertEqual(args.max_hunk_lines, 120)

    def test_134_multilayer_script_passes_v53_kernel_budget_flags(self):
        txt = (ROOT / "scripts" / "run_multilayer_pro6000.sh").read_text(encoding="utf-8")
        for tok in ("--builder-max-tokens", "--kernel-max-tokens", "--max-hunk-lines", "KERNEL_MAX_TOKENS", "--patch", "[multilayer-campaign]"):
            self.assertIn(tok, txt)

    def test_135_mechanical_layer_attribution_blocks_false_kernel_claim_on_python_edit(self):
        """Python-only edit claiming selected_layer='kernel' MUST be recorded as layer='engine'."""
        from tests.test_v5_humanize_kda_rsibench import TestRLCRStateMachine, _init_temp_git_repo

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            repo = root / "target"
            base_sha = _init_temp_git_repo(repo)
            ws = root / "ws"
            t_rlcr = TestRLCRStateMachine()
            contract = create_plan_contract(
                run_id="layer_ground_truth",
                objective="Verify mechanical layer attribution",
                target_device="cuda",
                target_model="Qwen3-8B",
                baseline_commit=base_sha,
                allowed_layers=("engine", "kernel", "build_runtime"),
                oracle_prompts=6,
                max_rounds=1,
                max_tokens_budget=50000,
            )
            csha = contract.sha256()[:12]
            b_false_kernel = t_rlcr._builder_json(new_val=128, sha_token=csha).replace(
                '"selected_layer": "engine"', '"selected_layer": "kernel"'
            )
            rev_ok = json.dumps({"verdict": "COMPLETE", "critique": "Verified.", "risk_flags": []})
            captured: list[dict] = []
            backend = LocalInfiniLMBackend(
                base_url="http://127.0.0.1:8120",
                transport=t_rlcr._mock_transport([b_false_kernel, rev_ok], captured),
            )
            eng = RLCREngine(
                RLCRConfig(target_repo=repo, workspace_dir=ws, contract=contract),
                backend,
                baseline_profiler_fn=lambda: {"device": "cuda", "bottleneck": "vram", "peak_vram_mib": 34982.0, "load_s": 2.45},
                evaluator_fn=lambda r, rd, idx: t_rlcr._passing_outcome(),
                wiki_query_fn=lambda q: [],
            )
            summary = eng.run()
            pa = ParetoArchive.load(ws / "pareto_archive.json")
            self.assertEqual(pa.layer_visits["engine"], 1)
            self.assertEqual(pa.layer_visits["kernel"], 0)
            r1 = [e for e in pa.entries if e.entry_id == "round_01"][0]
            self.assertEqual(r1.layer, "engine")
            self.assertEqual(summary.series_metrics[-1]["layer"], "engine")
            self.assertEqual(summary.series_metrics[-1]["layers_touched"], ["engine"])

    def test_136_large_cpp_file_line_numbers_stay_exact_across_middle_truncation(self):
        """Large (>16KB) C++ file preserves true 1-indexed line numbers on head AND tail lines."""
        from tests.test_v5_humanize_kda_rsibench import _init_temp_git_repo

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            repo = root / "target"
            base_sha = _init_temp_git_repo(repo)
            (repo / "csrc" / "layers").mkdir(parents=True)
            big_lines = [f"int line_{i:04d}_padding_for_byte_budget_test_abcdefghijklmno = {i};" for i in range(1, 351)]
            (repo / "csrc" / "layers" / "big.cpp").write_text("\n".join(big_lines) + "\n", encoding="utf-8", newline="\n")
            contract = create_plan_contract(
                run_id="big_line_num",
                objective="Test exact line numbers",
                target_device="cuda",
                target_model="Qwen3-8B",
                baseline_commit=base_sha,
            )
            eng = RLCREngine(
                RLCRConfig(target_repo=repo, workspace_dir=root / "ws", contract=contract),
                LocalInfiniLMBackend(base_url="http://127.0.0.1:8120"),
                baseline_profiler_fn=lambda: {},
                evaluator_fn=lambda r, rd, idx: EvaluationOutcome(build_ok=True),
            )
            fetched, fmeta, numbered = eng._read_requested_files_detailed(["csrc/layers/big.cpp"], start_line=1)
            self.assertIn(" 350 | int line_0350_", numbered["csrc/layers/big.cpp"])
            self.assertEqual(fmeta["csrc/layers/big.cpp"]["tail_end_line"], 350)
            # s > 1 char-limited window reports exact end_line matching last returned line
            fetched2, fmeta2, numbered2 = eng._read_requested_files_detailed(["csrc/layers/big.cpp"], start_line=50)
            last_ln = int(numbered2["csrc/layers/big.cpp"].splitlines()[-1].split("|", 1)[0].strip())
            self.assertEqual(fmeta2["csrc/layers/big.cpp"]["end_line"], last_ln)
            self.assertLess(last_ln, 350)

    def test_137_unified_diff_handles_inter_hunk_and_trailing_blank_lines(self):
        """Blank separator lines between/after unified_diff hunks do not corrupt hunk context."""
        with tempfile.TemporaryDirectory() as td:
            repo = pathlib.Path(td) / "repo"
            (repo / "csrc" / "cache").mkdir(parents=True)
            (repo / "csrc" / "cache" / "t.cpp").write_text("a\nb\nc\nd\ne\nf\n", encoding="utf-8", newline="\n")
            patch = "@@ -1,2 +1,2 @@\n-a\n+A\n b\n\n@@ -5,2 +5,2 @@\n-e\n+E\n f\n\n"
            apply_edit_hunks(repo, [EditHunk(path="csrc/cache/t.cpp", mode="unified_diff", patch=patch)])
            self.assertEqual((repo / "csrc/cache/t.cpp").read_text(encoding="utf-8"), "A\nb\nc\nd\nE\nf\n")

    def test_138_cpp_lexer_handles_u8_char_prefixed_raw_strings_and_multi_hunk_same_file(self):
        """C++ lexer handles u8'{', LR\"(\\n{)\", u8R\"(\\n{)\", and complementary 2-hunk same-file edits."""
        src = (
            'int f() {\n'
            "  char8_t a = u8'{';\n"
            "  char8_t b = u8'\"';\n"
            '  const wchar_t* w = LR"(\n{)";\n'
            '  const char8_t* u = u8R"(\n[)";\n'
            "  int big = 1'000'000 + 0xFF'AA;\n"
            '  return big;\n'
            '}\n'
        )
        validate_cpp_balanced_delimiters(src, "utf8_raw.cpp")
        with tempfile.TemporaryDirectory() as td:
            repo = pathlib.Path(td) / "repo"
            (repo / "csrc" / "cache").mkdir(parents=True)
            (repo / "csrc" / "cache" / "comp.cpp").write_text(
                "int f(int x) {\n  int y = x;\n  return y;\n}\n", encoding="utf-8", newline="\n"
            )
            # Hunk 1 opens '{', Hunk 2 closes '}' -> valid complementary multi-hunk edit!
            apply_edit_hunks(
                repo,
                [
                    EditHunk(path="csrc/cache/comp.cpp", mode="line_range", start_line=2, end_line=2, new_text="  if (x > 0) {\n    int y = x;"),
                    EditHunk(path="csrc/cache/comp.cpp", mode="line_range", start_line=4, end_line=4, new_text="    return y;\n  }\n  return 0;"),
                ],
            )
            self.assertIn("if (x > 0) {", (repo / "csrc/cache/comp.cpp").read_text(encoding="utf-8"))

    def test_139_reviewer_truncation_prompt_omits_builder_line_range_hint(self):
        """Reviewer truncation repair prompt stays schema-clean (no Builder line_range instructions)."""
        calls: list[dict] = []

        def transport(url, payload, timeout):
            calls.append(dict(payload))
            if len(calls) == 1:
                return {
                    "choices": [{"message": {"content": '{"verdict": "COMPL'}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 2048, "total_tokens": 2148},
                }
            return {
                "choices": [{"message": {"content": '{"verdict": "COMPLETE", "critique": "ok", "risk_flags": []}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 20, "total_tokens": 140},
            }

        b = LocalInfiniLMBackend(base_url="http://127.0.0.1:8120", model="local-27b", transport=transport)
        obj, rec = b.chat_json([{"role": "user", "content": "review"}], role="reviewer", max_tokens=2048)
        self.assertEqual(obj["verdict"], "COMPLETE")
        self.assertTrue(rec.truncated_retry)
        self.assertNotIn("line_range", calls[1]["messages"][-1]["content"])

    def test_140_read_files_coerces_scalar_file_and_non_int_start_line(self):
        """Malformed read_files scalar string / non-integer start_line never crashes round."""
        from tests.test_v5_humanize_kda_rsibench import TestRLCRStateMachine, _init_temp_git_repo

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            repo = root / "target"
            base_sha = _init_temp_git_repo(repo)
            ws = root / "ws"
            t_rlcr = TestRLCRStateMachine()
            contract = create_plan_contract(
                run_id="malformed_read",
                objective="Resilient read_files coercion",
                target_device="cuda",
                target_model="Qwen3-8B",
                baseline_commit=base_sha,
                oracle_prompts=6,
                max_rounds=1,
            )
            csha = contract.sha256()[:12]
            bad_read = json.dumps({"action": "read_files", "files": "python/infinilm/llm/engine_cfg.py", "start_line": "abc"})
            b_ok = t_rlcr._builder_json(new_val=128, sha_token=csha)
            rev_ok = json.dumps({"verdict": "COMPLETE", "critique": "ok", "risk_flags": []})
            captured: list[dict] = []
            backend = LocalInfiniLMBackend(
                base_url="http://127.0.0.1:8120",
                transport=t_rlcr._mock_transport([bad_read, b_ok, rev_ok], captured),
            )
            eng = RLCREngine(
                RLCRConfig(target_repo=repo, workspace_dir=ws, contract=contract),
                backend,
                baseline_profiler_fn=lambda: {"device": "cuda", "bottleneck": "vram", "peak_vram_mib": 34982.0, "load_s": 2.45},
                evaluator_fn=lambda r, rd, idx: t_rlcr._passing_outcome(),
                wiki_query_fn=lambda q: [],
            )
            summary = eng.run()
            self.assertEqual(summary.final_state, "PROMOTED")
            self.assertIn("pool_blocks: int = 512", json.dumps(captured[1]["payload"]))

    def test_141_post_promotion_baseline_profile_retains_device_and_decode_grounding(self):
        """After round-1 promotion, baseline_profile preserves device/bottleneck and preflight accepts decode/tpot metrics."""
        from tests.test_v5_humanize_kda_rsibench import TestRLCRStateMachine, _init_temp_git_repo

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            repo = root / "target"
            base_sha = _init_temp_git_repo(repo)
            (repo / "csrc" / "models" / "qwen3").mkdir(parents=True)
            (repo / "csrc" / "models" / "qwen3" / "qwen3_attention.cpp").write_text(
                "int attn_step(int x) {\n  return x + 1;\n}\n", encoding="utf-8", newline="\n"
            )
            subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
            subprocess.run(
                ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "add qwen3 attn"],
                cwd=repo,
                check=True,
            )
            base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
            ws = root / "ws"
            t_rlcr = TestRLCRStateMachine()
            contract = create_plan_contract(
                run_id="post_promo_grounding",
                objective="Verify post-promotion preflight grounding and csrc/models kernel classification",
                target_device="cuda",
                target_model="Qwen3-8B",
                baseline_commit=base_sha,
                allowed_layers=("engine", "kernel", "build_runtime"),
                oracle_prompts=6,
                max_rounds=2,
            )
            csha = contract.sha256()[:12]
            b1 = t_rlcr._builder_json(new_val=256, sha_token=csha)
            rev_ok = json.dumps({"verdict": "COMPLETE", "critique": "Verified.", "risk_flags": []})
            # Round 2 grounds solely on decode_short_tok_s/tpot_short_ms and edits csrc/models/qwen3/qwen3_attention.cpp
            b2 = json.dumps(
                {
                    "preflight": {
                        "contract_sha_ack": csha,
                        "target_device_ack": "cuda",
                        "allowed_layers_ack": ["engine", "kernel", "build_runtime"],
                        "inspected_files": ["csrc/models/qwen3/qwen3_attention.cpp"],
                        "baseline_hotspot_ack": "decode_short_tok_s=78.63 tpot_short_ms=12.72 bottleneck on cuda",
                        "hypothesis": "Optimize C++ attention kernel step to reduce decode latency",
                        "selected_layer": "kernel",
                        "wiki_cards_consulted": [],
                    },
                    "edits": [
                        {
                            "mode": "line_range",
                            "path": "csrc/models/qwen3/qwen3_attention.cpp",
                            "start_line": 2,
                            "end_line": 2,
                            "expected_anchor": "return x + 1;",
                            "new_text": "  return x + 2;",
                        }
                    ],
                }
            )
            captured: list[dict] = []
            backend = LocalInfiniLMBackend(
                base_url="http://127.0.0.1:8120",
                transport=t_rlcr._mock_transport([b1, rev_ok, b2, rev_ok], captured),
            )
            eval_calls = {"n": 0}

            def eval_fn(r, rd, idx):
                eval_calls["n"] += 1
                out = t_rlcr._passing_outcome()
                out.candidate_metrics = {
                    "load_s": 2.38,
                    "tpot_short_ms": 12.72 if eval_calls["n"] == 1 else 12.10,
                    "decode_short_tok_s": 78.63 if eval_calls["n"] == 1 else 82.64,
                    "seq4_tok_s": 310.0 if eval_calls["n"] == 1 else 325.0,
                    "peak_vram_mib": 25444.0,
                }
                return out

            eng = RLCREngine(
                RLCRConfig(target_repo=repo, workspace_dir=ws, contract=contract),
                backend,
                baseline_profiler_fn=lambda: {
                    "device": "cuda",
                    "bottleneck": "vram",
                    "peak_vram_mib": 34660.0,
                    "tpot_short_ms": 12.87,
                    "decode_short_tok_s": 77.68,
                    "load_s": 2.39,
                },
                evaluator_fn=eval_fn,
                wiki_query_fn=lambda q: [],
            )
            summary = eng.run()
            self.assertEqual(len(summary.accepted_commits), 2)
            self.assertEqual(summary.series_metrics[1]["layer"], "engine")
            self.assertEqual(summary.series_metrics[2]["layer"], "kernel")
            # Round 2 Builder payload retained device & bottleneck in baseline_profile
            r2_user = json.loads(captured[2]["payload"]["messages"][1]["content"])
            self.assertEqual(r2_user["baseline_profile"]["device"], "cuda")
            self.assertEqual(r2_user["baseline_profile"]["bottleneck"], "vram")

    def test_142_csrc_models_classified_as_kernel_and_final_inspect_turn_notice(self):
        """csrc/models/ maps to kernel layer and 4th inspection turn warns 0 turns left."""
        self.assertEqual(classify_rsibench_layer("csrc/models/qwen3/qwen3_attention.cpp"), "kernel")
        from tests.test_v5_humanize_kda_rsibench import TestRLCRStateMachine, _init_temp_git_repo

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            repo = root / "target"
            base_sha = _init_temp_git_repo(repo)
            ws = root / "ws"
            t_rlcr = TestRLCRStateMachine()
            contract = create_plan_contract(
                run_id="final_inspect_notice",
                objective="Verify final inspection turn countdown",
                target_device="cuda",
                target_model="Qwen3-8B",
                baseline_commit=base_sha,
                oracle_prompts=6,
                max_rounds=1,
            )
            csha = contract.sha256()[:12]
            grep_req = json.dumps({"action": "grep", "pattern": "pool_blocks"})
            b_ok = t_rlcr._builder_json(new_val=128, sha_token=csha)
            rev_ok = json.dumps({"verdict": "COMPLETE", "critique": "ok", "risk_flags": []})
            captured: list[dict] = []
            backend = LocalInfiniLMBackend(
                base_url="http://127.0.0.1:8120",
                transport=t_rlcr._mock_transport([grep_req, grep_req, grep_req, grep_req, b_ok, rev_ok], captured),
            )
            eng = RLCREngine(
                RLCRConfig(target_repo=repo, workspace_dir=ws, contract=contract),
                backend,
                baseline_profiler_fn=lambda: {"device": "cuda", "bottleneck": "vram", "peak_vram_mib": 34982.0, "load_s": 2.45},
                evaluator_fn=lambda r, rd, idx: t_rlcr._passing_outcome(),
                wiki_query_fn=lambda q: [],
            )
            summary = eng.run()
            self.assertEqual(summary.final_state, "PROMOTED")
            # 5th builder call (index 4) saw remaining_inspection_turns=0 FINAL TURN notice
            last_msg = json.loads(captured[4]["payload"]["messages"][-1]["content"])
            self.assertEqual(last_msg["remaining_inspection_turns"], 0)
            self.assertIn("FINAL TURN", last_msg["instruction"])

    def test_143_incremental_build_injects_python_and_pybind_include_paths(self):
        """run_incremental_build injects PYTHON_INCLUDE_DIR and CPLUS_INCLUDE_PATH into xmake env."""
        from unittest import mock

        captured_env: dict[str, str] = {}

        def fake_run(cmd, cwd=None, env=None, capture_output=True, text=True, timeout=None):
            if cmd[:2] == ["xmake", "build"]:
                captured_env.update(env or {})
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

        with tempfile.TemporaryDirectory() as td:
            repo = pathlib.Path(td) / "repo"
            (repo / "csrc" / "layers").mkdir(parents=True)
            (repo / "csrc" / "layers" / "lin.cpp").write_text("int f() { return 1; }\n", encoding="utf-8")
            with mock.patch("infinievo.rsibench.action_space.subprocess.run", side_effect=fake_run):
                res = run_incremental_build(repo, ["csrc/layers/lin.cpp"], deps_prefix=repo / "deps")
            self.assertTrue(res.ok)
            self.assertIn("PYTHON_INCLUDE_DIR", captured_env)
            self.assertIn("CPLUS_INCLUDE_PATH", captured_env)
            self.assertIn(captured_env["PYTHON_INCLUDE_DIR"], captured_env["CPLUS_INCLUDE_PATH"])
            self.assertIn("CPATH", captured_env)

    def test_144_routine_build_failure_downgrades_reviewer_block_to_reject_and_continues(self):
        """A routine C++ compile error (build_ok=False) downgrades BLOCK->REJECT so Round 2 still promotes."""
        from tests.test_v5_humanize_kda_rsibench import TestRLCRStateMachine, _init_temp_git_repo

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            repo = root / "target"
            base_sha = _init_temp_git_repo(repo)
            ws = root / "ws"
            t_rlcr = TestRLCRStateMachine()
            contract = create_plan_contract(
                run_id="block_downgrade",
                objective="Verify build failure does not abort campaign",
                target_device="cuda",
                target_model="Qwen3-8B",
                baseline_commit=base_sha,
                oracle_prompts=6,
                max_rounds=2,
            )
            csha = contract.sha256()[:12]
            b1 = t_rlcr._builder_json(new_val=256, sha_token=csha)
            rev_block = json.dumps({"verdict": "BLOCK", "critique": "Build failed.", "risk_flags": ["G-BUILD-01"]})
            b2 = t_rlcr._builder_json(new_val=128, sha_token=csha)
            rev_ok = json.dumps({"verdict": "COMPLETE", "critique": "Verified.", "risk_flags": []})
            captured: list[dict] = []
            backend = LocalInfiniLMBackend(
                base_url="http://127.0.0.1:8120",
                transport=t_rlcr._mock_transport([b1, rev_block, b2, rev_ok], captured),
            )
            calls = {"n": 0}

            def eval_fn(r, rd, idx):
                calls["n"] += 1
                if calls["n"] == 1:
                    return EvaluationOutcome(build_ok=False, build_detail="xmake compile error")
                return t_rlcr._passing_outcome()

            eng = RLCREngine(
                RLCRConfig(target_repo=repo, workspace_dir=ws, contract=contract),
                backend,
                baseline_profiler_fn=lambda: {"device": "cuda", "bottleneck": "vram", "peak_vram_mib": 34982.0, "load_s": 2.45},
                evaluator_fn=eval_fn,
                wiki_query_fn=lambda q: [],
            )
            summary = eng.run()
            self.assertEqual(summary.rounds_executed, 2)
            self.assertEqual(summary.final_state, "PROMOTED")
            self.assertEqual(len(summary.accepted_commits), 1)

    def test_145_comment_only_cpp_line_range_edit_triggers_noop_redirect_in_turn(self):
        """A comment-only C++ line_range edit is redirected in-turn before wasting a build/benchmark round."""
        from tests.test_v5_humanize_kda_rsibench import TestRLCRStateMachine, _init_temp_git_repo

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            repo = root / "target"
            _init_temp_git_repo(repo)
            (repo / "csrc" / "cache").mkdir(parents=True)
            (repo / "csrc" / "cache" / "kv_cache.cpp").write_text(
                "int alloc_blocks(int n) {\n  // allocate blocks\n  return n * 2;\n}\n",
                encoding="utf-8",
                newline="\n",
            )
            subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
            subprocess.run(
                ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "add kv_cache"],
                cwd=repo,
                check=True,
            )
            base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
            ws = root / "ws"
            t_rlcr = TestRLCRStateMachine()
            contract = create_plan_contract(
                run_id="comment_noop_guard",
                objective="Block comment-only kernel edits in-turn",
                target_device="cuda",
                target_model="Qwen3-8B",
                baseline_commit=base_sha,
                allowed_layers=("engine", "kernel"),
                oracle_prompts=6,
                max_rounds=1,
            )
            csha = contract.sha256()[:12]
            comment_only = json.dumps(
                {
                    "preflight": {
                        "contract_sha_ack": csha,
                        "target_device_ack": "cuda",
                        "allowed_layers_ack": ["engine", "kernel"],
                        "inspected_files": ["csrc/cache/kv_cache.cpp"],
                        "baseline_hotspot_ack": "vram peak_vram_mib=34660 on cuda",
                        "hypothesis": "Add a clarifying comment about block allocation",
                        "selected_layer": "kernel",
                        "wiki_cards_consulted": [],
                    },
                    "edits": [
                        {
                            "mode": "line_range",
                            "path": "csrc/cache/kv_cache.cpp",
                            "start_line": 2,
                            "end_line": 2,
                            "expected_anchor": "// allocate blocks",
                            "new_text": "  // updated comment only\n  // extra note",
                        }
                    ],
                }
            )
            real_edit = json.dumps(
                {
                    "preflight": {
                        "contract_sha_ack": csha,
                        "target_device_ack": "cuda",
                        "allowed_layers_ack": ["engine", "kernel"],
                        "inspected_files": ["csrc/cache/kv_cache.cpp"],
                        "baseline_hotspot_ack": "vram peak_vram_mib=34660 on cuda",
                        "hypothesis": "Halve KV block multiplier in C++ allocator to cut VRAM",
                        "selected_layer": "kernel",
                        "wiki_cards_consulted": [],
                    },
                    "edits": [
                        {
                            "mode": "line_range",
                            "path": "csrc/cache/kv_cache.cpp",
                            "start_line": 3,
                            "end_line": 3,
                            "expected_anchor": "return n * 2;",
                            "new_text": "  return n;",
                        }
                    ],
                }
            )
            rev_ok = json.dumps({"verdict": "COMPLETE", "critique": "ok", "risk_flags": []})
            captured: list[dict] = []
            backend = LocalInfiniLMBackend(
                base_url="http://127.0.0.1:8120",
                transport=t_rlcr._mock_transport([comment_only, real_edit, rev_ok], captured),
            )
            eng = RLCREngine(
                RLCRConfig(target_repo=repo, workspace_dir=ws, contract=contract),
                backend,
                baseline_profiler_fn=lambda: {"device": "cuda", "bottleneck": "vram", "peak_vram_mib": 34660.0, "load_s": 2.4},
                evaluator_fn=lambda r, rd, idx: t_rlcr._passing_outcome(),
                wiki_query_fn=lambda q: [],
            )
            summary = eng.run()
            self.assertEqual(summary.final_state, "PROMOTED")
            events = [json.loads(ln) for ln in (ws / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertTrue(any(e["kind"] == "builder_noop_edit_redirect" for e in events))
            self.assertIn("return n;", (repo / "csrc/cache/kv_cache.cpp").read_text(encoding="utf-8"))

    def test_146_zero_delta_diagnostic_and_untruncated_cache_repo_index(self):
        """Zero-delta rollback injects grep diagnostic into Round 2 critique; repo index exceeds 240 files incl. csrc/cache/."""
        from tests.test_v5_humanize_kda_rsibench import TestRLCRStateMachine, _init_temp_git_repo

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            repo = root / "target"
            _init_temp_git_repo(repo)
            (repo / "csrc" / "models" / "dummy").mkdir(parents=True)
            for i in range(260):
                (repo / "csrc" / "models" / "dummy" / f"m_{i:03d}.cpp").write_text("int x = 0;\n", encoding="utf-8")
            (repo / "csrc" / "cache").mkdir(parents=True)
            (repo / "csrc" / "cache" / "kv_cache.cpp").write_text("int k = 1;\n", encoding="utf-8")
            subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
            subprocess.run(
                ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "add files"],
                cwd=repo,
                check=True,
            )
            base_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
            ws = root / "ws"
            t_rlcr = TestRLCRStateMachine()
            contract = create_plan_contract(
                run_id="zero_delta_diag",
                objective="Verify zero-delta diagnostic and full repo index",
                target_device="cuda",
                target_model="Qwen3-8B",
                baseline_commit=base_sha,
                allowed_layers=("engine", "kernel", "build_runtime"),
                oracle_prompts=6,
                max_rounds=2,
            )
            csha = contract.sha256()[:12]
            b1 = t_rlcr._builder_json(new_val=256, sha_token=csha)
            rev_rej = json.dumps({"verdict": "REVISE", "critique": "G=1.001 M=1.000 insufficient.", "risk_flags": ["G-PERF-05"]})
            b2 = t_rlcr._builder_json(new_val=128, sha_token=csha)
            rev_ok = json.dumps({"verdict": "COMPLETE", "critique": "ok", "risk_flags": []})
            captured: list[dict] = []
            backend = LocalInfiniLMBackend(
                base_url="http://127.0.0.1:8120",
                transport=t_rlcr._mock_transport([b1, rev_rej, b2, rev_ok], captured),
            )
            calls = {"n": 0}

            def eval_fn(r, rd, idx):
                calls["n"] += 1
                out = t_rlcr._passing_outcome()
                if calls["n"] == 1:
                    out.gains = {"L": 1.001, "T": 1.001, "M": 1.000, "G": 1.001}
                return out

            eng = RLCREngine(
                RLCRConfig(target_repo=repo, workspace_dir=ws, contract=contract),
                backend,
                baseline_profiler_fn=lambda: {"device": "cuda", "bottleneck": "vram", "peak_vram_mib": 34660.0, "load_s": 2.4},
                evaluator_fn=eval_fn,
                wiki_query_fn=lambda q: [],
            )
            idx = eng._build_repo_index()
            self.assertGreater(len(idx), 240)
            self.assertIn("csrc/cache/kv_cache.cpp", idx)
            summary = eng.run()
            self.assertEqual(summary.final_state, "PROMOTED")
            r2_payload = json.loads(captured[2]["payload"]["messages"][1]["content"])
            self.assertIn("Zero-delta diagnostic", r2_payload["prior_reviewer_critique"])

    def test_147_live_v54_self_contained_all_9_diffs_and_oci_patch_verified(self):
        """Committed records/v54_live_pro6000 is 100% self-contained with all 9/9 evaluated diffs and exact OCI patch SHA-256."""
        import hashlib

        live = ROOT / "records" / "v54_live_pro6000"
        expected_diffs = ("round_01", "round_03", "round_04", "round_05", "round_06", "round_08", "round_10", "round_11", "round_12")
        for name in expected_diffs:
            fp = live / "diffs" / f"{name}.diff"
            self.assertTrue(fp.is_file() and fp.stat().st_size > 0, f"Missing self-contained diff: {fp}")
            self.assertTrue((live / "gates" / f"{name}_gates_24.json").is_file())
        self.assertIn("num_blocks: int = 128", (live / "diffs" / "round_03.diff").read_text(encoding="utf-8"))
        self.assertIn("num_blocks: int = 16", (live / "diffs" / "round_11.diff").read_text(encoding="utf-8"))
        self.assertIn("xmake.lua", (live / "diffs" / "round_05.diff").read_text(encoding="utf-8"))

        oci = json.loads((live / "oci_layer_manifest.json").read_text(encoding="utf-8"))
        cum_sha = hashlib.sha256((live / "cumulative.patch").read_bytes()).hexdigest()
        self.assertEqual(oci["annotations"]["io.infinievo.patch_sha256"], cum_sha)

    def test_148_acyclic_imports_any_module_standalone(self):
        """Every infinievo/ and skills/ module imports cleanly in a fresh interpreter (strict acyclic DAG)."""
        import os

        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(ROOT)
        modules = (
            "infinievo.rsibench.cleanroom",
            "infinievo.rsibench.pareto_archive",
            "infinievo.rsibench.action_space",
            "infinievo.humanize.contract",
            "infinievo.humanize.rlcr_loop",
            "infinievo.cli",
            "skills.infini_wiki.distill",
            "skills.edge_autotuner.conformance",
        )
        for mod in modules:
            proc = subprocess.run(
                [sys.executable, "-B", "-c", f"import {mod}"],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(proc.returncode, 0, f"Circular/broken standalone import for {mod}: {proc.stderr}")

    def test_149_cli_verify_ab_interleaved_and_sign_test(self):
        """run_interleaved_verify_ab alternates AB/BA order, computes exact sign tests, and CLI parser accepts script flags."""
        from infinievo.rsibench.cleanroom import run_interleaved_verify_ab

        parser = build_parser()
        args = parser.parse_args(
            [
                "verify-ab",
                "--baseline-repo", "/tmp/b",
                "--evolved-repo", "/tmp/e",
                "--deps-prefix", "/tmp/d",
                "--model-path", "/tmp/m",
                "--device", "cuda",
                "--dtype", "bfloat16",
                "--gpu-id", "0",
                "--max-cache-len", "2048",
                "--pairs", "8",
                "--repeats", "4",
                "--out-json", "/tmp/out.json",
            ]
        )
        self.assertEqual(args.pairs, 8)
        self.assertEqual(args.repeats, 4)

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            orders: list[tuple[int, str]] = []
            bm = {
                "load_s": 2.40, "ttft_short_ms": 13.0, "ttft_long_ms": 13.0,
                "tpot_short_ms": 12.9, "tpot_long_ms": 12.9, "prefill_long_tok_s": 305.0,
                "decode_short_tok_s": 77.5, "decode_long_tok_s": 77.5, "seq4_tok_s": 305.0,
                "peak_vram_mib": 34660.0, "peak_rss_mib": 4450.0, "steady_rss_mib": 1150.0,
            }
            em = dict(bm, peak_vram_mib=18532.0, decode_short_tok_s=78.6, decode_long_tok_s=78.6, seq4_tok_s=310.0)
            out_fp = root / "ab_out.json"
            res = run_interleaved_verify_ab(
                baseline_repo=root,
                evolved_repo=root,
                deps_prefix=root,
                model_path="Qwen3-8B",
                device="cpu",
                pairs=4,
                repeats=2,
                out_json=out_fp,
                probe_fn=lambda r, o, i, s: (orders.append((i, s)) or {"ok": True, "metrics": (bm if s == "baseline" else em)}),
            )
            self.assertEqual(
                orders,
                [(0, "baseline"), (0, "evolved"), (1, "evolved"), (1, "baseline"), (2, "baseline"), (2, "evolved"), (3, "evolved"), (3, "baseline")],
            )
            self.assertTrue(res["oracle_all_pass"])
            self.assertEqual(res["paired_sign_tests"]["G"]["wins"], 4)
            self.assertTrue(out_fp.is_file())

    def test_150_dashboard_multilayer_diffs_sha256_badge_and_tamper_alert(self):
        """render_dashboard.py showcases 3-layer compounding diffs, XML-valid SVGs, live SHA-256 badge, and tamper detection."""
        import re
        import shutil
        import xml.etree.ElementTree as ET
        from scripts.render_dashboard import build_dashboard_html

        doc = build_dashboard_html(ROOT, run_dir=ROOT / "records" / "v54_live_pro6000")
        low = doc.lower()
        self.assertNotIn("<script src=", low)
        self.assertNotIn("<link ", low)
        self.assertNotIn("https://", low)
        svgs = re.findall(r"<svg\b.*?</svg>", doc, flags=re.DOTALL)
        self.assertEqual(len(svgs), 3)
        for svg_txt in svgs:
            ET.fromstring(svg_txt)
        for token in (
            "InfiniEvoAgent v5.4",
            "SHA-256 CHAIN VERIFIED",
            "113 Events",
            "G = 1.1208",
            "HV = 0.053445",
            "3/3 Layers · 2 Promoted",
            "PROMOTED STEP R03 · 24/24 PASS",
            "PROMOTED STEP R11 · 24/24 PASS",
            "csrc/cache/kv_cache.cpp",
            "xmake.lua",
            "engine_config.py",
            "Dual-Vendor Clean-Room 8-Pair A/B Proof",
            "emp_v54_live_pro6000",
        ):
            self.assertIn(token, doc)

        # Verify 1-byte ledger tamper flips cryptographic badge RED
        with tempfile.TemporaryDirectory() as td:
            bad_dir = pathlib.Path(td) / "tampered_v54"
            shutil.copytree(ROOT / "records" / "v54_live_pro6000", bad_dir)
            evp = bad_dir / "events.jsonl"
            evp.write_text(evp.read_text(encoding="utf-8").replace("PROMOTED", "FORGED", 1), encoding="utf-8", newline="\n")
            bad_doc = build_dashboard_html(ROOT, run_dir=bad_dir)
            self.assertIn("SHA-256 CHAIN VERIFICATION FAILED", bad_doc)
            self.assertNotIn("SHA-256 CHAIN VERIFIED", bad_doc)

    def test_151_distill_multilayer_pareto_and_throughput(self):
        """distill_l3_card_from_run distills 3-layer coverage, exact 3D HV, and throughput without canned diffs."""
        from skills.infini_wiki.distill import distill_l3_card_from_run

        with tempfile.TemporaryDirectory() as td:
            res = distill_l3_card_from_run(ROOT / "records" / "v54_live_pro6000", td)
            self.assertTrue(res["ok"])
            self.assertEqual(res["verified_events"], 113)
            self.assertEqual(res["promoted_layers"], ["engine"])
            self.assertEqual(set(res["visited_layers"]), {"engine=4", "kernel=3", "build_runtime=2"})
            txt = pathlib.Path(res["card_path"]).read_text(encoding="utf-8")
            self.assertIn("hypervolume=0.053445", txt)
            self.assertIn("Batch-4", txt)
            self.assertNotIn("num_blocks: int = 16", txt)

    def test_152_compare_series_renders_layer_column_when_present(self):
        """render_compare_series includes RSIBench Layer column when series entries carry layer metadata."""
        from skills.profiler_report.report import render_compare_series

        rs = json.loads((ROOT / "records" / "v54_live_pro6000" / "run_summary.json").read_text(encoding="utf-8"))
        md = render_compare_series(rs["series_metrics"])
        self.assertIn("| Layer |", md)
        self.assertIn("`baseline`", md)
        self.assertIn("`engine`", md)
        self.assertIn("1.0845", md)
        self.assertIn("1.1208", md)

    def test_153_live_dashboard_html_verified_offline_zero_cdn(self):
        """Committed records/v54_live_pro6000/dashboard.html is zero-CDN, XML-valid, and showcases all 3 layers."""
        import re
        import xml.etree.ElementTree as ET

        dash = (ROOT / "records" / "v54_live_pro6000" / "dashboard.html").read_text(encoding="utf-8")
        low = dash.lower()
        self.assertNotIn("<script src=", low)
        self.assertNotIn("<link ", low)
        self.assertNotIn("https://", low)
        svgs = re.findall(r"<svg\b.*?</svg>", dash, flags=re.DOTALL)
        self.assertEqual(len(svgs), 3)
        for svg_txt in svgs:
            ET.fromstring(svg_txt)
        for tok in ("G = 1.1208", "HV = 0.053445", "SHA-256 CHAIN VERIFIED", "csrc/cache/kv_cache.cpp", "xmake.lua"):
            self.assertIn(tok, dash)

    def test_154_reproduce_cleanroom_script_invokes_registered_cli_subcommand(self):
        """scripts/reproduce_cleanroom_ab_and_edge.sh invokes registered `verify-ab` subcommand in infinievo CLI."""
        txt = (ROOT / "scripts" / "reproduce_cleanroom_ab_and_edge.sh").read_text(encoding="utf-8")
        self.assertIn("-m infinievo verify-ab", txt)
        parser = build_parser()
        # Confirm subcommand is genuinely registered in the unified CLI
        sub_actions = [a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict)]
        self.assertTrue(any("verify-ab" in a.choices for a in sub_actions))

    def test_155_verify_ab_and_rlcr_forward_gpu_dtype_cache_len_and_repeats(self):
        """verify-ab & run forward GPU pinning + dtype/max_cache_len/repeats overrides into deploy_and_verify.sh and fail closed on drift."""
        import contextlib
        import io
        from types import SimpleNamespace
        from unittest import mock
        from infinievo import cli as cli_mod
        from infinievo.rsibench.cleanroom import run_interleaved_verify_ab

        # 1. _run_edge_probe_metrics forwards vendor GPU env var + all 4 overrides
        seen_envs: list[dict[str, str]] = []

        def fake_subproc_run(cmd, env=None, capture_output=True, text=True, timeout=None):
            seen_envs.append(dict(env or {}))
            out_fp = pathlib.Path(cmd[cmd.index("--out-json") + 1])
            out_fp.parent.mkdir(parents=True, exist_ok=True)
            is_evo = "evolved" in cmd[cmd.index("--source-dir") + 1]
            rep = {
                "ok": True,
                "device": env.get("EDGE_DEVICE_OVERRIDE", "cuda"),
                "dtype": env.get("EDGE_DTYPE_OVERRIDE", "bfloat16"),
                "max_cache_len": int(env.get("EDGE_MAX_CACHE_LEN_OVERRIDE", "1024")),
                "inner_repeats": int(env.get("EDGE_REPEATS_OVERRIDE", "1")),
                "load_s": 2.38 if is_evo else 2.40,
                "peak_vram_polled_mib": 18532.0 if is_evo else 34660.0,
                "peak_rss_mib": 4450.0,
                "steady_rss_mib": 1150.0,
                "private_dirty_mib": 900.0,
                "results": [
                    {"prompt_idx": 0, "ttft_ms": 12.9, "tpot_ms": 12.7, "decode_tok_s": 78.6 if is_evo else 77.5, "token_ids": [1, 2, 3]},
                    {"prompt_idx": 1, "ttft_ms": 13.0, "tpot_ms": 12.8, "decode_tok_s": 78.5 if is_evo else 77.4, "token_ids": [4, 5, 6]},
                ],
                "batch4": {
                    "tok_s": 310.0 if is_evo else 305.0,
                    "token_ids_per_prompt": [[1, 2], [3, 4], [5, 6], [7, 8]],
                },
            }
            out_fp.write_text(json.dumps(rep), encoding="utf-8", newline="\n")
            return subprocess.CompletedProcess(cmd, 0, stdout="{}", stderr="")

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            for dev, gpu_id, env_key in (("cuda", 2, "CUDA_VISIBLE_DEVICES"), ("metax", 1, "MACA_VISIBLE_DEVICES"), ("ascend", 3, "ASCEND_RT_VISIBLE_DEVICES")):
                with mock.patch("infinievo.cli.subprocess.run", side_effect=fake_subproc_run):
                    cli_mod._run_edge_probe_metrics(
                        target_repo=root / "repo",
                        deps_prefix=root / "deps",
                        model_path="Qwen3-8B",
                        profile_env=ROOT / "edge" / "profiles" / "edge_c550_lowvram.env",
                        out_json=root / f"out_{dev}.json",
                        edge_script=ROOT / "edge" / "deploy_and_verify.sh",
                        device=dev,
                        gpu_id=gpu_id,
                        dtype="float16",
                        max_cache_len=2048,
                        repeats=4,
                    )
                last_env = seen_envs[-1]
                self.assertEqual(last_env[env_key], str(gpu_id))
                self.assertEqual(last_env["EDGE_DEVICE_OVERRIDE"], dev)
                self.assertEqual(last_env["EDGE_DTYPE_OVERRIDE"], "float16")
                self.assertEqual(last_env["EDGE_MAX_CACHE_LEN_OVERRIDE"], "2048")
                self.assertEqual(last_env["EDGE_REPEATS_OVERRIDE"], "4")

            # 2. End-to-end _cmd_verify_ab forwards all 4 flags into every AB/BA subprocess and matches JSON
            seen_envs.clear()
            base_dir = root / "baseline"
            evo_dir = root / "evolved"
            base_dir.mkdir()
            evo_dir.mkdir()
            ab_out = root / "ab_verification.json"
            args = build_parser().parse_args(
                [
                    "verify-ab",
                    "--baseline-repo", str(base_dir),
                    "--evolved-repo", str(evo_dir),
                    "--deps-prefix", str(root / "deps"),
                    "--model-path", "Qwen3-8B",
                    "--device", "metax",
                    "--dtype", "float16",
                    "--gpu-id", "1",
                    "--max-cache-len", "2048",
                    "--pairs", "2",
                    "--repeats", "4",
                    "--out-json", str(ab_out),
                ]
            )
            with (
                mock.patch("infinievo.rsibench.cleanroom.check_gpu_preflight_idle", return_value=(True, "idle")),
                mock.patch("infinievo.cli.subprocess.run", side_effect=fake_subproc_run),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = cli_mod._cmd_verify_ab(args)
            self.assertEqual(rc, 0)
            self.assertEqual(len(seen_envs), 4)
            for e in seen_envs:
                self.assertEqual(e["MACA_VISIBLE_DEVICES"], "1")
                self.assertEqual(e["EDGE_DEVICE_OVERRIDE"], "metax")
                self.assertEqual(e["EDGE_DTYPE_OVERRIDE"], "float16")
                self.assertEqual(e["EDGE_MAX_CACHE_LEN_OVERRIDE"], "2048")
                self.assertEqual(e["EDGE_REPEATS_OVERRIDE"], "4")
            ab_data = json.loads(ab_out.read_text(encoding="utf-8"))
            self.assertTrue(ab_data["oracle_all_pass"])
            self.assertEqual(ab_data["device"], "metax")
            self.assertEqual(ab_data["gpu_id"], 1)
            self.assertEqual(ab_data["dtype"], "float16")
            self.assertEqual(ab_data["max_cache_len"], 2048)
            self.assertEqual(ab_data["inner_repeats"], 4)

            # 3. Fail-closed guard catches silent config drift from a misbehaving probe
            with self.assertRaises(RuntimeError):
                run_interleaved_verify_ab(
                    baseline_repo=base_dir,
                    evolved_repo=evo_dir,
                    deps_prefix=root,
                    model_path="Qwen3-8B",
                    device="cpu",
                    dtype="float16",
                    max_cache_len=2048,
                    pairs=1,
                    repeats=4,
                    probe_fn=lambda r, o, i, s: {
                        "ok": True,
                        "device": "cpu",
                        "dtype": "bfloat16",
                        "max_cache_len": 1024,
                        "inner_repeats": 1,
                        "metrics": {"peak_rss_mib": 1000.0},
                    },
                )

            # 4. _cmd_run_rlcr forwards device & gpu_id in BOTH baseline_profiler and evaluator
            rlcr_calls: list[dict] = []

            def fake_probe(**kwargs):
                rlcr_calls.append(kwargs)
                return {
                    "ok": True,
                    "load_s": 2.4,
                    "peak_vram_polled_mib": 18532.0,
                    "peak_rss_mib": 4400.0,
                    "steady_rss_mib": 1100.0,
                    "private_dirty_mib": 900.0,
                    "results": [{"ttft_ms": 13.0, "tpot_ms": 12.8, "decode_tok_s": 78.0, "token_ids": [1, 2]}],
                    "batch4": {"tok_s": 308.0, "token_ids_per_prompt": [[1], [2], [3], [4]]},
                }

            class FakeEngine:
                def __init__(self, cfg, backend, *, baseline_profiler_fn, evaluator_fn, **kwargs):
                    self.cfg = cfg
                    self.baseline_profiler_fn = baseline_profiler_fn
                    self.evaluator_fn = evaluator_fn

                def run(self):
                    self.cfg.workspace_dir.mkdir(parents=True, exist_ok=True)
                    self.baseline_profiler_fn()
                    self.evaluator_fn(self.cfg.target_repo, self.cfg.workspace_dir, 1)
                    return SimpleNamespace(series_metrics=[], to_dict=lambda: {"ok": True})

            run_args = build_parser().parse_args(
                [
                    "run",
                    "--target-repo", str(base_dir),
                    "--deps-prefix", str(root / "deps"),
                    "--model-path", "Qwen3-8B",
                    "--edge-profile", str(ROOT / "edge" / "profiles" / "edge_cuda_pro6000_paged.env"),
                    "--output-dir", str(root / "rlcr_ws"),
                    "--device", "cuda",
                    "--gpu-id", "2",
                ]
            )
            with (
                mock.patch("infinievo.cli.subprocess.check_output", side_effect=["deadbeef", "deadbeef", " M python/infinilm/llm/llm.py\n", ""]),
                mock.patch("infinievo.cli.snapshot_native_binaries"),
                mock.patch("infinievo.cli.wait_for_gpu_quiet", return_value=(True, 0)),
                mock.patch("infinievo.cli.check_gpu_preflight_idle", return_value=(True, "idle")),
                mock.patch("infinievo.cli.run_incremental_build", return_value=SimpleNamespace(ok=True, detail="ok", ldd_has_torch=False)),
                mock.patch("infinievo.cli.verify_patch_roundtrip", return_value=(True, "ok")),
                mock.patch("infinievo.cli._run_edge_probe_metrics", side_effect=fake_probe),
                mock.patch("infinievo.cli.RLCREngine", FakeEngine),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc_run = cli_mod._cmd_run_rlcr(run_args)
            self.assertEqual(rc_run, 0)
            self.assertEqual(len(rlcr_calls), 2)
            for call_kw in rlcr_calls:
                self.assertEqual(call_kw["device"], "cuda")
                self.assertEqual(call_kw["gpu_id"], 2)

        # 5. deploy_and_verify.sh applies *_OVERRIDE hooks AFTER `source "$PROFILE"` and runs inner_repeats
        sh_txt = (ROOT / "edge" / "deploy_and_verify.sh").read_text(encoding="utf-8")
        src_pos = sh_txt.index('source "$PROFILE"')
        for hook in ("EDGE_DEVICE_OVERRIDE", "EDGE_DTYPE_OVERRIDE", "EDGE_MAX_CACHE_LEN_OVERRIDE", "EDGE_REPEATS_OVERRIDE"):
            self.assertGreater(sh_txt.index(hook), src_pos)
        for tok in ("range(inner_repeats)", "statistics.median(", '"inner_repeats": inner_repeats'):
            self.assertIn(tok, sh_txt)

    def test_156_dashboard_falsy_zero_gates_passed_not_coerced_to_23(self):
        """render_dashboard.py renders 0/24 (not 23/24) when an archive entry explicitly has gates_passed=0."""
        import shutil
        from scripts.render_dashboard import build_dashboard_html

        with tempfile.TemporaryDirectory() as td:
            sim_dir = pathlib.Path(td) / "zero_gates_v54"
            shutil.copytree(ROOT / "records" / "v54_live_pro6000", sim_dir)
            pa_fp = sim_dir / "pareto_archive.json"
            pa = json.loads(pa_fp.read_text(encoding="utf-8"))
            for ent in pa.get("entries") or []:
                if not ent.get("promoted"):
                    ent["gates_passed"] = 0
                    ent["gates_total"] = 24
            pa_fp.write_text(json.dumps(pa, indent=2), encoding="utf-8", newline="\n")
            html_doc = build_dashboard_html(ROOT, run_dir=sim_dir)
            self.assertIn("EVALUATED &amp; ROLLED BACK · 0/24", html_doc)
            self.assertNotIn("EVALUATED &amp; ROLLED BACK · 23/24", html_doc)

    def test_157_evaluator_waits_for_gpu_quiet_before_preflight_idle_and_forwards_observed_config(self):
        """_cmd_run_rlcr evaluator waits for GPU quiet BEFORE check_gpu_preflight_idle and passes observed_engine_config."""
        import contextlib
        import io
        from types import SimpleNamespace
        from unittest import mock
        from infinievo import cli as cli_mod

        call_order: list[str] = []
        captured_base_profile: dict = {}
        captured_outcome: dict = {}

        def fake_quiet(*args, **kwargs):
            call_order.append("wait_for_gpu_quiet")
            return True, 0

        def fake_idle(*args, **kwargs):
            call_order.append("check_gpu_preflight_idle")
            return True, "idle"

        def fake_probe(**kwargs):
            return {
                "ok": True,
                "load_s": 2.13,
                "peak_vram_polled_mib": 20836.0,
                "peak_rss_mib": 4450.0,
                "steady_rss_mib": 1150.0,
                "private_dirty_mib": 800.0,
                "observed_engine_config": {"enable_graph": False, "num_blocks": 128, "cache_type": "paged"},
                "results": [
                    {"prompt_idx": 0, "ttft_ms": 13.0, "tpot_ms": 12.7, "decode_tok_s": 78.5, "token_ids": [1, 2]},
                    {"prompt_idx": 1, "ttft_ms": 12.8, "tpot_ms": 12.7, "decode_tok_s": 78.6, "token_ids": [3, 4]},
                ],
                "batch4": {"tok_s": 309.6, "token_ids_per_prompt": [[1], [2], [3], [4]]},
            }

        class FakeEngine:
            def __init__(self, cfg, backend, *, baseline_profiler_fn, evaluator_fn, **kw):
                self.cfg = cfg
                self.baseline_profiler_fn = baseline_profiler_fn
                self.evaluator_fn = evaluator_fn

            def run(self):
                self.cfg.workspace_dir.mkdir(parents=True, exist_ok=True)
                captured_base_profile.update(self.baseline_profiler_fn())
                out = self.evaluator_fn(self.cfg.target_repo, self.cfg.workspace_dir, 1)
                captured_outcome["obs"] = dict(out.observed_engine_config)
                return SimpleNamespace(series_metrics=[], to_dict=lambda: {"ok": True})

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            repo = root / "repo"
            repo.mkdir()
            run_args = build_parser().parse_args(
                [
                    "run",
                    "--target-repo", str(repo),
                    "--deps-prefix", str(root / "deps"),
                    "--model-path", "Qwen3-8B",
                    "--edge-profile", str(ROOT / "edge" / "profiles" / "edge_cuda_pro6000_paged.env"),
                    "--output-dir", str(root / "ws"),
                    "--device", "cuda",
                    "--gpu-id", "0",
                ]
            )
            with (
                mock.patch("infinievo.cli.subprocess.check_output", side_effect=["deadbeef", "deadbeef", " M python/infinilm/llm/llm.py\n", ""]),
                mock.patch("infinievo.cli.snapshot_native_binaries"),
                mock.patch("infinievo.cli.wait_for_gpu_quiet", side_effect=fake_quiet),
                mock.patch("infinievo.cli.check_gpu_preflight_idle", side_effect=fake_idle),
                mock.patch("infinievo.cli.run_incremental_build", return_value=SimpleNamespace(ok=True, detail="ok", ldd_has_torch=False)),
                mock.patch("infinievo.cli.verify_patch_roundtrip", return_value=(True, "ok")),
                mock.patch("infinievo.cli._run_edge_probe_metrics", side_effect=fake_probe),
                mock.patch("infinievo.cli.RLCREngine", FakeEngine),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc = cli_mod._cmd_run_rlcr(run_args)
            self.assertEqual(rc, 0)
            # baseline_profiler calls wait_for_gpu_quiet; evaluator calls wait_for_gpu_quiet BEFORE check_gpu_preflight_idle
            self.assertEqual(call_order, ["wait_for_gpu_quiet", "wait_for_gpu_quiet", "check_gpu_preflight_idle"])
            self.assertEqual(captured_base_profile["observed_engine_config"]["num_blocks"], 128)
            self.assertEqual(captured_base_profile["bottleneck"], "decode")
            self.assertEqual(captured_outcome["obs"]["enable_graph"], False)

    def test_158_post_promotion_carries_observed_engine_config_and_flips_decode_bottleneck(self):
        """After round-1 promotion to <=23000 MiB, RLCREngine carries observed_engine_config and sets bottleneck='decode'."""
        from tests.test_v5_humanize_kda_rsibench import TestRLCRStateMachine, _init_temp_git_repo

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            repo = root / "target"
            base_sha = _init_temp_git_repo(repo)
            ws = root / "ws"
            t_rlcr = TestRLCRStateMachine()
            contract = create_plan_contract(
                run_id="obs_cfg_carry",
                objective="Carry observed_engine_config across compounding promotions",
                target_device="cuda",
                target_model="Qwen3-8B",
                baseline_commit=base_sha,
                allowed_layers=("engine", "kernel", "build_runtime"),
                oracle_prompts=6,
                max_rounds=2,
            )
            csha = contract.sha256()[:12]
            b1 = t_rlcr._builder_json(new_val=128, sha_token=csha)
            b2 = t_rlcr._builder_json(new_val=64, sha_token=csha).replace("pool_blocks: int = 512", "pool_blocks: int = 128")
            rev_ok = json.dumps({"verdict": "COMPLETE", "critique": "ok", "risk_flags": []})
            captured: list[dict] = []
            backend = LocalInfiniLMBackend(
                base_url="http://127.0.0.1:8120",
                transport=t_rlcr._mock_transport([b1, rev_ok, b2, rev_ok], captured),
            )
            calls = {"n": 0}

            def eval_fn(r, rd, idx):
                calls["n"] += 1
                out = t_rlcr._passing_outcome()
                out.candidate_metrics = {
                    "load_s": 2.14,
                    "tpot_short_ms": 12.73,
                    "decode_short_tok_s": 78.55,
                    "seq4_tok_s": 309.66,
                    "peak_vram_mib": 20836.0 if calls["n"] == 1 else 16804.0,
                }
                out.observed_engine_config = {"enable_graph": False, "num_blocks": 128 if calls["n"] == 1 else 16}
                return out

            eng = RLCREngine(
                RLCRConfig(target_repo=repo, workspace_dir=ws, contract=contract),
                backend,
                baseline_profiler_fn=lambda: {
                    "device": "cuda",
                    "bottleneck": "vram",
                    "peak_vram_mib": 34660.0,
                    "tpot_short_ms": 12.86,
                    "decode_short_tok_s": 77.79,
                    "load_s": 2.14,
                    "observed_engine_config": {"enable_graph": False, "num_blocks": 512},
                },
                evaluator_fn=eval_fn,
                wiki_query_fn=lambda q: [],
            )
            summary = eng.run()
            self.assertEqual(len(summary.accepted_commits), 2)
            r2_user = json.loads(captured[2]["payload"]["messages"][1]["content"])
            self.assertEqual(r2_user["baseline_profile"]["bottleneck"], "decode")
            self.assertEqual(r2_user["baseline_profile"]["observed_engine_config"], {"enable_graph": False, "num_blocks": 128})

    def test_159_live_v54_pro6000_compounding_evidence_and_5th_chain_verified(self):
        """Committed records/v54_live_pro6000 passes 113-event SHA-256 chain, frozen contract, 2-step compounding G=1.1208 & HV=0.053445."""
        from infinievo.humanize.contract import load_contract, verify_contract_integrity

        live = ROOT / "records" / "v54_live_pro6000"
        ok, count, head = verify_hash_chain(live / "events.jsonl")
        self.assertTrue(ok)
        self.assertEqual(count, 113)
        self.assertEqual(head, "fa2988dce866ede33cd9ef00b161130f9b27bd7e791052d8119d06eae88011af")

        plan = load_contract(live / "docs" / "plan.json")
        c_ok, _ = verify_contract_integrity(live, plan.sha256())
        self.assertTrue(c_ok)

        rs = json.loads((live / "run_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(rs["final_state"], "PROMOTED")
        self.assertEqual(rs["rounds_executed"], 12)
        self.assertEqual(rs["ledger_events"], 113)
        self.assertEqual(len(rs["accepted_commits"]), 2)
        v1 = rs["series_metrics"][1]
        v2 = rs["series_metrics"][2]
        self.assertAlmostEqual(v1["gains"]["G"], 1.0845, places=4)
        self.assertAlmostEqual(v1["metrics"]["peak_vram_mib"], 20836.0, places=1)
        self.assertAlmostEqual(v2["gains"]["G"], 1.1208, places=4)
        self.assertAlmostEqual(v2["gains"]["M"], 1.3841, places=4)
        self.assertAlmostEqual(v2["metrics"]["peak_vram_mib"], 16804.0, places=1)

        pa = json.loads((live / "pareto_archive.json").read_text(encoding="utf-8"))
        self.assertEqual(pa["layer_visits"], {"engine": 4, "kernel": 3, "build_runtime": 2})
        self.assertAlmostEqual(pa["hypervolume_proxy"], 0.053445, places=6)
        self.assertEqual(pa["frontier_ids"], ["round_11"])

        for rnum in ("03", "11"):
            g = json.loads((live / "gates" / f"round_{rnum}_gates_24.json").read_text(encoding="utf-8"))
            self.assertEqual(g["passed"], 24)
            self.assertEqual(g["total"], 24)
        self.assertIn("csrc/cache/kv_cache.cpp", (live / "diffs" / "round_04.diff").read_text(encoding="utf-8"))
        self.assertIn("csrc/layers/linear/base_linear.cpp", (live / "diffs" / "round_06.diff").read_text(encoding="utf-8"))
        self.assertIn("xmake.lua", (live / "diffs" / "round_12.diff").read_text(encoding="utf-8"))
        self.assertIn("num_blocks: int = 16", (live / "cumulative.patch").read_text(encoding="utf-8"))
        self.assertNotIn("libtorch", (live / "host_ldd.txt").read_text(encoding="utf-8").lower())

        conf = json.loads((live / "conformance" / "conformance_report.json").read_text(encoding="utf-8"))
        r11_24g = [r for r in conf["checks"] if r["profile"] == "nvidia_bf16_v54_r11_16blk" and r["tier"] == "24GB"][0]
        self.assertTrue(r11_24g["passed"])
        self.assertAlmostEqual(r11_24g["headroom_mib"], 6543.2, places=1)

    def test_160_v54_compounding_dashboard_conformance_and_multistep_diffs(self):
        """Committed records/v54_live_pro6000/dashboard.html matches render_dashboard.py, has 3 XML-valid SVGs, compounding diffs, run conformance, and tamper alert."""
        import re
        import shutil
        import xml.etree.ElementTree as ET
        from scripts.render_dashboard import build_dashboard_html

        live = ROOT / "records" / "v54_live_pro6000"
        rendered = build_dashboard_html(ROOT, run_dir=live)
        committed = (live / "dashboard.html").read_text(encoding="utf-8")
        self.assertEqual(committed, rendered)

        low = committed.lower()
        self.assertNotIn("<script src=", low)
        self.assertNotIn("<link ", low)
        self.assertNotIn("https://", low)
        svgs = re.findall(r"<svg\b.*?</svg>", committed, flags=re.DOTALL)
        self.assertEqual(len(svgs), 3)
        for svg_txt in svgs:
            ET.fromstring(svg_txt)
        for token in (
            "InfiniEvoAgent v5.4",
            "SHA-256 CHAIN VERIFIED",
            "113 Events",
            "G = 1.1208",
            "HV = 0.053445",
            "3/3 Layers · 2 Promoted",
            "CUMULATIVE PROMOTED (R03+R11) · 24/24 PASS",
            "PROMOTED STEP R03 · 24/24 PASS",
            "PROMOTED STEP R11 · 24/24 PASS",
            "nvidia_bf16_v54_r11_16blk",
            "+6543.2",
            "csrc/cache/kv_cache.cpp",
            "csrc/layers/linear/base_linear.cpp",
            "csrc/layers/quantization/w4_marlin_adapter.cpp",
            "EVALUATED &amp; ROLLED BACK · 12/24",
            "xmake.lua",
            "emp_v54_live_pro6000",
        ):
            self.assertIn(token, committed)

        # Verify 1-byte ledger tamper flips cryptographic badge RED on v5.4 dashboard
        with tempfile.TemporaryDirectory() as td:
            bad_dir = pathlib.Path(td) / "tampered_v54"
            shutil.copytree(live, bad_dir)
            evp = bad_dir / "events.jsonl"
            evp.write_text(evp.read_text(encoding="utf-8").replace("PROMOTED", "FORGED", 1), encoding="utf-8", newline="\n")
            bad_doc = build_dashboard_html(ROOT, run_dir=bad_dir)
            self.assertIn("SHA-256 CHAIN VERIFICATION FAILED", bad_doc)
            self.assertNotIn("SHA-256 CHAIN VERIFIED", bad_doc)

    def test_161_start_model_and_run_agent_scripts_portable_and_compliant(self):
        """Canonical entrypoint scripts are portable (zero hardcoded /data/contest paths) and multi-backend compliant."""
        start_txt = (ROOT / "scripts" / "start_model.sh").read_text(encoding="utf-8")
        for tok in (
            "nvidia-smi",
            "mx-smi",
            "GPU_ID",
            "CUDA_VISIBLE_DEVICES",
            "MACA_VISIBLE_DEVICES",
            "--awq",
            "--gptq",
            "REQUIRE_ZERO_TORCH",
            "127.0.0.1",
            "${WORKDIR:-$REPO_ROOT/.runtime}",
        ):
            self.assertIn(tok, start_txt)
        self.assertNotIn("/data/contest/t4-agent-p2", start_txt)

        agent_txt = (ROOT / "scripts" / "run_agent.sh").read_text(encoding="utf-8")
        for tok in (
            "--target-repo",
            "--deps-prefix",
            "--model-path",
            "--output-dir",
            "--device",
            "--gpu-id",
            "--edge-profile",
            "--rounds",
            "--layers",
            "--require-zero-torch",
            "--help",
            "-m infinievo run",
            "verify-chain",
            "INFINIEVO_LOCAL_ONLY=1",
        ):
            self.assertIn(tok, agent_txt)
        self.assertNotIn("/data/contest/t4-agent-p2", agent_txt)

        for rel in ("scripts/env.sh", "scripts/stop_model.sh", "scripts/reproduce_cleanroom_ab_and_edge.sh"):
            txt = (ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("/data/contest/t4-agent-p2", txt)

    def test_162_official_script_trio_records_readme_and_infer_edit_mode(self):
        """Official script trio + records/README.md exist, redundant PR doc/legacy script removed, and shared infer_edit_mode works."""
        from infinievo.edit import infer_edit_mode

        for rel in ("scripts/install.sh", "scripts/start_model.sh", "scripts/run_agent.sh", "records/README.md"):
            self.assertTrue((ROOT / rel).is_file(), f"Missing required file: {rel}")
        self.assertFalse((ROOT / "PR_DESCRIPTION.md").exists())
        self.assertFalse((ROOT / "scripts" / "run_rlcr_v5.sh").exists())

        readme_txt = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("Qwen3.8-27B", readme_txt)
        self.assertIn("scripts/run_agent.sh", readme_txt)
        self.assertNotIn("PR_DESCRIPTION.md", readme_txt)
        self.assertNotIn("run_rlcr_v5.sh", readme_txt)

        self.assertEqual(infer_edit_mode({"old_text": "a", "new_text": "b"}), "search_replace")
        self.assertEqual(infer_edit_mode({"start_line": 2, "end_line": 4, "new_text": "x"}), "line_range")
        self.assertEqual(infer_edit_mode({"patch": "@@ -1 +1 @@\n-a\n+b\n"}), "unified_diff")
        self.assertEqual(infer_edit_mode({"mode": "LINE_RANGE"}), "line_range")
        self.assertEqual(infer_edit_mode({"mode": "bogus", "patch": "@@"}, strict=False), "unified_diff")
        self.assertEqual(infer_edit_mode({"mode": "bogus", "patch": "@@"}, strict=True), "bogus")


if __name__ == "__main__":
    unittest.main()
