"""Unit & integration test suite for InfiniEvoAgent v5.1/v5.2 upgrades (tests 81-118).

Covers:
  - RSIBench-Infra 3D Pareto Archive, Exact 3D Hypervolume & UCB1 Selector (tests 81-88, 109-110)
  - InfiniWiki L3 Empirical Card Distillation & Tamper Refusal (tests 89-94, 112)
  - Multi-Device Edge VRAM Budget Conformance Suite 24GB/16GB/12GB (tests 95-100, 111, 114)
  - Interactive Self-Contained Offline HTML Evolution Dashboard (tests 101-104, 113)
  - Live 27B Multi-Layer Campaign Script, Version & Live v5.2 PRO 6000 Proof (tests 105-108, 115-118)
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import infinievo
from infinievo.humanize.ledger import EventLedger
from infinievo.rsibench.pareto_archive import ArchiveEntry, ParetoArchive, dominates
from scripts.render_dashboard import build_dashboard_html
from skills.edge_autotuner.autotuner import recommend_edge_dispatch, synthesize_edge_profiles
from skills.edge_autotuner.conformance import (
    EDGE_VRAM_TIERS_MIB,
    EdgeProfileSpec,
    default_repo_conformance_profiles,
    evaluate_edge_conformance,
    render_conformance_markdown,
)
from skills.infini_wiki.distill import distill_l3_card_from_run
from skills.infini_wiki.wiki_cli import InfiniWiki


class TestRSIBenchParetoArchive(unittest.TestCase):
    def _entry(self, eid: str, speedup: float, vram_eff: float, acc: float, g: float, *, layer: str = "engine", promoted: bool = True, rnd: int = 1, parent: str | None = "v0") -> ArchiveEntry:
        return ArchiveEntry(
            entry_id=eid, parent_id=parent, round_idx=rnd, commit_sha=f"sha_{eid}", layer=layer,
            speedup=speedup, vram_mib=20000.0, vram_efficiency=vram_eff, accuracy_score=acc,
            composite_g=g, gates_passed=24 if promoted else 23, promoted=promoted,
        )

    def test_81_pareto_dominance_3d_relation(self):
        a = self._entry("a", 1.10, 1.30, 1.0, 1.12)
        b = self._entry("b", 1.05, 1.20, 1.0, 1.08)
        c = self._entry("c", 1.20, 1.10, 1.0, 1.10)
        self.assertTrue(dominates(a, b))
        self.assertFalse(dominates(b, a))
        self.assertFalse(dominates(a, c))
        self.assertFalse(dominates(c, a))

    def test_82_frontier_excludes_dominated_and_unpromoted(self):
        arch = ParetoArchive()
        arch.add(self._entry("v0", 1.0, 1.0, 1.0, 1.0, rnd=0, parent=None))
        arch.add(self._entry("r1", 1.01, 1.25, 1.0, 1.08, rnd=1))
        arch.add(self._entry("r2_bad", 1.50, 1.50, 1.0, 1.50, rnd=2, promoted=False))
        arch.add(self._entry("r3", 1.02, 1.32, 1.0, 1.10, rnd=3))
        arch.add(self._entry("r4_fast", 1.25, 1.10, 1.0, 1.12, layer="kernel", rnd=4))
        front_ids = [e.entry_id for e in arch.pareto_frontier()]
        self.assertEqual(set(front_ids), {"r3", "r4_fast"})
        self.assertNotIn("r2_bad", front_ids)
        self.assertNotIn("v0", front_ids)

    def test_83_hypervolume_proxy_increases_monotonically(self):
        arch = ParetoArchive()
        arch.add(self._entry("v0", 1.0, 1.0, 1.0, 1.0, rnd=0, parent=None))
        hv0 = arch.hypervolume_proxy()
        arch.add(self._entry("r1", 1.02, 1.32, 1.0, 1.10, rnd=1))
        hv1 = arch.hypervolume_proxy()
        arch.add(self._entry("r2", 1.25, 1.15, 1.0, 1.15, layer="kernel", rnd=2))
        hv2 = arch.hypervolume_proxy()
        self.assertGreater(hv1, hv0)
        self.assertGreater(hv2, hv1)

    def test_84_ucb_layer_explores_unvisited_layers_first(self):
        arch = ParetoArchive(("engine", "kernel", "build_runtime"))
        self.assertEqual(arch.select_next_layer_ucb(), "engine")
        arch.add(self._entry("r1", 1.02, 1.25, 1.0, 1.08, layer="engine", rnd=1))
        self.assertEqual(arch.select_next_layer_ucb(), "kernel")
        arch.add(self._entry("r2", 1.15, 1.05, 1.0, 1.07, layer="kernel", rnd=2))
        self.assertEqual(arch.select_next_layer_ucb(), "build_runtime")

    def test_85_ucb_layer_exploits_highest_reward_after_exploration(self):
        arch = ParetoArchive(("engine", "kernel"))
        for i in range(1, 5):
            arch.add(self._entry(f"e{i}", 1.01, 1.02, 1.0, 1.01, layer="engine", rnd=i, promoted=False))
            arch.add(self._entry(f"k{i}", 1.30, 1.30, 1.0, 1.30, layer="kernel", rnd=i + 10, promoted=True))
        self.assertEqual(arch.select_next_layer_ucb(exploration_c=0.1), "kernel")

    def test_86_ucb_parent_selects_frontier_member(self):
        arch = ParetoArchive()
        arch.add(self._entry("v0", 1.0, 1.0, 1.0, 1.0, rnd=0, parent=None))
        arch.add(self._entry("r1", 1.05, 1.32, 1.0, 1.12, rnd=1))
        rec = arch.select_next_parent_and_layer()
        self.assertEqual(rec["recommended_parent_id"], "r1")
        self.assertEqual(rec["frontier_size"], 1)

    def test_87_pareto_archive_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            arch = ParetoArchive(("engine", "kernel"))
            arch.add(self._entry("v0", 1.0, 1.0, 1.0, 1.0, rnd=0, parent=None))
            arch.add(self._entry("r1", 1.02, 1.32, 1.0, 1.10, layer="engine", rnd=1))
            fp = arch.save(pathlib.Path(td) / "pareto_archive.json")
            reloaded = ParetoArchive.load(fp)
            self.assertEqual(reloaded.to_dict()["frontier_ids"], ["r1"])
            self.assertEqual(reloaded.layer_visits["engine"], 1)
            self.assertEqual(reloaded.hypervolume_proxy(), arch.hypervolume_proxy())

    def test_88_rlcr_engine_writes_pareto_archive_and_logs_ucb(self):
        from tests.test_v5_humanize_kda_rsibench import TestRLCRStateMachine

        with tempfile.TemporaryDirectory() as td:
            t_rlcr = TestRLCRStateMachine()
            rev_ok = json.dumps({"verdict": "COMPLETE", "critique": "Promoted.", "risk_flags": []})
            summary, _, ws, captured, _ = t_rlcr._run_loop(
                pathlib.Path(td), [t_rlcr._builder_json(), rev_ok], t_rlcr._passing_outcome()
            )
            self.assertEqual(summary.final_state, "PROMOTED")
            pa = ws / "pareto_archive.json"
            self.assertTrue(pa.is_file())
            data = json.loads(pa.read_text(encoding="utf-8"))
            self.assertEqual(data["promoted_count"], 2)  # baseline + round_01
            self.assertIn("pareto_ucb_guidance", json.dumps(captured[0]["payload"]))
            self.assertIn('"kind":"pareto_archive_updated"', (ws / "events.jsonl").read_text(encoding="utf-8"))


class TestInfiniWikiL3Distillation(unittest.TestCase):
    def test_89_distill_l3_from_verified_live_pro6000_run(self):
        with tempfile.TemporaryDirectory() as td:
            res = distill_l3_card_from_run(ROOT / "records" / "v54_live_pro6000", td)
            self.assertTrue(res["ok"])
            self.assertEqual(res["confidence"], "L3")
            self.assertEqual(res["verified_events"], 113)
            self.assertEqual(res["promoted_rounds"], 2)
            self.assertEqual(res["rolled_back_rounds"], 7)
            card_txt = pathlib.Path(res["card_path"]).read_text(encoding="utf-8")
            self.assertIn("confidence: L3", card_txt)
            self.assertIn("34660.0 MiB to 16804.0 MiB", card_txt)

    def test_90_distill_refuses_tampered_sha256_ledger(self):
        with tempfile.TemporaryDirectory() as td:
            src = ROOT / "records" / "v54_live_pro6000"
            bad_dir = pathlib.Path(td) / "tampered"
            shutil.copytree(src, bad_dir)
            evp = bad_dir / "events.jsonl"
            evp.write_text(evp.read_text(encoding="utf-8").replace("PROMOTED", "FORGED"), encoding="utf-8")
            with self.assertRaises(ValueError):
                distill_l3_card_from_run(bad_dir, pathlib.Path(td) / "out")

    def test_91_distill_refuses_unfinalized_ledger(self):
        with tempfile.TemporaryDirectory() as td:
            led = EventLedger(pathlib.Path(td) / "incomplete")
            led.append("stage1", ok=True)
            with self.assertRaises(ValueError):
                distill_l3_card_from_run(pathlib.Path(td) / "incomplete", pathlib.Path(td) / "out")

    def test_92_cli_wiki_distill_subprocess(self):
        with tempfile.TemporaryDirectory() as td:
            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONPATH"] = str(ROOT)
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "infinievo", "wiki", "distill", "--run-dir", str(ROOT / "records" / "v54_live_pro6000"), "--out-dir", td],
                env=env, capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = json.loads(proc.stdout)
            self.assertEqual(out["confidence"], "L3")

    def test_93_infini_wiki_supports_l3_search_and_validation(self):
        with tempfile.TemporaryDirectory() as td:
            cards_copy = pathlib.Path(td) / "cards"
            shutil.copytree(ROOT / "skills" / "infini_wiki" / "cards", cards_copy)
            distill_l3_card_from_run(ROOT / "records" / "v54_live_pro6000", cards_copy)
            wiki = InfiniWiki(cards_copy)
            ok, errs = wiki.validate()
            self.assertTrue(ok, errs)
            l3_hits = wiki.search("vram", confidence="L3")
            self.assertEqual(len(l3_hits), 1)
            self.assertEqual(l3_hits[0].confidence, "L3")

    def test_94_distilled_l3_card_contains_zero_canned_diffs_or_cloud_apis(self):
        with tempfile.TemporaryDirectory() as td:
            res = distill_l3_card_from_run(ROOT / "records" / "v54_live_pro6000", td)
            txt = pathlib.Path(res["card_path"]).read_text(encoding="utf-8")
            self.assertNotIn("num_blocks: int = 16", txt)
            self.assertNotIn("num_blocks: int = 64", txt)
            self.assertNotIn("diff --git", txt)
            self.assertNotIn("api.openai.com", txt)


class TestEdgeVramConformanceSuite(unittest.TestCase):
    def test_95_default_repo_profiles_across_24gb_16gb_12gb_tiers(self):
        rep = evaluate_edge_conformance(default_repo_conformance_profiles(ROOT))
        self.assertEqual(rep["total_checks"], 12)  # 4 profiles x 3 tiers
        ts = rep["tier_summary"]
        self.assertIn("nvidia_bf16_evolved_64blk", ts["24GB"]["passing_profiles"])
        self.assertNotIn("nvidia_bf16_baseline_512blk", ts["24GB"]["passing_profiles"])
        self.assertIn("nvidia_marlin_w4a16_evolved_64blk", ts["16GB"]["passing_profiles"])

    def test_96_12gb_tier_safety_margin_boundary(self):
        # 12GB = 12288 MiB, 5% margin => effective limit = 11673.6 MiB
        fit = EdgeProfileSpec("fit_12g", "cuda", "w4a16", "paged", 11500.0, 8192, 160.0, 600.0, True, True)
        over = EdgeProfileSpec("over_12g", "cuda", "w4a16", "paged", 11900.0, 8192, 160.0, 600.0, True, True)
        rep = evaluate_edge_conformance([fit, over], tiers={"12GB": EDGE_VRAM_TIERS_MIB["12GB"]}, safety_margin_pct=5.0)
        by_name = {c["profile"]: c for c in rep["checks"]}
        self.assertTrue(by_name["fit_12g"]["passed"])
        self.assertFalse(by_name["over_12g"]["passed"])

    def test_97_low_kv_capacity_fails_conformance(self):
        p = EdgeProfileSpec("tiny_kv", "cuda", "w4a16", "paged", 10000.0, 512, 160.0, 600.0, True, True)
        rep = evaluate_edge_conformance([p], tiers={"12GB": 12288}, min_kv_tokens=2048)
        self.assertFalse(rep["checks"][0]["kv_capacity_ok"])
        self.assertFalse(rep["checks"][0]["passed"])

    def test_98_parity_failure_blocks_conformance(self):
        p = EdgeProfileSpec("bad_parity", "cuda", "w4a16", "paged", 10000.0, 8192, 160.0, 600.0, False, True)
        rep = evaluate_edge_conformance([p], tiers={"12GB": 12288})
        self.assertFalse(rep["checks"][0]["passed"])

    def test_99_require_zero_torch_blocks_torch_linked_profile(self):
        p = EdgeProfileSpec("torch_linked", "metax", "bf16", "paged", 18208.0, 16384, 66.8, 247.3, True, False)
        rep = evaluate_edge_conformance([p], tiers={"24GB": 24576}, require_zero_torch=True)
        self.assertFalse(rep["checks"][0]["zero_torch_ok"])
        self.assertFalse(rep["checks"][0]["passed"])

    def test_100_autotuner_12gb_tier_and_conformance_cli(self):
        rec12 = recommend_edge_dispatch({"peak_vram_mib": 11200.0}, "cuda", 12288)
        self.assertEqual(rec12["dtype"], "w4a16")
        self.assertTrue(rec12["fits_budget"])
        with tempfile.TemporaryDirectory() as td:
            syn = synthesize_edge_profiles({"peak_vram_mib": 18532.0}, "cuda", pathlib.Path(td) / "syn")
            self.assertIn("cuda_12gb", syn["plans"])
            self.assertTrue((pathlib.Path(td) / "syn" / "edge_cuda_12gb.env").is_file())
            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONPATH"] = str(ROOT)
            out_c = pathlib.Path(td) / "conf"
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "infinievo", "autotune", "conformance", "--repo-root", str(ROOT), "--out-dir", str(out_c)],
                env=env, capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue((out_c / "conformance_report.json").is_file())
            self.assertIn("24GB / 16GB / 12GB", (out_c / "conformance_report.md").read_text(encoding="utf-8"))


class TestOfflineHtmlDashboard(unittest.TestCase):
    def test_101_dashboard_html_structure_and_inline_svg(self):
        doc = build_dashboard_html(ROOT)
        self.assertIn("<!DOCTYPE html>", doc)
        self.assertIn("<svg viewBox=", doc)
        self.assertIn("function filterGates(", doc)
        self.assertIn("24 Deterministic Mechanical Gates Explorer", doc)

    def test_102_dashboard_strictly_offline_zero_cdn_or_external_scripts(self):
        doc = build_dashboard_html(ROOT)
        low = doc.lower()
        self.assertNotIn("<script src=", low)
        self.assertNotIn("<link ", low)
        self.assertNotIn("https://", low)
        non_loopback_http = [
            m.group(0)
            for m in re.finditer(r"http://[^\s'\"<>)]+", low)
            if not m.group(0).startswith(("http://127.0.0.1", "http://localhost"))
        ]
        self.assertEqual(non_loopback_http, [])

    def test_103_dashboard_embeds_verified_metrics(self):
        doc = build_dashboard_html(ROOT)
        for val in ("1.1208", "16804", "1.0999", "1.0976", "13281", "52.58", "174.88", "24/24 Gates"):
            self.assertIn(val, doc)
        self.assertNotIn("0/24 Gates", doc)

    def test_104_dashboard_cli_subprocess_writes_file(self):
        with tempfile.TemporaryDirectory() as td:
            out_html = pathlib.Path(td) / "evolution_dashboard.html"
            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            proc = subprocess.run(
                [sys.executable, "-B", str(ROOT / "scripts" / "render_dashboard.py"), "--repo-root", str(ROOT), "--out", str(out_html)],
                env=env, capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out_html.is_file())
            self.assertGreater(out_html.stat().st_size, 8000)


class TestV51MultilayerCampaignScript(unittest.TestCase):
    def test_105_multilayer_script_exists_and_enforces_local_only(self):
        sp = ROOT / "scripts" / "run_multilayer_pro6000.sh"
        self.assertTrue(sp.is_file())
        txt = sp.read_text(encoding="utf-8")
        self.assertIn("INFINIEVO_LOCAL_ONLY=1", txt)
        self.assertIn("127.0.0.1", txt)
        self.assertIn("--require-zero-torch", txt)
        self.assertIn("unset HTTP_PROXY HTTPS_PROXY", txt)

    def test_106_multilayer_script_runs_full_stage3_pipeline(self):
        txt = (ROOT / "scripts" / "run_multilayer_pro6000.sh").read_text(encoding="utf-8")
        for token in ("verify-chain", "wiki distill", "autotune conformance", "build_oci_layer.sh", "render_dashboard.py"):
            self.assertIn(token, txt)

    def test_107_multilayer_script_zero_hardcoded_winning_diffs_or_cloud_urls(self):
        txt = (ROOT / "scripts" / "run_multilayer_pro6000.sh").read_text(encoding="utf-8")
        self.assertNotIn("num_blocks: int = 64", txt)
        self.assertNotIn("num_blocks: int = 16", txt)
        self.assertNotIn("api.openai.com", txt)
        self.assertNotIn("api.anthropic.com", txt)

    def test_108_package_version_is_5_4_0(self):
        self.assertEqual(infinievo.__version__, "5.4.0")
        self.assertIn('version = "5.4.0"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    def test_109_pareto_archive_compounding_rounds_cumulative_not_evicted(self):
        """Compounding promoted rounds store cumulative v0 gains so superior round 2 dominates round 1."""
        from infinievo.backend import LocalInfiniLMBackend
        from infinievo.humanize.contract import create_plan_contract
        from infinievo.humanize.rlcr_loop import EvaluationOutcome, RLCRConfig, RLCREngine
        from infinievo.rsibench.cleanroom import compute_composite_gains
        from tests.test_v5_humanize_kda_rsibench import TestRLCRStateMachine, _init_temp_git_repo

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            repo = root / "target"
            base_sha = _init_temp_git_repo(repo)
            ws = root / "ws"
            t_rlcr = TestRLCRStateMachine()
            contract = create_plan_contract(
                run_id="compound_test",
                objective="Compound KV memory optimization across rounds",
                target_device="cuda",
                target_model="Qwen3-8B",
                baseline_commit=base_sha,
                oracle_prompts=6,
                max_rounds=2,
                max_tokens_budget=50000,
            )
            m0 = {
                "load_s": 2.308, "ttft_short_ms": 13.03, "ttft_long_ms": 12.85,
                "tpot_short_ms": 12.92, "tpot_long_ms": 12.92, "prefill_long_tok_s": 306.0,
                "decode_short_tok_s": 77.38, "decode_long_tok_s": 77.38, "seq4_tok_s": 306.0,
                "peak_vram_mib": 34660.0, "peak_rss_mib": 4453.3, "steady_rss_mib": 1150.2,
                "device": "cuda", "bottleneck": "vram",
            }
            m1 = dict(m0, peak_vram_mib=20836.0, decode_short_tok_s=78.38, decode_long_tok_s=78.54, seq4_tok_s=309.05, tpot_short_ms=12.76, tpot_long_ms=12.73)
            m2 = dict(m0, peak_vram_mib=18532.0, decode_short_tok_s=78.70, decode_long_tok_s=78.58, seq4_tok_s=309.20, tpot_short_ms=12.71, tpot_long_ms=12.73)
            csha = contract.sha256()[:12]
            b1 = t_rlcr._builder_json(new_val=128, sha_token=csha)
            b2 = t_rlcr._builder_json(new_val=64, sha_token=csha).replace("pool_blocks: int = 512", "pool_blocks: int = 128")
            rev_ok = json.dumps({"verdict": "COMPLETE", "critique": "Verified 24/24 gates.", "risk_flags": []})
            captured: list[dict] = []
            backend = LocalInfiniLMBackend(
                base_url="http://127.0.0.1:8120",
                transport=t_rlcr._mock_transport([b1, rev_ok, b2, rev_ok], captured),
            )
            calls = {"n": 0}

            def eval_fn(r, rd, idx):
                calls["n"] += 1
                cand = m1 if calls["n"] == 1 else m2
                parent = m0 if calls["n"] == 1 else m1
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
            self.assertEqual(len(summary.accepted_commits), 2)
            pa = ParetoArchive.load(ws / "pareto_archive.json")
            self.assertEqual([e.entry_id for e in pa.pareto_frontier()], ["round_02"])
            r2 = [e for e in pa.entries if e.entry_id == "round_02"][0]
            self.assertGreater(r2.composite_g, 1.10)
            self.assertGreater(r2.vram_efficiency, 1.30)
            inc1 = compute_composite_gains(m0, m1, device="cuda")["G"] - 1.0
            inc2 = compute_composite_gains(m1, m2, device="cuda")["G"] - 1.0
            self.assertAlmostEqual(pa.layer_rewards["engine"], inc1 + inc2, places=3)

    def test_110_pareto_exact_3d_hypervolume_and_nan_rejection(self):
        arch = ParetoArchive(("engine",))
        arch.add(ArchiveEntry("a", None, 1, "s1", "engine", 1.2, 18000.0, 1.5, 0.5, 1.10, 24, promoted=True))
        hv1 = arch.hypervolume_proxy((0.9, 0.9, 0.0))
        self.assertAlmostEqual(hv1, 0.09, places=6)
        arch.add(ArchiveEntry("b", None, 2, "s2", "engine", 1.2, 22000.0, 1.1, 1.0, 1.10, 24, promoted=True))
        hv2 = arch.hypervolume_proxy((0.9, 0.9, 0.0))
        self.assertAlmostEqual(hv2, 0.12, places=6)
        arch.add(ArchiveEntry("nan_bad", None, 3, "s3", "engine", float("nan"), 10000.0, 2.0, 1.0, float("nan"), 24, promoted=True))
        self.assertNotIn("nan_bad", [e.entry_id for e in arch.pareto_frontier()])
        self.assertAlmostEqual(arch.hypervolume_proxy((0.9, 0.9, 0.0)), 0.12, places=6)

    def test_111_autotuner_direct_module_conformance_cli(self):
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(ROOT)
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "skills.edge_autotuner.autotuner", "conformance", "--repo-root", str(ROOT)],
            env=env, capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["total_checks"], 12)

    def test_112_distill_device_mapping_vram_increase_and_actual_failed_gate(self):
        with tempfile.TemporaryDirectory() as td:
            rdir = pathlib.Path(td) / "ascend_run"
            rdir.mkdir()
            led = EventLedger(rdir)
            led.append("stage1_contract_frozen", run_id="ascend\nrun_1", target_device="ascend")
            led.append("gates_24_evaluated", round=1, failed_gates=["G-BUILD-01"])
            led.append("round_rolled_back", round=1, verdict="REVISE", critique="Compile error in kernel")
            led.append("round_promoted", round=2, gains={"G": 1.05})
            led.finalize(run_id="ascend_run_1", final_state="PROMOTED", accepted_commits=["abc"], total_tokens=100)
            (rdir / "run_summary.json").write_text(json.dumps({
                "series_metrics": [
                    {"version": "v0", "metrics": {"peak_vram_mib": 18000.0}, "gains": {"G": 1.0}},
                    {"version": "v1", "metrics": {"peak_vram_mib": 18270.0}, "gains": {"G": 1.05}},
                ]
            }), encoding="utf-8", newline="\n")
            res = distill_l3_card_from_run(rdir, pathlib.Path(td) / "out")
            self.assertIn("hw_ascend_910_9382", res["related_cards"])
            txt = pathlib.Path(res["card_path"]).read_text(encoding="utf-8")
            self.assertNotIn("--", txt.split("---", 2)[2])
            self.assertIn("increased from 18000.0 MiB to 18270.0 MiB (+1.50%)", txt)
            self.assertIn("G-BUILD-01", txt)
            self.assertNotIn("G-PERF-05", txt)
            # CLI clean JSON rc=2 on tampered run
            (rdir / "events.jsonl").write_text("tampered\n", encoding="utf-8", newline="\n")
            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONPATH"] = str(ROOT)
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "skills.infini_wiki.wiki_cli", "distill", "--run-dir", str(rdir), "--out-dir", str(pathlib.Path(td) / "bad_out")],
                env=env, capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertFalse(json.loads(proc.stdout)["ok"])

    def test_113_dashboard_dynamic_run_dir_no_hardcoded_kpis(self):
        with tempfile.TemporaryDirectory() as td:
            rdir = pathlib.Path(td) / "custom_run"
            (rdir / "gates").mkdir(parents=True)
            (rdir / "run_summary.json").write_text(json.dumps({
                "run_id": "custom_a100_run",
                "ledger_events": 19,
                "final_state": "PROMOTED",
                "series_metrics": [
                    {"version": "v0", "metrics": {"peak_vram_mib": 24000.0}, "gains": {"G": 1.0}},
                    {"version": "v1", "metrics": {"peak_vram_mib": 14400.0}, "gains": {"G": 1.2345}},
                ],
            }), encoding="utf-8", newline="\n")
            (rdir / "gates" / "round_01_gates_24.json").write_text(json.dumps({
                "all_passed": True, "passed": 24, "total": 24,
                "gates": [{"gate_id": "G-PERF-05", "category": "G-PERF", "name": "gain", "passed": True, "detail": "G=1.2345"}],
            }), encoding="utf-8", newline="\n")
            doc = build_dashboard_html(ROOT, run_dir=rdir)
            self.assertIn("G = 1.2345", doc)
            self.assertIn("24/24 Gates", doc)
            self.assertIn("19 Chained SHA-256 Events", doc)
            self.assertIn("All (1)", doc)
            self.assertNotIn("G = 1.1063", doc)

    def test_114_conformance_clamped_margin_and_nonpositive_or_nan_vram_rejected(self):
        bad_zero = EdgeProfileSpec("zero_gpu", "cuda", "bf16", "paged", 0.0, 8192, 50.0, 150.0, True, True)
        bad_nan = EdgeProfileSpec("nan_gpu", "cuda", "bf16", "paged", float("nan"), 8192, 50.0, 150.0, True, True)
        ok_cpu = EdgeProfileSpec("ok_cpu", "cpu", "fp32", "static", 0.0, 4096, 12.0, 20.0, True, True)
        rep = evaluate_edge_conformance([bad_zero, bad_nan, ok_cpu], tiers={"12GB": 12288}, safety_margin_pct=99.0)
        self.assertEqual(rep["safety_margin_pct"], 40.0)
        by_prof = {c["profile"]: c for c in rep["checks"]}
        self.assertFalse(by_prof["zero_gpu"]["passed"])
        self.assertFalse(by_prof["nan_gpu"]["passed"])
        self.assertTrue(by_prof["ok_cpu"]["passed"])

    def test_115_v54_live_pro6000_chain_and_pareto_archive_verified(self):
        from infinievo.humanize.ledger import verify_hash_chain

        rdir = ROOT / "records" / "v54_live_pro6000"
        ok, n_ev, head = verify_hash_chain(rdir)
        self.assertTrue(ok)
        self.assertEqual(n_ev, 113)
        self.assertTrue(head.startswith("fa2988dce866"))
        pa = ParetoArchive.load(rdir / "pareto_archive.json")
        self.assertEqual([e.entry_id for e in pa.pareto_frontier()], ["round_11"])
        self.assertAlmostEqual(pa.hypervolume_proxy(), 0.053445, places=6)
        self.assertEqual(pa.select_next_layer_ucb(), "build_runtime")
        ldd_txt = (rdir / "host_ldd.txt").read_text(encoding="utf-8").lower()
        self.assertNotIn("libtorch", ldd_txt)
        self.assertNotIn("libc10", ldd_txt)

    def test_116_v54_live_distilled_l3_card_validates_with_base_wiki(self):
        from skills.infini_wiki.wiki_cli import WikiCard, _parse_frontmatter

        card_fp = ROOT / "records" / "v54_live_pro6000" / "distilled_wiki" / "emp_v54_live_pro6000.md"
        txt = card_fp.read_text(encoding="utf-8")
        meta, body = _parse_frontmatter(txt, card_fp)
        wiki = InfiniWiki(ROOT / "skills" / "infini_wiki" / "cards")
        wiki.cards[meta["id"]] = WikiCard(
            id=str(meta["id"]), title=str(meta["title"]), category=str(meta["category"]),
            confidence=str(meta["confidence"]), hardware=tuple(meta["hardware"]),
            metrics=tuple(meta["metrics"]), related_cards=tuple(meta["related_cards"]),
            source=str(meta["source"]), body=body, path=card_fp,
        )
        ok, errs = wiki.validate()
        self.assertTrue(ok, errs)
        self.assertEqual(meta["confidence"], "L3")

    def test_117_v54_live_conformance_oci_and_dashboard_verified(self):
        rdir = ROOT / "records" / "v54_live_pro6000"
        conf = json.loads((rdir / "conformance" / "conformance_report.json").read_text(encoding="utf-8"))
        self.assertEqual(conf["total_checks"], 12)
        oci = json.loads((rdir / "oci_layer_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(oci["layers"][0]["size"], 40960)
        self.assertTrue(str(oci["layers"][0]["digest"]).startswith("sha256:eb5164c2"))
        dash = (rdir / "dashboard.html").read_text(encoding="utf-8")
        self.assertIn("G = 1.1208", dash)
        self.assertIn("24/24 Gates", dash)
        self.assertIn("<svg viewBox=", dash)
        self.assertNotIn("<script src=", dash.lower())

    def test_118_multilayer_script_uses_canonical_infinilm_server_flags(self):
        txt = (ROOT / "scripts" / "run_multilayer_pro6000.sh").read_text(encoding="utf-8")
        for flag in ("--model ", "--device nvidia", "--attn flash-attn", "--awq", "CUDA_VISIBLE_DEVICES="):
            self.assertIn(flag, txt)


if __name__ == "__main__":
    unittest.main()
