import csv
import importlib.util
import json
import sys
import tomllib
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import evaluate
import recipe as discovery
from build_dashboard import render_dashboard
from check_modifications import check_modifications
from evaluate import aggregate_workspace, check_feasibility
from recipe import build_recipe, build_run_argv, build_train_argv, render_recipe_toml, run, validate_recipe

ROOT = Path(__file__).resolve().parent.parent


CORE = ROOT.parent / "moss-thin-core"
SPEC = {"model_dir": "model", "cache_dirs": ["low", "high"], "gold_grid_path": "grid.json"}
CONTROL = dict(style_similarity_pct=75, skipped=0, valid_updates=10, dropped_keys=0,
               artifact_check_passed=True, visual_checks_passed=True, verdict="PASS")
LEGACY = dict(steps=1400, rank=32, alpha=32.0, stream="bf16", adapter_dtype="fp32",
              attn_backend="cudnn", blocks_to_swap=32, compile=True, activation_budget=0.25,
              qkv_mode="fused", optimizer="adamw", sigma_mode="shift5", use_gold_grid=True,
              lr=1e-4, eps=1e-6, weight_decay=0.01, grad_accum=1, max_grad_norm=1.0,
              caption_dropout_rate=0.0, save_every=200, save_dtype="bf16", seed=42)


class DiscoveryHarnessTest(unittest.TestCase):
    def test_ast_guard_allows_only_build_recipe_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "recipe.py"
            src = (ROOT / "recipe.py").read_text(encoding="utf-8")
            edited = src.replace('"factor": 8,', '"factor": 4,')
            self.assertNotEqual(src, edited)
            cand.write_text(edited, encoding="utf-8")
            self.assertTrue(check_modifications(cand, ROOT / "recipe.py"))
            cand.write_text(src.replace("    n_plates =", "    break\n    n_plates ="), encoding="utf-8")
            self.assertFalse(check_modifications(cand, ROOT / "recipe.py"))

            tampered = Path(tmp) / "tampered.py"
            tampered.write_text(src.replace("steps must be >= 200", "steps >= 1"), encoding="utf-8")
            self.assertFalse(check_modifications(tampered, ROOT / "recipe.py"))

    def test_baseline_recipe_scales_steps_and_validates(self):
        r69 = build_recipe({"n_plates": 69}, {"vram_gib": 16})
        r87 = build_recipe({"n_plates": 87}, {"vram_gib": 16})
        self.assertEqual(r69["steps"], 1400)
        self.assertEqual(r87["steps"], 1800)
        self.assertEqual(validate_recipe(r69), [])
        for gib, blocks in ((16, 38), (8, 40), (128, 0)):
            auto = build_recipe({}, {"vram_gib": gib})
            self.assertEqual(auto["hw"], "auto")
            self.assertNotIn("blocks_to_swap", auto)
            pinned = build_recipe({}, {"blocks_to_swap": blocks})
            self.assertEqual(pinned["blocks_to_swap"], blocks)
            argv = build_run_argv(pinned, SPEC, "out", "recipe.toml")
            self.assertEqual(argv[argv.index("--blocks_to_swap") + 1], str(blocks))
        self.assertIsNone(build_train_argv(r87, SPEC, "out"))
        self.assertEqual(tomllib.loads(render_recipe_toml(r69)), r69)

    def test_legacy_lora(self):
        self.assertEqual(validate_recipe(LEGACY), [])
        argv = build_train_argv(LEGACY, SPEC, "out")
        self.assertIn("--adapter_dtype", argv)
        self.assertIn("fp32", argv)
        self.assertIn("--gold_grid", argv)
        config = tomllib.loads(render_recipe_toml(LEGACY | {"name": "old"}))
        self.assertEqual(config["adapter"], "lora")
        self.assertEqual(config["sigma_lineage"], "core")
        self.assertFalse({"name", "use_gold_grid", "caption_dropout_rate"} & config.keys())

    def test_invalid_recipe_rejected(self):
        for overrides in (
            dict(grad_checkpointing=True, compile=True), dict(grad_checkpointing=True, selective_olse=True),
            dict(adapter="other"), dict(factor=0), dict(factor=True), dict(hw="small"),
            dict(optimizer="loraplus"), dict(sigma_mode="tln"), dict(save_every=-1),
            dict(gb10_fast="fast4", blocks_to_swap=38), dict(sdpa_backend="cudnn"), dict(view_schedule="unknown"),
            dict(base_qunat="fp8"), dict(sigma_sampling="stratified10", sigma_mode="shift2"),
            dict(compute_profile="bf16_exact", base_quant="fp8"), dict(blocks_to_swap=42),
            dict(blocks_to_swap=43), dict(fp8_skip_blocks=""), dict(base_quant="fp8", fp8_skip_blocks=""),
            dict(base_quant="fp8", fp8_skip_blocks="0,42"),
            dict(discovery="not a mapping"),
        ):
            with self.subTest(overrides=overrides):
                bad = build_recipe({}, {}) | overrides
                self.assertTrue(validate_recipe(bad))
                with self.assertRaises(ValueError):
                    render_recipe_toml(bad)

    def test_views_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            inst = Path(tmp) / "artist.json"
            spec = SPEC | dict(views_dir="two views", view_schedule="full80_core20")
            inst.write_text(json.dumps(spec))
            with patch.object(discovery, "validate_training_recipe", wraps=discovery.validate_training_recipe) as validate:
                plan = run(str(inst), tmp)
            validate.assert_called_once()
            self.assertEqual(plan, json.loads((Path(tmp) / "recipe_plan.json").read_text()))
            config = tomllib.loads(Path(plan["recipe_toml_path"]).read_text())
            self.assertEqual(config["view_schedule"], spec["view_schedule"])
            self.assertEqual(config["views_dir"], spec["views_dir"])
            self.assertIsNone(plan["train_argv"])
            self.assertEqual(plan["run_argv"], [
                "--config", str(Path(tmp) / "recipe.toml"), "--dit", "model", "--cache", "low,high",
                "--out", tmp, "--name", "moss_lokr", "--views_dir", "two views",
            ])

    def test_instance_options_are_not_silently_dropped(self):
        annotations = {"label": "synthetic"}
        instance = SPEC | dict(base_quant="fp8", sigma_sampling="stratified10", discovery=annotations)
        recipe = build_recipe(instance, {})
        self.assertEqual(recipe["discovery"], annotations)
        config = tomllib.loads(render_recipe_toml(recipe))
        self.assertNotIn("discovery", config)
        self.assertEqual((config["base_quant"], config["sigma_sampling"]), ("fp8", "stratified10"))
        with self.assertRaisesRegex(ValueError, "unknown training key: sigma_samplng"):
            render_recipe_toml(build_recipe(instance | {"sigma_samplng": "uniform"}, {}))

    @unittest.skipUnless(
        CORE.is_dir() and importlib.util.find_spec("torch") is not None,
        "requires sibling moss-thin-core and torch",
    )
    def test_core_contract(self):
        with patch.object(sys, "path", [str(CORE), *sys.path]):
            from moss_core.recipe import parse_args
            from moss_core.train import parse_args as parse_train

        self.assertEqual(parse_train(build_train_argv(LEGACY, SPEC, "out")).gold_grid, "grid.json")
        cpu = dict(steps=200, device="cpu")
        args = parse_train(build_train_argv(cpu, SPEC, "out"))
        self.assertEqual((args.device, args.attn_backend, args.blocks_to_swap), ("cpu", "sdpa", 0))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "recipe.toml"
            for adapter in ("lokr", "lora"):
                spec = SPEC | dict(adapter=adapter, views_dir="views")
                recipe = build_recipe(spec, {}) | dict(name="synthetic", selective_olse=True)
                path.write_text(render_recipe_toml(recipe))
                config = tomllib.loads(path.read_text())
                self.assertNotIn("name", config)
                args = parse_args(build_run_argv(recipe, spec, tmp, path))
                self.assertEqual((args.adapter, args.hw, args.name), (adapter, "auto", "synthetic"))
                self.assertEqual(args.view_schedule, "full70_core20_anchor10")
                self.assertEqual(args.views_dir, "views")
                self.assertEqual(args.resume, "auto")
                self.assertTrue(args.selective_olse)
                self.assertEqual(args.ema_start_step, 200 if adapter == "lokr" else 0)
                if adapter == "lora":
                    self.assertEqual(parse_train(build_train_argv(recipe, spec, tmp)).rank, 32)

            for gib, blocks in ((16, 38), (8, 40), (128, 0)):
                recipe = build_recipe({"n_plates": 69}, {"vram_gib": gib})
                path.write_text(render_recipe_toml(recipe))
                args = parse_args([*build_run_argv(recipe, SPEC, tmp, path), "--plan-vram", f"120:{gib}:windows"])
                self.assertEqual(args.blocks_to_swap, blocks)
            recipe = build_recipe(dict(base_quant="fp8", sigma_sampling="stratified10"), {})
            path.write_text(render_recipe_toml(recipe | {"discovery": {"label": "synthetic"}}))
            self.assertEqual(tomllib.loads(path.read_text()), recipe)
            args = parse_args([*build_run_argv(recipe, SPEC, tmp, path), "--plan-vram", "120:16:windows"])
            self.assertEqual((args.base_quant, args.sigma_sampling), ("fp8", "stratified10"))

    def test_compute_profile_round_trip(self):
        self.assertEqual(tomllib.loads(render_recipe_toml(dict(device="cpu", steps=200)))["device"], "cpu")
        cpu = build_train_argv(dict(device="cpu", steps=200), SPEC, "out")
        self.assertEqual(cpu[cpu.index("--device") + 1], "cpu")
        for name in ("bf16_exact", "fp8_balanced", "blackwell_fast"):
            r = build_recipe({"adapter": "lora"}, {"compute_profile": name})
            self.assertEqual(tomllib.loads(render_recipe_toml(r))["compute_profile"], name)
            argv = build_run_argv(r, SPEC, "out", "recipe.toml")
            self.assertFalse({"--gb10_fast", "--attn_backend", "--sdpa_backend"} & set(argv))
            self.assertIsNone(build_train_argv(r, SPEC, "out"))
            self.assertTrue(validate_recipe(r | {"gb10_fast": "off"}))
        self.assertTrue(validate_recipe(r | {"compute_profile": "invalid"}))

    def test_hardware_overrides(self):
        recipe = build_recipe({}, {"vram_gib": 128}) | dict(gb10_fast="fast5", sdpa_backend="cudnn")
        argv = build_run_argv(recipe, SPEC, "out", "recipe.toml")
        self.assertEqual(argv[argv.index("--gb10_fast") + 1], "fast5")
        self.assertIn("--no-compile", argv)
        self.assertIn("--no-selective_olse", argv)
        self.assertEqual(tomllib.loads(render_recipe_toml(recipe)), recipe)

    def test_memory_limits(self):
        self.assertTrue(check_feasibility(dict(dxgi_local_mib=15000, max_dxgi_local_mib=16000)).feasible)
        self.assertFalse(check_feasibility(dict(dxgi_local_mib=8001, max_dxgi_local_mib=8000)).feasible)
        self.assertFalse(check_feasibility(dict(dxgi_nonlocal_mib=513)).feasible)
        self.assertFalse(check_feasibility(dict(peak_vram_mib=13000)).feasible)
        self.assertFalse(check_feasibility(dict(peak_vram_mib=8100, max_vram_mib=8000)).feasible)
        self.assertFalse(check_feasibility(dict(max_vram_mib=8000)).feasible)

    def test_failed_and_incomplete_experiments_are_never_ranked(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            cases = {
                "synthetic-failed": dict(verdict="FAIL", skipped=2, style_similarity_pct=99),
                "synthetic-control": CONTROL | dict(is_baseline=True),
                "explicit-failure": CONTROL | dict(verdict="FAIL", style_similarity_pct=99),
                "skipped": CONTROL | dict(skipped=2, style_similarity_pct=99),
                "conflicting-counts": CONTROL | dict(skipped_steps=1, style_similarity_pct=99),
                "missing-recipe": CONTROL | dict(style_similarity_pct=99),
                "unverified": dict(style_similarity_pct=99),
                "invalid-check": CONTROL | dict(artifact_check_passed=1, style_similarity_pct=99),
                "unfinished": CONTROL | dict(status="running", style_similarity_pct=99),
                "inconsistent-counts": CONTROL | dict(step=11, style_similarity_pct=99),
                "unreached-best": CONTROL | dict(best_step=1400, style_similarity_pct=99),
                "invalid-best": CONTROL | dict(best_step=True, style_similarity_pct=99),
                "uncompilable": CONTROL | dict(style_similarity_pct=99),
                "no-updates": CONTROL | dict(valid_updates=0, style_similarity_pct=99),
                "missing-score": CONTROL | dict(style_similarity_pct=None),
                "too-high": CONTROL | dict(style_similarity_pct=101),
                "negative": CONTROL | dict(style_similarity_pct=-1),
                "nonfinite": CONTROL | dict(style_similarity_pct=float("inf")),
                "bad-visual": CONTROL | dict(style_similarity_pct=99, visual_score=float("nan")),
                "bad-reference": CONTROL | dict(style_similarity_pct=99, reference_similarity_pct=101),
            }
            for field in ("skipped", "valid_updates", "dropped_keys", "artifact_check_passed", "visual_checks_passed"):
                incomplete = CONTROL | dict(style_similarity_pct=99)
                del incomplete[field]
                cases[f"missing-{field}"] = incomplete
            for name, metrics in cases.items():
                folder = workspace / "experiments" / name
                folder.mkdir(parents=True)
                (folder / "metrics.json").write_text(json.dumps(metrics))
                if name == "uncompilable":
                    source = (ROOT / "recipe.py").read_text()
                    (folder / "recipe.py").write_text(source.replace("    n_plates =", "    break\n    n_plates ="))
                elif name not in ("synthetic-failed", "missing-recipe"):
                    shutil.copy2(ROOT / "recipe.py", folder / "recipe.py")
            with (patch.object(evaluate, "_load_metrics", wraps=evaluate._load_metrics) as read,
                  patch.object(evaluate, "score_experiment", wraps=evaluate.score_experiment) as score):
                index = aggregate_workspace(workspace)
            self.assertEqual((read.call_count, score.call_count), (len(cases), len(cases)))
            self.assertEqual(index["total_experiments"], len(cases))
            self.assertEqual(index["eligible_experiments"], 1)
            self.assertEqual(index["best_experiment_id"], "synthetic-control")
            self.assertEqual(index["best_similarity_pct"], 75)
            broken = next(r for r in index["experiments"] if r["experiment_id"] == "uncompilable")
            self.assertFalse(broken["code_integrity_ok"])
            failed = next(r for r in index["experiments"] if r["experiment_id"] == "synthetic-failed")
            self.assertEqual((failed["verdict"], failed["skipped"], failed["style_similarity_pct"]), ("FAIL", 2, 99))
            self.assertFalse(failed["ranking_eligible"] or failed["feasible"] or failed["code_integrity_ok"])
            json.dumps(index, allow_nan=False)
            (workspace / "experiments/synthetic-control/metrics.json").write_text("{}")
            self.assertIsNone(aggregate_workspace(workspace)["best_experiment_id"])
            self.assertNotIn(">BEST<", render_dashboard(workspace).read_text())

    def test_unique_winner_and_unranked_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            for i in range(6):
                folder = ws / "experiments" / f"run-{i}"
                folder.mkdir(parents=True)
                shutil.copy2(ROOT / "recipe.py", folder / "recipe.py")
                metrics = CONTROL | dict(experiment_id="shared", best_step=10-i, visual_score=i,
                                         is_baseline=i == 0, verdict="FAIL" if i == 0 else "PASS")
                (folder / "metrics.json").write_text(json.dumps(metrics))
            index = aggregate_workspace(ws)
            reports = index["experiments"]
            self.assertEqual(len({r["experiment_id"] for r in reports}), 6)
            self.assertEqual(index["eligible_experiments"], 5)
            self.assertEqual(index["best_experiment_id"], reports[-1]["experiment_id"])
            self.assertEqual(render_dashboard(ws).read_text().count(">BEST<"), 1)
            for report in reports:
                self.assertIsNone(report["delta_similarity_vs_baseline"])
                self.assertIsNone(report["delta_visual_score_vs_baseline"])
                saved = ws / "experiments" / report["name"] / "report.json"
                self.assertEqual(json.loads(saved.read_text()), report)

    def test_feasibility_and_dashboard_rendering(self):
        self.assertEqual(set(evaluate.LEGACY_FIELDS),
                         {"skipped_steps", "valid_steps", "eff_dw", "o_ratio", "q_ratio", "sv22", "gn_max"})
        self.assertFalse(check_feasibility(CONTROL | dict(dropped_keys=1)).feasible)
        self.assertFalse(check_feasibility(CONTROL | dict(dxgi_local_mib=13100)).feasible)
        self.assertFalse(check_feasibility(dict(artifact_check_passed=False, visual_checks_passed=False)).feasible)
        self.assertTrue(check_feasibility(CONTROL | dict(skipped_steps=0, dxgi_local_mib=12800,
                                                         dxgi_nonlocal_mib=512)).feasible)

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            e1 = ws / "experiments" / "a-synthetic-invalid"
            e2 = ws / "experiments" / "b-synthetic-control"
            e3 = ws / "experiments" / "c-synthetic-match"
            for d in (e1, e2, e3):
                d.mkdir(parents=True)
            shutil.copy2(ROOT / "recipe.py", e2 / "recipe.py")
            shutil.copy2(ROOT / "recipe.py", e3 / "recipe.py")
            (e1 / "metrics.json").write_text(json.dumps({
                "name": "Synthetic Squares", "style_similarity_pct": 25,
                "visual_score": 2, "artifact_check_passed": False, "visual_checks_passed": False, "dxgi_nonlocal_mib": 1024,
            }), encoding="utf-8")
            (e2 / "metrics.json").write_text(json.dumps({
                **CONTROL, "name": "Synthetic Circles", "is_baseline": True, "visual_score": 5,
                "dxgi_local_mib": 8000.0, "dxgi_nonlocal_mib": 100.0, "wall_min": 10,
            }), encoding="utf-8")
            (e3 / "metrics.json").write_text(json.dumps({
                "name": "Synthetic Triangles", "skipped_steps": 0, "valid_steps": 10, "dropped_keys": 0,
                "style_similarity_pct": 90, "visual_score": 9, "artifact_check_passed": True,
                "visual_checks_passed": True, "reference_similarity_pct": 80,
                "peak_vram_mib": 65000, "max_vram_mib": 120000, "steps_per_sec": 2, "sec_per_step": 0.5, "wall_min": 35.0,
            }), encoding="utf-8")
            idx = aggregate_workspace(ws, ROOT / "recipe.py")
            self.assertEqual(idx["best_experiment_id"], "c-synthetic-match")
            self.assertEqual(idx["feasible_experiments"], 2)
            self.assertEqual(idx["eligible_experiments"], 2)
            report = json.loads((e3 / "report.json").read_text())
            self.assertEqual(report["delta_similarity_vs_baseline"], 15)
            self.assertEqual(report["delta_visual_score_vs_baseline"], 4)
            self.assertEqual(report["reference_similarity_pct"], 80)
            with (ws / "metrics.csv").open() as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(rows[2]["reference_similarity_pct"], "80")
            for old in evaluate.LEGACY_FIELDS:
                self.assertNotIn(old, report)
                self.assertNotIn(old, rows[2])
            for key, value in dict(steps_per_sec=2, sec_per_step=0.5, peak_vram_mib=65000).items():
                self.assertEqual(report[key], value)
                self.assertEqual(rows[2][key], str(value))
                self.assertEqual(rows[1][key], "")
            dash = render_dashboard(ws)
            html_text = dash.read_text(encoding="utf-8")
            self.assertIn("65000", html_text)
            self.assertIn("<td>8000</td>", html_text)  # Windows runs report local DXGI memory instead.
            self.assertEqual(html_text.count("<th>"), 8)
            self.assertIn("95% TARGET", html_text)
            self.assertIn("Synthetic Triangles", html_text)
            self.assertIn("Synthetic Squares", html_text)
            self.assertIn("UNRANKED", html_text)

            inst = ws / "artist.json"
            inst.write_text(json.dumps(SPEC | {"name": "synthetic-shapes", "n_plates": 69}), encoding="utf-8")
            plan = run(str(inst), str(ws / "plan_out"))
            self.assertEqual(plan["recipe"]["steps"], 1400)


if __name__ == "__main__":
    unittest.main()
