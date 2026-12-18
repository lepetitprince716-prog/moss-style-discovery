# moss-style-discovery

Generate a MOSS-Image-Base training plan for `moss-thin-core` and compare experiments in an offline dashboard. Only the body of `build_recipe(artist_spec, hardware)` is editable during discovery. `check_modifications.py` checks the rest of the harness against a reference copy.

## Generate a plan

Install the current `moss-thin-core` or place its checkout next to this directory. Planning uses its recipe validator without loading PyTorch or probing a GPU. Save an instance as `artist.json`:

```json
{
  "name": "example",
  "model_dir": "models/transformer",
  "cache_dirs": ["cache/low", "cache/high"],
  "n_plates": 69,
  "adapter": "lokr"
}
```

```sh
python3 recipe.py --instance-path artist.json --output-dir runs/example
moss-run --config runs/example/recipe.toml --dit models/transformer \
  --cache cache/low,cache/high --out runs/example --name moss_lokr
```

The first command writes the plan without starting training. For other instances, pass `recipe_plan.json`’s `run_argv` to `moss-run` from the same working directory. The plan also records the artist, recipe and TOML path.

- The default factor-8 LoKr recipe scales steps with plate count, starts EMA at step 200 and uses automatic resume. Set `adapter` to `lora` for LoRA.
- Add `views_dir` to enable `full70_core20_anchor10`, or set `view_schedule` to `full80_core20` for two views.
- The runner resolves `hw = "auto"` on the training device. Use `--hardware-path` for explicit overrides such as `hw`, `blocks_to_swap`, `selective_olse` or `gb10_fast`. A memory estimate alone does not override the device profile.
- Set `base_quant` and `sigma_sampling` in the instance to select quantization and sampling. Unknown recipe keys are rejected. Put experiment annotations under `discovery` to retain them in the JSON plan without sending them to the trainer.
- Recipes without an adapter are legacy LoRA. `train_argv` targets the older single-view trainer and is null for LoKr or unsupported sigma modes. Use `run_argv` for v0.3 features. Legacy gold-grid and caption-dropout options only apply to `train_argv`.

## Compare experiments

Place each `metrics.json` and the corresponding `recipe.py` under `experiments/<experiment>/` in a workspace. Mark one baseline with `is_baseline: true`. Run `evaluate.py --workspace-dir WORKSPACE`, then `build_dashboard.py --workspace-dir WORKSPACE`.

Ranking requires a matching recipe outside `build_recipe`, a positive `valid_updates` count, zero `skipped` and `dropped_keys`, and both `artifact_check_passed` and `visual_checks_passed` set to `true`. Copy the update counts from the selected checkpoint in `run_manifest.json`. The required `style_similarity_pct` and optional `reference_similarity_pct` range from 0 to 100; optional `visual_score` ranges from 0 to 10. An explicit verdict must be `PASS`. Incomplete or failed records remain visible with `ranking_eligible: false` and `exclusion_reasons`.

Skipped steps, dropped keys, failed visual checks and memory overruns exclude a run from ranking. WDDM limits default to 12,800 MiB local and 512 MiB nonlocal. Override the local limit with `max_dxgi_local_mib`. For Linux, pair `peak_vram_mib` with `max_vram_mib` (default 12,800 MiB). An explicit limit requires its measurement. Reports and CSV preserve optional peak memory, `steps_per_sec` and `sec_per_step`.

Run `./check` with Python 3.11+. If a sibling `moss-thin-core` checkout is present, set `MOSS_STYLE_PYTHON` to a Python executable with its dependencies to test both CLI parsers.
