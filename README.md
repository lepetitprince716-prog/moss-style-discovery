# moss-style-discovery

Write a training config for a MOSS-Image-Base style LoRA, train it with moss-thin-core, and compare runs in an offline dashboard.

## Generate a plan

Install [moss-thin-core](https://github.com/lepetitprince716-prog/moss-thin-core), or clone it next to this folder. Writing the config needs no GPU. Describe the style in `artist.json`:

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

The first command only writes files; the second one trains. `run_argv` in `runs/example/recipe_plan.json` lists the exact `moss-run` arguments for your `artist.json`.

- The default LoKr recipe sets the number of steps from `n_plates`, the number of training images. It starts a moving average of the weights (EMA) at step 200 and resumes automatically. Set `adapter` to `lora` for LoRA.
- Add `views_dir` to enable `full70_core20_anchor10`, or set `view_schedule` to `full80_core20` for two views.
- The runner resolves `hw = "auto"` on the training device. Use `--hardware-path` for explicit overrides such as `hw`, `blocks_to_swap`, `selective_olse` or `gb10_fast`. A memory estimate alone does not override the device profile.
- Set `base_quant` and `sigma_sampling` in the instance to select quantization and sampling. Unknown recipe keys are rejected. Put experiment annotations under `discovery` to retain them in the JSON plan without sending them to the trainer.

## Compare experiments

Make one folder per run, `experiments/<run>/`, inside a workspace folder. Put two files in it: the `recipe.py` you used, and a `metrics.json` like this:

```json
{
  "name": "LoKr, 1400 steps",
  "is_baseline": true,
  "style_similarity_pct": 75,
  "valid_updates": 1400,
  "skipped": 0,
  "dropped_keys": 0,
  "artifact_check_passed": true,
  "visual_checks_passed": true
}
```

```sh
python3 evaluate.py --workspace-dir WORKSPACE
python3 build_dashboard.py --workspace-dir WORKSPACE
```

This writes `dashboard.html` and `metrics.csv` to the workspace folder.

You fill in the numbers; the scripts only compare them.

- `style_similarity_pct` is your score from 0 to 100. You can add a `visual_score` from 0 to 10.
- `valid_updates` and `skipped` come from the checkpoint's entry in `run_manifest.json`, which `moss-run` writes.
- `dropped_keys` is the number of adapter keys that did not load.
- `artifact_check_passed` and `visual_checks_passed` record that you checked the file and the images.
- `is_baseline` marks the one run that the others are compared with.

A run is ranked when all of these hold. Other runs stay on the dashboard as unranked, and `report.json` in the run's folder gives the reason.

- All fields above except `name` and `is_baseline` are present, `valid_updates` is positive, `skipped` and `dropped_keys` are zero, and both checks are `true`.
- `recipe.py` matches this repository's copy, except for the body of `build_recipe`, which you may change.
- Memory use, if you record it, is within the limit: 12,800 MiB for `peak_vram_mib` (change it with `max_vram_mib`), or 12,800 MiB for `dxgi_local_mib` on Windows (change it with `max_dxgi_local_mib`) and 512 MiB for `dxgi_nonlocal_mib`.

Run `./check` with Python 3.11+. If a sibling `moss-thin-core` checkout is present, set `MOSS_STYLE_PYTHON` to a Python executable with its dependencies to test both CLI parsers.
