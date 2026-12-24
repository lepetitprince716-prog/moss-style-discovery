"""Generate and validate MOSS-Image-Base style adapter recipes."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CORE = Path(__file__).resolve().parents[1] / "moss-thin-core"
if CORE.is_dir():
    sys.path.insert(0, str(CORE))

from moss_core.recipe import validate_recipe as validate_training_recipe


def build_recipe(artist_spec: dict, hardware: dict) -> dict:
    """Set the number of steps from the number of training images; the runner profiles the training device."""
    n_plates = max(1, int(artist_spec.get("n_plates", 69)))
    # 1400 / 69 updates per image, rounded to 200-update intervals with a minimum of 800.
    steps = max(800, round(7 * n_plates / 69) * 200)
    adapter = artist_spec.get("adapter", "lokr")
    recipe = {
        "adapter": adapter, "factor": 8, "w1_gain": 0.5,
        "hw": "auto",
        "lr": 3.8e-5, "sigma_lineage": "foundry", "sigma_mode": "shift5",
        "ema_start_step": 200 if adapter == "lokr" else 0, "ema_half_life": 32.0,
        "resume": "auto", "steps": steps, "save_every": 200, "seed": 42,
    }
    instance_fields = {"name", "model_dir", "cache_dirs", "n_plates", "gold_grid_path", "views_dir"}
    recipe.update({k: v for k, v in artist_spec.items() if k not in instance_fields})
    recipe.update({k: v for k, v in hardware.items() if k != "vram_gib"})
    if artist_spec.get("views_dir"):
        recipe["views_dir"] = str(artist_spec["views_dir"])
        recipe.setdefault("view_schedule", "full70_core20_anchor10")
    return recipe


CORE_SIGMAS = ("shift5", "shift3", "tln")
PLAN_FIELDS = {"name", "discovery", "use_gold_grid", "caption_dropout_rate"}


def _normalized(recipe: dict) -> dict:
    if "adapter" not in recipe:
        return {"adapter": "lora", "sigma_lineage": "core", **recipe}
    return recipe


def validate_recipe(recipe: dict) -> list[str]:
    """Delegate trainer options to moss-run; only plan and legacy fields live here."""
    r = _normalized(recipe)
    try:
        validate_training_recipe({k: v for k, v in r.items() if k not in PLAN_FIELDS})
    except (ValueError, RuntimeError) as exc:
        return [str(exc)]
    errors = []
    for key in ("dit", "cache", "out"):
        if key in r:
            errors.append(f"unknown training key: {key}")
    if not isinstance(r.get("name", ""), str) or not isinstance(r.get("discovery", {}), dict):
        errors.append("expected a string name and discovery mapping")
    if r.get("steps", 0) < 200:
        errors.append("steps must be >= 200")
    if r.get("alpha", 1) <= 0 or r.get("ema_half_life", 1) <= 0 or r.get("ema_start_step", 0) < 0:
        errors.append("alpha and ema_half_life must be positive and ema_start_step nonnegative")
    rate = r.get("caption_dropout_rate", 0)
    if type(rate) not in (float, int) or not 0 <= rate <= 1:
        errors.append("caption_dropout_rate must lie in [0, 1]")
    grid = r.get("use_gold_grid", False)
    if type(grid) is not bool or (grid and r.get("sigma_mode", "shift5") != "shift5"):
        errors.append("use_gold_grid must be boolean and requires sigma_mode=shift5")
    if r.get("grad_checkpointing") and r.get("compile"):
        errors.append("grad_checkpointing conflicts with compile")
    if r.get("view_schedule", "none") != "none" and not r.get("views_dir"):
        errors.append("view_schedule requires views_dir")
    return errors


def _checked(recipe: dict) -> dict:
    errors = validate_recipe(recipe)
    if errors:
        raise ValueError("Invalid recipe: " + "; ".join(errors))
    return _normalized(recipe)


def render_recipe_toml(recipe: dict) -> str:
    """Flat scalar TOML; keep experiment metadata in the JSON plan."""
    return _render_toml(_checked(recipe))


def _render_toml(recipe):
    return "".join(
        f"{key} = {json.dumps(value, ensure_ascii=False)}\n".replace("\x7f", "\\u007f")
        for key, value in recipe.items() if key not in PLAN_FIELDS
    )


def build_run_argv(recipe: dict, artist_spec: dict, out_dir: str, config_path: str | Path) -> list[str]:
    return _run_argv(_checked(recipe), artist_spec, out_dir, config_path)


def _run_argv(r, artist_spec, out_dir, config_path):
    argv = [
        "--config", str(config_path), "--dit", str(artist_spec["model_dir"]),
        "--cache", ",".join(map(str, artist_spec["cache_dirs"])), "--out", str(out_dir),
        "--name", str(r.get("name", "moss_" + r["adapter"])),
    ]
    if artist_spec.get("views_dir"):
        argv.extend(["--views_dir", str(artist_spec["views_dir"])])
    # Device profiles overwrite TOML hardware settings before applying CLI overrides.
    fast = r.get("gb10_fast")
    if fast is not None:
        argv.extend(["--gb10_fast", fast])
    if fast and fast != "off":
        r = r | {"blocks_to_swap": 0}
    for key in ("blocks_to_swap", "activation_budget"):
        if key in r:
            argv.extend(["--" + key, str(r[key])])
    if (fast and fast != "off") or r.get("grad_checkpointing"):
        r = r | {"compile": False, "selective_olse": False}
    for key in ("compile", "selective_olse", "grad_checkpointing", "gpu_cache"):
        if key in r:
            argv.append(("--" if r[key] else "--no-") + key)
    return argv


def build_train_argv(recipe: dict, artist_spec: dict, out_dir: str) -> list[str] | None:
    """Project compatible LoRA settings onto the legacy training CLI."""
    return _train_argv(_checked(recipe), artist_spec, out_dir)


def _train_argv(r, artist_spec, out_dir):
    if ("compute_profile" in r or r["adapter"] != "lora" or r.get("sigma_mode", "shift5") not in CORE_SIGMAS
            or r.get("attn_backend") in ("auto", "flash")
            or r.get("base_quant", "off") != "off" or r.get("sigma_sampling", "uniform") != "uniform"):
        return None
    device = r.get("device", "cuda")
    recipe = dict(save_every=200, seed=42, rank=32, alpha=32.0, qkv_mode="fused",
                  stream="bf16", adapter_dtype="fp32", attn_backend="sdpa" if device == "cpu" else "cudnn",
                  blocks_to_swap=0 if device == "cpu" else 32,
                  sigma_mode="shift5", optimizer="adamw", lr=3.8e-5, eps=1e-8, weight_decay=0.0,
                  grad_accum=1, max_grad_norm=1.0, caption_dropout_rate=0.0, save_dtype="bf16",
                  activation_budget=0.25, lr_a=2.5e-5, lr_b=1e-4, fused_adamw=device == "cuda") | r
    argv = [
        "--model", str(artist_spec["model_dir"]),
        "--cache", ",".join(str(c) for c in artist_spec["cache_dirs"]),
        "--out_dir", str(out_dir),
        "--device", device,
        "--steps", str(int(recipe["steps"])),
        "--save_every", str(int(recipe["save_every"])),
        "--seed", str(int(recipe["seed"])),
        "--rank", str(int(recipe["rank"])),
        "--alpha", str(float(recipe["alpha"])),
        "--qkv_mode", str(recipe["qkv_mode"]),
        "--stream", str(recipe["stream"]),
        "--adapter_dtype", str(recipe["adapter_dtype"]),
        "--attn_backend", str(recipe["attn_backend"]),
        "--blocks_to_swap", "0" if recipe.get("gb10_fast") == "fast2" else str(int(recipe["blocks_to_swap"])),
        "--sigma_mode", str(recipe["sigma_mode"]),
        "--optimizer", str(recipe["optimizer"]),
        "--lr", str(float(recipe["lr"])),
        "--eps", str(float(recipe["eps"])),
        "--weight_decay", str(float(recipe["weight_decay"])),
        "--grad_accum", str(int(recipe["grad_accum"])),
        "--max_grad_norm", str(float(recipe["max_grad_norm"])),
        "--caption_dropout_rate", str(float(recipe["caption_dropout_rate"])),
        "--save_dtype", str(recipe["save_dtype"]),
    ]
    if recipe.get("exclude_layer22"):
        argv.append("--exclude_layer22")
    if recipe.get("compile"):
        budget = 1.0 if recipe.get("selective_olse") else recipe["activation_budget"]
        argv.extend(["--compile", "--activation_budget", str(float(budget))])
    else:
        argv.append("--no_compile")
    if recipe.get("grad_checkpointing"):
        argv.append("--grad_checkpointing")
    if recipe.get("selective_olse"):
        argv.append("--selective_olse")
    if recipe.get("gb10_fast") == "fast2":
        argv.append("--gb10_fast2")
    if recipe.get("gpu_cache"):
        argv.append("--gpu_cache")
    if recipe.get("fused_adamw"):
        argv.append("--fused_adamw")
    else:
        argv.append("--no-fused_adamw")
    if recipe.get("use_gold_grid") and artist_spec.get("gold_grid_path"):
        argv.extend(["--gold_grid", str(artist_spec["gold_grid_path"])])
    if recipe.get("sigma_mode") == "tln":
        argv.extend(["--uniform_ratio", str(float(recipe.get("uniform_ratio", 0.01)))])
    if recipe.get("optimizer") == "loraplus":
        argv.extend(["--lr_a", str(float(recipe["lr_a"])), "--lr_b", str(float(recipe["lr_b"]))])
    return argv


def run(instance_path: str, output_dir: str, hardware_path: str | None = None) -> dict:
    """Load an instance and write the validated training plan."""
    artist_spec = json.loads(Path(instance_path).read_text(encoding="utf-8"))
    hardware = json.loads(Path(hardware_path).read_text(encoding="utf-8")) if hardware_path else {}
    recipe = _checked(build_recipe(artist_spec, hardware))
    out = Path(output_dir)
    config = out / "recipe.toml"
    plan = {
        "artist": artist_spec.get("name", Path(instance_path).stem),
        "recipe": recipe, "recipe_toml_path": str(config),
        "run_argv": _run_argv(recipe, artist_spec, output_dir, config),
        "train_argv": _train_argv(recipe, artist_spec, output_dir),
    }
    out.mkdir(parents=True, exist_ok=True)
    config.write_text(_render_toml(recipe), encoding="utf-8")
    (out / "recipe_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return plan


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Compile validated MOSS style recipe plan.")
    p.add_argument("--instance-path", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--hardware-path", default=None)
    args = p.parse_args()
    print(json.dumps(run(args.instance_path, args.output_dir, args.hardware_path), indent=2))
