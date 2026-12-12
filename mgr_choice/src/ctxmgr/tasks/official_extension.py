"""Add Log Triage and Sudoku using the upstream grader and the team's instance receipt."""

import importlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from contextbench import grade_run, instruction_for, load_instance, render_op
from contextbench.cli import level_entry, resolve_level
from contextbench.feasibility import evaluate, write_receipt
from contextbench.levels import level_regime
from contextbench.tokens import count_text, count_tokens, encoder_name, snapshot_paths

from . import core, scoring

OFFICIAL_FAMILIES = (*core.FAMILIES, "log_triage", "sudoku_sketchpad")


def generate_instance(family, level, seed, out_dir):
    if family in core.FAMILIES:
        return core.generate_instance(family, level, seed, out_dir)
    if family not in OFFICIAL_FAMILIES:
        raise ValueError(f"Unrecognized official family: {family}")
    core.require_exact_tokens()
    if type(seed) is not int:
        raise TypeError("seed must be an integer")
    cfg = core.paper_config()
    knobs = resolve_level(cfg, family, level)
    regime = level_regime(level_entry(cfg, family, level))
    generator = importlib.import_module(f"contextbench.tasks.{family}.generate")
    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "instance"
        generator.write_outputs(stage, generator.generate(seed=seed, **knobs))
        verdict = evaluate(stage, core.BUDGET, core.RESERVE, regime=regime)
        if not verdict["feasible"]:
            raise ValueError(f"Official generator failed feasibility checks: {verdict['checks']}")
        write_receipt(stage, verdict)
        instance = load_instance(stage)
        instruction = instruction_for(instance)
        ops = [render_op(op, remaining=instance.n_ops - i - 1) for i, op in enumerate(instance.ops)]
        public = stage / "public" / "stream.json"
        public.parent.mkdir()
        public.write_text(
            json.dumps(
                {
                    "family": family,
                    "level": level,
                    "seed": seed,
                    "instruction": instruction,
                    "operations": ops,
                },
                indent=2,
            )
            + "\n"
        )
        total = count_text(instruction) + sum(map(count_text, ops))
        report = {
            "family": family,
            "level": level,
            "seed": seed,
            "knobs": knobs,
            "regime": regime,
            "upstream_commit": core.UPSTREAM_COMMIT,
            "token_method": encoder_name(),
            "budget": core.BUDGET,
            "reserve": core.RESERVE,
            "gate_pressure": verdict["P"],
            "environment_input_tokens": total,
            "environment_pressure": total / core.BUDGET,
            "max_operation_tokens": verdict["max_op_tokens"],
            "retained_tokens": verdict["retained_tokens"],
            "n_ops": instance.n_ops,
            "checks": verdict["checks"],
            "sha256": {
                name: core._digest(stage / name)
                for name in ("chunks.jsonl", "gold.json", "meta.json", "public/stream.json")
            },
        }
        (stage / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        core.validate_instance(stage)
        stage.rename(out)
    return report


def score_run(instance_dir, run_dir):
    family = json.loads((Path(instance_dir) / "manifest.json").read_text())["family"]
    if family in core.FAMILIES:
        return scoring.score_run(instance_dir, run_dir)
    if family not in OFFICIAL_FAMILIES:
        raise ValueError(f"Unrecognized official family: {family}")
    core.validate_instance(instance_dir)
    sizes = []
    for path in snapshot_paths(run_dir):
        frame = json.loads(path.read_text())
        if not isinstance(frame.get("messages"), list) or not frame["messages"]:
            raise ValueError(f"Missing context in {path}")
        tokens, method = count_tokens(frame["messages"])
        if (
            method != "tiktoken:o200k_base"
            or method != frame.get("token_method")
            or tokens != frame.get("tokens")
        ):
            raise ValueError(f"Invalid snapshot token count in {path}")
        sizes.append(tokens)
    if not sizes:
        raise ValueError("Official scoring requires model snapshots")
    primary = grade_run(run_dir, load_instance(instance_dir).gold)
    if primary["graded_from"] != "snapshots" or not primary["grader_valid"]:
        raise ValueError("Official grader did not validate snapshots")
    peak = max(sizes)
    return {
        "family": family,
        "official": primary,
        "diagnostics": {
            "observed_peak_tokens": peak,
            "snapshot_budget_exceeded": peak > core.BUDGET - core.RESERVE,
        },
    }
