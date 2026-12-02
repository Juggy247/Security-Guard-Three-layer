"""What is left to run: the learning-rate grid first, then the seeds at the rate chosen for each model.

Everything here reads the finished runs under root/runs/ (never root/smoke/) and only their validation F1,
so the choice of a learning rate cannot be influenced by the test split."""
import json
from pathlib import Path

from scripts.benchmark_results import select_learning_rate
from scripts.benchmark_runs import LEARNING_RATES, MODELS, SEEDS, grid_runs, pending, run_folder, seed_runs


def validation_f1(root, run):
    """The best-epoch validation F1 (at 0.5, on the visible validation rows) that a finished run recorded."""
    path = run_folder(Path(root) / "runs", *run) / "result.json"
    return json.loads(path.read_text(encoding="utf-8"))["training"]["val_f1"]


def chosen_rates(root, models=MODELS, lrs=LEARNING_RATES):
    """{model: the learning rate with the best validation F1 among its grid runs}; a tie goes to the smaller rate.
    Only once every grid run is finished, so that no rate is chosen from a part of the grid."""
    runs = grid_runs(models, lrs)
    left = pending(runs, Path(root) / "runs")
    if left:
        raise ValueError(f"the grid is not finished: {len(left)} of its {len(runs)} runs are pending")
    return {m: select_learning_rate({r.lr: validation_f1(root, r) for r in runs if r.model == m}) for m in models}


def plan(root, models=MODELS, lrs=LEARNING_RATES, seeds=SEEDS):
    """{"stage": "grid" | "seeds" | "done", "pending": [Run, ...] in running order, "chosen": {model: lr} or None}.
    While the grid is not finished it is the stage and nothing is chosen; then the seeds of each model at its
    chosen rate (the grid run at seed 0 is the same run, so it is not repeated); then done."""
    runs_root = Path(root) / "runs"
    grid_left = pending(grid_runs(models, lrs), runs_root)
    if grid_left:
        return {"stage": "grid", "pending": grid_left, "chosen": None}
    chosen = chosen_rates(root, models, lrs)
    left = pending(seed_runs(chosen, seeds), runs_root)
    return {"stage": "seeds" if left else "done", "pending": left, "chosen": chosen}
