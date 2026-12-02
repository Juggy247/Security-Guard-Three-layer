"""Where a benchmark run lives and whether it is finished."""
import json
import os
from collections import namedtuple
from pathlib import Path

Run = namedtuple("Run", "model lr seed")
MODELS = ("distilbert-base-uncased", "roberta-base", "microsoft/deberta-v3-base", "answerdotai/ModernBERT-base")
LEARNING_RATES = (1e-5, 2e-5, 5e-5)
SEEDS = (0, 1, 2, 3, 4)


def run_id(model, lr, seed):
    """The folder name of one run, e.g. distilbert-base-uncased__lr2e-05__seed0. A "/" in a model name is
    written as "--" so that it cannot make a folder level."""
    return f"{model.replace('/', '--')}__lr{lr:g}__seed{seed}"


def run_folder(root, model, lr, seed):
    return Path(root) / run_id(model, lr, seed)


def write_result(folder, record):
    """Write result.json, the last file of a run. It is written beside its place and then renamed, so it is
    either absent or complete: its presence is what says the run finished."""
    text = json.dumps(record, indent=2, sort_keys=True)
    path = Path(folder) / "result.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("result.json.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)
    return path


def is_finished(folder):
    """A run is finished when it has a readable result.json and its predictions.csv. The runner writes the
    predictions first and the result last, so a run that crashed in between is run again."""
    folder = Path(folder)
    try:
        json.loads((folder / "result.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return False
    return (folder / "predictions.csv").is_file()


def grid_runs(models=MODELS, lrs=LEARNING_RATES, seed=0):
    """Stage one: every learning rate of every model with a single seed, model by model."""
    return [Run(m, lr, seed) for m in models for lr in lrs]


def seed_runs(chosen, seeds=SEEDS):
    """Stage two: {model: learning rate chosen on validation} with every seed. The run with the first seed at the
    chosen rate is the stage-one run (same id), so it is found finished and not trained again."""
    return [Run(m, lr, s) for m, lr in chosen.items() for s in seeds]


def pending(runs, root):
    """The runs that are not finished under `root`, in the same order, so a restarted session continues where it stopped."""
    return [r for r in runs if not is_finished(run_folder(root, *r))]
