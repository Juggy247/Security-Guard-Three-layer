"""Where a benchmark run lives and whether it is finished."""
import json
import os
from pathlib import Path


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
