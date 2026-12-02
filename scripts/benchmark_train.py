"""Fine-tuning one classifier for the benchmark."""
import json
import os
from pathlib import Path


def best_epoch(f1_by_epoch):
    """The epoch (counting from 1) with the highest validation F1; a tie goes to the earlier epoch and an epoch
    whose F1 is None is skipped. Only validation numbers go in, so the test split cannot influence it."""
    scored = [(f1, -epoch) for epoch, f1 in enumerate(f1_by_epoch, start=1) if f1 is not None]
    if not scored:
        raise ValueError("no epoch has a defined validation F1")
    return -max(scored)[1]


def should_stop(f1_by_epoch, patience):
    """True when the best epoch so far is `patience` or more epochs behind the last one: early stopping on validation."""
    if patience < 1:
        raise ValueError("patience must be at least 1")
    return len(f1_by_epoch) - best_epoch(f1_by_epoch) >= patience


def should_replace(kept_f1, new_f1):
    """True when a run's best validation F1 is strictly higher than that of the checkpoint kept for its model (or
    nothing is kept yet). A tie keeps the earlier run, which is also the smaller learning rate in the grid order.
    A run without a defined F1 never keeps a checkpoint. Validation only: the test split plays no part."""
    if new_f1 is None:
        return False
    return kept_f1 is None or new_f1 > kept_f1


def checkpoint_folder(root, model):
    """The one folder in which the kept checkpoint of a model lives."""
    return Path(root) / "checkpoints" / model.replace("/", "--")


def kept_f1(folder):
    """The validation F1 of the checkpoint kept in `folder`, or None when there is none (or its record is unreadable)."""
    try:
        return json.loads((Path(folder) / "info.json").read_text(encoding="utf-8"))["val_f1"]
    except (FileNotFoundError, ValueError, KeyError):
        return None


def write_kept(folder, run_id, val_f1):
    """Record which run the kept checkpoint came from and its validation F1, written beside its place and renamed."""
    path = Path(folder) / "info.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("info.json.tmp")
    temporary.write_text(json.dumps({"run_id": run_id, "val_f1": val_f1}, indent=2), encoding="utf-8")
    os.replace(temporary, path)
    return path
