"""Fine-tuning one classifier for the benchmark."""
import json
import math
import os
import random
from pathlib import Path

from scripts.benchmark_data import apply_visibility, model_visibility
from scripts.tokenizer_audit import SPLITS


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


def lr_factor(step, total_steps, warmup_ratio):
    """The factor the learning rate is multiplied by at `step`: a linear rise from 0 to 1 over the warmup (the
    warmup_ratio share of the planned steps, rounded up to whole steps), then a linear fall to 0 at total_steps,
    and 0 after that. Written out here, with torch's LambdaLR applying it, so that no library's scheduler can
    change its meaning between versions."""
    warmup = math.ceil(total_steps * warmup_ratio)
    if step < warmup:
        return step / max(1, warmup)
    return max(0.0, (total_steps - step) / max(1, total_steps - warmup))


def batch_indices(n, batch_size, seed, epoch):
    """The row positions 0..n-1 in a random order that depends only on the seed and the epoch, cut into batches
    of batch_size; the last batch may be shorter."""
    order = list(range(n))
    random.Random(f"{seed}|{epoch}").shuffle(order)
    return [order[i:i + batch_size] for i in range(0, n, batch_size)]


def decay_groups(named_params):
    """Split (name, parameter) pairs into the parameters that get weight decay (matrices and embeddings) and those
    that do not (biases and norm weights, which are one-dimensional)."""
    decay, no_decay = [], []
    for _, param in named_params:
        (decay if param.ndim >= 2 else no_decay).append(param)
    return decay, no_decay


def prepare_data(rows_by_split, count_tokens, window):
    """What one model trains, selects and is scored on, from the rows of load_split for train, validation and test.

    Visibility is this model's own (its tokenizer's count_tokens and window), not the stored DistilBERT flag. A pair
    whose payload ends beyond the window looks identical to its clean twin for this model, so both rows are dropped
    from "train" and from "validation_selection" (the validation rows the epoch is chosen on). "validation" and
    "test" keep every row, with visible_model, because predictions are written for all of them and the blind spot is
    measured on test. "hidden_pairs" lists the hidden pair ids of each split, so the analysis needs no tokenizer."""
    if set(rows_by_split) != set(SPLITS):
        raise ValueError("rows are needed for train, validation and test")
    owner = {}
    for split in SPLITS:
        for r in rows_by_split[split]:
            if r["pair_id"] and owner.setdefault(r["pair_id"], split) != split:
                raise ValueError(f"pair {r['pair_id']} is in more than one split")
    visible = model_visibility([r for split in SPLITS for r in rows_by_split[split]], count_tokens, window)
    train, _ = apply_visibility(rows_by_split["train"], visible, drop_hidden=True)
    selection, _ = apply_visibility(rows_by_split["validation"], visible, drop_hidden=True)
    validation, _ = apply_visibility(rows_by_split["validation"], visible, drop_hidden=False)
    test, _ = apply_visibility(rows_by_split["test"], visible, drop_hidden=False)
    hidden = {split: sorted(p for p, s in owner.items() if s == split and not visible[p]) for split in SPLITS}
    return {"train": train, "validation_selection": selection, "validation": validation, "test": test, "hidden_pairs": hidden}


def count_truncated(count_tokens, rows, window):
    """How many rows have more content tokens than fit in the window, so that the model reads only their start.
    It is recorded per split, so the thesis can say how much of the data the 128-token limit cuts."""
    return sum(count_tokens(r["prompt"]) > window for r in rows)
