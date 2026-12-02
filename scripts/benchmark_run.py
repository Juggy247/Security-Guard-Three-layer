"""Run one benchmark run: the data, the model through a backend, the files that say what happened.

The backend is the part that needs torch (scripts.benchmark_torch.TorchBackend). It is passed in, so that
everything around it can be tested without torch and so that this file never touches the test labels."""
import os
import shutil
import time
from pathlib import Path

from scripts.benchmark_data import load_split
from scripts.benchmark_results import write_predictions
from scripts.benchmark_runs import LIBRARIES, is_finished, library_versions, run_folder, run_id, run_record, write_result
from scripts.benchmark_train import (checkpoint_folder, count_truncated, kept_f1, prepare_data, should_replace,
                                     write_kept)
from scripts.freeze_dataset import verify
from scripts.tokenizer_audit import SPLITS

SETTINGS = {"max_length": 128, "batch_size": 16, "max_epochs": 10, "patience": 2, "weight_decay": 0.01,
            "warmup_ratio": 0.1, "grad_clip": 1.0, "selection_threshold": 0.5}


def smoke_subset(rows, n):
    """A tiny version of a split for a quick check of the machinery: the first n pairs (both rows of each) and the
    first n unpaired rows of each label, in file order. The rows keep their `row` position in the full file."""
    keep = set(list(dict.fromkeys(r["pair_id"] for r in rows if r["pair_id"]))[:n])
    taken, out = {0: 0, 1: 0}, []
    for r in rows:
        if r["pair_id"]:
            if r["pair_id"] in keep:
                out.append(r)
        elif taken[r["label"]] < n:
            taken[r["label"]] += 1
            out.append(r)
    return out


def swap_in(new, final):
    """Put the folder `new` in the place of the folder `final`. The old one is renamed aside first and removed
    last, so a crash leaves either the old checkpoint or the new one, never a mixture of the two."""
    new, final = Path(new), Path(final)
    if not new.is_dir():
        raise FileNotFoundError(f"{new} is not a folder")
    old = final.with_name(final.name + ".old")
    if old.exists():
        shutil.rmtree(old)
    if final.exists():
        os.replace(final, old)
    os.replace(new, final)
    if old.exists():
        shutil.rmtree(old)


def run_one(run, root, data_folder, backend, code_commit, settings=SETTINGS, smoke=0):
    """Do one run (model, learning rate, seed) unless it is finished, and write its files under root/runs/<id>/:
    predictions.csv for every validation and test row, then result.json last. If the model's best validation F1 is
    the best of its model so far, it also becomes the kept checkpoint. Returns "done" or "skipped".

    Test rows reach the backend only as text to predict; the labels of test are not used here at all, and the epoch
    and the checkpoint are chosen on validation rows alone. smoke=N runs on a tiny subset in root/smoke/."""
    base = Path(root) / "smoke" if smoke else Path(root)
    folder = run_folder(base / "runs", *run)
    if is_finished(folder):
        return "skipped"
    manifest = verify(data_folder)
    rows = {split: load_split(data_folder, split) for split in SPLITS}
    if smoke:
        rows = {split: smoke_subset(part, smoke) for split, part in rows.items()}
    started = time.time()
    model, tokenizer = backend.load(run.model, run.seed)
    count, window = backend.count_tokens(tokenizer), backend.window(tokenizer, settings["max_length"])
    data = prepare_data(rows, count, window)
    fit = backend.train(model, tokenizer, data["train"], data["validation_selection"], run.lr, run.seed, settings)
    probs = {}
    for split in ("validation", "test"):
        predicted = backend.predict(model, tokenizer, [r["prompt"] for r in data[split]], settings)
        probs.update({(split, r["row"]): p for r, p in zip(data[split], predicted)})
    write_predictions(folder / "predictions.csv", probs)
    val_f1 = fit["f1_by_epoch"][fit["best_epoch"] - 1]
    checkpoint = checkpoint_folder(base, run.model)
    keep = should_replace(kept_f1(checkpoint), val_f1)
    if keep:
        staging = checkpoint.with_name(checkpoint.name + ".new")
        if staging.exists():
            shutil.rmtree(staging)
        backend.save(model, tokenizer, staging)
        swap_in(staging, checkpoint)
        write_kept(checkpoint, run_id(*run), val_f1)
    training = {**settings, "dtype": "float32", "best_epoch": fit["best_epoch"], "f1_by_epoch": fit["f1_by_epoch"],
                "epochs_run": fit["epochs_run"], "val_f1": val_f1,
                "rows": {"train": len(data["train"]), "validation_selection": len(data["validation_selection"])},
                "hidden_pairs": data["hidden_pairs"],
                "truncated_rows": {split: count_truncated(count, rows[split], window) for split in SPLITS},
                "checkpoint_kept": keep, "smoke": smoke, "seconds": round(time.time() - started, 1)}
    write_result(folder, run_record(run, code_commit, manifest, library_versions(LIBRARIES), backend.gpu_name(), training))
    return "done"
