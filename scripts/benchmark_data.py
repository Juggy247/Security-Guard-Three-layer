"""The data the benchmark trains and evaluates on, seen through one model's tokenizer."""
import csv
from collections import defaultdict
from pathlib import Path

from scripts.tokenizer_audit import SPLITS, payload_span


def model_visibility(rows, count_tokens, window):
    """pair_id -> True when the payload of the pair ends inside the first `window` content tokens.

    The stored `visible` flag was computed with the DistilBERT tokenizer only. Other tokenizers count
    the same text differently, so every model gets its own answer: the prefix of the attack prompt up to
    the end of the payload (the words in which attack and clean twin differ) is counted with the model's own
    counter. Rows without a pair_id are skipped."""
    members = defaultdict(dict)
    for r in rows:
        if r["pair_id"]:
            members[r["pair_id"]][r["label"]] = r
    out = {}
    for pid, m in members.items():
        if set(m) != {0, 1}:
            raise ValueError(f"pair {pid} needs one attack and one clean row")
        _, end = payload_span(m[1]["prompt"], m[0]["prompt"])
        out[pid] = count_tokens(m[1]["prompt"][:end]) <= window
    return out

def apply_visibility(rows, visible, drop_hidden):
    """Add `visible_model` to every row: this model's flag for the pair rows, None for the others.

    With drop_hidden both members of a pair whose payload this model cannot see are removed (for the
    training and validation data: such an attack looks identical to its clean twin, which is label noise).
    Without it they stay, flagged, so the blind spot can be measured. Returns (rows, number of pairs dropped);
    the input rows are not changed."""
    out, dropped = [], 0
    for r in rows:
        pid = r["pair_id"]
        if not pid:
            out.append({**r, "visible_model": None})
            continue
        if pid not in visible:
            raise ValueError(f"pair {pid} has no visibility flag")
        ok = visible[pid]
        if ok or not drop_hidden:
            out.append({**r, "visible_model": ok})
        else:
            dropped += r["label"] == 1
    return out, dropped


def load_split(folder, split):
    """The rows of one frozen split, as dicts: empty fields are None, label is an int and `row` is the
    position in the file (a prediction file is matched back to the data by it). A repeated prompt is an
    error, not something to drop silently: the frozen files have none."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    rows, seen = [], {}
    with open(Path(folder) / f"dataset_v2_{split}.csv", newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            r = {k: (v if v != "" else None) for k, v in r.items()}
            if r["prompt"] in seen:
                raise ValueError(f"{split}: row {i} repeats the prompt of row {seen[r['prompt']]}")
            seen[r["prompt"]] = i
            rows.append({**r, "label": int(r["label"]), "row": i})
    return rows
