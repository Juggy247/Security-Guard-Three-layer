"""The data the benchmark trains and evaluates on, seen through one model's tokenizer."""
from collections import defaultdict

from scripts.tokenizer_audit import payload_span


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