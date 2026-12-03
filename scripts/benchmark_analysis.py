"""Reading a finished run back as rows that evaluate_run can score."""
import json
from pathlib import Path

from scripts.benchmark_data import apply_visibility
from scripts.benchmark_results import attach_probs, read_predictions


def run_rows(folder, validation_rows, test_rows):
    """(validation rows, test rows) of one finished run, each with prob and visible_model, ready for evaluate_run.

    The pairs the run recorded as hidden (payload outside its model's window, in result.json) are taken out of
    validation, as they were for its training and selection, so that a threshold is chosen on what the model can
    see. In test they stay, flagged visible_model=False, so that the blind spot is measured. The rows are those of
    load_split for the frozen files; the input is not changed. A hidden pair that is not in the data, or a row
    without a prediction, means that the run and the data do not belong together, and is an error."""
    folder = Path(folder)
    hidden = json.loads((folder / "result.json").read_text(encoding="utf-8"))["training"]["hidden_pairs"]
    probs = read_predictions(folder / "predictions.csv")
    out = []
    for split, rows, drop_hidden in (("validation", validation_rows, True), ("test", test_rows, False)):
        pairs = {r["pair_id"] for r in rows if r["pair_id"]}
        unknown = sorted(set(hidden[split]) - pairs)
        if unknown:
            raise ValueError(f"{split}: the run hides pair {unknown[0]}, which is not in the data")
        visible = {pid: pid not in hidden[split] for pid in pairs}
        kept, _ = apply_visibility(attach_probs(rows, probs, split), visible, drop_hidden)
        out.append(kept)
    return tuple(out)
