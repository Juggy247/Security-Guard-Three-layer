"""Reading a finished run back as rows that evaluate_run can score."""
import json
from pathlib import Path

from scripts.benchmark_bootstrap import bootstrap_rates
from scripts.benchmark_data import apply_visibility
from scripts.benchmark_results import attach_probs, evaluate_run, read_predictions, summarize_runs
from scripts.benchmark_runs import LEARNING_RATES, MODELS, SEEDS, Run, is_finished, run_folder, run_id, seed_runs
from scripts.benchmark_stage import chosen_rates, final_runs, validation_f1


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


def evaluate_runs(root, validation_rows, test_rows, runs, target_fpr=0.05):
    """{run: evaluate_run result} for the finished runs under root/runs/, in the order given.

    Each run is read with its own hidden pairs (run_rows) and scored under the three threshold policies. The
    validation-selected threshold is chosen on the validation rows the model can see, and test plays no part
    in any threshold. An unfinished run is an error naming it, so that a table is never made from part of a plan."""
    results = {}
    for run in runs:
        folder = run_folder(Path(root) / "runs", *run)
        if not is_finished(folder):
            raise ValueError(f"{run_id(*run)} is not finished")
        validation, test = run_rows(folder, validation_rows, test_rows)
        results[run] = evaluate_run(validation, test, target_fpr)
    return results


def collect(root, validation_rows, test_rows, models=MODELS, lrs=LEARNING_RATES, seeds=SEEDS, target_fpr=0.05,
            n_boot=1000, seed=0):
    """Everything the result tables need, from the finished runs under root/runs/:

    chosen    {model: learning rate chosen on validation}
    grid      {model: {learning rate: validation F1 of its seed-0 run}}
    final     {model: the run with the best validation F1 among all of the model's runs}
    seeds     {model: summarize_runs over the seeds at the chosen rate}: mean and sd per policy, slice and metric
    intervals {model: {policy: {"threshold", "slices": bootstrap_rates of the model's final run}}}

    Every choice here (rate, final run, threshold) is made on validation; the test rows are only scored. All the
    runs must be finished. The seed of the bootstrap is fixed, so the same files give the same intervals."""
    chosen = chosen_rates(root, models, lrs)
    final = final_runs(root, models, lrs, seeds)
    grid = {m: {lr: validation_f1(root, Run(m, lr, 0)) for lr in lrs} for m in models}
    results = evaluate_runs(root, validation_rows, test_rows, seed_runs(chosen, seeds), target_fpr)
    summaries = {m: summarize_runs([results[Run(m, chosen[m], s)] for s in seeds]) for m in models}
    finals = evaluate_runs(root, validation_rows, test_rows, list(final.values()), target_fpr)
    intervals = {}
    for model, run in final.items():
        _, test = run_rows(run_folder(Path(root) / "runs", *run), validation_rows, test_rows)
        intervals[model] = {policy: {"threshold": cell["threshold"],
                                     "slices": bootstrap_rates(test, cell["threshold"], n_boot, seed)}
                            for policy, cell in finals[run].items()}
    return {"chosen": chosen, "grid": grid, "final": final, "seeds": summaries, "intervals": intervals}
