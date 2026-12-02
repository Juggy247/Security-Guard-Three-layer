import pytest

from scripts.benchmark_loop import format_plan, run_pending
from scripts.benchmark_runs import LEARNING_RATES, MODELS, Run, run_folder, run_id, write_result
from scripts.benchmark_stage import plan

LOW, MID, HIGH = LEARNING_RATES
VAL_F1 = {MODELS[0]: (0.80, 0.90, 0.85), MODELS[1]: (0.70, 0.75, 0.95), MODELS[2]: (0.99, 0.90, 0.80), MODELS[3]: (0.60, 0.65, 0.62)}


def finish(root, run):
    """What a finished run leaves: a result with its validation F1 and a predictions file."""
    folder = run_folder(root / "runs", *run)
    write_result(folder, {"training": {"val_f1": VAL_F1[run.model][LEARNING_RATES.index(run.lr)]}})
    (folder / "predictions.csv").write_text("split,row,prob\n")


class Runner:
    """Stands in for run_one: records the runs it is given and finishes each of them."""
    def __init__(self, fail_on=None, finishes=True):
        self.calls, self.fail_on, self.finishes = [], fail_on, finishes

    def __call__(self, run, root, data_folder, backend, code_commit):
        self.calls.append((run, root, data_folder, backend, code_commit))
        if len(self.calls) == self.fail_on:
            raise RuntimeError("out of memory")
        if self.finishes:
            finish(root, run)
        return "done"


def go(tmp_path, runner, **kwargs):
    return run_pending(tmp_path, "data", "backend", "c0ffee", runner=runner, log=kwargs.pop("log", lambda line: None), **kwargs)


def test_everything_runs_grid_first_and_then_the_seeds_at_the_chosen_rates(tmp_path):
    runner = Runner()
    done = go(tmp_path, runner)
    runs = [call[0] for call in runner.calls]
    assert len(runs) == 28 and [r for r, status in done] == runs and {status for r, status in done} == {"done"}
    assert runs[:12] == [Run(m, lr, 0) for m in MODELS for lr in LEARNING_RATES]
    assert runs[12:] == [Run(m, lr, s) for m, lr in zip(MODELS, (MID, HIGH, LOW, MID)) for s in (1, 2, 3, 4)]
    assert plan(tmp_path)["stage"] == "done"


def test_each_run_gets_the_root_the_data_the_backend_and_the_code_commit(tmp_path):
    runner = Runner()
    go(tmp_path, runner, limit=1)
    assert runner.calls == [(Run(MODELS[0], LOW, 0), tmp_path, "data", "backend", "c0ffee")]


def test_the_grid_stage_stops_when_the_grid_is_finished(tmp_path):
    runner = Runner()
    go(tmp_path, runner, stage="grid")
    assert len(runner.calls) == 12 and plan(tmp_path)["stage"] == "seeds"


def test_a_limit_caps_how_many_runs_start(tmp_path):
    runner = Runner()
    assert len(go(tmp_path, runner, limit=5)) == 5 and len(runner.calls) == 5


def test_finished_runs_are_not_run_again(tmp_path):
    for lr in LEARNING_RATES:
        finish(tmp_path, Run(MODELS[0], lr, 0))
    runner = Runner()
    go(tmp_path, runner, stage="grid")
    assert len(runner.calls) == 9 and runner.calls[0][0] == Run(MODELS[1], LOW, 0)


def test_nothing_is_run_when_everything_is_finished(tmp_path):
    go(tmp_path, Runner())
    runner = Runner()
    assert go(tmp_path, runner) == [] and runner.calls == []


def test_a_failed_run_stops_the_loop_and_a_second_call_resumes_after_the_finished_ones(tmp_path):
    with pytest.raises(RuntimeError, match="out of memory"):
        go(tmp_path, Runner(fail_on=3))
    runner = Runner()
    go(tmp_path, runner)
    assert len(runner.calls) == 26 and runner.calls[0][0] == Run(MODELS[0], HIGH, 0)


def test_a_run_that_does_not_finish_is_an_error_and_not_an_endless_loop(tmp_path):
    with pytest.raises(RuntimeError, match="did not finish"):
        go(tmp_path, Runner(finishes=False))


def test_one_line_is_logged_for_each_run(tmp_path):
    lines = []
    go(tmp_path, Runner(), limit=2, log=lines.append)
    assert len(lines) == 2 and run_id(MODELS[0], LOW, 0) in lines[0] and "done" in lines[0] and run_id(MODELS[0], MID, 0) in lines[1]


def test_an_unknown_stage_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="stage"):
        go(tmp_path, Runner(), stage="everything")


def test_the_plan_is_shown_with_its_stage_the_chosen_rates_and_the_pending_runs(tmp_path):
    assert format_plan(plan(tmp_path)).splitlines()[:3] == ["stage: grid", "pending runs: 12", "  " + run_id(MODELS[0], LOW, 0)]
    go(tmp_path, Runner(), stage="grid")
    lines = format_plan(plan(tmp_path)).splitlines()
    assert lines[:2] == ["stage: seeds", "pending runs: 16"]
    assert lines[2:6] == [f"chosen {m}: lr {lr:g}" for m, lr in zip(MODELS, (MID, HIGH, LOW, MID))]
    assert lines[6] == "  " + run_id(MODELS[0], MID, 1) and len(lines) == 22


def test_a_finished_plan_shows_no_runs(tmp_path):
    go(tmp_path, Runner())
    assert format_plan(plan(tmp_path)).splitlines()[:2] == ["stage: done", "pending runs: 0"] and len(format_plan(plan(tmp_path)).splitlines()) == 6
