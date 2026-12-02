"""Run everything that is left of the benchmark: the learning-rate grid, then the seeds at the chosen rates.

The loop asks scripts.benchmark_stage.plan what is pending before every run, so that it moves from the grid to
the seeds by itself and a restart (a new Colab session) continues where the last one stopped. It stops at the
first run that fails: that run is left unfinished, and the next call runs it again."""
import argparse
import time

from scripts.benchmark_run import run_one
from scripts.benchmark_runs import run_id
from scripts.benchmark_stage import plan

STAGES = ("grid", "all")


def run_pending(root, data_folder, backend, code_commit, stage="all", limit=None, runner=run_one, log=print):
    """Run the pending runs one after another and return [(run, status), ...] for those run in this call.
    stage="grid" stops when the grid is finished (so that its results can be looked at first); stage="all"
    goes on with the seeds. limit caps how many runs start in this call (a Colab session has a time limit)."""
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, not {stage!r}")
    done = []
    while limit is None or len(done) < limit:
        result = plan(root)
        if result["stage"] == "done" or (stage == "grid" and result["stage"] != "grid"):
            break
        run = result["pending"][0]
        started = time.time()
        status = runner(run, root, data_folder, backend, code_commit)
        if run in plan(root)["pending"]:
            raise RuntimeError(f"{run_id(*run)} did not finish")
        done.append((run, status))
        log(f"{len(done)}: {status} {run_id(*run)} ({time.time() - started:.0f} s)")
    return done


def format_plan(result):
    """The plan as text: its stage, how many runs are pending, the rate chosen for each model (once the grid is
    finished) and the pending runs in running order."""
    lines = [f"stage: {result['stage']}", f"pending runs: {len(result['pending'])}"]
    lines += [f"chosen {model}: lr {lr:g}" for model, lr in (result["chosen"] or {}).items()]
    lines += [f"  {run_id(*run)}" for run in result["pending"]]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="Run the pending benchmark runs (grid first, then seeds).")
    p.add_argument("--root", required=True, help="where runs/ and checkpoints/ are (on Colab: a folder on Drive)")
    p.add_argument("--data", default="data/v2/final")
    p.add_argument("--stage", choices=STAGES, default="all")
    p.add_argument("--limit", type=int, default=None, help="run at most this many runs in this call")
    p.add_argument("--dry-run", action="store_true", help="only show what is pending")
    a = p.parse_args()
    if a.dry_run:
        print(format_plan(plan(a.root)))
        return
    from scripts.benchmark_torch import TorchBackend, code_commit
    run_pending(a.root, a.data, TorchBackend(), code_commit(), stage=a.stage, limit=a.limit)


if __name__ == "__main__":
    main()
