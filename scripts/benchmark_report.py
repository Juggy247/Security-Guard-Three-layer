"""Write the stage-one result report (Markdown) from the finished runs.

Nothing is chosen here: collect takes the learning rates, final runs and thresholds from validation, and the test
rows are only scored. The seed of the bootstrap is fixed, so the same files give the same report."""
import argparse
from pathlib import Path

from scripts.benchmark_analysis import collect
from scripts.benchmark_data import load_split
from scripts.benchmark_tables import render


def main():
    p = argparse.ArgumentParser(description="Write the result tables of the benchmark as Markdown.")
    p.add_argument("--root", default="benchmark_out", help="the folder with runs/")
    p.add_argument("--data", default="data/v2/final")
    p.add_argument("--out", default="benchmark_out/tables.md")
    p.add_argument("--target-fpr", type=float, default=0.05)
    p.add_argument("--n-boot", type=int, default=1000)
    a = p.parse_args()
    result = collect(a.root, load_split(a.data, "validation"), load_split(a.data, "test"),
                     target_fpr=a.target_fpr, n_boot=a.n_boot)
    Path(a.out).write_text(render(result, a.target_fpr), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
