"""Inference latency of the four models: one prompt at a time, from text to attack probability.

summarize, measure, sample_prompts and run_rounds are the tested part. main loads the kept checkpoint of each model
with the same code as the benchmark runs and times it, so it is checked by running it (a short run first), and, like
the torch backend, has no unit test. Loading is not timed: the clock covers only tokenizing, the forward pass and the
softmax of one prompt."""
import argparse
import json
import os
import platform
import random
import subprocess
import time
from pathlib import Path

from scripts.benchmark_data import load_split
from scripts.benchmark_run import SETTINGS
from scripts.benchmark_runs import MODELS, run_id
from scripts.benchmark_stage import final_runs
from scripts.benchmark_train import checkpoint_folder


def summarize(times_ms):
    """Median, 95th percentile (linear interpolation), mean, standard deviation (n - 1; None for a single measurement),
    minimum and maximum of the measurements in ms."""
    if not times_ms:
        raise ValueError("no measurements to summarise")
    v = sorted(times_ms)
    k = (len(v) - 1) * 0.95
    low = int(k)
    p95 = v[low] + (v[min(low + 1, len(v) - 1)] - v[low]) * (k - low)
    mid = len(v) // 2
    mean = sum(v) / len(v)
    sd = (sum((x - mean) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else None
    return {"n": len(v), "median": v[mid] if len(v) % 2 else (v[mid - 1] + v[mid]) / 2, "p95": p95,
            "mean": mean, "sd": sd, "min": v[0], "max": v[-1]}


def measure(predict_one, texts, warmup=20, clock=time.perf_counter):
    """The milliseconds that predict_one takes for each text, one call per text. Before timing, predict_one runs
    `warmup` more times on the first texts (cycled), because the first calls are slower (memory, caches)."""
    for i in range(warmup):
        predict_one(texts[i % len(texts)])
    times = []
    for text in texts:
        start = clock()
        predict_one(text)
        times.append((clock() - start) * 1000)
    return times


def sample_prompts(rows, n, seed):
    """n different rows chosen with a fixed seed, the same ones whatever order the rows come in (they are sorted by
    their position in the file first), so that every model is timed on the same prompts."""
    if n > len(rows):
        raise ValueError(f"cannot take {n} prompts, there are only {len(rows)} prompts")
    return random.Random(seed).sample(sorted(rows, key=lambda r: r["row"]), n)


def run_rounds(predictors, texts, rounds=3, warmup=20, clock=time.perf_counter):
    """{name: [times of round 1, times of round 2, ...]} in ms. In each round every model in turn is warmed up and
    timed on the same texts, so that a busy moment of the machine falls on all the models, not on one of them."""
    out = {name: [] for name in predictors}
    for _ in range(rounds):
        for name, predict_one in predictors.items():
            out[name].append(measure(predict_one, texts, warmup, clock))
    return out


def _sysctl(key):
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment(torch, device, commit):
    """What the numbers were measured on: machine, software, precision and the number of CPU threads."""
    import tokenizers
    import transformers
    mac = platform.system() == "Darwin"
    return {"device": device.type, "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "cuda": torch.version.cuda if device.type == "cuda" else None,
            "chip": (_sysctl("machdep.cpu.brand_string") if mac else None) or platform.processor() or None,
            "memory_gb": round(int(_sysctl("hw.memsize")) / 2 ** 30) if mac and _sysctl("hw.memsize") else None,
            "logical_cpus": os.cpu_count(), "platform": platform.platform(), "machine": platform.machine(),
            "python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__, "precision": "float32",
            "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
            "code_commit": commit}


def main():
    p = argparse.ArgumentParser(description="Time the kept checkpoint of each model, one prompt at a time.")
    p.add_argument("--root", default="benchmark_out", help="the folder with runs/ and checkpoints/")
    p.add_argument("--data", default="data/v2/final")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--n", type=int, default=300, help="prompts, the same for every model")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--seed", type=int, default=0, help="seed of the choice of prompts")
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: the library's own choice)")
    p.add_argument("--out", default=None, help="default: <root>/latency_<device>.json")
    a = p.parse_args()

    import torch
    from scripts.benchmark_torch import TorchBackend, code_commit
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda was asked for but there is no GPU here")
    if a.threads:
        torch.set_num_threads(a.threads)
    backend = TorchBackend()
    backend.device = torch.device(a.device)
    final = final_runs(a.root)
    rows = sample_prompts(load_split(a.data, "validation"), a.n, a.seed)
    texts = [r["prompt"] for r in rows]

    predictors, info = {}, {}
    for model in MODELS:
        folder = checkpoint_folder(a.root, model)
        kept = json.loads((folder / "info.json").read_text(encoding="utf-8"))["run_id"]
        if kept != run_id(*final[model]):
            raise SystemExit(f"{folder} holds {kept}, the final run of {model} is {run_id(*final[model])}")
        net, tokenizer = backend.load(str(folder), 0)
        net.eval()
        predictors[model] = lambda text, net=net, tokenizer=tokenizer: backend.predict(net, tokenizer, [text], SETTINGS)[0]
        info[model] = {"run_id": kept, "parameters": sum(x.numel() for x in net.parameters()),
                       "tokens": [len(tokenizer(t, truncation=True, max_length=SETTINGS["max_length"])["input_ids"])
                                  for t in texts]}

    rounds = run_rounds(predictors, texts, a.rounds, a.warmup)
    result = {"environment": environment(torch, backend.device, code_commit()),
              "settings": {"prompts": a.n, "prompt_seed": a.seed, "rounds": a.rounds, "warmup_calls": a.warmup,
                           "batch_size": 1, "max_length": SETTINGS["max_length"], "split": "validation"},
              "prompt_rows": [r["row"] for r in rows], "models": {}}
    print(f"{'model':32s} {'params (M)':>10s} {'median':>8s} {'p95':>8s} {'mean':>8s} {'sd':>8s}   ms per prompt, {a.device}")
    for model in MODELS:
        pooled = summarize([t for r in rounds[model] for t in r])
        result["models"][model] = {**info[model], "rounds_ms": rounds[model], "pooled": pooled,
                                   "per_round": [summarize(r) for r in rounds[model]]}
        print(f"{model:32s} {info[model]['parameters'] / 1e6:10.1f} {pooled['median']:8.1f} {pooled['p95']:8.1f} "
              f"{pooled['mean']:8.1f} {pooled['sd']:8.1f}")
    out = Path(a.out or Path(a.root) / f"latency_{a.device}.json")
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
