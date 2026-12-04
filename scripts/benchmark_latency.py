"""Inference latency of the four models: one prompt at a time, from text to attack probability.

summarize and measure are the tested part; main loads each model with the same code as the benchmark runs and times
it, so it is checked by running it (and, like the torch backend, has no unit test)."""
import random
import time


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
