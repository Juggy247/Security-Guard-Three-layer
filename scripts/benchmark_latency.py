"""Inference latency of the four models: one prompt at a time, from text to attack probability.

summarize and measure are the tested part; main loads each model with the same code as the benchmark runs and times
it, so it is checked by running it (and, like the torch backend, has no unit test)."""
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
