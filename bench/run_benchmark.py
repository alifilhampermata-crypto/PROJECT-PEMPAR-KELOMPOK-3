import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import csv
import gc
import statistics
import threading
import time
from pathlib import Path

import pandas as pd
import psutil

from src.pipeline import (
    load_smsa_tsv,
    train_sentiment_model,
    evaluate_on_smsa_test,
    run_pandas,
    run_joblib,
    run_dask,
)


class PeakMemoryMonitor:
    def __init__(self, interval: float = 0.01):
        self.interval = interval
        self.proc = psutil.Process(os.getpid())
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)

    def _rss_total(self) -> int:
        total = 0
        try:
            total += self.proc.memory_info().rss
            for child in self.proc.children(recursive=True):
                try:
                    total += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        return total

    def _poll(self):
        while not self._stop.is_set():
            rss = self._rss_total()
            if rss > self.peak_bytes:
                self.peak_bytes = rss
            time.sleep(self.interval)

    def __enter__(self):
        self.peak_bytes = self._rss_total()
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        self._thread.join()

    @property
    def peak_mb(self) -> float:
        return self.peak_bytes / (1024 * 1024)


def run_scenario(name: str, scale: str, n_rows: int, npartitions: int, fn, n_runs: int = 5):
    # Warm-up terpisah
    _ = fn()
    gc.collect()

    times, rams, rows = [], [], []
    for run_id in range(1, n_runs + 1):
        gc.collect()
        with PeakMemoryMonitor(interval=0.01) as mem:
            t0 = time.perf_counter()
            _ = fn()
            elapsed = time.perf_counter() - t0
        times.append(elapsed)
        rams.append(mem.peak_mb)
        rows.append({
            "approach": name,
            "scale": scale,
            "n_rows": n_rows,
            "npartitions": npartitions,
            "run_id": run_id,
            "time_sec": round(elapsed, 6),
            "peak_ram_mb": round(mem.peak_mb, 2),
        })

    print(
        f"[{scale:>6} | {name:<22} | part={npartitions:<2}] "
        f"median={statistics.median(times):.4f}s "
        f"(mean={statistics.mean(times):.4f}±{statistics.stdev(times):.4f}s) | "
        f"peak_ram={statistics.median(rams):.1f} MB"
    )
    return rows


if __name__ == "__main__":
    train_df = load_smsa_tsv("verified/topik_b/smsa_train.tsv")
    test_df = load_smsa_tsv("verified/topik_b/smsa_test.tsv")
    model = train_sentiment_model(train_df)
    acc = evaluate_on_smsa_test(model, test_df)
    print(f"Akurasi Split Test SmSA Asli: {acc:.4f}\n")

    datasets = {
        "685": "verified/topik_b/evaluasi_sintetis_685.csv",
        "10k": "verified/topik_b/evaluasi_benchmark_10000.csv",
        "100k": "verified/topik_b/evaluasi_benchmark_100000.csv",
        "500k": "verified/topik_b/evaluasi_benchmark_500000.csv",
    }

    all_rows = []
    for scale, path in datasets.items():
        df = pd.read_csv(path)
        n = len(df)
        all_rows += run_scenario("pandas_seq", scale, n, 1, lambda d=df: run_pandas(d, model))
        all_rows += run_scenario("joblib_p1", scale, n, 1, lambda d=df: run_joblib(d, model, n_jobs=1, n_chunks=1))
        all_rows += run_scenario("joblib_p4", scale, n, 4, lambda d=df: run_joblib(d, model, n_jobs=4, n_chunks=8))
        for sched in ("threads", "processes"):
            for part in (2, 8, 32):
                all_rows += run_scenario(
                    f"dask_{sched}_p4",
                    scale,
                    n,
                    part,
                    lambda d=df, s=sched, p=part: run_dask(d, model, npartitions=p, scheduler=s, num_workers=4),
                )

    out_path = Path("results/benchmark_raw.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["approach", "scale", "n_rows", "npartitions", "run_id", "time_sec", "peak_ram_mb"]
        )
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nSelesai! Log mentah tersimpan di {out_path}")
