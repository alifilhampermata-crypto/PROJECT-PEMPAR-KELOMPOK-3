import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import csv
import gc
import statistics
import time
from pathlib import Path

import dask
import dask.dataframe as dd
import pandas as pd
from dask.distributed import Client, LocalCluster

dask.config.set({"dataframe.convert-string": False})

from src.pipeline import (
    _finalize,
    _process_chunk,
    load_smsa_tsv,
    train_sentiment_model,
)


def run_distributed(client: Client, df: pd.DataFrame, model_future, npartitions: int = 8):
    meta = df.iloc[:0].copy()
    meta["clean_text"] = pd.Series(dtype="object")
    meta["text_len"] = pd.Series(dtype="int64")
    meta["word_count"] = pd.Series(dtype="int64")
    meta["pred_sentiment"] = pd.Series(dtype="object")

    ddf = dd.from_pandas(df, npartitions=npartitions)
    res = ddf.map_partitions(_process_chunk, model=model_future, meta=meta)
    processed = client.compute(res, sync=True)
    return _finalize(processed)


if __name__ == "__main__":
    train_df = load_smsa_tsv("verified/topik_b/smsa_train.tsv")
    model = train_sentiment_model(train_df)

    # Catatan: memory_limit disesuaikan dengan RAM WSL2 (3.7 GB)
    cluster = LocalCluster(
        n_workers=4,
        threads_per_worker=1,
        memory_limit="750MiB",
        dashboard_address="127.0.0.1:8787",
    )
    client = Client(cluster)
    model_future = client.scatter(model, broadcast=True)

    datasets = {
        "685": "verified/topik_b/evaluasi_sintetis_685.csv",
        "10k": "verified/topik_b/evaluasi_benchmark_10000.csv",
        "100k": "verified/topik_b/evaluasi_benchmark_100000.csv",
    }

    rows = []
    for scale, path in datasets.items():
        df = pd.read_csv(path)
        for part in (2, 8, 32):
            # Warm-up
            _ = run_distributed(client, df, model_future, npartitions=part)
            gc.collect()

            times = []
            for run_id in range(1, 6):
                t0 = time.perf_counter()
                _ = run_distributed(client, df, model_future, npartitions=part)
                elapsed = time.perf_counter() - t0
                times.append(elapsed)
                rows.append({
                    "approach": "dask_distributed_local_p4",
                    "scale": scale,
                    "n_rows": len(df),
                    "npartitions": part,
                    "run_id": run_id,
                    "time_sec": round(elapsed, 6),
                })

            print(
                f"[{scale:>4} | dask_dist_local | part={part:<2}] "
                f"median={statistics.median(times):.4f}s "
                f"(mean={statistics.mean(times):.4f}±{statistics.stdev(times):.4f}s)"
            )

    out_path = Path("results/dask_distributed_local.csv")
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["approach", "scale", "n_rows", "npartitions", "run_id", "time_sec"]
        )
        writer.writeheader()
        writer.writerows(rows)

    client.close()
    cluster.close()
    print(f"Selesai! Log tersimpan di {out_path}")
