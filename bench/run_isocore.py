import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import csv
import gc
import statistics
import sys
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
    if len(sys.argv) < 2 or sys.argv[1] not in ("cluster", "local"):
        print("Pemakaian:")
        print("  python -m bench.run_isocore cluster tcp://192.168.38.122:8786")
        print("  python -m bench.run_isocore local")
        sys.exit(1)

    mode = sys.argv[1]
    cluster = None

    if mode == "cluster":
        if len(sys.argv) < 3:
            print("Masukkan alamat scheduler, contoh: tcp://192.168.38.122:8786")
            sys.exit(1)
        scheduler_addr = sys.argv[2]
        client = Client(scheduler_addr)
        approach_name = "dask_cluster_3laptop_p3"
        out_path = Path("results/isocore_cluster.csv")
    else:
        cluster = LocalCluster(
            n_workers=3,
            threads_per_worker=1,
            memory_limit="750MiB",
            dashboard_address=None,
        )
        client = Client(cluster)
        approach_name = "dask_local_isocore_p3"
        out_path = Path("results/isocore_local.csv")

    print(f"Mode: {mode} | Workers terhubung: {len(client.scheduler_info()['workers'])}")

    train_df = load_smsa_tsv("verified/topik_b/smsa_train.tsv")
    model = train_sentiment_model(train_df)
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
            _ = run_distributed(client, df, model_future, npartitions=part)
            gc.collect()

            times = []
            for run_id in range(1, 6):
                t0 = time.perf_counter()
                _ = run_distributed(client, df, model_future, npartitions=part)
                elapsed = time.perf_counter() - t0
                times.append(elapsed)
                rows.append({
                    "approach": approach_name,
                    "scale": scale,
                    "n_rows": len(df),
                    "npartitions": part,
                    "run_id": run_id,
                    "time_sec": round(elapsed, 6),
                })

            print(
                f"[{scale:>4} | {approach_name} | part={part:<2}] "
                f"median={statistics.median(times):.4f}s "
                f"(mean={statistics.mean(times):.4f}±{statistics.stdev(times):.4f}s)"
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["approach", "scale", "n_rows", "npartitions", "run_id", "time_sec"]
        )
        writer.writeheader()
        writer.writerows(rows)

    client.close()
    if cluster is not None:
        cluster.close()
    print(f"Selesai! Log tersimpan di {out_path}")
