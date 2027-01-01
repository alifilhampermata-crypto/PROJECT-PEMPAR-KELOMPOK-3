import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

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
    evaluate_on_smsa_test,
    run_pandas,
    run_joblib,
    run_dask,
)


def assert_equal_outputs(df_seq, agg_seq, df_par, agg_par, label: str):
    pd.testing.assert_frame_equal(df_seq, df_par, check_dtype=True)
    assert (df_seq["pred_sentiment"] == df_par["pred_sentiment"]).all(), f"{label}: label sentimen beda!"
    pd.testing.assert_frame_equal(agg_seq, agg_par, check_dtype=True)
    print(f"[LOLOS] {label}")


def run_distributed_local(client: Client, df: pd.DataFrame, model_future, npartitions: int):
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
    test_df = load_smsa_tsv("verified/topik_b/smsa_test.tsv")
    model = train_sentiment_model(train_df)
    acc = evaluate_on_smsa_test(model, test_df)
    print(f"Akurasi Split Test SmSA asli: {acc:.4f}")

    df = pd.read_csv("verified/topik_b/evaluasi_sintetis_685.csv")
    df_seq, agg_seq = run_pandas(df, model)

    # Uji joblib
    df_j, agg_j = run_joblib(df, model, n_jobs=4, n_chunks=8)
    assert_equal_outputs(df_seq, agg_seq, df_j, agg_j, "joblib (p=4, chunks=8)")

    # Uji Dask lokal (threads & processes)
    for sched in ("threads", "processes"):
        for part in (2, 8, 32):
            df_d, agg_d = run_dask(df, model, npartitions=part, scheduler=sched, num_workers=4)
            assert_equal_outputs(df_seq, agg_seq, df_d, agg_d, f"dask ({sched}, part={part})")

    # Uji Dask Distributed (LocalCluster p=4)
    cluster = LocalCluster(
        n_workers=4,
        threads_per_worker=1,
        memory_limit="750MiB",
        dashboard_address=None,
    )
    client = Client(cluster)
    try:
        model_future = client.scatter(model, broadcast=True)
        for part in (2, 8, 32):
            df_dist, agg_dist = run_distributed_local(client, df, model_future, npartitions=part)
            assert_equal_outputs(df_seq, agg_seq, df_dist, agg_dist, f"dask_distributed_local (p=4, part={part})")
    finally:
        client.close()
        cluster.close()