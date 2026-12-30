import pandas as pd
from src.pipeline import (
    ID_COL,
    GROUP_COL,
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

    # Uji Dask threads & processes
    for sched in ("threads", "processes"):
        for part in (2, 8, 32):
            df_d, agg_d = run_dask(df, model, npartitions=part, scheduler=sched, num_workers=4)
            assert_equal_outputs(df_seq, agg_seq, df_d, agg_d, f"dask ({sched}, part={part})")
