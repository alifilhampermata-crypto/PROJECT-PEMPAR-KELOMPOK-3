import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import re
import numpy as np
import pandas as pd
import dask
import dask.dataframe as dd
dask.config.set({"dataframe.convert-string": False})
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

_CLEAN_RE = re.compile(r"[^a-z0-9\s]")
_SPACE_RE = re.compile(r"\s+")

ID_COL = "responden_id"
GROUP_COL = "jurusan"
TEXT_COL = "komentar_terbuka"


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = _CLEAN_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def load_smsa_tsv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", header=None, names=["text", "label"])


def train_sentiment_model(train_df: pd.DataFrame) -> Pipeline:
    """Latih TF-IDF + Logistic Regression pada split train SmSA."""
    with threadpool_limits(limits=1):
        cleaned = train_df["text"].map(clean_text)
        model = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=10000, ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=500, random_state=42)),
        ])
        model.fit(cleaned, train_df["label"])
    return model


def evaluate_on_smsa_test(model: Pipeline, test_df: pd.DataFrame) -> float:
    """Evaluasi akurasi hanya pada split test SmSA asli."""
    with threadpool_limits(limits=1):
        cleaned = test_df["text"].map(clean_text)
        preds = model.predict(cleaned)
    return float(accuracy_score(test_df["label"], preds))


def _process_chunk(chunk: pd.DataFrame, model: Pipeline) -> pd.DataFrame:
    """Fungsi inti ETL + prediksi sentimen per potongan (chunk/partisi)."""
    with threadpool_limits(limits=1):
        out = chunk.copy()
        out["clean_text"] = out[TEXT_COL].map(clean_text)
        out["text_len"] = out["clean_text"].str.len().astype("int64")
        out["word_count"] = out["clean_text"].str.split().str.len().astype("int64")
        out = out[out["word_count"] > 0].copy()
        if len(out) > 0:
            out["pred_sentiment"] = model.predict(out["clean_text"])
        else:
            out["pred_sentiment"] = pd.Series(dtype="object")
    return out


def _finalize(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Urutkan deterministik agar lolos pandas.testing.assert_frame_equal."""
    df_sorted = df.sort_values(by=ID_COL, kind="mergesort").reset_index(drop=True)
    agg_df = (
        df_sorted.groupby([GROUP_COL, "pred_sentiment"], as_index=False)
        .agg(
            jumlah_komentar=(ID_COL, "count"),
            rata_skor_materi=("skor_materi", "mean"),
            rata_panjang_kata=("word_count", "mean"),
        )
        .sort_values(by=[GROUP_COL, "pred_sentiment"], kind="mergesort")
        .reset_index(drop=True)
    )
    return df_sorted, agg_df


def run_pandas(df: pd.DataFrame, model: Pipeline) -> tuple[pd.DataFrame, pd.DataFrame]:
    processed = _process_chunk(df, model)
    return _finalize(processed)


def run_joblib(
    df: pd.DataFrame,
    model: Pipeline,
    n_jobs: int = 4,
    n_chunks: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    idx_chunks = np.array_split(np.arange(len(df)), n_chunks)
    chunks = [df.iloc[idx] for idx in idx_chunks if len(idx) > 0]
    parts = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_process_chunk)(c, model) for c in chunks
    )
    processed = pd.concat(parts, ignore_index=True)
    return _finalize(processed)


def run_dask(
    df: pd.DataFrame,
    model: Pipeline,
    npartitions: int = 8,
    scheduler: str = "threads",
    num_workers: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    meta = df.iloc[:0].copy()
    meta["clean_text"] = pd.Series(dtype="object")
    meta["text_len"] = pd.Series(dtype="int64")
    meta["word_count"] = pd.Series(dtype="int64")
    meta["pred_sentiment"] = pd.Series(dtype="object")

    ddf = dd.from_pandas(df, npartitions=npartitions)
    result_ddf = ddf.map_partitions(_process_chunk, model=model, meta=meta)
    processed = result_ddf.compute(scheduler=scheduler, num_workers=num_workers)
    return _finalize(processed)
