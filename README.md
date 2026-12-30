# Topik B: Pipeline ETL & Analisis Sentimen Data Evaluasi (Pandas, Joblib, Dask)

Proyek Akhir Mata Kuliah **Pemrograman Paralel (Berbasis Python)** — Analisis empiris performa pipeline ETL dan analisis sentimen komentar berbahasa Indonesia menggunakan metode **Opsi (a): TF-IDF + Logistic Regression** pada Pandas sekuensial, `joblib`, Dask (`threads`/`processes`), dan `Dask Distributed` (`LocalCluster`).

## 1. Spesifikasi Lingkungan Pengujian

Berdasarkan hasil `python cek_lingkungan.py`:

| Parameter | Nilai |
| :--- | :--- |
| Hostname | `LAPTOP-BM9JT2RQ` |
| Sistem Operasi | `Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.43` |
| Arsitektur / CPU | `x86_64` (6 core fisik / 12 core logis) |
| RAM (terlihat di WSL2) | `3.7 GB` |
| Versi Python | `3.14.4` (`gil_aktif: true` — build standar) |
| Sidik Jari Lingkungan | `ad6cf43b240a73b2` |
| Pustaka Utama | `numpy 2.5.5`, `pandas 3.1.2`, `pyarrow 27.0.0`, `scikit-learn 1.10.0`, `joblib 1.6.0`, `dask 2026.11.0`, `distributed 2026.11.0` |

*Catatan:* Seluruh eksperimen dijalankan dengan penguncian thread numerik (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, dan `threadpoolctl.threadpool_limits(limits=1)`).

## 2. Struktur Repositori

- `src/pipeline.py` — Implementasi pipeline ETL + model TF-IDF & Logistic Regression (Pandas, `joblib`, Dask).
- `tests/test_correctness.py` — Uji kriteria kebenaran (`pandas.testing.assert_frame_equal` setelah sorting + label sentimen identik 100%).
- `bench/run_benchmark.py` — Harness pengukuran Pandas, `joblib`, dan Dask (`threads` & `processes`, partisi `2, 8, 32`).
- `bench/run_dask_distributed.py` — Harness pengukuran `Dask Distributed` (`LocalCluster`, `n_workers=4`, `client.scatter(model)`).
- `results/` — Log CSV mentah (`benchmark_raw.csv`, `dask_distributed_local.csv`), ringkasan metrik (`benchmark_summary.csv`), skrip `make_plots.py`, dan grafik di `results/plots/`.
- `download_verified_datasets.py` — Skrip verifikasi & generator dataset ber-seed (data primer institusi **tidak** diunggah ke repositori ini).
- `cek_lingkungan.py` — Skrip pemeriksa keseragaman lingkungan dan `SIDIK_JARI` antar-node.
- `requirements.lock` — Daftar versi pustaka yang dikunci.

## 3. Langkah Reproduksi (Satu Perintah per Tahap)

```bash
# 1. Buat & aktifkan virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock

# 2. Verifikasi paket data Topik B
python download_verified_datasets.py verify --topik B

# 3. Uji kriteria kebenaran (wajib LOLOS semua)
python -m tests.test_correctness

# 4. Jalankan benchmark utama (warm-up terpisah, 5 run, Peak RAM via psutil)
python -m bench.run_benchmark

# 5. Jalankan benchmark Dask Distributed (LocalCluster)
python -m bench.run_dask_distributed

# 6. Hasilkan ringkasan metrik & 3 grafik wajib dari CSV mentah
python results/make_plots.py


