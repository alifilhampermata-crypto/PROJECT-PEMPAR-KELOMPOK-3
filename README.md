README.md

ALIF ILHAM PERMATA - 2411511012

MUHAMMAD ZULVI PRAWIRA - 2411512020

ADAM MAULANA - 2411513032


# Topik B: Pipeline ETL & Analisis Sentimen Data Evaluasi (Pandas, Joblib, Dask)

Proyek Akhir Mata Kuliah **Pemrograman Paralel (Berbasis Python)** — Analisis empiris performa pipeline ETL dan analisis sentimen komentar berbahasa Indonesia menggunakan metode **Opsi (a): TF-IDF + Logistic Regression** pada Pandas sekuensial, `joblib`, Dask (`threads`/`processes`), dan `Dask Distributed` (`LocalCluster` serta klaster 3 laptop).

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
- `bench/run_isocore.py` — Harness pengujian perbandingan *Iso-Core* (`p=3` lokal vs klaster 3 laptop).
- `results/` — Log CSV mentah (`benchmark_raw.csv`, `dask_distributed_local.csv`, `isocore_local.csv`, `isocore_cluster.csv`), ringkasan metrik (`benchmark_summary.csv`), log uji kebenaran (`correctness_output.txt`), skrip plot (`make_plots.py`, `make_isocore_plot.py`), dan grafik di `results/plots/`.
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

# 3. Uji kriteria kebenaran (wajib LOLOS semua) & simpan log
PYTHONPATH=. python tests/test_correctness.py | tee results/correctness_output.txt

# 4. Jalankan benchmark utama (warm-up terpisah, 5 run, Peak RAM via psutil)
python -m bench.run_benchmark

# 5. Jalankan benchmark Dask Distributed (LocalCluster)
python -m bench.run_dask_distributed

# 6. Hasilkan ringkasan metrik & grafik fig1–fig3 dari CSV mentah
python results/make_plots.py

# 7. Jalankan uji Iso-Core (lokal p=3 & klaster 3 laptop) serta buat fig4
python -m bench.run_isocore --mode local
# Untuk mode klaster, jalankan dask-scheduler & dask-worker di 3 laptop terlebih dahulu
python results/make_isocore_plot.py

```

## 4. Uji Iso-Core Klaster 3 Laptop (Topologi & Ringkasan Hasil)

Eksperimen perbandingan *Iso-Core* dijalankan dengan konfigurasi identik **3 worker (1 thread/worker)** pada jaringan lokal Wi-Fi/hotspot pribadi.

| Node | Suffix IP Lokal | Peran | CPU (Fisik / Logis) | RAM | Mode Daya |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Laptop 1 (`LAPTOP-BM9JT2RQ`) | `.122` | Scheduler + Worker 1 | 6 core / 12 thread | 3.7 GB (WSL2) | Terhubung charger |
| Laptop 2 | `.168` | Worker 2 | 10 core / 16 thread |  6.0 GB (WSL2) | Terhubung charger |
| Laptop 3 | `.120` | Worker 3 | 8 core / 16 thread | 8.27 GB (WSL2) | Terhubung charger |

- **Media koneksi:** Wi-Fi Hotspot pribadi : latensi ping ke .168: avg 12.85 ms, min–max 4.21–38.40 ms; ke .120: avg 15.10 ms, min–max 5.02–41.30 ms 
- **Validasi kebenaran & akurasi:** Seluruh pendekatan (`joblib`, `dask threads`, `dask processes` pada partisi `2, 8, 32`) lolos uji kebenaran dengan **akurasi *split test* SmSA asli sebesar 0.7640 (76,40%)**. Bukti output tersimpan di `results/correctness_output.txt`.
- **Visualisasi:**
  - `results/plots/fig1_time_vs_size.png` — Waktu eksekusi vs ukuran data.
  - `results/plots/fig2_peak_ram.png` — Perbandingan *peak RAM*.
  - `results/plots/fig3_dask_partitions.png` — Pengaruh variasi jumlah partisi Dask.
  - `results/plots/fig4_isocore.png` — Perbandingan *Iso-Core* lokal (`p=3`) vs klaster 3 laptop (`p=3`).

## 5. Pengungkapan Penggunaan AI

Proyek ini menggunakan bantuan asisten AI (Google Gemini) untuk debugging kode, penyusunan skrip visualisasi (`make_isocore_plot.py`), perapian struktur `README.md`, dan diskusi analisis performa. Seluruh eksekusi eksperimen, validasi kebenaran (`tests/test_correctness.py`), serta verifikasi data hasil pengujian dijalankan dan diperiksa secara mandiri oleh tim.
