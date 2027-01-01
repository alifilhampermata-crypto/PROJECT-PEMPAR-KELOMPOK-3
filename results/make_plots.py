from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

CSV_PATH = Path("results/benchmark_raw.csv")
OUT_DIR = Path("results/plots")
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH)

# Hitung median & mean±std per skenario
summary = (
    df.groupby(["scale", "n_rows", "approach", "npartitions"], as_index=False)
    .agg(
        median_sec=("time_sec", "median"),
        mean_sec=("time_sec", "mean"),
        std_sec=("time_sec", "std"),
        median_ram_mb=("peak_ram_mb", "median"),
    )
    .sort_values(["n_rows", "approach", "npartitions"])
)

# 1. Absolute Speedup (terhadap baseline sekuensial murni: pandas_seq)
base_abs = summary[summary["approach"] == "pandas_seq"][["n_rows", "median_sec"]].rename(
    columns={"median_sec": "t1_abs"}
)
summary = summary.merge(base_abs, on="n_rows", how="left")
summary["speedup_abs"] = summary["t1_abs"] / summary["median_sec"]

# 2. Relative Speedup (terhadap kode paralel p=1: joblib_p1)
base_rel = summary[summary["approach"] == "joblib_p1"][["n_rows", "median_sec"]].rename(
    columns={"median_sec": "t1_rel"}
)
summary = summary.merge(base_rel, on="n_rows", how="left")
summary["speedup_rel"] = summary["t1_rel"] / summary["median_sec"]


def calc_eff(row):
    if "p4" in row["approach"]:
        return row["speedup_abs"] / 4.0
    return 1.0


def calc_kf(row):
    if "p4" in row["approach"] and row["speedup_abs"] > 0:
        p = 4.0
        return (1.0 / row["speedup_abs"] - 1.0 / p) / (1.0 - 1.0 / p)
    return 0.0


summary["efficiency_p4"] = summary.apply(calc_eff, axis=1)
summary["karp_flatt"] = summary.apply(calc_kf, axis=1)
summary.to_csv("results/benchmark_summary.csv", index=False)

print("=== RINGKASAN METRIK (Absolute vs pandas_seq & Relative vs joblib_p1) ===")
cols = [
    "scale", "approach", "npartitions", "median_sec",
    "speedup_abs", "speedup_rel", "efficiency_p4", "karp_flatt", "median_ram_mb",
]
print(summary[cols].to_string(index=False))

# 1. Grafik Waktu Eksekusi vs Ukuran Data (partisi 8 untuk Dask sebagai representasi utama)
fig, ax = plt.subplots(figsize=(8, 5))
plot_defs = [
    ("pandas_seq", 1, "Pandas Sekuensial"),
    ("joblib_p4", 4, "joblib (p=4)"),
    ("dask_threads_p4", 8, "Dask Threads (p=4, part=8)"),
    ("dask_processes_p4", 8, "Dask Processes (p=4, part=8)"),
]
for app, part, label in plot_defs:
    sub = summary[(summary["approach"] == app) & (summary["npartitions"] == part)].sort_values("n_rows")
    ax.plot(sub["n_rows"], sub["median_sec"], marker="o", linewidth=2, label=label)

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Jumlah Baris Data (log scale)")
ax.set_ylabel("Waktu Eksekusi Median (detik, log scale)")
ax.set_title("Waktu Eksekusi vs. Ukuran Data (Topik B)")
ax.grid(True, which="both", linestyle="--", alpha=0.4)
ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "fig1_time_vs_size.png", dpi=200)
plt.close(fig)

# 2. Grouped Bar Chart: Peak RAM (MB)
ram_apps = [
    ("pandas_seq", 1, "Pandas"),
    ("joblib_p4", 4, "joblib p=4"),
    ("dask_threads_p4", 8, "Dask Threads (p=8)"),
    ("dask_processes_p4", 8, "Dask Processes (p=8)"),
]
scales = ["685", "10k", "100k", "500k"]
x = range(len(scales))
width = 0.2

fig, ax = plt.subplots(figsize=(9, 5))
for idx, (app, part, label) in enumerate(ram_apps):
    vals = []
    for s in scales:
        row = summary[(summary["scale"] == s) & (summary["approach"] == app) & (summary["npartitions"] == part)]
        vals.append(float(row["median_ram_mb"].iloc[0]) if len(row) else 0.0)
    offsets = [i + (idx - 1.5) * width for i in x]
    ax.bar(offsets, vals, width=width, label=label)

ax.set_xticks(list(x))
ax.set_xticklabels(scales)
ax.set_xlabel("Ukuran Dataset (baris)")
ax.set_ylabel("Peak RAM Median (MB)")
ax.set_title("Perbandingan Peak RAM per Pendekatan (psutil)")
ax.grid(True, axis="y", linestyle="--", alpha=0.4)
ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "fig2_peak_ram.png", dpi=200)
plt.close(fig)

# 3. Pengaruh Jumlah Partisi Dask (2, 8, 32) pada 100k & 500k
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=False)
for ax, scale in zip(axes, ["100k", "500k"]):
    for app, label in [("dask_threads_p4", "Dask Threads"), ("dask_processes_p4", "Dask Processes")]:
        sub = summary[(summary["scale"] == scale) & (summary["approach"] == app)].sort_values("npartitions")
        ax.plot(sub["npartitions"], sub["median_sec"], marker="o", linewidth=2, label=label)
    ax.set_xticks([2, 8, 32])
    ax.set_xlabel("Jumlah Partisi Dask")
    ax.set_ylabel("Waktu Eksekusi Median (detik)")
    ax.set_title(f"Pengaruh Partisi ({scale} baris)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

fig.tight_layout()
fig.savefig(OUT_DIR / "fig3_dask_partitions.png", dpi=200)
plt.close(fig)

print(f"\nGrafik tersimpan di {OUT_DIR}/:")
for p in sorted(OUT_DIR.glob("*.png")):
    print(" -", p)
