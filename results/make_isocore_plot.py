import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Baca data CSV Iso-Core
local_path = Path("results/isocore_local.csv")
cluster_path = Path("results/isocore_cluster.csv")

df_local = pd.read_csv(local_path)
df_cluster = pd.read_csv(cluster_path)

# Gabungkan dan hitung statistik (median, mean, std)
df = pd.concat([df_local, df_cluster], ignore_index=True)

summary = (
    df.groupby(["scale", "n_rows", "npartitions", "approach"], as_index=False)
    .agg(
        median_sec=("time_sec", "median"),
        mean_sec=("time_sec", "mean"),
        std_sec=("time_sec", "std"),
    )
)

scales = [("685", "685 baris"), ("10k", "10.000 baris"), ("100k", "100.000 baris")]
partitions = [2, 8, 32]

local_key = "dask_local_isocore_p3"
cluster_key = "dask_cluster_3laptop_p3"

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), sharey=False)
x = np.arange(len(partitions))
width = 0.36

color_local = "#2B6CB0"    # biru
color_cluster = "#C53030"  # merah

for ax, (scale_code, scale_label) in zip(axes, scales):
    sub = summary[summary["scale"] == scale_code]

    local_meds, local_stds = [], []
    cluster_meds, cluster_stds = [], []

    for p in partitions:
        row_l = sub[(sub["approach"] == local_key) & (sub["npartitions"] == p)]
        row_c = sub[(sub["approach"] == cluster_key) & (sub["npartitions"] == p)]

        local_meds.append(row_l["median_sec"].values[0] if not row_l.empty else 0.0)
        local_stds.append(row_l["std_sec"].values[0] if not row_l.empty else 0.0)

        cluster_meds.append(row_c["median_sec"].values[0] if not row_c.empty else 0.0)
        cluster_stds.append(row_c["std_sec"].values[0] if not row_c.empty else 0.0)

    bars_l = ax.bar(
        x - width / 2,
        local_meds,
        width,
        yerr=local_stds,
        capsize=3,
        label="Lokal (3 worker)",
        color=color_local,
        edgecolor="white",
        linewidth=0.6,
        zorder=3,
    )
    bars_c = ax.bar(
        x + width / 2,
        cluster_meds,
        width,
        yerr=cluster_stds,
        capsize=3,
        label="Klaster 3 Laptop (3 worker)",
        color=color_cluster,
        edgecolor="white",
        linewidth=0.6,
        zorder=3,
    )

    # Label nilai median di atas ujung error bar
    for bar, err in zip(bars_l, local_stds):
        h = bar.get_height()
        ax.annotate(
            f"{h:.2f}s" if h >= 1 else f"{h:.3f}s",
            xy=(bar.get_x() + bar.get_width() / 2, h + err),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    for bar, err in zip(bars_c, cluster_stds):
        h = bar.get_height()
        ax.annotate(
            f"{h:.2f}s" if h >= 1 else f"{h:.3f}s",
            xy=(bar.get_x() + bar.get_width() / 2, h + err),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    ax.set_title(f"Skala: {scale_label}", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Jumlah Partisi (npartitions)", fontsize=9.5)
    ax.set_xticks(x)
    ax.set_xticklabels([str(p) for p in partitions])
    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Beri ruang di atas agar label dan error bar tidak terpotong
    ymax = max(
        max(h + e for h, e in zip(local_meds, local_stds)),
        max(h + e for h, e in zip(cluster_meds, cluster_stds)),
    )
    ax.set_ylim(0, ymax * 1.22)

axes[0].set_ylabel("Waktu Eksekusi Median (detik)", fontsize=10)

# Legenda tunggal di atas
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="upper center",
    ncol=2,
    frameon=False,
    fontsize=10,
    bbox_to_anchor=(0.5, 0.99),
)

fig.suptitle(
    "Perbandingan Uji Iso-Core: Dask Lokal (p=3) vs. Klaster 3 Laptop (p=3)",
    fontsize=12.5,
    fontweight="bold",
    y=1.06,
)

plt.tight_layout(rect=[0, 0, 1, 0.92])

out_dir = Path("results/plots")
out_dir.mkdir(parents=True, exist_ok=True)
out_file = out_dir / "fig4_isocore.png"
fig.savefig(out_file, dpi=300, bbox_inches="tight")
print(f"Grafik berhasil disimpan ke {out_file}")