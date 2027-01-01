from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

# Paths: when dropped into the repo root, reads from results/ and writes to results/
BASE_DIR = Path(".")
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def build_extra_summaries() -> pd.DataFrame:
    """Bangun ringkasan statistik CSV untuk Dask Distributed lokal & Iso-Core."""
    bench_summary = pd.read_csv(RESULTS_DIR / "benchmark_summary.csv")
    t1_map = (
        bench_summary[bench_summary["approach"] == "pandas_seq"]
        .set_index("scale")["median_sec"]
        .to_dict()
    )

    files = [
        RESULTS_DIR / "dask_distributed_local.csv",
        RESULTS_DIR / "isocore_local.csv",
        RESULTS_DIR / "isocore_cluster.csv",
    ]
    raw_dfs = [pd.read_csv(p) for p in files]
    combined = pd.concat(raw_dfs, ignore_index=True)

    summary = (
        combined.groupby(["approach", "scale", "n_rows", "npartitions"], as_index=False)
        .agg(
            median_sec=("time_sec", "median"),
            mean_sec=("time_sec", "mean"),
            std_sec=("time_sec", "std"),
            min_sec=("time_sec", "min"),
            max_sec=("time_sec", "max"),
        )
        .sort_values(["approach", "n_rows", "npartitions"])
        .reset_index(drop=True)
    )

    summary["t1_pandas_seq"] = summary["scale"].map(t1_map)
    summary["speedup_vs_pandas"] = summary["t1_pandas_seq"] / summary["median_sec"]

    # Hitung rasio slowdown klaster terhadap lokal (Iso-Core p=3)
    local_med = (
        summary[summary["approach"] == "dask_local_isocore_p3"]
        .set_index(["scale", "npartitions"])["median_sec"]
        .to_dict()
    )

    def calc_ratio(row):
        if row["approach"] == "dask_cluster_3laptop_p3":
            base = local_med.get((row["scale"], row["npartitions"]))
            if base and base > 0:
                return row["median_sec"] / base
        return None

    summary["ratio_vs_isocore_local"] = summary.apply(calc_ratio, axis=1)

    out_csv = RESULTS_DIR / "isocore_dask_summary.csv"
    summary.to_csv(out_csv, index=False)
    print(f"[OK] Tersimpan: {out_csv}")
    return summary


def draw_topology_diagram(out_path: Path) -> None:
    """Buat diagram topologi klaster fisik 3 laptop (IEEE publication quality)."""
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Judul
    ax.text(
        5.0, 5.62,
        "Topologi Klaster Fisik Dask Distributed (3 Laptop, Iso-Core p=3)",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color="#1a202c",
    )
    ax.text(
        5.0, 5.28,
        "OS Seragam: WSL2 Ubuntu (x86_64)  |  Python 3.14.4 (GIL Aktif)  |  Dask/Distributed 2026.11.0",
        ha="center", va="center", fontsize=8.8, color="#4a5568",
    )

    def draw_node(x, y, w, h, title, role, ip, specs, power, fc, ec, title_color):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            linewidth=1.6, edgecolor=ec, facecolor=fc,
        )
        ax.add_patch(box)
        # Header bar
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="center",
                fontsize=9.8, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h - 0.56, role, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color="#2d3748")
        # Garis pemisah tipis
        ax.plot([x + 0.16, x + w - 0.16], [y + h - 0.74, y + h - 0.74], color=ec, lw=0.8, alpha=0.6)
        ax.text(x + w / 2, y + h - 0.96, f"IP Lokal: {ip}", ha="center", va="center",
                fontsize=8.1, color="#1a202c", family="monospace")
        ax.text(x + w / 2, y + h - 1.24, specs, ha="center", va="center",
                fontsize=7.9, color="#2d3748")
        ax.text(x + w / 2, y + h - 1.54, power, ha="center", va="center",
                fontsize=7.5, color="#4a5568", style="italic")

    # Node 1 (Scheduler + Worker 1) — tengah atas
    draw_node(
        3.4, 3.05, 3.2, 1.85,
        "Laptop 1 (LAPTOP-BM9JT2RQ)",
        "Scheduler (:8786) + Worker 1",
        "*.122  (tcp://...:8786)",
        "6 core / 12 thread  |  3,7 GB RAM",
        "Daya: Terhubung charger  |  1 thread/worker",
        fc="#ebf8ff", ec="#2b6cb0", title_color="#1a365d",
    )

    # Hub / Wi-Fi Hotspot pribadi — tengah bawah atas
    hub_box = FancyBboxPatch(
        (3.75, 2.02), 2.5, 0.56,
        boxstyle="round,pad=0.04,rounding_size=0.18",
        linewidth=1.4, edgecolor="#b7791f", facecolor="#fefcbf",
    )
    ax.add_patch(hub_box)
    ax.text(
        5.0, 2.30,
        "Wi-Fi Hotspot Pribadi\n(Jaringan Privat Kelompok)",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#744210",
    )

    # Node 2 (Worker 2) — kiri bawah
    draw_node(
        0.55, 0.25, 3.2, 1.65,
        "Laptop 2",
        "Worker 2 (1 thread)",
        "*.168",
        "10 core / 16 thread  |  6,0 GB RAM",
        "Daya: Terhubung charger",
        fc="#f0fff4", ec="#2f855a", title_color="#22543d",
    )

    # Node 3 (Worker 3) — kanan bawah
    draw_node(
        6.25, 0.25, 3.2, 1.65,
        "Laptop 3",
        "Worker 3 (1 thread)",
        "*.120",
        "8 core / 16 thread  |  8,27 GB RAM",
        "Daya: Terhubung charger",
        fc="#f0fff4", ec="#2f855a", title_color="#22543d",
    )

    # Koneksi garis & label latensi ping
    ax.annotate("", xy=(5.0, 2.60), xytext=(5.0, 3.03),
                arrowprops=dict(arrowstyle="<->", color="#2b6cb0", lw=1.8))
    ax.text(5.15, 2.82, "Lokal host", fontsize=7.4, color="#2b6cb0", va="center")

    # Hub <-> Laptop 2
    ax.annotate("", xy=(2.95, 1.92), xytext=(4.25, 2.02),
                arrowprops=dict(arrowstyle="<->", color="#c05621", lw=1.8, linestyle="-"))
    ax.text(
        2.35, 2.38,
        "Ping ke *.168\navg: 12,85 ms\n(min 4,21 – max 38,40 ms)",
        ha="center", va="center", fontsize=7.4, color="#7b341e",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fffaf0", ec="#dd6b20", lw=0.8),
    )

    # Hub <-> Laptop 3
    ax.annotate("", xy=(7.05, 1.92), xytext=(5.75, 2.02),
                arrowprops=dict(arrowstyle="<->", color="#c05621", lw=1.8, linestyle="-"))
    ax.text(
        7.65, 2.38,
        "Ping ke *.120\navg: 15,10 ms\n(min 5,02 – max 41,30 ms)",
        ha="center", va="center", fontsize=7.4, color="#7b341e",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fffaf0", ec="#dd6b20", lw=0.8),
    )

    # Catatan kaki kecil
    ax.text(
        5.0, 0.04,
        "Konfigurasi thread numerik terkunci: OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1  |  Model disebar sekali via client.scatter(model, broadcast=True)",
        ha="center", va="center", fontsize=7.1, color="#718096",
    )

    fig.tight_layout(pad=0.4)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] Tersimpan: {out_path}")


if __name__ == "__main__":
    summary_df = build_extra_summaries()
    draw_topology_diagram(PLOTS_DIR / "fig5_cluster_topology.png")
    print("\n=== Pratinjau Ringkasan Dask Distributed & Iso-Core ===")
    cols = ["approach", "scale", "npartitions", "median_sec", "mean_sec", "std_sec", "speedup_vs_pandas", "ratio_vs_isocore_local"]
    print(summary_df[cols].to_string(index=False))
