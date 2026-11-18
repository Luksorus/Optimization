"""Построение графиков практики 7 по benchmark_results.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
LABELS = {
    "baseline": "Чистый Python",
    "numpy": "NumPy",
    "numba": "Numba",
    "numba_parallel": "Numba prange",
    "processes": "Процессы",
}
COLORS = {
    "baseline": "#64748b", "numpy": "#2563eb", "numba": "#16a34a",
    "numba_parallel": "#9333ea", "processes": "#ea580c",
}
MARKERS = {"baseline": "o", "numpy": "s", "numba": "^",
           "numba_parallel": "D", "processes": "P"}


def main():
    data = json.loads((ROOT / "benchmark_results.json").read_text(encoding="utf-8"))
    rows = {(r["size"], r["mode"], r["model"]): r for r in data["rows"]}
    sizes = data["environment"]["sizes"]
    models = tuple(LABELS)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for model in models:
        values = [rows[(size, "end_to_end", model)]["median_s"] * 1000 for size in sizes]
        axes[0].plot(sizes, values, marker=MARKERS[model], color=COLORS[model],
                     linewidth=2, label=LABELS[model])
        baseline = [rows[(size, "end_to_end", "baseline")]["median_s"] for size in sizes]
        speedup = [base / rows[(size, "end_to_end", model)]["median_s"]
                   for size, base in zip(sizes, baseline)]
        axes[1].plot(sizes, speedup, marker=MARKERS[model], color=COLORS[model],
                     linewidth=2, label=LABELS[model])
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.grid(True, alpha=.25)
        ax.legend(fontsize=8)
        ax.set_xlabel("Размер N")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Медиана end-to-end, мс")
    axes[0].set_title("Время обработки")
    axes[1].set_ylabel("Ускорение относительно Python")
    axes[1].set_title("Speedup")
    axes[1].axhline(1, color="#111827", linewidth=1, alpha=.5)
    fig.savefig(ROOT / "time_speedup.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for model in models:
        memory = [rows[(size, "end_to_end", model)]["peak_bytes"] / 1024
                  for size in sizes]
        axes[0].plot(sizes, memory, marker=MARKERS[model], color=COLORS[model],
                     linewidth=2, label=LABELS[model])
        baseline = [rows[(size, "core", "numba")]["median_s"] for size in sizes]
        parallel = [rows[(size, "core", "numba_parallel")]["median_s"] for size in sizes]
        if model == "numba_parallel":
            speedup = [a / b for a, b in zip(baseline, parallel)]
            axes[1].plot(sizes, speedup, marker=MARKERS[model], color=COLORS[model],
                         linewidth=2, label="Numba prange / Numba")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.grid(True, alpha=.25)
        ax.set_xlabel("Размер N")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Пик tracemalloc, КиБ")
    axes[0].set_title("Пиковая память")
    axes[0].set_ylabel("Пик tracemalloc, КиБ")
    axes[1].set_ylabel("Ускорение prange / Numba")
    axes[1].set_title("Параллелизм Numba")
    axes[1].axhline(1, color="#111827", linewidth=1, alpha=.5)
    axes[1].legend()
    fig.savefig(ROOT / "memory_parallel.png", dpi=180)
    plt.close(fig)

    cold = data["cold_warm"]
    warm = [rows[(1200, "core", model)]["median_s"] for model in ("numba", "numba_parallel")]
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    labels = ["Numba", "Numba prange"]
    x = range(2)
    bars1 = ax.bar([i - .18 for i in x], [r["time_s"] * 1000 for r in cold],
                   .36, label="Cold, первый вызов", color="#f59e0b")
    bars2 = ax.bar([i + .18 for i in x], [v * 1000 for v in warm],
                   .36, label="Warm, N=1200", color="#16a34a")
    ax.bar_label(bars1, fmt="%.1f", padding=3)
    ax.bar_label(bars2, fmt="%.3f", padding=3)
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("Время, мс")
    ax.set_title("Cold и warm вызовы Numba")
    ax.grid(axis="y", alpha=.25)
    ax.legend()
    fig.savefig(ROOT / "numba_cold_warm.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
