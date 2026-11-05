from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
ORIGINAL = ROOT / "RPKApp4" / "original" / "Program.cs"
REFACTORED = ROOT / "RPKApp4" / "refactored" / "Program.cs"


def metrics(path: Path) -> dict[str, int]:
    text = path.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    code_lines = [line for line in lines if line.strip() and not line.strip().startswith("//")]
    methods = []
    current = None
    depth = 0
    start = 0
    for index, line in enumerate(lines, 1):
        if current is None and re.search(r"\b(?:public|private|protected|internal)\b.*\([^;]*\)\s*(?:=>|\{|$)", line):
            current = index
            start = index
            depth = line.count("{") - line.count("}")
        elif current is not None:
            depth += line.count("{") - line.count("}")
            if depth <= 0 and "}" in line:
                methods.append((start, index))
                current = None
    method_lengths = [end - start + 1 for start, end in methods]
    decisions = len(re.findall(r"\b(if|for|foreach|while|case|catch)\b|&&|\|\|", text))
    return {
        "total_lines": len(lines),
        "code_lines": len(code_lines),
        "method_count": len(methods),
        "max_method_lines": max(method_lengths, default=0),
        "cyclomatic_estimate": decisions + 1,
    }


def make_chart(data: dict[str, dict[str, int]]) -> None:
    labels = ["Исходный", "После рефакторинга"]
    keys = [
        ("code_lines", "Строки кода"),
        ("max_method_lines", "Максимальный размер метода"),
        ("cyclomatic_estimate", "Цикломатическая оценка"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for axis, (key, title) in zip(axes, keys):
        values = [data["original"][key], data["refactored"][key]]
        bars = axis.bar(labels, values, color=["#c45a5a", "#4f81bd"])
        axis.set_title(title, fontsize=10)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, value, str(value), ha="center", va="bottom")
    fig.suptitle("Статические метрики RPKApp4", fontsize=14)
    fig.tight_layout()
    fig.savefig(ROOT / "refactoring_metrics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_responsibility_chart() -> None:
    labels = ["Program\nисходный", "Program\nпосле", "Middleware", "Validator", "Registration", "Notification", "Authentication"]
    values = [6, 2, 1, 2, 2, 1, 3]
    fig, axis = plt.subplots(figsize=(10, 4.5))
    bars = axis.bar(labels, values, color=["#c45a5a"] + ["#4f81bd"] * 6)
    axis.set_title("Распределение ответственности между компонентами")
    axis.set_ylabel("Количество задач")
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    for bar, value in zip(bars, values):
        axis.text(bar.get_x() + bar.get_width() / 2, value, str(value), ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(ROOT / "responsibility_split.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

def main() -> None:
    data = {"original": metrics(ORIGINAL), "refactored": metrics(REFACTORED)}
    (ROOT / "metrics.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    make_chart(data)
    print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


