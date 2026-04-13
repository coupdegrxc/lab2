from pathlib import Path
import csv
import math
import sys

import matplotlib.pyplot as plt


def load_rows(report_path: Path) -> list[dict[str, str]]:
    with report_path.open("r", encoding="utf-8", newline="") as report_file:
        return list(csv.DictReader(report_file))


def build_series(rows: list[dict[str, str]], size: int) -> dict[int, tuple[list[int], list[int], list[float]]]:
    grouped: dict[int, list[dict[str, str]]] = {}
    for row in rows:
        if int(row["n"]) != size:
            continue
        cores = int(row["cores"])
        grouped.setdefault(cores, []).append(row)

    result: dict[int, tuple[list[int], list[int], list[float]]] = {}
    for cores, core_rows in grouped.items():
        core_rows.sort(key=lambda item: int(item["threads"]))
        threads = [int(item["threads"]) for item in core_rows]
        times = [int(item["time_ms"]) for item in core_rows]
        speedups = [float(item["speedup"]) for item in core_rows]
        result[cores] = (threads, times, speedups)

    return result


def main() -> int:
    root_dir = Path(__file__).resolve().parent.parent
    data_dir = root_dir / "benchmark_data"
    report_path = data_dir / "performance_report.csv"
    image_path = data_dir / "time_speedup_summary.png"

    if not report_path.exists():
        print("File benchmark_data/performance_report.csv not found")
        return 1

    rows = load_rows(report_path)
    if not rows:
        print("No rows found in performance_report.csv")
        return 1

    sizes = sorted({int(row["n"]) for row in rows})
    columns = 2
    figure, axes = plt.subplots(len(sizes), columns, figsize=(12, 4 * len(sizes)))
    if len(sizes) == 1:
        axes = [axes]

    for index, size in enumerate(sizes):
        time_axis = axes[index][0]
        speedup_axis = axes[index][1]
        series = build_series(rows, size)

        for cores, (threads, times, speedups) in sorted(series.items()):
            time_axis.plot(threads, times, marker="o", linewidth=2, label=f"cores={cores}")
            speedup_axis.plot(threads, speedups, marker="o", linewidth=2, label=f"cores={cores}")

        time_axis.set_title(f"n={size}: execution time")
        time_axis.set_xlabel("Threads")
        time_axis.set_ylabel("Time, ms")
        time_axis.grid(True, linestyle="--", alpha=0.5)
        time_axis.legend()

        speedup_axis.set_title(f"n={size}: speedup")
        speedup_axis.set_xlabel("Threads")
        speedup_axis.set_ylabel("Speedup")
        speedup_axis.grid(True, linestyle="--", alpha=0.5)
        speedup_axis.legend()

    figure.tight_layout()
    figure.savefig(image_path, dpi=150)
    print(f"Plot saved to {image_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
