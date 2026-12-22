"""Verify the shipped five-fold reports without training or data downloads."""
import csv
import json
import math
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLD_LOGS = {
    "repro_fc": 8, "repro_fl": 8, "cnn_results": 4, "moment_results": 8,
    "run_ablation_results": 108, "run_fc_results": 29, "run_obs_results": 96,
    "run_stride_results": 36, "run_tim10_results": 8,
}
BASELINES = {
    "fc": ("f1_macro", "f1_macro_fault_only"),
    "fl_one_ended": ("mae", "mae_settled", "coverage"),
    "fl_two_ended": ("mae", "mae_settled", "coverage"),
}
LOG_PATTERN = re.compile(r"mean=(\d+\.\d{4}) std=(\d+\.\d{4})[^\n]*?per_fold=\[([^]]+)\]")


def close(actual, expected, context, tolerance=1e-10):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"{context}: calculated {actual!r}, archived {expected!r}")


def verify_baselines(folder):
    count = 0
    for task, metrics in BASELINES.items():
        for width in (20, 50):
            run = folder / f"{task}_W{width}ms"
            with (run / "cv_results.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            folds = {int(row["fold"]): row for row in rows}
            summary = json.loads((run / "cv_summary.json").read_text(encoding="utf-8"))
            if len(rows) != 5 or set(folds) != set(range(1, 6)):
                raise ValueError(f"{run.name}: expected folds 1 through 5 exactly once")
            if (summary["task"], summary["window_ms"], summary["n_splits"]) != (task, width, 5):
                raise ValueError(f"{run.name}: unexpected summary metadata")
            for metric in metrics:
                summary_key = "mae_settled_per_episode" if metric == "mae_settled" else metric
                expected = summary[summary_key]
                scores = [float(folds[i][metric]) for i in range(1, 6)]
                if scores != expected["per_fold"] or not all(map(math.isfinite, scores)):
                    raise ValueError(f"{run.name}/{metric}: ordered fold scores differ")
                close(statistics.mean(scores), expected["mean"], f"{run.name}/{metric} mean")
                close(statistics.pstdev(scores), expected["std"], f"{run.name}/{metric} SD")
                count += 1
    return count


def verify_fold_logs(folder):
    count = 0
    for name, expected_count in FOLD_LOGS.items():
        text = (folder / f"{name}.txt").read_text(encoding="utf-8")
        matches = list(LOG_PATTERN.finditer(text))
        if len(matches) != expected_count or text.count("per_fold=") != expected_count:
            raise ValueError(f"{name}: expected {expected_count} five-fold records")
        for match in matches:
            mean, sd, fields = match.groups()
            scores = [float(value) for value in fields.split(",")]
            context = f"{name}:{text.count(chr(10), 0, match.start()) + 1}"
            if len(scores) != 5 or not all(map(math.isfinite, scores)):
                raise ValueError(f"{context}: invalid fold scores")
            # Each logged fold and the reported aggregate can differ from its
            # unrounded value by half a unit in the fourth decimal place.
            # Population SD is Lipschitz-bounded by the RMS fold perturbation.
            close(statistics.mean(scores), float(mean), f"{context} mean", 1e-4 + 1e-12)
            close(statistics.pstdev(scores), float(sd), f"{context} SD", 1e-4 + 1e-12)
            count += 1
    return count


def verify_false_positives(path):
    text = path.read_text(encoding="utf-8")
    fold_pattern = r"fold (\d+):\s+naive_FP=\s*([\d.]+)%\s*\(\s*(\d+)/\s*(\d+)\)\s+nuisance_clean=\s*([\d.]+)%\s*\(\s*(\d+)/\s*(\d+)\)"
    folds = re.findall(fold_pattern, text)
    if [int(record[0]) for record in folds] != list(range(1, 6)):
        raise ValueError("Expected five ordered false-positive folds")
    groups = (("naive FP rate", [r[1:4] for r in folds]), ("honest nuisance", [r[4:7] for r in folds]))
    for name, entries in groups:
        rates = []
        counts = []
        for display, n, total in entries:
            count = (int(n), int(total))
            if not 0 <= count[0] <= count[1] or count[1] <= 0:
                raise ValueError(f"{name}: invalid counts {count}")
            pct = 100 * count[0] / count[1]
            close(pct, float(display), name, 5e-5 + 1e-12)
            counts.append(count)
            rates.append(pct)
        mean, sample, population = re.search(
            rf"{name}\s*:\s*mean=([\d.]+)%\s+std=([\d.]+)% .*?\[ddof=0 std=([\d.]+)%\]", text
        ).groups()
        for calc, value in zip([statistics.mean(rates), statistics.stdev(rates), statistics.pstdev(rates)],
                               [mean, sample, population]):
            close(calc, float(value), name, 5e-5 + 1e-12)
        rate, n, total = re.search(rf"{name}\s*:\s*([\d.]+)%\s*\((\d+)/(\d+)\)", text).groups()
        if (int(n), int(total)) != tuple(map(sum, zip(*counts))):
            raise ValueError(f"{name}: pooled counts differ")
        close(100 * int(n) / int(total), float(rate), name, 5e-5 + 1e-12)


if __name__ == "__main__":
    reports = ROOT / "reports"
    baselines = verify_baselines(reports / "baselines")
    runs = verify_fold_logs(reports / "runs")
    verify_false_positives(reports / "runs/fc_falsepos_results.txt")
    print(f"Verified {baselines} baseline summaries, {runs} rounded run summaries and two false-positive series.")
