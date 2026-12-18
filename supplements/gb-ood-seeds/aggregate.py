"""Regenerate the Table C.1 supplement from the released metric rows."""
import argparse
import csv
from decimal import Decimal, localcontext
import json
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parent
TASKS = ("FC", "FL")
DIRECTIONS = ("high", "low")
CELLS = [(task, direction) for task in TASKS for direction in DIRECTIONS]
OUTPUTS = ("gb_summary.csv", "seed42_check.csv", "table_c1.md")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def read_runs(path, seeds):
    rows = read_csv(path)
    runs = {}
    for row in rows:
        key = (row["task"], row["direction"], int(row["seed"]))
        value = Decimal(row["value"])
        if key in runs or not value.is_finite():
            raise ValueError(f"{path.name}: duplicate run or non-finite metric for {key}")
        runs[key] = value
    expected = {(task, direction, seed) for task, direction in CELLS for seed in seeds}
    if set(runs) != expected:
        raise ValueError(f"{path.name}: unexpected run grid")
    return runs


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(values):
    with localcontext() as ctx:
        ctx.prec = 48
        avg = sum(values) / len(values)
        sd = (sum((x - avg) ** 2 for x in values) / len(values)).sqrt()
        for computed, check in zip((avg, sd), (mean(values), pstdev(values))):
            if abs(computed - check) > Decimal("1e-44"):
                raise ValueError("Independent aggregate mismatch")
        return avg, sd


def render_table(ref, summaries):
    lines = [
        "# Table C.1 supplement",
        "",
        "ID and MLP values are published references. GB OOD values are means ± population SD",
        "over seeds 0–4 on each fixed split. MAE is in percent of line length.",
        "",
        "| Metric | Model | ID reference | High Rf (OOD) | Low Rf (OOD) |",
        "|---|---|---:|---:|---:|",
    ]
    for task in TASKS:
        values = ref["tasks"][task]
        dp = values["display_decimals"]
        metric = values["metric"]
        for model in ("MLP", "GB"):
            id_value = f"{Decimal(values['id'][model]):.{dp}f}"
            if model == "MLP":
                cells = [values["published_mlp_ood"][direction] for direction in DIRECTIONS]
            else:
                cells = [
                    f"{summaries[task, direction]['mean']:.{dp}f} ± "
                    f"{summaries[task, direction]['population_sd']:.{dp}f}"
                    for direction in DIRECTIONS
                ]
            lines.append(f"| {metric} | {model} | {id_value} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines) + "\n"


def generate(root, out):
    ref = json.loads((root / "reference_values.json").read_text(encoding="utf-8"))
    sweep = read_runs(root / "seeds_0_4.csv", range(5))
    controls = read_runs(root / "seed_42_controls.csv", (42,))
    summaries, reproduction = {}, []
    for task, direction in CELLS:
        config = ref["tasks"][task]
        historical = config["published_gb_seed42_ood"][direction]
        id_reference = config["id"]["GB"]
        values = [sweep[task, direction, seed] for seed in range(5)]
        avg, sd = summarize(values)
        summaries[task, direction] = dict(
            task=task, direction=direction, metric=config["metric"], n_seeds=len(values),
            mean=avg, population_sd=sd, minimum=min(values), maximum=max(values),
            difference_vs_historical_seed42=avg - Decimal(historical),
            difference_vs_id=avg - Decimal(id_reference), historical_seed42=historical,
            id_reference_source=id_reference, distinct_metric_values=len(set(values)),
        )
        observed = controls[task, direction, 42]
        reproduction.append(dict(
            task=task, direction=direction, metric=config["metric"], historical_seed42=historical,
            observed_seed42=observed, difference=observed - Decimal(historical),
            matches_historical_four_decimals=f"{observed:.4f}" == historical,
        ))
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / OUTPUTS[0], list(summaries.values()))
    write_csv(out / OUTPUTS[1], reproduction)
    with (out / OUTPUTS[2]).open("x", encoding="utf-8", newline="\n") as file:
        file.write(render_table(ref, summaries))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory for generated files")
    args = parser.parse_args()
    generate(ROOT, args.out)
    print("Wrote " + ", ".join(OUTPUTS))
