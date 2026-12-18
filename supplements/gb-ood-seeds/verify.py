"""Verify the supplement and optionally reconstruct splits from PROTECT-90 labels."""
import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from aggregate import CELLS, OUTPUTS, ROOT, generate, read_csv, read_runs


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_hashes(root):
    listing = root / "SHA256SUMS"
    for line in listing.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        require(hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, f"Hash mismatch: {name}")
    print("Package SHA-256 checks passed.")


def verify_results(root):
    expected_cells = {
        ("FC", "high"): ("0.7306", "0.0263", "0.718", "0.008"),
        ("FC", "low"): ("0.7253", "0.0344", "0.710", "0.009"),
        ("FL", "high"): ("16.7931", None, "16.79", "0.05"),
        ("FL", "low"): ("14.2982", None, "14.25", "0.04"),
    }
    sweep = read_runs(root / "seeds_0_4.csv", range(5))
    controls = read_runs(root / "seed_42_controls.csv", (42,))
    ref = json.loads((root / "reference_values.json").read_text(encoding="utf-8"))
    require(ref["tasks"]["FC"]["id"]["GB"] == "0.7447", "Unexpected GB FC ID reference")
    expected = root / "tables"
    with TemporaryDirectory() as work:
        generated = Path(work) / "tables"
        generate(root, generated)
        for file in OUTPUTS:
            require((generated / file).read_bytes() == (expected / file).read_bytes(), f"Table differs: {file}")
    print("20 sweep runs, four controls, and byte-identical regeneration of all three tables.")
    summary = {(r["task"], r["direction"]): r for r in read_csv(expected / "gb_summary.csv")}
    for task, direction in CELLS:
        historical, drop, shown_avg, shown_sd = expected_cells[task, direction]
        values = [Fraction(sweep[task, direction, seed]) for seed in range(5)]
        avg = sum(values) / 5
        variance = sum(v * v for v in values) / 5 - avg**2
        row = summary[task, direction]
        with localcontext() as ctx:
            ctx.prec = 65
            avg_decimal = Decimal(avg.numerator) / Decimal(avg.denominator)
            sd = (Decimal(variance.numerator) / Decimal(variance.denominator)).sqrt()
            require(abs(avg_decimal - Decimal(row["mean"])) < Decimal("1e-44"), f"Wrong mean: {task}/{direction}")
            require(abs(sd - Decimal(row["population_sd"])) < Decimal("1e-44"), f"Wrong SD: {task}/{direction}")
            places = ref["tasks"][task]["display_decimals"]
            require((f"{avg_decimal:.{places}f}", f"{sd:.{places}f}") == (shown_avg, shown_sd),
                    f"Wrong rounded summary: {task}/{direction}")
            observed = controls[task, direction, 42]
            require(f"{observed:.4f}" == historical, f"Seed-42 control differs: {task}/{direction}")
            message = f"{task} {direction}: {shown_avg} ± {shown_sd}, Seed 42 = {observed:.4f}"
            if drop:
                loss = Decimal("0.7447") - avg_decimal
                require(f"{loss:.4f}" == drop, f"Unexpected FC drop: {direction}")
                require(observed > Decimal(str(max(sweep[task, direction, seed] for seed in range(5)))),
                        f"Seed 42 no longer exceeds each sweep seed: {direction}")
                message += f", decrease from 0.7447 = {loss:.4f}"
            print(message)


def verify_reference(path):
    ref = json.loads((ROOT / "reference_values.json").read_text(encoding="utf-8"))
    for name, expected in ref["reference_file_sha256"].items():
        normalized = (path / name).read_text(encoding="utf-8").encode("utf-8")
        require(hashlib.sha256(normalized).hexdigest() == expected, f"Reference file differs: {name}")
    print(f"Three reference archives match public {ref['reference_tag']} (LF-normalized SHA-256).")


def episode_hash(ids):
    return hashlib.sha256(b"".join(struct.pack("<q", i) for i in sorted(ids))).hexdigest()


def verify_episode_splits(path):
    config = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
    require(hashlib.sha256(path.read_bytes()).hexdigest() == config["dataset"]["episode_csv_sha256"],
            "Episode label file SHA-256 mismatch")
    rows = read_csv(path)
    episodes = {int(row["sample_id"]): Decimal(row["fault_resistance"]) for row in rows}
    require(len(episodes) == len(rows) == config["dataset"]["episodes"], "Unexpected episode count")
    resistances = sorted(episodes.values())
    for direction, spec in config["splits"].items():
        rank = Decimal(len(resistances) - 1) * Decimal(spec["percentile"]) / 100
        lower = int(rank)
        threshold = resistances[lower] + (rank - lower) * (resistances[lower + 1] - resistances[lower])
        require(abs(threshold - Decimal(str(spec["threshold_ohm"]))) < Decimal("1e-12"), f"Threshold: {direction}")
        test = {i for i, value in episodes.items() if (value > threshold if direction == "high" else value < threshold)}
        train = episodes.keys() - test
        require(not train & test and len(train) == spec["train_episodes"] and len(test) == spec["test_episodes"],
                f"Episode partition mismatch: {direction}")
        require(episode_hash(train) == spec["train_episode_sha256"] and
                episode_hash(test) == spec["test_episode_sha256"], f"Episode membership mismatch: {direction}")
        print(f"{direction} split: {len(train)} train, {len(test)} test, zero shared episodes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-labels", type=Path, help="published PROTECT-90 v1.0.0 episode CSV")
    parser.add_argument("--reference-repo", type=Path, help="public v1.0.0 source checkout")
    args = parser.parse_args()
    verify_hashes(ROOT)
    verify_results(ROOT)
    if args.reference_repo:
        verify_reference(args.reference_repo)
    if args.episode_labels:
        verify_episode_splits(args.episode_labels)
