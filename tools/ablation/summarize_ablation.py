"""Merge five OOF folds per seed and write the three prespecified comparison tables."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_targets import BudgetProtocol
from train_hdt import metrics

MEASURES = ("mae", "ccc", "pearson", "srcc", "r2")
TABLES = {
    "core": ("hs", "hdtd", "without_correction", "hdtm"),
    "fusion": ("single_teacher", "hdtm"),
    "replacement": ("supervised_mlp", "hs", "hu", "ths", "hdtd", "hdtm"),
}
VARIANTS = {"without_correction", "single_teacher"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "work", "ledger", "audit", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text())
    if "report" in audit:
        audit = audit["report"]
    folds = {(x["seed"], x["fold"]): x for x in audit["folds"] if x["budget"] == 500}
    with args.ledger.open() as stream:
        formal = {(x["model"], int(x["seed"]), int(x["fold"])): Path(x["oof_path"])
                  for x in csv.DictReader(stream) if x["budget"] == "500"}
    args.out.mkdir(parents=False, exist_ok=False)
    records, statuses = [], {}
    for model in sorted(set().union(*TABLES.values())):
        if model == "without_correction" and all(
            row.get("gaussian_targets_equal") is True for row in folds.values()
        ):
            statuses[model] = "equivalent to hdtm"
            continue
        paths = {(seed, fold): (args.work / model / "students" / f"s{seed}_f{fold}" / "oof_predictions.parquet"
                               if model in VARIANTS else formal.get((model, seed, fold)))
                 for seed in range(3) for fold in range(5)}
        if model not in VARIANTS and any(not row["controls"].get(model) for row in folds.values()):
            statuses[model] = "control not verified"
            continue
        if any(path is None or not path.is_file() for path in paths.values()):
            statuses[model] = "pending"
            continue
        statuses[model] = "complete"
        for seed in range(3):
            parts = []
            for fold in range(5):
                p = BudgetProtocol(500, seed, fold, root=args.assets)
                part = pd.read_parquet(paths[seed, fold])
                if len(part) != 100 or set(part["id"]) != set(p.outer_hold_ids()):
                    raise ValueError(f"invalid OOF identities for {model}, seed {seed}, fold {fold}")
                parts.append(part)
            all_oof = pd.concat(parts, ignore_index=True)
            if not all_oof["id"].is_unique or len(all_oof) != 500:
                raise ValueError("OOF must contain 500 distinct IDs per seed")
            result = metrics(all_oof[["y_V", "y_A", "y_D"]].to_numpy(),
                             all_oof[["raw_V", "raw_A", "raw_D"]].to_numpy())
            for dim, values in {"macro": result, **result["per_dim"]}.items():
                records.append({"model": model, "seed": seed, "dimension": dim,
                                **{measure: values[measure] for measure in MEASURES}})
    per_seed = pd.DataFrame(records)
    per_seed.to_csv(args.out / "per_seed.csv", index=False)
    summary = []
    if records:
        for (model, dim), group in per_seed.groupby(["model", "dimension"]):
            row = {"model": model, "dimension": dim, "status": "complete"}
            for measure in MEASURES:
                row[measure + "_mean"] = group[measure].mean()
                row[measure + "_sd"] = group[measure].std(ddof=1)
            summary.append(row)
    for name, models in TABLES.items():
        rows = []
        for model in models:
            rows.extend([row for row in summary if row["model"] == model] or
                        [{"model": model, "status": statuses[model]}])
        pd.DataFrame(rows).to_csv(args.out / (name + ".csv"), index=False)
    comparisons = (("hdtd", "hs"), ("without_correction", "hdtd"), ("hdtm", "without_correction"),
                   ("hdtm", "hs"), ("hdtm", "single_teacher"), ("without_correction", "ths"))
    differences = []
    for left, right in comparisons:
        if statuses[left] != "complete" or statuses[right] != "complete":
            continue
        a = per_seed[per_seed["model"] == left].set_index(["seed", "dimension"])
        b = per_seed[per_seed["model"] == right].set_index(["seed", "dimension"])
        for seed, dim in a.index:
            differences.append({"left": left, "right": right, "seed": seed, "dimension": dim,
                                **{m: a.loc[(seed, dim), m] - b.loc[(seed, dim), m] for m in MEASURES}})
    pd.DataFrame(differences, columns=["left", "right", "seed", "dimension", *MEASURES]).to_csv(
        args.out / "paired_seed_differences.csv", index=False)


if __name__ == "__main__":
    main()
