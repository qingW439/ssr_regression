"""CPU audit of archived teachers, targets, and 500-label controls."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from build_targets import BudgetProtocol, expectation, probabilities
from hist_loss import decode_corrected, gaussian_target
from ablation_config import config, verify_sizes
from budget_protocol import _sha256_file


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def inspect(assets, ledger):
    torch.set_num_threads(1)
    entries = {}
    with ledger.open() as stream:
        for row in csv.DictReader(stream):
            key = (row["model"], *(int(row[k]) for k in ("budget", "seed", "fold")))
            entries.setdefault(key, []).append(row)
    recipe = config("student")
    scope = ("steps", "batch_size", "lr", "weight_decay", "layer_decay",
             "readout_steps", "readout_lr", "readout_wd")
    init_hash = _sha256_file(assets / "pretrained/roberta-base-uvr-clean/model.safetensors")
    require(init_hash == config("ablation")["uvr_sha256"], "formal UVR SHA256 mismatch")
    report = {"uvr_sha256": init_hash, "folds": [], "issues": []}

    def check(label, callback):
        try:
            return callback()
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            report["issues"].append({"item": label, "error": str(error)})
            return None

    for budget in (250, 500, 1000):
        for seed in range(3):
            for fold in range(5):
                p = BudgetProtocol(budget, seed, fold, root=assets)
                key = (budget, seed, fold)
                train, hold = p.student_unit()
                ids = p.load_u_ids()
                verify_sizes(p, train, hold)
                unit = {"budget": budget, "seed": seed, "fold": fold, "teachers": [], "controls": {}}
                report["folds"].append(unit)

                def teacher(j):
                    tr, _, _ = p.teacher_unit(j)
                    verify_sizes(p, train, hold, tr)
                    path = p.teacher_path(j)
                    with np.load(path, allow_pickle=True) as z:
                        require(set(z["train_ids"]) == set(tr["id"]) and len(z["train_ids"]) == len(tr),
                                "historical train_ids mismatch")
                        q = probabilities(z, ids)
                        delta = float(np.abs(expectation(q).numpy() - z["u_pred"]).max())
                        if delta > 2e-6:
                            report["issues"].append({"item": f"{key} teacher {j}", "budget": budget,
                                                     "error": f"archived u_pred expectation delta={delta:.9g}"})
                        return q, z["u_pred"], {"train_count": len(tr), "sha256": _sha256_file(path),
                                                "expectation_max_delta": delta}

                teachers = [check(f"{key} teacher {j}", lambda j=j: teacher(j)) for j in range(4)]
                unit["teachers"] = [item[2] if item else None for item in teachers]

                def fused():
                    with np.load(p.fused_path(), allow_pickle=True) as z:
                        q = probabilities(z, ids)
                        corrected = torch.tensor(z["u_value"])
                        mean = z["u_value_mean"]
                    if all(teachers):
                        merged = torch.stack([item[0] for item in teachers]).mean(0)
                        merged /= merged.sum(-1, keepdim=True)
                        require(torch.allclose(q, merged, atol=2e-6, rtol=0), "fused Q differs from four teacher mean")
                        require(np.allclose(mean, np.stack([item[1] for item in teachers]).mean(0),
                                            atol=2e-6, rtol=0), "fused u_value_mean mismatch")
                    require(torch.allclose(corrected, decode_corrected(q.clamp_min(1e-12).log()), atol=2e-6, rtol=0),
                            "archived fused u_value differs from corrected decoding")
                    delta = (gaussian_target(expectation(q)) - gaussian_target(corrected)).abs()
                    unit["gaussian_targets_equal"] = bool((delta == 0).all())
                    unit["gaussian_max_absolute_delta"] = float(delta.max())
                    return mean

                mean = check(f"{key} fused", fused)

                def control(model):
                    row, = entries[(model, *key)]
                    result = json.loads(Path(row["result_path"]).read_text())
                    actual = result["config"]
                    require(all(actual[x] == recipe[x] for x in scope), "training recipe mismatch")
                    require(tuple(actual[k] for k in ("budget", "seed", "fold")) == key, "unit mismatch")
                    oof = pd.read_parquet(row["oof_path"])
                    y = hold.set_index("id").loc[list(oof["id"]), ["V_norm", "A_norm", "D_norm"]]
                    require(set(oof["id"]) == set(hold["id"]) and len(oof) == len(hold), "OOF coverage mismatch")
                    require(np.allclose(y, oof[["y_V", "y_A", "y_D"]], rtol=0, atol=1e-6), "OOF label mismatch")
                    if model in ("hdtd", "hdtm"):
                        require(actual["arm"] == model and actual["lam"] == recipe["lam"] and
                                actual.get("encoder_init") is None and
                                "/init-uvr_clean/" in actual["fused"] and
                                Path(actual["fused"]).name == p.fused_path().name, "HDT initialization or fused mismatch")
                    if model == "hs":
                        require(actual["arm"] == "hs" and actual["targets"] is None, "H-S target mismatch")
                    if model == "ths":
                        target = actual["targets"]
                        path = assets / target[target.index("m1_clean_final/"):]
                        require("hist" in path.relative_to(assets).parts and actual["arm"] == "raw" and mean is not None,
                                "T-HS historical source is not the distribution teacher mean")
                        with np.load(path, allow_pickle=True) as z:
                            require(list(z["u_ids"]) == ids and np.array_equal(z["target_raw"], np.clip(mean, 0, 1)),
                                    "T-HS target_raw differs from fused u_value_mean")
                    return {"oof_sha256": _sha256_file(Path(row["oof_path"])), "code_commit": row["code_commit"]}

                models = ("hs", "hdtd", "hdtm", "ths", "hu", "supervised_mlp") if budget == 500 else ("ths",)
                for model in models:
                    unit["controls"][model] = check(f"{key} {model}", lambda: control(model))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    args = parser.parse_args()
    report = inspect(args.assets, args.ledger)
    print(json.dumps(report, indent=2))
    if report["issues"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
