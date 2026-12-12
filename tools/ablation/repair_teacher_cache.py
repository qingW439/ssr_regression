"""Prepare independent 1000-label cache and T-HS target repairs on CPU."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np
import torch

from build_targets import BudgetProtocol, expectation, probabilities
from ablation_config import output_path
from budget_protocol import _sha256_file, _sha256_list

ISSUE = re.compile(r"\(1000, ([0-2]), ([0-4])\) teacher ([0-3])")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    with np.load(path, allow_pickle=True) as archive:
        return dict(archive)


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez(stream, **payload)


def repair_unit(protocol, indices, work, ledger, log_lines):
    ids = protocol.load_u_ids()
    unit = f"B_s{protocol.seed}_f{protocol.fold}"
    values, probs, original_values, records = [], [], [], []
    for j in range(4):
        source = protocol.teacher_path(j)
        cache = load(source)
        tr, hold, query = protocol.teacher_unit(j)
        require(list(cache["train_ids"]) == list(tr["id"]) and
                list(cache["hold_ids"]) == list(hold["id"]) and
                list(cache["query_ids"]) == list(query["id"]) and len(tr) == 600 and len(hold) == 200,
                f"teacher split identity mismatch: {source}")
        require(int(cache["budget"]) == 1000 and
                str(cache["u_ids_sha256"]) == protocol.u_ids_sha256(),
                f"teacher budget or ID digest mismatch: {source}")
        q = probabilities(cache, ids)
        before = cache["u_pred"]
        after = expectation(q).numpy()
        delta = np.abs(after - before)
        require(bool(delta.max() > 2e-6) == (j in indices), f"anomaly list changed: {source}")
        command_lines = [line for line in log_lines if "train_teacher_hist.py" in line and
                         line.endswith("/" + source.name)]
        completions = [line for line in log_lines if line.startswith("DONE ") and
                       "/" + source.name + " budget 1000 " in line]
        require(len(command_lines) == 1 and len(completions) == 1, f"unresolved log identity: {source}")
        record = {"teacher": j, "path": str(source), "sha256": _sha256_file(source),
                  "train_ids_sha256": _sha256_list(cache["train_ids"]),
                  "probability_dtype": str(cache["u_probs"].dtype), "value_dtype": str(before.dtype),
                  "probability_sum_max_error": float((q.sum(-1) - 1).abs().max()),
                  "expectation_max_delta": float(delta.max()),
                  "values_over_2e_6": int(np.count_nonzero(delta > 2e-6)),
                  "command": command_lines[0], "completion": completions[0]}
        if j in indices:
            original_sha = record["sha256"]
            output = work / "teachers" / source.name
            save(output, {**cache, "u_pred": after})
            require(_sha256_file(source) == original_sha, "source cache changed")
            record["repaired_sha256"] = _sha256_file(output)
        original_values.append(before)
        values.append(after if j in indices else before)
        probs.append(q)
        records.append(record)

    fused_path = protocol.fused_path()
    fused = load(fused_path)
    combined = torch.stack(probs).mean(0)
    combined = combined / combined.sum(-1, keepdim=True)
    require(torch.equal(probabilities(fused, ids), combined), "archived fused probabilities differ")
    old_mean = torch.from_numpy(np.stack(original_values)).mean(0).numpy()
    new_mean = torch.from_numpy(np.stack(values)).mean(0).numpy()
    require(np.array_equal(fused["u_value_mean"], old_mean), "archived teacher mean differs")
    out_fused = work / "fused" / fused_path.name
    save(out_fused, {**fused, "u_value_mean": new_mean})

    student, = [row for row in ledger if row["model"] == "ths"]
    result_path = Path(student["result_path"])
    result = json.loads(result_path.read_text())
    config = result["config"]
    configured = config["targets"]
    old_target = protocol.root / configured[configured.index("m1_clean_final/"):]
    require(old_target == protocol.root / "m1_clean_final/targets/hist/lb1000" / (unit + ".npz") and
            config["arm"] == "raw", f"T-HS source mismatch: {configured}")
    target = load(old_target)
    require(list(target["u_ids"]) == ids and np.array_equal(target["target_raw"], np.clip(old_mean, 0, 1)),
            f"T-HS payload mismatch: {old_target}")
    repaired = np.clip(new_mean, 0, 1)
    diff = np.abs(repaired - target["target_raw"])
    out_target = work / "targets" / old_target.name
    save(out_target, {**target, "target_raw": repaired})
    consumers = []
    for row in ledger:
        path = Path(row["result_path"])
        actual = json.loads(path.read_text()).get("config", {})
        if actual.get("targets") == configured:
            consumers.append(row["model"])
    require(consumers == ["ths"], f"unexpected consumers of the historical T-HS target: {consumers}")
    return {"seed": protocol.seed, "fold": protocol.fold, "teachers": records,
            "source_fused_sha256": _sha256_file(fused_path), "repaired_fused_sha256": _sha256_file(out_fused),
            "stored_probability_fusion_bitwise_equal": True,
            "changed_student_target_entries": int(np.count_nonzero(diff)),
            "target_max_absolute_delta": float(diff.max()),
            "source_target_sha256": _sha256_file(old_target),
            "repaired_target_sha256": _sha256_file(out_target), "repaired_target": str(out_target),
            "consumer": student["model"], "original_result": str(result_path),
            "original_result_sha256": _sha256_file(result_path),
            "original_oof_sha256": _sha256_file(Path(student["oof_path"])),
            "historical_student_code": student["code_commit"], "student_config": config}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "work", "audit", "ledger", "training-log"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    work = output_path(args.assets, args.work)
    audit = json.loads(args.audit.read_text())
    anomalies = {}
    for issue in audit["issues"]:
        match = ISSUE.fullmatch(issue["item"])
        if match:
            seed, fold, j = map(int, match.groups())
            anomalies.setdefault((seed, fold), set()).add(j)
    require(len(anomalies) == 9 and sum(map(len, anomalies.values())) == 15, "unexpected repair scope")
    with args.ledger.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["budget"] == "1000"]
    log_lines = args.training_log.read_text().splitlines()
    work.mkdir(parents=True)
    records = []
    for (seed, fold), indices in sorted(anomalies.items()):
        unit = [row for row in rows if (int(row["seed"]), int(row["fold"])) == (seed, fold)]
        protocol = BudgetProtocol(1000, seed, fold, root=args.assets)
        records.append(repair_unit(protocol, indices, work, unit, log_lines))
    manifest = {"budget": 1000, "source_audit_sha256": _sha256_file(args.audit),
                "historical_training_log_sha256": _sha256_file(args.training_log),
                "teacher_retrain_count": 0, "folds": records}
    with (work / "repair_manifest.json").open("x") as stream:
        json.dump(manifest, stream, indent=2)
    print(f"Prepared {sum(map(len, anomalies.values()))} teacher cache repairs in {len(records)} folds.")
    print(f"T-HS targets changed: {sum(bool(r['changed_student_target_entries']) for r in records)}")


if __name__ == "__main__":
    main()
