import json
import shutil
from pathlib import Path

ROOT = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-dvcp")
HIST = Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/auto_search/run_history.jsonl")
import hashlib


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


lines = HIST.read_text(encoding="utf-8").splitlines()
print("history_lines", len(lines), "all_valid", all(bool(json.loads(x)) for x in lines))
for line in lines[-2:]:
    r = json.loads(line)
    print("record", r["run_id"], r["status"], r["exit_code"], r["level"])

artifacts = [
    ROOT / "docs/M1_DVCP_PREREG_20261106.md",
    ROOT / "docs/M1_DVCP_RESULT_20261106.md",
    ROOT / "outputs/dvcp/idf/idf.npz",
    ROOT / "outputs/dvcp/idf/idf_stats.json",
    ROOT / "outputs/dvcp/idf/run_config.json",
    ROOT / "outputs/dvcp/gate0/gate0.json",
    ROOT / "outputs/dvcp/gate0/gate0_features.npz",
    ROOT / "outputs/dvcp/logs/idf.log",
    ROOT / "outputs/dvcp/logs/gate0.log",
    ROOT / "outputs/dvcp/dvcp_summary.json",
    HIST,
]
for p in artifacts:
    print("artifact", p, p.exists(), p.stat().st_size if p.exists() else None)
print("prereg_sha", sha(artifacts[0]))
print("result_sha", sha(artifacts[1]))
print("gate0_sha", sha(ROOT / "outputs/dvcp/gate0/gate0.json"))
print("summary_sha", sha(ROOT / "outputs/dvcp/dvcp_summary.json"))
ckpts = list((ROOT / "outputs/dvcp").rglob("*.pth"))
print("checkpoints", [str(x) for x in ckpts])
print("free_mb", shutil.disk_usage("/root/autodl-tmp").free // 1048576)
g = json.loads((ROOT / "outputs/dvcp/gate0/gate0.json").read_text())
print("gate0_decision", g["decision"], "checks", g["checks"])
print("gate0_macro", {k: v["macro"] for k, v in g["ridge"]["metrics"].items()})
