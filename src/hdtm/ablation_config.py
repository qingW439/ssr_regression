import os
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs/hdtm"
ASSETS = Path(os.environ.get("SSR_ASSETS","./assets"))


def config(name):
    return json.loads((CONFIG / (name + ".json")).read_text())


def output_path(assets, path):
    root = assets.resolve() / "ablation"
    path = path.absolute()
    resolved = path.resolve()
    if root.resolve() != root or root not in resolved.parents or path != resolved:
        raise ValueError("output must be a real path below the independent EmoBank ablation directory")
    if path.exists():
        raise FileExistsError(path)
    return path


def target_output(assets, path):
    path = path.absolute()
    if path.resolve() != path or path.exists():
        raise ValueError("output must be new and contain no symlink or parent traversal")
    if any(path.is_relative_to((assets / name).resolve())
           for name in ("data", "pretrained", "m1_clean_final", "matched", "teachers", "experiments", "results")):
        raise ValueError("output overlaps formal assets")
    return path


def verify_sizes(protocol, train, hold, teacher=None):
    expected = config("budgets")[str(protocol.budget)]
    if (len(train), len(hold)) != (expected["student"], expected["outer_holdout"]):
        raise ValueError("protocol student/outer holdout counts differ from configuration")
    if teacher is not None and len(teacher) != expected["teacher"]:
        raise ValueError("protocol cross-fit teacher count differs from configuration")
