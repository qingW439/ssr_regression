"""RESEARCH_0012 CPPL Gate 0 (frozen before any pilot).

G0.1 writer signal (ridge on label-free SimCSE features, 400 fit rows only)
G0.2 independence of writer vs reader labels (400 fit rows only)
G0.3 frozen writer teacher non-collapse on the 7562 unlabeled texts
G0.4 gradient ratio of the unlabeled writer-distillation loss vs labeled reader L1

No holdout reader/writer label and no DEV/TEST is read.  Writes the frozen
teacher's unlabeled predictions for the pilot (if Gate 0 passes).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-cppl")))
from cppl_common import (  # noqa
    BASE_CKPT, COMP2, DATA_ROOT, DIMS, MANIFEST, NORM_COLUMNS, PREREG,
    PRETRAIN, WORK, WriterTeacher, TwoHeadRegressor, ccc, collate, load_split,
    load_teacher_from_base, load_twohead_from_base, load_writer_train,
    predict_writer, ridge_oof, set_seed, sha256_file, train_writer_teacher,
    TextData,
)
from torch.utils.data import DataLoader  # noqa

ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
N_FOLDS = 5


@torch.inference_mode()
def encode_frozen(texts, tok, dev, max_len=128, bs=32):
    enc_model = AutoModel.from_pretrained(str(PRETRAIN), local_files_only=True).to(dev)
    enc_model.eval()
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt")
        enc = {k: v.to(dev) for k, v in enc.items()}
        states = enc_model(**enc, return_dict=True).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(dtype=states.dtype)
        pooled = (states * m).sum(1) / m.sum(1).clamp_min(1)
        pooled = F.normalize(pooled, dim=-1)
        out.append(pooled.float().cpu().numpy())
    return np.concatenate(out, 0).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path,
                    default=WORK / "outputs/cppl/gate0")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--teacher-steps", type=int, default=96)
    ap.add_argument("--bootstrap", type=int, default=10000)
    a = ap.parse_args()
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    out = a.out_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output: {out}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"[start] {np.datetime64('now')} device={dev}", flush=True)

    d = load_split(0)
    train_ids, hold_ids = d["train_ids"], d["hold_ids"]
    y_reader = d["y_train_reader"]
    y_writer = load_writer_train(train_ids)
    tok = AutoTokenizer.from_pretrained(str(PRETRAIN), local_files_only=True,
                                        use_fast=True)

    # ---------------- G0.2 independence ----------------
    corr, mad = {}, {}
    for j, dim in enumerate(DIMS):
        r = y_reader[:, j]
        w = y_writer[:, j]
        corr[dim] = float(np.corrcoef(r, w)[0, 1])
        mad[dim] = float(np.abs(r - w).mean() * 4.0)  # 1-5 scale
    n_indep = sum(1 for dim in DIMS if corr[dim] < 0.90 and mad[dim] >= 0.15)
    g02 = n_indep >= 2
    print(f"[G0.2] corr={corr} mad15={mad} -> {g02}", flush=True)

    # ---------------- G0.1 writer signal ----------------
    X = encode_frozen(d["train_texts"], tok, dev)
    folds = np.zeros(len(train_ids), np.int64)
    perm = np.random.default_rng(20261105).permutation(len(train_ids))
    for k in range(N_FOLDS):
        folds[perm[k::N_FOLDS]] = k
    ridge = {}
    for target_name, Y in (("writer", y_writer), ("reader", y_reader)):
        rec = {}
        for j, dim in enumerate(DIMS):
            best = None
            for alpha in ALPHAS:
                p = ridge_oof(X, Y[:, j:j + 1], alpha, folds)[:, 0]
                mse = float(np.mean((p - Y[:, j]) ** 2))
                if best is None or mse < best[0]:
                    best = (mse, alpha, p)
            mse, alpha, p = best
            rec[dim] = {"alpha": float(alpha), "mse": mse,
                        "ccc": float(ccc(Y[:, j], p))}
        ridge[target_name] = rec
    writer_ccc = [ridge["writer"][dim]["ccc"] for dim in DIMS]
    g01 = (float(np.mean(writer_ccc)) >= 0.15
           and sum(c >= 0.10 for c in writer_ccc) >= 2)
    print(f"[G0.1] writer ridge CCC={writer_ccc} -> {g01}", flush=True)

    # ---------------- G0.3 teacher non-collapse ----------------
    teacher, teacher_loss = train_writer_teacher(
        train_ids, d["train_texts"], y_writer, tok, dev,
        steps=a.teacher_steps)
    t_pred = predict_writer(teacher, d["ul_texts"], tok, dev)
    t_std = [float(t_pred[:, j].std()) for j in range(3)]
    finite = bool(np.isfinite(t_pred).all())
    n_std = sum(s >= 0.02 for s in t_std)
    g03 = finite and n_std >= 2
    print(f"[G0.3] teacher loss={teacher_loss:.6f} pred_std={t_std} "
          f"finite={finite} -> {g03}", flush=True)

    # ---------------- G0.4 gradient ratio ----------------
    set_seed(2000)
    student = TwoHeadRegressor(str(PRETRAIN), dropout=0.1, offline=True).to(dev)
    load_twohead_from_base(student)
    student.train()
    ds = TextData(train_ids, d["train_texts"], y_reader)
    dl = DataLoader(ds, batch_size=16, shuffle=True, collate_fn=collate(tok),
                    generator=torch.Generator().manual_seed(17000))
    b, yy, batch_ids = next(iter(dl))
    b = {k: v.to(dev) for k, v in b.items()}
    yy = yy.to(dev)
    id_to_row = {i: j for j, i in enumerate(train_ids)}
    yw = torch.tensor(y_writer[[id_to_row[i] for i in batch_ids]],
                      dtype=torch.float32, device=dev)
    ul_perm = np.random.default_rng(20261106).permutation(len(d["ul_texts"]))
    idx = ul_perm[:16]
    ul_texts = [d["ul_texts"][i] for i in idx]
    ul_t = torch.tensor(t_pred[idx], dtype=torch.float32, device=dev)
    enc_u = tok(ul_texts, padding=True, truncation=True, max_length=128,
                return_tensors="pt")
    enc_u = {k: v.to(dev) for k, v in enc_u.items()}
    r, w = student(**b)
    reader_loss = F.l1_loss(r, yy)
    _, wu = student(**enc_u)
    aux = F.l1_loss(wu, ul_t)
    params = [p for p in student.parameters() if p.requires_grad]
    gr = torch.autograd.grad(reader_loss, params, retain_graph=True, allow_unused=True)
    ga = torch.autograd.grad(aux, params, retain_graph=False, allow_unused=True)
    nr = float(torch.sqrt(sum((g.detach().float() ** 2).sum() for g in gr if g is not None)))
    na = float(torch.sqrt(sum((g.detach().float() ** 2).sum() for g in ga if g is not None)))
    ratio = na / max(nr, 1e-12)
    g04 = 0.01 <= ratio <= 10.0
    print(f"[G0.4] reader_grad={nr:.6f} aux_grad={na:.6f} ratio={ratio:.6f} "
          f"-> {g04}", flush=True)

    checks = {
        "G0_1_writer_signal": bool(g01),
        "G0_2_independence": bool(g02),
        "G0_3_teacher_noncollapse": bool(g03),
        "G0_4_gradient_ratio": bool(g04),
    }
    decision = "GO_GATE0" if all(checks.values()) else "NO-GO"

    np.save(out / "teacher_unlabeled_preds.npy", t_pred.astype(np.float32))
    res = {
        "candidate": "CPPL (Cross-Perspective Pseudo-Labeling)",
        "task_id": "RESEARCH_0012",
        "level": "gate0",
        "decision": decision,
        "checks": checks,
        "writer_reader_corr": corr,
        "writer_reader_mad_1_5": mad,
        "independence_dims": int(n_indep),
        "ridge_5fold_cv": ridge,
        "writer_ridge_macro_ccc": float(np.mean(writer_ccc)),
        "teacher": {
            "steps": a.teacher_steps, "last_l1": teacher_loss,
            "pred_std": t_std, "finite": finite,
            "unlabeled_n": int(len(t_pred)),
        },
        "gradient_ratio": {"reader": nr, "aux": na, "ratio": ratio},
        "teacher_preds_path": str(out / "teacher_unlabeled_preds.npy"),
        "teacher_preds_sha256": sha256_file(out / "teacher_unlabeled_preds.npy"),
        "prereg_path": str(PREREG),
        "prereg_sha256": sha256_file(PREREG),
        "script_sha256": sha256_file(Path(__file__)),
        "base_ckpt": str(BASE_CKPT),
        "base_ckpt_sha256": sha256_file(BASE_CKPT),
        "data_sha256": {
            "train_lb": sha256_file(DATA_ROOT / "lb500_s0/train_lb.parquet"),
            "train_ulb": sha256_file(DATA_ROOT / "lb500_s0/train_ulb.parquet"),
            "writer_csv": sha256_file(
                Path("/root/autodl-tmp/rankup_project/data/emobank_source/EmoBank/corpus/writer.csv")),
        },
        "label_isolation": {
            "fit_n": 400, "holdout_n": 100,
            "writer_rows_retained": 400,
            "writer_rows_for_holdout_read": False,
            "writer_rows_for_unlabeled_read": False,
            "holdout_reader_labels_used": False,
            "dev_read": False, "test_read": False,
        },
    }
    (out / "gate0.json").write_text(json.dumps(res, indent=2) + "\n")
    (out / "run_config.json").write_text(json.dumps(vars(a), indent=2,
                                                    default=str) + "\n")
    print(json.dumps({"decision": decision, "checks": checks,
                      "writer_ccc": writer_ccc, "teacher_std": t_std,
                      "grad_ratio": ratio}, indent=2))
    print("DONE", out)


if __name__ == "__main__":
    main()
