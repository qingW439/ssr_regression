"""CPPL shared code: two-head model, data, teacher targets, metrics.

Reader labels are the official EmoBank V_norm/A_norm/D_norm.  Writer labels are
the independent EmoBank writer perspective and are retained ONLY for the 400
fit ids; every other writer row is discarded at load time.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

ROOT = Path("/root/autodl-tmp/rankup_project")
COMP2 = ROOT / "Semi-Supervised-Regression-comp2"
WORK = ROOT / "Semi-Supervised-Regression-cppl"
PRETRAIN = ROOT / "pretrained/roberta-base-simcse"
BASE_CKPT = COMP2 / "outputs/simcse_e0/seed0_fold0/base.pth"
MANIFEST = COMP2 / "outputs/p0/fold_manifest.json"
DATA_ROOT = ROOT / "data/emobank_processed"
WRITER_CSV = ROOT / "data/emobank_source/EmoBank/corpus/writer.csv"
DIMS = ("V", "A", "D")
NORM_COLUMNS = ("V_norm", "A_norm", "D_norm")
PREREG = WORK / "docs/M1_CPPL_PREREG_20261106.md"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split(fold: int):
    sys.path.insert(0, str(COMP2))
    from semilearn.datasets.nlp_datasets.emobank import read_gold  # noqa

    lb = read_gold(DATA_ROOT / "lb500_s0/train_lb.parquet", expected_n=500)
    lb["id"] = lb["id"].astype(str)
    man = json.loads(MANIFEST.read_text())
    hold_ids = [str(i) for i in man["fold_ids"][str(fold)]]
    hold_set = set(hold_ids)
    train_ids = [str(i) for i in lb["id"] if str(i) not in hold_set]
    if len(hold_ids) != 100 or len(train_ids) != 400:
        raise ValueError("bad fold sizes")
    if set(train_ids) & hold_set:
        raise ValueError("held-out ids leaked into training ids")
    txt = {str(r.id): str(r.text) for r in lb.itertuples()}
    y_reader = {str(r.id): np.array([getattr(r, c) for c in NORM_COLUMNS], np.float64)
                for r in lb.itertuples()}
    ulb = pd.read_parquet(DATA_ROOT / "lb500_s0/train_ulb.parquet")
    ulb["id"] = ulb["id"].astype(str)
    ul_ids = [str(i) for i in ulb["id"]]
    if set(ul_ids) & (set(train_ids) | hold_set):
        raise ValueError("unlabeled ids overlap labeled ids")
    ul_texts = [str(t) for t in ulb["text"]]
    return {
        "train_ids": train_ids, "hold_ids": hold_ids,
        "train_texts": [txt[i] for i in train_ids],
        "hold_texts": [txt[i] for i in hold_ids],
        "y_train_reader": np.stack([y_reader[i] for i in train_ids]),
        "y_hold_reader": np.stack([y_reader[i] for i in hold_ids]),
        "ul_ids": ul_ids, "ul_texts": ul_texts,
    }


def load_writer_train(train_ids):
    """Stream writer.csv; retain only rows for the 400 fit ids, discard the rest."""
    keep = set(train_ids)
    rows: dict[str, np.ndarray] = {}
    with open(WRITER_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            i = str(r["id"])
            if i in keep:
                rows[i] = np.array([float(r[d]) for d in DIMS], np.float64)
    missing = [i for i in train_ids if i not in rows]
    if missing:
        raise RuntimeError(f"missing writer rows for {len(missing)} train ids")
    if set(rows) - keep:
        raise RuntimeError("writer rows outside the 400 fit ids were retained")
    y = np.stack([rows[i] for i in train_ids])
    y = (y - 1.0) / 4.0
    if not np.isfinite(y).all():
        raise RuntimeError("non-finite writer labels")
    return y


class TextData(Dataset):
    def __init__(self, ids, texts, y=None):
        self.ids, self.texts = list(ids), list(texts)
        self.y = None if y is None else np.asarray(y, np.float32)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        if self.y is None:
            return self.texts[i], np.zeros(3, np.float32), self.ids[i]
        return self.texts[i], self.y[i], self.ids[i]


def collate(tok, max_len=128):
    def f(batch):
        texts = [x[0] for x in batch]
        y = torch.tensor(np.stack([x[1] for x in batch]), dtype=torch.float32)
        ids = [x[2] for x in batch]
        enc = tok(texts, padding=True, truncation=True, max_length=max_len,
                  return_tensors="pt")
        return enc, y, ids
    return f


class TwoHeadRegressor(nn.Module):
    def __init__(self, model_name, dropout=0.1, offline=True):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, local_files_only=offline)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.reader_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 3))
        self.writer_head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 3))

    def forward(self, **inputs):
        states = self.encoder(**inputs, return_dict=True).last_hidden_state
        m = inputs["attention_mask"].unsqueeze(-1).to(dtype=states.dtype)
        pooled = (states * m).sum(dim=1) / m.sum(dim=1).clamp_min(1)
        h = self.dropout(pooled)
        return self.reader_head(h), self.writer_head(h)


def load_twohead_from_base(model, base_ckpt=BASE_CKPT):
    ck = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    sd = ck["model"]
    enc_sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    head_sd = {k[len("head."):]: v for k, v in sd.items() if k.startswith("head.")}
    if not enc_sd or not head_sd:
        raise RuntimeError("unexpected base checkpoint keys")
    missing, unexpected = model.encoder.load_state_dict(enc_sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"encoder load mismatch: {missing} {unexpected}")
    model.reader_head.load_state_dict(head_sd)
    model.writer_head.load_state_dict(head_sd)
    return model


class WriterTeacher(nn.Module):
    """Same backbone/head as the base regressor; trained on writer labels only."""
    def __init__(self, model_name, dropout=0.1, offline=True):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, local_files_only=offline)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 3))

    def forward(self, **inputs):
        states = self.encoder(**inputs, return_dict=True).last_hidden_state
        m = inputs["attention_mask"].unsqueeze(-1).to(dtype=states.dtype)
        pooled = (states * m).sum(dim=1) / m.sum(dim=1).clamp_min(1)
        return self.head(self.dropout(pooled))


def load_teacher_from_base(model, base_ckpt=BASE_CKPT):
    ck = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    sd = ck["model"]
    enc_sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    head_sd = {k[len("head."):]: v for k, v in sd.items() if k.startswith("head.")}
    model.encoder.load_state_dict(enc_sd, strict=False)
    model.head.load_state_dict(head_sd)
    return model


@torch.inference_mode()
def predict_reader(model, ids, texts, tok, dev, max_len=128, bs=32):
    model.eval()
    ys = np.zeros((len(ids), 3), np.float64)
    ds = TextData(ids, texts, ys)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate(tok, max_len))
    out, got = [], []
    for b, _, bid in dl:
        b = {k: v.to(dev) for k, v in b.items()}
        r, _ = model(**b)
        out.append(r.float().cpu().numpy())
        got.extend(bid)
    P = np.concatenate(out).astype(np.float64)
    order = {k: i for i, k in enumerate(got)}
    return np.stack([P[order[i]] for i in ids]).astype(np.float64)


@torch.inference_mode()
def predict_writer(model, texts, tok, dev, max_len=128, bs=32):
    model.eval()
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt")
        enc = {k: v.to(dev) for k, v in enc.items()}
        out.append(model(**enc).float().cpu().numpy())
    return np.concatenate(out, 0).astype(np.float64)


def train_writer_teacher(train_ids, train_texts, y_writer, tok, dev, steps=96,
                         lr=5e-6, wd=0.01, bs=16, clip=1.0, max_len=128,
                         order_seed=18000, init_seed=3000):
    set_seed(init_seed)
    model = WriterTeacher(str(PRETRAIN), dropout=0.1, offline=True).to(dev)
    load_teacher_from_base(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    ds = TextData(train_ids, train_texts, y_writer)
    dl = DataLoader(ds, batch_size=bs, shuffle=True,
                    collate_fn=collate(tok, max_len),
                    generator=torch.Generator().manual_seed(order_seed))
    it = iter(dl)
    model.train()
    last = None
    for _ in range(steps):
        try:
            b, yy, _ = next(it)
        except StopIteration:
            it = iter(dl)
            b, yy, _ = next(it)
        b = {k: v.to(dev) for k, v in b.items()}
        yy = yy.to(dev)
        loss = F.l1_loss(model(**b), yy)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        last = float(loss.detach())
    model.eval()
    return model, last


def train_student(arm, train_ids, train_texts, y_reader, y_writer,
                  ul_texts, teacher_targets, tok, dev, steps=96, lr=5e-6,
                  wd=0.01, bs=16, clip=1.0, max_len=128, alpha_writer=0.5,
                  lam_unlabeled=0.5, order_seed=17000, ul_order_seed=20261106,
                  init_seed=2000):
    """arm in {ctrl, mtl, cppl, shuf}.  All arms run the same forward passes."""
    set_seed(init_seed)
    model = TwoHeadRegressor(str(PRETRAIN), dropout=0.1, offline=True).to(dev)
    load_twohead_from_base(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    ds = TextData(train_ids, train_texts, y_reader)
    dl = DataLoader(ds, batch_size=bs, shuffle=True,
                    collate_fn=collate(tok, max_len),
                    generator=torch.Generator().manual_seed(order_seed))
    it = iter(dl)
    # fixed unlabeled order, identical for every arm
    ul_perm = np.random.default_rng(ul_order_seed).permutation(len(ul_texts))
    ul_it = 0
    id_to_row = {i: j for j, i in enumerate(train_ids)}
    model.train()
    last = {"sup": None, "aux": None, "total": None}
    for _ in range(steps):
        try:
            b, yy, batch_ids = next(it)
        except StopIteration:
            it = iter(dl)
            b, yy, batch_ids = next(it)
        idx = ul_perm[ul_it:ul_it + bs]
        if len(idx) < bs:
            ul_it = 0
            idx = ul_perm[:bs]
        ul_it += bs
        ul_batch = [ul_texts[i] for i in idx]
        ul_target = torch.tensor(teacher_targets[idx], dtype=torch.float32, device=dev)

        b = {k: v.to(dev) for k, v in b.items()}
        yy = yy.to(dev)
        widx = [id_to_row[i] for i in batch_ids]
        yw = torch.tensor(y_writer[widx], dtype=torch.float32, device=dev)

        r, w = model(**b)
        sup = F.l1_loss(r, yy)
        sup = sup + alpha_writer * F.l1_loss(w, yw)
        enc_u = tok(ul_batch, padding=True, truncation=True, max_length=max_len,
                    return_tensors="pt")
        enc_u = {k: v.to(dev) for k, v in enc_u.items()}
        _, wu = model(**enc_u)
        aux = F.l1_loss(wu, ul_target)
        total = sup + lam_unlabeled * aux
        opt.zero_grad(set_to_none=True)
        total.backward()
        if clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        last = {"sup": float(sup.detach()), "aux": float(aux.detach()),
                "total": float(total.detach())}
    model.eval()
    return model, last


def ridge_oof(X, Y, alpha, folds):
    """Standardised ridge OOF predictions; folds is an int array over rows."""
    pred = np.zeros_like(Y)
    for k in np.unique(folds):
        tr = folds != k
        va = folds == k
        mx, sx = X[tr].mean(0), X[tr].std(0)
        sx = np.where(sx < 1e-12, 1.0, sx)
        my = Y[tr].mean(0)
        Xtr = (X[tr] - mx) / sx
        Xva = (X[va] - mx) / sx
        A = Xtr.T @ Xtr + alpha * np.eye(X.shape[1])
        W = np.linalg.solve(A, Xtr.T @ (Y[tr] - my))
        pred[va] = Xva @ W + my
    return pred


def ccc(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    cov = np.mean((y - y.mean()) * (p - p.mean()))
    vy, vp = y.var(), p.var()
    return 2 * cov / (vy + vp + (y.mean() - p.mean()) ** 2 + 1e-12)
