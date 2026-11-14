#!/usr/bin/env python3
"""Repair the ridge-arm feature states in the E0* / component audits.

Bug (found in the supervisor's 410a388 review): `train_oof_fold.py` saves
`features_labeled.npy` from the encoder state BEFORE the JACF phase, but
`features_holdout.npy` from the encoder state AFTER it.  A ridge fitted on the first and
applied to the second mixes two encoder states, so the earlier "ridge" OOF numbers are
invalid.  This script recomputes the holdout features with each fold's own supervised
`p1_final.pth` (i.e. the same state as `features_labeled.npy`) and writes
`features_holdout_p1.npy`, which the patched auditors now read.

Nothing else is touched: the neural arms, the ACLDP arms and the difference references are
unaffected (they are all computed in-process from a single encoder state).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from semilearn.datasets.nlp_datasets.emobank import read_gold  # noqa: E402
from scripts.vad_research.train_roberta_vad_supervised import RobertaVADRegressor  # noqa: E402


@torch.inference_mode()
def encode_raw(encoder, texts, tok, device, bs=128):
    encoder.eval()
    out = []
    for i in range(0, len(texts), bs):
        b = tok(list(texts[i:i + bs]), padding=True, truncation=True, max_length=128,
                return_tensors="pt")
        b = {k: v.to(device) for k, v in b.items()}
        st = encoder(**b, return_dict=True).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).to(dtype=st.dtype)
        pooled = (st * m).sum(1) / m.sum(1).clamp_min(1)
        out.append(F.normalize(pooled, dim=-1).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path,
                    default=Path("/root/autodl-tmp/rankup_project/data/emobank_processed"))
    ap.add_argument("--pretrain-path", type=Path,
                    default=Path("/root/autodl-tmp/rankup_project/pretrained/roberta-base"))
    ap.add_argument("--mainline", type=Path,
                    default=Path("/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-avrrc"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    assert a.device != "cuda" or torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(str(a.pretrain_path), local_files_only=True, use_fast=True)

    done, skipped = [], []
    for s in (0, 1, 2):
        lb = read_gold(a.data_root / f"lb500_s{s}" / "train_lb.parquet", expected_n=500)
        for f in range(5):
            d = (a.mainline / "outputs" / "oof" / f"fold{f}") if s == 0 else \
                (Path(".") / "outputs" / f"oof_seed{s}" / f"fold{f}")
            target = d / "features_holdout_p1.npy"
            ck = d / "p1_final.pth"
            if not ck.exists():
                skipped.append(str(ck)); continue
            if target.exists():
                done.append(str(target)); continue
            par = pd.read_parquet(d / "oof_predictions.parquet")
            hold_ids = par["id"].tolist()
            lbh = lb.set_index("id").loc[hold_ids]
            model = RobertaVADRegressor(str(a.pretrain_path), dropout=0.1, offline=True)
            model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["model"],
                                  strict=True)
            model.to(dev)
            arr = encode_raw(model.encoder, lbh["text"].tolist(), tok, dev)
            np.save(target, arr)
            done.append(str(target))
            print(f"seed{s} fold{f}: wrote {target.name} {arr.shape}", flush=True)
            del model
            torch.cuda.empty_cache()
    print(json.dumps({"written_or_present": len(done), "skipped": skipped}, indent=1))


if __name__ == "__main__":
    main()
