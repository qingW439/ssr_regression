import json, os, glob
import torch
from transformers import AutoConfig, AutoModelForMaskedLM, AutoModel, AutoTokenizer

root = "/root/autodl-tmp/rankup_project"
paths = [
    f"{root}/pretrained/roberta-base",
    f"{root}/pretrained/roberta-base-simcse",
    f"{root}/pretrained/roberta-base-dapt",
]
for p in paths:
    print("===", p, "===")
    print("files:", sorted(os.listdir(p))[:20])
    cfg = AutoConfig.from_pretrained(p)
    print("arch:", getattr(cfg, "architectures", None))
    tok = AutoTokenizer.from_pretrained(p)
    print("vocab:", len(tok), "bos/eos:", tok.bos_token, tok.eos_token)
    if os.path.exists(os.path.join(p, "pytorch_model.bin")):
        sd = torch.load(os.path.join(p, "pytorch_model.bin"), map_location="cpu")
    elif os.path.exists(os.path.join(p, "model.safetensors")):
        from safetensors.torch import load_file
        sd = load_file(os.path.join(p, "model.safetensors"))
    else:
        sd = None
    if sd is not None:
        keys = list(sd.keys())
        print("n_keys:", len(keys))
        print("first:", keys[:5])
        print("lm_head:", [k for k in keys if "lm_head" in k][:5])
        print("pooler:", [k for k in keys if "pooler" in k][:5])
        print("emb:", [k for k in keys if "word_embeddings" in k][:5])

base = f"{root}/Semi-Supervised-Regression-comp2/outputs/simcse_e0/seed0_fold0/base.pth"
print("=== base.pth ===", os.path.exists(base), os.path.getsize(base) if os.path.exists(base) else None)
obj = torch.load(base, map_location="cpu")
print(type(obj))
if isinstance(obj, dict):
    print("top keys:", list(obj.keys())[:10])
    for k, v in list(obj.items())[:5]:
        print(k, type(v), getattr(v, "shape", None))
