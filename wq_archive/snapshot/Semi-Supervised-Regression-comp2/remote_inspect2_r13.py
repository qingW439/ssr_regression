import torch, hashlib, os
p = "/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2/outputs/simcse_e0/seed0_fold0/base.pth"
obj = torch.load(p, map_location="cpu", weights_only=False)
sd = obj["model"]
print("meta:", {k: v for k, v in obj.items() if k != "model"})
print("n keys:", len(sd))
for k in list(sd.keys())[:8]:
    print(k, tuple(sd[k].shape))
print("last keys:", list(sd.keys())[-8:])
print("has classifier:", [k for k in sd if "classif" in k or "regress" in k or "head" in k][:10])
# compare encoder with pretrained simcse
from safetensors.torch import load_file
sim = load_file("/root/autodl-tmp/rankup_project/pretrained/roberta-base-simcse/model.safetensors")
print("sim keys:", len(sim), list(sim.keys())[:3])
# map base keys: maybe no prefix
same = 0
for k, v in sim.items():
    bk = k
    if bk in sd and sd[bk].shape == v.shape:
        if torch.allclose(sd[bk], v):
            same += 1
print("identical tensors to simcse:", same, "/", len(sim))
