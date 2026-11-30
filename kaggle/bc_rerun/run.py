import os, sys, json, glob, subprocess, traceback

import numpy as np
import torch
import yaml

OUT = "/kaggle/working"
REPO = "/kaggle/working/repo"

try:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm", "pyyaml"], check=True)
    print("deps installed")
except Exception:
    traceback.print_exc()


def hook(t, v, tb):
    open(os.path.join(OUT, "error.txt"), "w").write("".join(traceback.format_exception(t, v, tb)))
    sys.__excepthook__(t, v, tb)


sys.excepthook = hook

if not os.path.isdir(REPO):
    subprocess.run(["git", "clone", "--depth", "1", "-b", "work-192d",
                    "https://github.com/tegga8/metasurface-jepa.git", REPO], check=True)
subprocess.run(["git", "-C", REPO, "fetch", "--depth", "1", "origin", "work-192d"], check=True)
subprocess.run(["git", "-C", REPO, "checkout", "-f", "FETCH_HEAD"], check=True)
print(subprocess.run(["git", "-C", REPO, "log", "--oneline", "-1"],
                     capture_output=True, text=True).stdout)

sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "external", "metadit"))

from assembly import build_unified_model
from data.dataset import MetaDiTDataset
from data.factorize import factorize_geometry
from data.mask import random_masks
from physics.physics_loop import load_surrogate


def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return sorted(hits, key=len)[0]


TEST = find("test_set.mat")
SURR = find("surrogate_model.bin")
SPECW = find("spec_encoder.pth")
BASE = find("full_epoch_final.pt")
IMP1 = find("imp1_seed0.pt")
for p in (TEST, SURR, SPECW, BASE, IMP1):
    print("using", p, os.path.getsize(p) // 1024 // 1024, "MB")

IDX = [1658, 3750, 3807, 7292, 10321, 11422, 11497, 13300, 14523, 15838]
N = len(IDX)
ds = MetaDiTDataset(TEST)
pos = {int(v): i for i, v in enumerate(ds.indices)}
rows = torch.stack([ds[pos[i]][0] for i in IDX])
spec = torch.stack([ds[pos[i]][1] for i in IDX])
occ, scal = factorize_geometry(rows)
surrogate = load_surrogate(SURR)


def build(ckpt, cfg_path):
    c = yaml.safe_load(open(os.path.join(REPO, cfg_path), encoding="utf-8"))
    c["weights"]["spectrum"] = SPECW
    m = build_unified_model(c, SPECW, device="cpu")
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd.get("state_dict", sd)) if isinstance(sd, dict) else sd
    m.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=False)
    m.eval()
    return m


REG = {"B": (0.492, [True, False, False], 12), "C": (0.25, [True, True, True], 13)}
res = {}
for tag, ck, cfgf in (("base", BASE, "configs/unified.yaml"),
                      ("variant", IMP1, "configs/unified_imp1.yaml")):
    model = build(ck, cfgf)
    for reg, (ratio, known, seed) in REG.items():
        rng = torch.Generator().manual_seed(seed)
        mask = random_masks(rng, N, ratio, grid=16, min_side=3, k_range=(1, 4))
        if not torch.is_tensor(mask):
            mask = torch.as_tensor(mask)
        mask = mask.float()
        print(f"{tag} {reg}: hidden fraction {1.0 - mask.mean().item():.3f}")
        sk = torch.tensor([known] * N, dtype=torch.bool)
        with torch.no_grad():
            o = model(occ, scal, sk, spec, mask, with_target=False)
            geom, _ = model.decode_geometry(o["z_hat"], o["scalar_pred"], occ_input=occ,
                                            mask=mask, scalar_known=sk, scalar_values=scal,
                                            hard_forward=True)
            pred = surrogate(geom).prediction
        mae = float(np.abs((pred - spec).numpy()).mean())
        sd_ = spec.reshape(N, -1).std(dim=1).clamp_min(1e-3)
        nl1 = float((np.abs((pred - spec).numpy()).mean(axis=(1, 2)) / sd_.numpy()).mean())
        corr = float(np.mean([np.corrcoef(pred[i].ravel(), spec[i].ravel())[0, 1] for i in range(N)]))
        gi = (geom[:, :1] > 0).float()
        gt = occ
        iou = float((((gi > 0) & (gt > 0)).sum(dim=(1, 2)) /
                     (((gi > 0) | (gt > 0)).sum(dim=(1, 2)) + 1e-8)).mean())
        print(f"  MAE {mae:.4f}  nL1 {nl1:.4f}  corr {corr:.4f}  IoU {iou:.3f}")
        res[f"{tag}_{reg}"] = {"mae": mae, "nl1": nl1, "corr": corr, "iou": iou,
                               "hidden": float(1.0 - mask.mean().item())}

json.dump(res, open(os.path.join(OUT, "bc_rerun.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
print("DONE")
