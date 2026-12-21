# Stage21 validation-only Grad-CAM. Does not read TRAIN or TEST CSVs.
from pathlib import Path
import sys, json, hashlib, traceback
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = Path(r"D:\LIDC_OUTPUT\CAET_SWIN_PULMONETV2_HYBRID")
ROOT = Path(r"D:\LIDC_OUTPUT\S21_CAET_PULMONET_IMPROVED")
DATA = Path(r"D:\LIDC_CLEAN_DATASET")
VAL_CSV = DATA / "STAGE5_FINAL_PATIENT_LEVEL_SPLIT_342" / "SPLITS" / "VALIDATION_342_PATIENT_LEVEL.csv"
AUDIT_CSV = DATA / "STAGE6_IMAGE_PREPROCESSING_342" / "AUDITS" / "04_IMAGE_PREPROCESSING_AUDIT.csv"
FUSION_CKPT = ROOT / "CHECKPOINTS" / "hybrid_norm_concat_original_frozen_head_seed44_BEST.pt"
META_PATH = Path(str(FUSION_CKPT) + ".meta.json")
CAE_CKPT = ROOT / "CHECKPOINTS" / "CAE_PRETRAINED.pt"
PULMO_CKPT = DATA / "STAGE9B_PULMONET_V2_342" / "CHECKPOINTS" / "PulmoNetV2_Best_Checkpoint.pt"
OUT = ROOT / "XAI_VALIDATION_ONLY"
MAPS, OVERLAYS = OUT / "GRADCAM_MAPS", OUT / "OVERLAYS"
THRESHOLD, N_EXPECTED, SIZE = 0.61, 1198, 224
MASTER = Path(r"D:\LIDC_CLEAN_DATASET\FINAL_MERGE_230_PLUS_BATCH1_DICOM_FIXED\LIDC_IDRI_FINAL_MERGED_230_PLUS_BATCH1.csv")
MASTER_SHA = "f4bb129ce063c8760dd6dfe72b2836c185feb6a6c3085ff0197ea7444aa25c33"
IDS = ["PatientID", "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "NoduleID"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def need(path):
    if not path.is_file():
        raise FileNotFoundError(str(path))

def label(v):
    s = str(v).strip().upper()
    if s in ("0", "0.0", "B", "BENIGN", "FALSE"): return 0
    if s in ("1", "1.0", "M", "MALIGNANT", "TRUE"): return 1
    raise ValueError(f"Unrecognized label: {v!r}")

def norm(v):
    return "" if pd.isna(v) else str(v).strip()

def key(row):
    return tuple(norm(row[c]) for c in IDS)

def load_records():
    # Deliberately opens only VALIDATION CSV and Stage6 audit. Never call S19_COMMON.load_and_validate_data.
    need(VAL_CSV); need(AUDIT_CSV)
    v = pd.read_csv(VAL_CSV, dtype=str, low_memory=False)
    a = pd.read_csv(AUDIT_CSV, dtype=str, low_memory=False)
    for df, name in ((v, "validation"), (a, "audit")):
        miss = [c for c in IDS if c not in df.columns]
        if miss: raise KeyError(f"{name} missing identity columns: {miss}")
    def col(df, names, what):
        for n in names:
            if n in df.columns: return n
        raise KeyError(f"Missing {what}; columns={list(df.columns)}")
    vl = col(v, ["Final_Label", "Label", "label"], "validation label")
    al = col(a, ["Final_Label", "Label", "label"], "audit label")
    pc = col(a, ["OUTPUT_PATH", "Output_Path", "output_path"], "image output path")
    sc = col(a, ["STATUS", "Status", "status"], "audit status")
    v["_key"] = v.apply(key, axis=1); v["_label"] = v[vl].map(label)
    a["_key"] = a.apply(key, axis=1); a["_label"] = a[al].map(label)
    passed = a[a[sc].fillna("").str.strip().str.upper().isin(["PASS", "PASSED", "SUCCESS", "OK"])].copy()
    dup = passed["_key"].duplicated(keep=False)
    if dup.any(): raise RuntimeError(f"Duplicate PASS Stage6 audit identity keys: {int(dup.sum())}")
    lookup = {r["_key"]: r for _, r in passed.iterrows()}
    recs = []
    for _, r in v.iterrows():
        k = r["_key"]
        if k not in lookup: raise RuntimeError(f"Validation identity has no unique PASS Stage6 audit row: {k}")
        ar = lookup[k]
        if int(r["_label"]) != int(ar["_label"]): raise RuntimeError(f"Label mismatch for identity {k}")
        p = Path(str(ar[pc]).strip())
        if not p.is_file(): raise FileNotFoundError(f"Stage6 image missing: {p}")
        recs.append({**{c: norm(r[c]) for c in IDS}, "Label": int(r["_label"]), "OUTPUT_PATH": str(p)})
    if len(recs) != len(v) or len(recs) != N_EXPECTED:
        raise RuntimeError(f"Expected {N_EXPECTED} mapped validation rows; CSV={len(v)}, mapped={len(recs)}")
    return recs

def torch_load(path):
    try: return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError: return torch.load(path, map_location="cpu")

def state_from(ck, keys, name):
    if isinstance(ck, dict):
        for k in keys:
            if isinstance(ck.get(k), dict): return ck[k]
        if ck and all(torch.is_tensor(v) for v in ck.values()): return ck
    raise KeyError(f"Cannot find {name} state dict. keys={list(ck) if isinstance(ck, dict) else type(ck)}")

def build_models():
    for p in [FUSION_CKPT, META_PATH, CAE_CKPT, PULMO_CKPT]: need(p)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    if meta.get("seed") != 44 or meta.get("fusion_type") != "norm_concat":
        raise RuntimeError(f"Unexpected Stage21 metadata seed/fusion: {meta.get('seed')}/{meta.get('fusion_type')}")
    if abs(float(meta.get("selected_threshold", -999)) - THRESHOLD) > 1e-8:
        raise RuntimeError("Metadata threshold does not equal 0.61")
    if str(SRC) not in sys.path: sys.path.insert(0, str(SRC))
    from S19_CAET_SWIN import CAETSwin2DAdapt
    from S19_PULMONETV2_IMPROVED import PulmoNetV2Original
    from S19_CAET_PULMONET_HYBRID import FusionCore
    # Uses the exact ImageNet1K_V1 Swin-T weights specified by Stage21.
    swin = CAETSwin2DAdapt(pretrained_swin=True, swin_normalize="imagenet", with_decoder=True)
    cae_ck = torch_load(CAE_CKPT)
    swin.cae_path.load_state_dict(state_from(cae_ck, ["cae_state_dict", "model_state_dict", "state_dict"], "CAE"), strict=True)
    pulmo = PulmoNetV2Original()
    pck = torch_load(PULMO_CKPT)
    pulmo.load_state_dict(state_from(pck, ["model_state_dict", "state_dict", "model"], "PulmoNet"), strict=True)
    fusion = FusionCore(swin_in_dim=2048, pulmo_in_dim=256, fusion_type="norm_concat", project_dim=256, dropout=0.30, head_hidden=128)
    fck = torch_load(FUSION_CKPT)
    if fck.get("unit_class") != "FusionCore" or fck.get("branch_source") != "pulmonet_original_9b_explicit" or fck.get("fusion_type") != "norm_concat":
        raise RuntimeError("Fusion checkpoint metadata does not match Stage21 seed-44 norm_concat original PulmoNet run")
    fusion.load_state_dict(fck["unit_state_dict"], strict=True)
    for m in (swin, pulmo, fusion):
        m.to(DEVICE).eval()
        for p in m.parameters(): p.requires_grad_(False)
    return swin, pulmo, fusion, meta

def hook_capture(module):
    holder = {"act": None}
    def hook(_m, _i, out):
        holder["act"] = out[0] if isinstance(out, (tuple, list)) else out
    return holder, module.register_forward_hook(hook)

def cam_from(act, grad):
    # Swin features are [B,H,W,C]; CAE/Pulmo maps are [B,C,H,W].
    if act.ndim != 4 or act.shape != grad.shape: raise RuntimeError("Bad activation/gradient shape")
    if act.shape[-1] == 768:
        weights = grad.mean((1, 2), keepdim=True)
        cam = F.relu((weights * act).sum(dim=-1).unsqueeze(1))
    else:
        weights = grad.mean((2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    return (cam / (cam.max() + 1e-8)).detach().cpu().numpy().astype(np.float32)

def safe(s):
    return "".join(ch if (ch.isalnum() or ch in "-_.=") else "_" for ch in str(s))[:120].strip("_") or "sample"

def save_images(cam, img, map_path, overlay_path, title):
    map_path.parent.mkdir(parents=True, exist_ok=True); overlay_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4, 4), dpi=110)
    ax.imshow(cam, cmap="jet", vmin=0, vmax=1); ax.set_title(title, fontsize=8); ax.axis("off")
    fig.tight_layout(pad=0.1); fig.savefig(map_path, bbox_inches="tight", pad_inches=0.02); plt.close(fig)
    fig, ax = plt.subplots(figsize=(4, 4), dpi=110)
    ax.imshow(img, cmap="gray", vmin=0, vmax=1); ax.imshow(cam, cmap="jet", alpha=.40, vmin=0, vmax=1)
    ax.set_title(title, fontsize=8); ax.axis("off")
    fig.tight_layout(pad=0.1); fig.savefig(overlay_path, bbox_inches="tight", pad_inches=0.02); plt.close(fig)

def one_image(img_np, swin, pulmo, fusion, modules):
    x = torch.from_numpy(img_np.copy()).float().unsqueeze(0).unsqueeze(0).to(DEVICE)
    holders, handles = {}, []
    try:
        for name, module in modules.items():
            holders[name], h = hook_capture(module); handles.append(h)
        with torch.enable_grad():
            x.requires_grad_(True)
            fs = swin.extract_features(x)
            if isinstance(fs, (tuple, list)): fs = fs[0]
            fp = pulmo.extract_features(x)
            logit = fusion(fs, fp).reshape(())
            prob = torch.sigmoid(logit)
            names = list(modules)
            cams = {}
            for i, name in enumerate(names):
                act = holders[name]["act"]
                if act is None: raise RuntimeError(f"No activation captured for {name}")
                grad = torch.autograd.grad(logit, act, retain_graph=i < len(names)-1, allow_unused=False)[0]
                cams[name] = cam_from(act.detach(), grad.detach())
        return float(prob.detach().cpu()), cams
    finally:
        for h in handles: h.remove()

def main():
    start = datetime.now()
    OUT.mkdir(parents=True, exist_ok=True); MAPS.mkdir(parents=True, exist_ok=True); OVERLAYS.mkdir(parents=True, exist_ok=True)
    print("=" * 80)
    print("STAGE21 VALIDATION-ONLY BRANCH-SPECIFIC GRAD-CAM")
    print(f"Device: {DEVICE}\nOutput: {OUT}")
    print("This script does not open TRAIN or TEST CSVs.")
    if MASTER.is_file():
        got = sha256(MASTER)
        if got != MASTER_SHA: raise RuntimeError(f"Master SHA mismatch: {got}")
        print("Master SHA-256: PASS")
    else:
        print("WARNING: master CSV absent; SHA check skipped. Its contents are not read.")
    records = load_records()
    print(f"Validation records mapped: {len(records)}")
    swin, pulmo, fusion, meta = build_models()
    modules = {
        "swin_branch": swin.swin_path.backbone.features,
        "cae_branch": swin.cae_path.encoder,
        "pulmonet_branch": pulmo.cnn,
    }
    rows = []
    for i, r in enumerate(records, 1):
        img = np.asarray(np.load(r["OUTPUT_PATH"]), dtype=np.float32)
        if img.shape != (SIZE, SIZE) or not np.isfinite(img).all():
            raise RuntimeError(f"Invalid Stage6 image: {r['OUTPUT_PATH']} shape={img.shape}")
        img = np.clip(img, 0, 1)
        prob, cams = one_image(img, swin, pulmo, fusion, modules)
        pred = int(prob >= THRESHOLD)
        sample = "__".join([safe(r["PatientID"]), safe(r["NoduleID"]), safe(r["SOPInstanceUID"]), f"val{i:04d}"])
        rows.append({**{c:r[c] for c in IDS}, "Label":r["Label"], "Malignancy_Probability":prob,
                     "Threshold":THRESHOLD, "Predicted_Label":pred, "Correct":int(pred == r["Label"]),
                     "Image_Path":r["OUTPUT_PATH"], "Explanation_Type":"branch-specific Grad-CAM"})
        for branch, cam in cams.items():
            mp = MAPS / branch / f"{sample}_{branch}_gradcam.png"
            op = OVERLAYS / branch / f"{sample}_{branch}_overlay.png"
            save_images(cam, img, mp, op, f"{branch} | p={prob:.3f} | pred={pred}")
        if i == 1 or i % 25 == 0 or i == len(records): print(f"[{i}/{len(records)}] probability={prob:.4f} label={r['Label']} pred={pred}")
    pred_csv = OUT / "validation_predictions_with_threshold_0.61.csv"
    df = pd.DataFrame(rows); df.to_csv(pred_csv, index=False, encoding="utf-8-sig")
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_score, recall_score, f1_score, matthews_corrcoef, roc_auc_score, average_precision_score
    y = df["Label"].to_numpy(dtype=int); yp = df["Predicted_Label"].to_numpy(dtype=int); pr = df["Malignancy_Probability"].to_numpy(dtype=float)
    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0,1]).ravel()
    metrics = {
        "accuracy":float(accuracy_score(y,yp)), "balanced_accuracy":float(balanced_accuracy_score(y,yp)),
        "sensitivity":float(recall_score(y,yp,zero_division=0)), "specificity":float(tn/(tn+fp)) if tn+fp else None,
        "precision":float(precision_score(y,yp,zero_division=0)), "f1":float(f1_score(y,yp,zero_division=0)),
        "mcc":float(matthews_corrcoef(y,yp)), "roc_auc":float(roc_auc_score(y,pr)),
        "pr_auc_average_precision":float(average_precision_score(y,pr)),
        "tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)
    }
    summary = {
        "experiment":"Stage21 CAET-SWin-2D-Adapt + original PulmoNet V2",
        "purpose":"validation-only branch-specific Grad-CAM",
        "created_at":datetime.now().isoformat(timespec="seconds"), "device":str(DEVICE),
        "fusion_checkpoint":str(FUSION_CKPT), "fusion_checkpoint_sha256":sha256(FUSION_CKPT),
        "cae_checkpoint":str(CAE_CKPT), "pulmonet_checkpoint":str(PULMO_CKPT),
        "fusion_type":"norm_concat","seed":44,"branch_source":"pulmonet_original_9b_explicit",
        "threshold":THRESHOLD,"threshold_selection":"Stage21 metadata; validation only",
        "validation_csv":str(VAL_CSV),"validation_rows":len(rows),
        "test_csv_read":False,"test_images_loaded":False,"test_labels_loaded":False,
        "training_performed":False,"checkpoint_modified":False,"master_sha256_expected":MASTER_SHA,
        "master_sha256_verified":MASTER.is_file(),"metrics_at_threshold_0.61":metrics,
        "xai":{"method":"Grad-CAM","branches":list(modules),
               "native_map_resolution":{"swin_branch":"7x7","cae_branch":"7x7","pulmonet_branch":"14x14"},
               "caveat":"Branch-specific gradient visualizations; not proof of clinical validity, causal importance, or reliable lesion localization."},
        "outputs":{"maps":str(MAPS),"overlays":str(OVERLAYS),"predictions_csv":str(pred_csv)},
        "elapsed_seconds":(datetime.now()-start).total_seconds()
    }
    (OUT / "validation_xai_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (OUT / "README_XAI_VALIDATION_ONLY.txt").write_text(
        "STAGE21 VALIDATION-ONLY XAI\n"
        f"Rows explained: {len(rows)}\nThreshold: {THRESHOLD}\n"
        "Maps and overlays are branch-specific Grad-CAM.\n"
        "Swin and CAE maps originate at 7x7; PulmoNet at 14x14 before resizing.\n"
        "Test CSV/images/labels were not read. No training or checkpoint modification occurred.\n"
        "Grad-CAM does not establish clinical validity.\n", encoding="utf-8")
    print("\nXAI COMPLETE")
    print(f"Predictions: {pred_csv}\nSummary: {OUT / 'validation_xai_summary.json'}")
    print(f"Maps: {MAPS}\nOverlays: {OVERLAYS}\nElapsed: {summary['elapsed_seconds']:.1f}s")

if __name__ == "__main__":
    try: main()
    except Exception as e:
        print(f"\nFATAL: {type(e).__name__}: {e}")
        traceback.print_exc()
        raise
