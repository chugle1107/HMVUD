"""ĐÁNH GIÁ CUỐI TRÊN TẬP TEST — chạy MỘT LẦN theo danh sách đã chốt trong docs/experiment-log.md
(mục "CHỐT MÔ HÌNH CUỐI + DANH SÁCH TEST", 24/11). Không TTA, đủ metadata, ảnh bản 512 ở độ phân giải của checkpoint.

  python scripts/test_final.py
Kết quả: reports/test_final/ (metrics.json gồm cả ma trận nhầm lẫn, summary.md, predictions_<số>.csv)
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dermnet.constants import CLASSES  # noqa: E402
from dermnet.data.dataset import SkinDataset, find_data_root, load_split  # noqa: E402
from dermnet.data.transforms import build_transforms  # noqa: E402
from dermnet.models import build_model  # noqa: E402
from dermnet.training.metrics import compute_metrics  # noqa: E402

E = ROOT / "experiments"
MODELS = {  # tên → thư mục checkpoint (best.pt + oof_val.csv của fold 0 để chọn ngưỡng lâm sàng)
    "DermNet (CHÍNH, E16 seed 42)": E / "e16/e16a/experiments/e16_full_448_fold0",
    "ResNet-18 (ĐỐI CHỨNG, E16 seed 2)": E / "e16/e16r18b/e16_r18_448_s2_fold0",
    "DermNet E16 seed 2 (phụ)": E / "e16/e16b/experiments/e16_full_448_s2_fold0",
    "ResNet-18 E16 seed 42 (phụ)": E / "e16/e16r18a/e16_r18_448_fold0",
    "DermNet 448 dữ liệu gốc fold 0 (phụ)": E / "final448/fin448f0/experiments/final_dn448_fold0",
    "ResNet-18 448 dữ liệu gốc fold 0 (phụ)": E / "final448/fin448f0/experiments/final_r18_448_fold0",
}
PRIMARY = ("DermNet (CHÍNH, E16 seed 42)", "ResNet-18 (ĐỐI CHỨNG, E16 seed 2)")
OUT = ROOT / "reports" / "test_final"
EXTRA_REF = None  # (tên, file dự đoán test đã có) để bootstrap ghép cặp thêm, không chạy lại mô hình đó

# Mô hình 2 (LG-EffNet) — danh sách chốt 01/12 trong docs/experiment-log.md ("DANH SÁCH TEST MÔ HÌNH 2")
E18 = E / "e18"
SET_E18 = dict(
    MODELS={
        "LG-EffNet E (CHÍNH, seed 42)": E18 / "e18es42/experiments/e18_e_448_fold0",
        "EfficientNet-B2 A (ĐỐI CHỨNG, seed 2)": E18 / "e18as2/experiments/e18_a_448_s2_fold0",
        "LG-EffNet E seed 2 (phụ)": E18 / "e18es2/experiments/e18_e_448_s2_fold0",
        "EfficientNet-B2 A seed 42 (phụ)": E18 / "e18as42/experiments/e18_a_448_fold0",
        "LG-EffNet C seed 2 (phụ, mask-SE)": E18 / "e18cs2/experiments/e18_c_448_s2_fold0",
        "EffNet B seed 42 (phụ, thành phần DermNet)": E18 / "e18bs42/experiments/e18_b_448_fold0",
    },
    PRIMARY=("LG-EffNet E (CHÍNH, seed 42)", "EfficientNet-B2 A (ĐỐI CHỨNG, seed 2)"),
    OUT=ROOT / "reports" / "test_e18",
    EXTRA_REF=("DermNet (CHÍNH, E16 seed 42)", ROOT / "reports" / "test_final" / "predictions_1.csv"),
)
MAL = [CLASSES.index(c) for c in ("MEL", "BCC", "SCC")]
BEN = [CLASSES.index(c) for c in ("NV", "BKL", "DF", "VASC")]


@torch.no_grad()
def predict(model, dl, dev):
    model.eval()
    P = []
    for b in dl:
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            P.append(torch.softmax(model(b["image"].to(dev), b["meta"].to(dev))["logits"].float(), 1).cpu())
    return torch.cat(P).numpy()


def val_thresholds(oof_csv, sens=(0.90, 0.95)):
    """Ngưỡng điểm ác tính (tổng p MEL+BCC+SCC) đạt độ nhạy cho trước — chọn trên VALIDATION fold 0."""
    o = pd.read_csv(oof_csv)
    s = o[[f"p_{CLASSES[i]}" for i in MAL]].sum(1).values
    m = np.isin(o.label.values, MAL)
    sm = np.sort(s[m])
    return {t: float(sm[int(np.floor((1 - t) * len(sm)))]) for t in sens}


def clinical(P, y, thr):
    pred = P.argmax(1)
    mal = np.isin(y, MAL)
    s = P[:, MAL].sum(1)
    out = {"auc_malignant_vs_rest": float(roc_auc_score(mal, s)),
           "malignant_missed_as_benign": float(np.isin(pred[mal], BEN).mean())}
    for t, v in thr.items():
        f = s >= v
        out[f"sens@val{int(t * 100)}"] = float(f[mal].mean())
        out[f"spec@val{int(t * 100)}"] = float((~f[~mal]).mean())
    return out


def main():
    global MODELS, PRIMARY, OUT, EXTRA_REF
    sys.stdout.reconfigure(encoding="utf-8")
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="dermnet", choices=["dermnet", "e18"])
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    if a.set == "e18":
        MODELS, PRIMARY, OUT, EXTRA_REF = (SET_E18[k] for k in ("MODELS", "PRIMARY", "OUT", "EXTRA_REF"))
    if (OUT / "metrics.json").exists():
        sys.exit(f"{OUT}/metrics.json đã có — tập test của danh sách này ĐÃ MỞ. Không chạy lại.")
    print("⚠ ĐÁNH GIÁ TRÊN TẬP TEST — chạy MỘT LẦN theo danh sách đã chốt.")
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = find_data_root("auto", "512")
    _, _, te = load_split(root, 0)
    probs, res = {}, {}
    for name, d in MODELS.items():
        ck = torch.load(d / "best.pt", map_location=dev, weights_only=False)
        cfg = ck["cfg"]
        size = (cfg["train"].get("stages") or [{}])[ck.get("stage", 1) - 1].get("img_size") or cfg["data"]["img_size"]
        m = build_model(cfg["model"], len(CLASSES)).to(dev)
        m.load_state_dict(ck["model"])
        ds = SkinDataset(te, root, build_transforms({**cfg["data"], "img_size": size}, train=False))
        P = predict(m, DataLoader(ds, batch_size=a.batch, num_workers=6), dev)
        y, mod = ds.labels, ds.modality
        r = compute_metrics(P, y, mod)
        r.update(clinical(P, y, val_thresholds(d / "oof_val.csv")))
        r["img_size"], r["checkpoint"] = size, str(d.relative_to(ROOT))
        probs[name], res[name] = P, r
        pd.concat([te[["image_id", "label", "label_name", "modality"]].reset_index(drop=True),
                   pd.DataFrame(P, columns=[f"p_{c}" for c in CLASSES])], axis=1).to_csv(
            OUT / f"predictions_{len(res)}.csv", index=False)
        print(f"✓ {name}: bacc {r['bacc']:.4f} | {size}px", flush=True)
        del m
        torch.cuda.empty_cache()

    # bootstrap 95%: bacc từng mô hình chính + chênh lệch ghép cặp (chính − đối chứng)
    rng = np.random.default_rng(0)
    a, b = PRIMARY
    boots = {a: [], b: [], "chênh": []}
    ref = None
    if EXTRA_REF:  # dự đoán test đã lưu của mô hình khác (cùng thứ tự ảnh) → chênh ghép cặp thêm
        rdf = pd.read_csv(EXTRA_REF[1])
        assert (rdf.image_id.values == te.image_id.values).all(), "thứ tự ảnh test không khớp"
        ref = rdf[[f"p_{c}" for c in CLASSES]].values
        boots["chênh so với " + EXTRA_REF[0]] = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        ba = compute_metrics(probs[a][i], y[i], mod[i])["bacc"]
        bb = compute_metrics(probs[b][i], y[i], mod[i])["bacc"]
        boots[a].append(ba); boots[b].append(bb); boots["chênh"].append(ba - bb)
        if ref is not None:
            boots["chênh so với " + EXTRA_REF[0]].append(ba - compute_metrics(ref[i], y[i], mod[i])["bacc"])
    ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boots.items()}
    ci["P(chênh > 0)"] = float(np.mean(np.array(boots["chênh"]) > 0))
    if ref is not None:
        k = "chênh so với " + EXTRA_REF[0]
        ci[f"P({k} > 0)"] = float(np.mean(np.array(boots[k]) > 0))
        ci[EXTRA_REF[0] + " bacc (đã có)"] = float(compute_metrics(ref, y, mod)["bacc"])
    json.dump({"models": res, "bootstrap_95": ci}, open(OUT / "metrics.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    keys = [("bacc", "bacc"), ("acc", "acc"), ("f1_macro", "F1"), ("precision_macro", "precision"),
            ("auc_macro", "AUC"), ("bacc_dermoscopy", "derm"), ("bacc_clinical", "clinical"),
            ("auc_malignant_vs_rest", "AUC ác tính"), ("malignant_missed_as_benign", "ác tính→lành tính"),
            ("sens@val95", "nhạy@95"), ("spec@val95", "đặc hiệu@95")]
    tab = pd.DataFrame([{"mô hình": n, **{lab: round(r[k], 4) for k, lab in keys}} for n, r in res.items()])
    cls = pd.DataFrame([{"mô hình": n, **{f"R {c}": round(r[f"recall_{c}"], 2) for c in CLASSES}} for n, r in res.items()])
    md = (f"# Kết quả TEST ({len(y)} ảnh) — chạy một lần, không TTA\n\n" + tab.to_markdown(index=False)
          + "\n\n## Recall từng lớp\n\n" + cls.to_markdown(index=False)
          + f"\n\n## Bootstrap 95% (1000 lần)\n\n- {a}: {ci[a]}\n- {b}: {ci[b]}\n"
          + f"- Chênh {a} − {b}: {ci['chênh']} · P(chênh > 0) = {ci['P(chênh > 0)']:.3f}\n"
          + ("".join(f"- {k}: {v}\n" for k, v in ci.items()
                     if k.startswith(("chênh so", "P(chênh so", EXTRA_REF[0]))) if EXTRA_REF else ""))
    (OUT / "summary.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
