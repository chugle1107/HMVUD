#!/usr/bin/env python
"""Vẽ biểu đồ cho báo cáo từ kết quả thật trong runs_kaggle/ -> results/figures/*.png

    python scripts/make_figures.py
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_curve, roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs_kaggle"
EVAL = RUNS / "hmvud-test1" / "eval"
OUT = ROOT / "results" / "figures"
CLASSES = ["MEL", "BCC", "SCC", "AK", "NV", "BKL", "DF", "VASC"]

# Bảng màu categorical cố định theo thực thể (đã kiểm tra bằng validator: CVD/normal-vision PASS).
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MODELS = {  # key: (nhãn, màu, marker)
    "dn121_80": ("DenseNet-121 (gốc)", "#257de0", "o"),
    "hmv_dn121_80": ("HMV-DenseNet (nhóm)", "#00b894", "D"),
}
HMV10 = ("HMV-DenseNet 10 mô hình (hệ thống cuối)", "#f2a600", "^")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.labelcolor": INK, "figure.dpi": 100, "savefig.dpi": 200,
    "savefig.bbox": "tight", "lines.linewidth": 2,
})


def summaries(name):
    out = []
    for p in RUNS.glob(f"*/runs/{name}/*/summary.json"):
        out.append(json.loads(p.read_text()))
    return out


def history(name, fold, seed=42):
    ps = sorted(RUNS.glob(f"*/runs/{name}/f{fold}_s{seed}/history.csv"))
    rows = list(csv.DictReader(open(ps[0])))
    return {k: np.array([float(r[k]) for r in rows]) for k in ("epoch", "train_loss", "bacc", "auc_macro")}


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print("saved", OUT / name)


def fig_curves():
    """Đường học: trung bình 5 fold (dải = min–max giữa các fold). Hai biểu đồ riêng, không dùng 2 trục y."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for key, (lab, col, _) in MODELS.items():
        H = [history(key, f) for f in range(5)]
        ep = H[0]["epoch"]
        for ax, metric in zip(axes, ["train_loss", "bacc"]):
            Y = np.stack([h[metric] for h in H])
            ax.fill_between(ep, Y.min(0), Y.max(0), color=col, alpha=0.12, lw=0)
            ax.plot(ep, Y.mean(0), color=col, label=lab)
    axes[0].set_title("Loss train (trung bình 5 fold)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss (có MixUp/CutMix + label smoothing)")
    axes[1].set_title("Balanced accuracy trên validation (trung bình 5 fold)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Balanced accuracy")
    axes[1].axvline(40, color=AXIS, lw=1, ls="--")
    axes[1].text(40.8, 0.405, "ảnh 160 → 192 px", color=INK2, fontsize=9)
    axes[1].set_ylim(0.4, 0.73)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.text(0, -0.1, "Dải màu nhạt = khoảng min–max giữa 5 fold. Loss train cao hơn loss thật vì có MixUp/CutMix.",
             color=INK2, fontsize=9)
    save(fig, "fig1_duong_hoc_train_val.png")


def fig_auc_curve():
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for key, (lab, col, _) in MODELS.items():
        H = [history(key, f) for f in range(5)]
        Y = np.stack([h["auc_macro"] for h in H])
        ax.plot(H[0]["epoch"], Y.mean(0), color=col, label=lab)
    ax.set_title("AUC macro trên validation theo epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("AUC macro")
    ax.set_ylim(0.84, 0.95)
    ax.legend(loc="lower right")
    save(fig, "fig2_auc_val_theo_epoch.png")


def fig_folds():
    """Dot plot bacc từng fold: 3 mô hình + seed 2 của HMV."""
    series = [(k, 42, *MODELS[k]) for k in MODELS] + [("hmv_dn121_80", 7, "HMV-DenseNet seed 2", "#00b894", "d")]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    offs = np.linspace(-0.24, 0.24, len(series))
    for (key, seed, lab, col, mk), o in zip(series, offs):
        d = {s["fold"]: s["best"]["bacc"] for s in summaries(key) if s["seed"] == seed}
        f = np.array(sorted(d))
        face = "white" if seed == 7 else col
        ax.scatter(f + o, [d[i] for i in f], s=64, color=face, edgecolor=col, linewidth=2, marker=mk,
                   label=f"{lab}: TB {np.mean(list(d.values())):.3f}", zorder=3)
    ax.set_xticks(range(5), [f"Fold {i}" for i in range(5)])
    ax.set_ylabel("Balanced accuracy (validation)")
    ax.set_title("Balanced accuracy từng fold: mô hình nhóm thắng mô hình gốc ở 9/10 cặp")
    ax.set_ylim(0.65, 0.725)
    ax.legend(loc="upper center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, -0.1))
    save(fig, "fig3_bacc_tung_fold.png")


def fig_data_ablation():
    steps = [("a0_baseline", "a0  Mô hình cơ sở"), ("a1_aug", "a1  + xoay / màu / viền tối"),
             ("a2_extra", "a2  + dữ liệu thu thêm"), ("a3_la", "a3  + loss chống mất cân bằng"),
             ("a4_mix", "a4  + MixUp / CutMix"), ("a5_meta", "a5  + metadata lâm sàng"),
             ("a6_seg", "a6  + nhánh phân vùng phụ")]
    vals = [summaries(k)[0]["best"]["bacc"] for k, _ in steps]
    fig, ax = plt.subplots(figsize=(8.5, 4))
    y = np.arange(len(steps))[::-1]
    ax.barh(y, vals, height=0.6, color="#257de0", edgecolor="white", linewidth=2)
    prev = None
    for yi, v in zip(y, vals):
        d = "" if prev is None else f"  ({v - prev:+.3f})"
        ax.text(v + 0.004, yi, f"{v:.3f}{d}", va="center", color=INK, fontsize=9)
        prev = v
    ax.set_yticks(y, [lab for _, lab in steps])
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("Balanced accuracy (validation fold 0)")
    ax.set_title("Đóng góp dữ liệu và công thức train (ablation, ResNet-18, 50 epoch)")
    ax.grid(axis="y", visible=False)
    save(fig, "fig4_ablation_du_lieu.png")


def fig_arch_ablation():
    items = [("dn121", "DenseNet-121 (gốc)"), ("hmv_dn121", "HMV-DenseNet đầy đủ"), ("hmv_dn121_conv7", "  bỏ stem màu–kết cấu (dùng conv 7×7)"),
             ("hmv_dn121_nogate", "  bỏ StatGate"), ("hmv_dn_dp", "  + DropPath"),
             ("hmv_dn_short", "  bớt lớp (16/12)"), ("hmv_dn_short_dp", "  bớt lớp + DropPath")]
    long = [("dn121_80", "DenseNet-121, 80 epoch"), ("hmv_dn121_80", "HMV-DenseNet, 80 epoch"),
            ("hmv_dn121_120", "HMV-DenseNet, 120 epoch")]

    def b(k):
        return [s for s in summaries(k) if s["fold"] == 0 and s["seed"] == 42][0]["best"]["bacc"]
    labels = [l for _, l in items] + [l for _, l in long]
    vals = [b(k) for k, _ in items] + [b(k) for k, _ in long]
    cols = ["#257de0" if k.startswith("dn") else "#00b894"
            for k, _ in items + long]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    y = np.arange(len(labels))[::-1]
    ax.hlines(y, 0.66, vals, color=GRID, lw=2)
    ax.scatter(vals, y, s=70, color=cols, zorder=3)
    for yi, v in zip(y, vals):
        ax.text(v + 0.0015, yi, f"{v:.3f}", va="center", color=INK, fontsize=9)
    ax.axhline(len(long) - 0.5, color=AXIS, lw=1)
    ax.text(0.661, len(long) - 0.35, "50 epoch ↑   ·   train dài hơn ↓", color=INK2, fontsize=8.5)
    ax.set_yticks(y, labels)
    ax.set_xlim(0.66, 0.715)
    ax.set_xlabel("Balanced accuracy (validation fold 0)")
    ax.set_title("Thử nghiệm kiến trúc DenseNet trên fold 0")
    ax.grid(axis="y", visible=False)
    save(fig, "fig5_thu_nghiem_kien_truc.png")


def load_test(name):
    return json.loads((EVAL / name / "test_metrics.json").read_text())


def fig_test():
    cfgs = [("dn121_80", *MODELS["dn121_80"]), ("hmv_dn121_80", *MODELS["hmv_dn121_80"]),
            ("hmv_dn121_80+hmvs7_dn121_80", *HMV10)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.0))
    for ax, key, title, lim in [(axes[0], "bacc", "Balanced accuracy trên TEST [CI 95%]", (0.69, 0.78)),
                                (axes[1], "auc_macro", "AUC macro trên TEST [CI 95%]", (0.935, 0.965))]:
        for i, (n, lab, col, mk) in enumerate(cfgs):
            r = load_test(n)
            v, (lo, hi) = r["metrics"][key], r["ci95"][key]
            yy = len(cfgs) - 1 - i
            ax.hlines(yy, lo, hi, color=col, lw=2)
            ax.scatter(v, yy, s=80, color=col, marker=mk, zorder=3, edgecolor="white", linewidth=1.5)
            ax.text(hi + (lim[1] - lim[0]) * 0.01, yy, f"{v:.3f}", va="center", color=INK, fontsize=9)
        ax.set_yticks(range(len(cfgs))[::-1], [c[1] for c in cfgs] if ax is axes[0] else [""] * len(cfgs))
        ax.set_xlim(*lim)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    fig.text(0, -0.05, "Test chạy 1 lần duy nhất (3.947 ảnh), ensemble + TTA ×8; CI bằng bootstrap 1000 lần.",
             color=INK2, fontsize=9)
    save(fig, "fig6_ket_qua_test.png")


def fig_confusion():
    r = load_test("hmv_dn121_80+hmvs7_dn121_80")
    C = np.array(r["confusion"], dtype=float)
    N = C / C.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
    im = ax.imshow(N, cmap=cmap, vmin=0, vmax=1)
    for i in range(8):
        for j in range(8):
            ax.text(j, i, f"{N[i, j]:.2f}\n({int(C[i, j])})", ha="center", va="center", fontsize=7.5,
                    color="white" if N[i, j] > 0.55 else INK)
    ax.set_xticks(range(8), CLASSES)
    ax.set_yticks(range(8), CLASSES)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Nhãn thật")
    ax.grid(False)
    ax.set_title("Ma trận nhầm lẫn trên TEST (hệ thống cuối)\ntỉ lệ theo hàng, (số ảnh)", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).outline.set_visible(False)
    save(fig, "fig7_ma_tran_nham_lan_test.png")


def fig_recall():
    base, ours = load_test("dn121_80"), load_test("hmv_dn121_80+hmvs7_dn121_80")
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(8)
    for r, (lab, col, mk), o in [(base, MODELS["dn121_80"], -0.14), (ours, HMV10, 0.14)]:
        v = [r["recall"][c] for c in CLASSES]
        lo = [r["ci95"][f"recall_{c}"][0] for c in CLASSES]
        hi = [r["ci95"][f"recall_{c}"][1] for c in CLASSES]
        ax.vlines(x + o, lo, hi, color=col, lw=2)
        ax.scatter(x + o, v, s=60, color=col, marker=mk, zorder=3, edgecolor="white", linewidth=1.2, label=lab)
    ax.set_xticks(x, CLASSES)
    ax.set_ylim(0.3, 1.02)
    ax.set_ylabel("Recall (độ nhạy) trên TEST")
    ax.set_title("Recall từng lớp trên TEST [CI 95%]")
    ax.legend(loc="lower right")
    save(fig, "fig8_recall_tung_lop_test.png")


def fig_roc():
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    cfgs = [("dn121_80", *MODELS["dn121_80"]), ("hmv_dn121_80+hmvs7_dn121_80", *HMV10)]
    for n, lab, col, _ in cfgs:
        z = np.load(EVAL / n / "test_probs.npz")
        y = np.isin(z["label"], [0, 1, 2])
        s = z["probs"][:, :3].sum(1)
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, color=col, label=f"{lab} (AUC {roc_auc_score(y, s):.3f})")
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls="--")
    ax.set_xlabel("Tỉ lệ dương tính giả (1 − độ đặc hiệu)")
    ax.set_ylabel("Độ nhạy")
    ax.set_title("ROC sàng lọc ác tính trên TEST\n(MEL + BCC + SCC so với còn lại)", fontsize=11)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_aspect("equal")
    save(fig, "fig9_roc_ac_tinh_test.png")


if __name__ == "__main__":
    fig_curves()
    fig_auc_curve()
    fig_folds()
    fig_data_ablation()
    fig_arch_ablation()
    fig_test()
    fig_confusion()
    fig_recall()
    fig_roc()
