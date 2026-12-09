#!/usr/bin/env python
"""Vẽ sơ đồ kiến trúc: DenseNet-121 (gốc) vs HMV-DenseNet-121 (nhóm).

    python scripts/draw_architecture.py   ->  results/figures/arch1_so_sanh_tong_the.png, arch2_chi_tiet_thay_doi.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "figures"
INK, INK2, AXIS = "#191919", "#666666", "#c2c2c2"
STY = {  # kiểu hộp: (nền, viền)
    "io": ("#ffffff", "#9a9a9a"),
    "base": ("#f2f2f2", "#9a9a9a"),   # giữ nguyên từ DenseNet-121
    "ours": ("#d2f3eb", "#00b894"),   # thay đổi của nhóm
}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})


def box(ax, cx, cy, w, h, text, kind="base", fs=8.5, bold=False, dashed=False):
    fc, ec = STY[kind]
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.6, ls="--" if dashed else "-", zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=INK, zorder=3,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, color="#7a7a7a", ls="-", rad=0.0, lw=1.3):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, color=color, lw=lw,
                                 ls=ls, connectionstyle=f"arc3,rad={rad}", zorder=1, shrinkA=1, shrinkB=1))


def legend(ax, loc="lower center", anchor=(0.5, -0.02), ncol=3):
    h = [Patch(fc=STY["base"][0], ec=STY["base"][1], label="Giữ nguyên như DenseNet-121 gốc"),
         Patch(fc=STY["ours"][0], ec=STY["ours"][1], label="Thay đổi trong HMV-DenseNet")]
    ax.legend(handles=h, loc=loc, bbox_to_anchor=anchor, ncol=ncol, frameon=False, fontsize=9.5)


# ------------------------------------------------------------------------------------------------------------------
# Hình 1: tổng thể 3 kiến trúc
# ------------------------------------------------------------------------------------------------------------------
def fig_overview():
    cols = {"dn": 4.2, "hmv": 11.4}
    W, step = 5.1, 0.74
    stage = [(6, 256, "48×48"), (12, 512, "24×24"), (24, 1024, "12×12"), (16, 1024, "6×6")]

    # Các "khe" dùng chung cho 2 cột, để các khối thẳng hàng; khe StatGate để trống ở DenseNet.
    slots = ["input", "stem"]
    for i in range(4):
        if i:
            slots.append(f"trans{i}")
        slots += [f"stage{i}", f"gate{i}"]
    slots += ["pool", "concat", "fc"]
    top = (len(slots) - 1) * step + 0.4
    Y = {k: top - j * step for j, k in enumerate(slots)}

    def content(k, slot):
        if slot == "input":
            return "Ảnh RGB 192×192  (+ metadata 32 chiều)", "io", 0.5
        if slot == "stem":
            if k == "hmv":
                return "① Color-Texture Stem\n1×1 màu ‖ 3×3 kết cấu → 2× Conv 3×3 s2", "ours", 0.56
            return "Stem: Conv 7×7 s2 + MaxPool 3×3 s2\n→ 64 kênh, 48×48", "base", 0.56
        if slot.startswith("trans"):
            return "Transition: Conv 1×1 nén ½ + AvgPool 2×2", "base", 0.42
        if slot.startswith("stage"):
            i = int(slot[-1]); n, c, hw = stage[i]
            extra = " + BN-ReLU" if i == 3 else ""
            if k == "dn":
                return f"Dense Block {i + 1}: {n} dense layer{extra}\n→ {c} kênh, {hw}", "base", 0.56
            return f"Khối {i + 1}: {n} layer, chia đôi luồng{extra}\n→ {c} kênh, {hw}", "ours", 0.56
        if slot.startswith("gate"):
            return ("② StatGate  (μ ‖ σ)", "ours", 0.4) if k == "hmv" else None
        if slot == "pool":
            if k == "hmv":
                return "③ Lesion-Aware Pooling\n[f trong tổn thương ‖ f da xung quanh] → 2048", "ours", 0.56
            return "Global Average Pooling → 1024", "base", 0.5
        if slot == "concat":
            return "Nối [ảnh ‖ Metadata MLP 32→128] → Dropout 0,3", "base", 0.42
        return "FC → 8 lớp (MEL, BCC, SCC, AK, NV, BKL, DF, VASC)", "io", 0.42

    fig, ax = plt.subplots(figsize=(15, 13))
    ax.set_xlim(1.2, 18.8)
    ax.set_ylim(-1.3, top + 1.9)
    ax.axis("off")
    heads = {"dn": ("DenseNet-121", "mô hình gốc · Huang et al. 2017", "6,95M tham số · 2,08 GMAC"),
             "hmv": ("HMV-DenseNet-121", "cải tiến của nhóm", "8,49M tham số · 2,54 GMAC")}
    for k, (t, s1, s2) in heads.items():
        ax.text(cols[k], top + 1.35, t, ha="center", fontsize=14, fontweight="bold", color=INK)
        ax.text(cols[k], top + 0.95, s1, ha="center", fontsize=9.5, color=INK2)
        ax.text(cols[k], top + 0.6, s2, ha="center", fontsize=9.5, color=INK2)

    for k, cx in cols.items():
        prev = None
        for slot in slots:
            c = content(k, slot)
            if c is None:
                continue
            text, kind, h = c
            w = W * 0.62 if slot.startswith("gate") else W
            box(ax, cx, Y[slot], w, h, text, kind, fs=8.6)
            if prev is not None:
                arrow(ax, cx, prev[0] - prev[1] / 2, cx, Y[slot] + h / 2)
            prev = (Y[slot], h)

    # Nhánh phân vùng của HMV
    sx = 16.6
    seg_y = (Y["stage1"] + Y["stage2"]) / 2
    box(ax, sx, seg_y, 3.6, 1.6, "Seg Head (FPN nhẹ)\nConv 1×1 + BN mỗi nhánh\n→ mask tổn thương 48×48\nloss BCE + Dice", "base",
        fs=8.6)
    for i in range(4):
        yy = Y[f"stage{i}"]
        arrow(ax, cols["hmv"] + W / 2, yy, sx - 1.8, seg_y + 0.55 - i * 0.37, color="#9a9a9a", ls="--")
        ax.text(cols["hmv"] + W / 2 + 0.1, yy + 0.1, f"feat{i + 1}", fontsize=8, color=INK2)
    arrow(ax, sx, seg_y - 0.8, cols["hmv"] + W / 2, Y["pool"], color="#00b894", rad=-0.2, lw=2)
    ax.text(sx + 0.2, (seg_y + Y["pool"]) / 2 - 0.6, "mask (dừng gradient)\ndùng để gộp đặc trưng ③", fontsize=8.6,
            color="#00805f")

    ax.text(1.3, -0.75, "Cả 2 mô hình dùng chung: nhánh metadata, nhánh phân vùng phụ khi train (loss BCE + Dice), "
            "công thức train và dữ liệu.\nVới DenseNet-121, mask chỉ là loss phụ; ở HMV, mask còn được dùng cho ③.",
            fontsize=9, color=INK2, va="top")
    legend(ax, anchor=(0.5, -0.06))
    ax.text(10.0, top + 2.25, "So sánh kiến trúc: DenseNet-121 (gốc)  →  HMV-DenseNet-121 (nhóm)", ha="center",
            fontsize=16, fontweight="bold", color=INK)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "arch1_so_sanh_tong_the.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", OUT / "arch1_so_sanh_tong_the.png")


# ------------------------------------------------------------------------------------------------------------------
# Hình 2: chi tiết từng thay đổi (cũ bên trái, mới bên phải)
# ------------------------------------------------------------------------------------------------------------------
def panel_title(ax, t, sub):
    ax.text(0.0, 10.55, t, fontsize=12, fontweight="bold", color=INK)
    ax.text(0.0, 10.05, sub, fontsize=9, color=INK2)


def setup(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 11)
    ax.axis("off")


def p_stem(ax):
    setup(ax)
    panel_title(ax, "① Stem: Conv 7×7  →  Color-Texture Stem", "Bằng chứng: dùng lại stem 7×7 thì bacc giảm 0,686 → 0,677 (−0,009)")
    ax.text(2.2, 9.3, "CŨ (DenseNet-121)", ha="center", fontsize=9.5, fontweight="bold", color=INK2)
    ax.text(7.2, 9.3, "MỚI (HMV)", ha="center", fontsize=9.5, fontweight="bold", color="#00805f")
    seq = [(8.4, "Ảnh 3×192×192", "io"), (6.9, "Conv 7×7, stride 2\n→ 64 kênh", "base"),
           (5.4, "MaxPool 3×3, stride 2", "base"), (3.9, "64 × 48×48", "io")]
    for i, (yy, t, k) in enumerate(seq):
        box(ax, 2.2, yy, 3.4, 0.9, t, k)
        if i:
            arrow(ax, 2.2, seq[i - 1][0] - 0.45, 2.2, yy + 0.45)
    box(ax, 7.2, 8.4, 3.4, 0.8, "Ảnh 3×192×192", "io")
    box(ax, 6.0, 7.0, 2.1, 0.95, "Conv 1×1 → 16\nnhánh MÀU", "ours")
    box(ax, 8.4, 7.0, 2.1, 0.95, "Conv 3×3 → 16\nnhánh KẾT CẤU", "ours")
    arrow(ax, 7.2, 8.0, 6.0, 7.48)
    arrow(ax, 7.2, 8.0, 8.4, 7.48)
    box(ax, 7.2, 5.6, 3.4, 0.8, "Nối → 32 kênh", "ours")
    arrow(ax, 6.0, 6.52, 7.0, 6.0)
    arrow(ax, 8.4, 6.52, 7.4, 6.0)
    box(ax, 7.2, 4.4, 3.4, 0.8, "Conv 3×3 s2 → 48  (không MaxPool)", "ours", fs=8)
    arrow(ax, 7.2, 5.2, 7.2, 4.8)
    box(ax, 7.2, 3.2, 3.4, 0.8, "Conv 3×3 s2 → 64 × 48×48", "ours", fs=8)
    arrow(ax, 7.2, 4.0, 7.2, 3.6)
    ax.text(0.0, 1.9, "• Conv 1×1 chỉ trộn R,G,B tại từng điểm ảnh = tự học \"không gian màu\" (màu là dấu hiệu chính:\n"
            "  MEL nhiều màu, VASC đỏ-tím, NV nâu đồng nhất).  • Bỏ MaxPool để giữ chi tiết sắc tố nhỏ.",
            fontsize=8.5, color=INK, va="top")


def p_split(ax):
    setup(ax)
    panel_title(ax, "② (a) Dense Block  →  khối chia đôi luồng", "½ kênh đi tắt, ½ kênh qua dense layer (kỹ thuật cross-stage partial, Wang et al. 2020)")
    ax.text(2.2, 9.3, "DenseNet-121", ha="center", fontsize=9.5, fontweight="bold", color=INK2)
    ax.text(7.2, 9.3, "MỚI (HMV)", ha="center", fontsize=9.5, fontweight="bold", color="#00805f")
    box(ax, 2.2, 8.4, 3.4, 0.8, "đầu vào c kênh", "io")
    box(ax, 2.2, 6.9, 3.4, 0.95, "Dense layer ×n\n(BN-ReLU-1×1 → BN-ReLU-3×3)", "base", fs=8)
    box(ax, 2.2, 5.4, 3.4, 0.8, "mỗi lớp nối +32 kênh", "base")
    box(ax, 2.2, 3.9, 3.4, 0.8, "c + 32n kênh", "io")
    arrow(ax, 2.2, 8.0, 2.2, 7.38)
    arrow(ax, 2.2, 6.42, 2.2, 5.8)
    arrow(ax, 2.2, 5.0, 2.2, 4.3)
    box(ax, 7.2, 8.4, 3.4, 0.8, "đầu vào c kênh", "io")
    box(ax, 5.95, 7.0, 1.9, 0.8, "½ kênh\nđi tắt", "ours", fs=8)
    box(ax, 8.45, 7.0, 1.9, 0.8, "½ kênh", "ours", fs=8)
    box(ax, 8.45, 5.75, 1.9, 0.9, "Dense layer ×n", "ours", fs=8)
    box(ax, 8.45, 4.55, 1.9, 0.8, "Partial\ntransition 1×1", "ours", fs=7.8)
    box(ax, 7.2, 3.2, 3.4, 0.8, "Nối → c + 32n kênh", "ours")
    arrow(ax, 7.2, 8.0, 5.95, 7.4)
    arrow(ax, 7.2, 8.0, 8.45, 7.4)
    arrow(ax, 8.45, 6.6, 8.45, 6.2)
    arrow(ax, 8.45, 5.3, 8.45, 4.95)
    arrow(ax, 5.95, 6.6, 6.6, 3.6)
    arrow(ax, 8.45, 4.15, 7.8, 3.6)
    ax.text(0.0, 1.9, "• Số kênh ra mỗi khối giữ như gốc (256/512/1024/1024).  • Khối chỉ xử lý một nửa số kênh,\n"
            "  gradient của nửa đi tắt không bị lặp lại qua các dense layer.", fontsize=8.5, color=INK, va="top")


def p_gate(ax):
    setup(ax)
    panel_title(ax, "② (b) Thêm StatGate sau mỗi khối", "Bằng chứng: bỏ StatGate thì bacc 0,686 → 0,684; StatGate giúp đường học ổn định hơn")
    ax.text(2.2, 9.3, "SE-Net (tham khảo, chỉ trung bình)", ha="center", fontsize=9.5, fontweight="bold", color=INK2)
    ax.text(7.2, 9.3, "StatGate (HMV)", ha="center", fontsize=9.5, fontweight="bold", color="#00805f")
    seq_l = [(8.4, "x: C × H × W", "io"), (7.1, "μ = trung bình mỗi kênh", "base"),
             (5.8, "FC → ReLU → FC → sigmoid", "base"), (4.5, "x · w", "io")]
    for i, (yy, t, k) in enumerate(seq_l):
        box(ax, 2.2, yy, 3.4, 0.8, t, k, dashed=(k == "base"))
        if i:
            arrow(ax, 2.2, seq_l[i - 1][0] - 0.4, 2.2, yy + 0.4)
    box(ax, 7.2, 8.4, 3.4, 0.8, "x: C × H × W", "io")
    box(ax, 6.0, 7.1, 2.1, 0.8, "μ  trung bình", "ours", fs=8)
    box(ax, 8.4, 7.1, 2.1, 0.8, "σ  độ lệch chuẩn", "ours", fs=8)
    arrow(ax, 7.2, 8.0, 6.0, 7.5)
    arrow(ax, 7.2, 8.0, 8.4, 7.5)
    box(ax, 7.2, 5.8, 3.4, 0.95, "[μ ‖ σ] (2C) → Conv 1×1 → ReLU\n→ Conv 1×1 → sigmoid = w", "ours", fs=8)
    arrow(ax, 6.0, 6.7, 6.9, 6.28)
    arrow(ax, 8.4, 6.7, 7.5, 6.28)
    box(ax, 7.2, 4.5, 3.4, 0.8, "x · w", "ours")
    arrow(ax, 7.2, 5.32, 7.2, 4.9)
    ax.text(0.0, 3.2, "• σ đo mức \"loang lổ\" của màu / kết cấu trên ảnh = tiêu chí C (Color variegation) trong quy tắc\n"
            "  ABCD của da liễu; trung bình μ không phân biệt được \"đều\" hay \"loang lổ\".\n"
            "• Đặt sau CẢ 4 stage: điều chỉnh kênh ở mức chi tiết (stage 1–2) lẫn mức ngữ nghĩa (stage 3–4).",
            fontsize=8.5, color=INK, va="top")


def p_pool(ax):
    setup(ax)
    panel_title(ax, "③ Global Average Pooling  →  Lesion-Aware Pooling", "Điểm ngang GAP; giữ vì giúp diễn giải và demo hiển thị được mask tổn thương")
    ax.text(2.2, 9.3, "CŨ (DenseNet-121)", ha="center", fontsize=9.5, fontweight="bold", color=INK2)
    ax.text(7.2, 9.3, "MỚI (HMV)", ha="center", fontsize=9.5, fontweight="bold", color="#00805f")
    box(ax, 2.2, 8.4, 3.4, 0.8, "F: 1024 × 6×6", "io")
    box(ax, 2.2, 6.9, 3.4, 0.95, "Trung bình toàn ảnh\n(trộn tổn thương + da nền)", "base", fs=8)
    box(ax, 2.2, 5.4, 3.4, 0.8, "1024 chiều", "io")
    arrow(ax, 2.2, 8.0, 2.2, 7.38)
    arrow(ax, 2.2, 6.42, 2.2, 5.8)
    box(ax, 6.0, 8.4, 2.1, 0.8, "F: 1024 × 6×6", "io", fs=8)
    box(ax, 8.4, 8.4, 2.1, 0.8, "mask m (Seg Head)\ndừng gradient", "ours", fs=7.8)
    box(ax, 6.0, 6.9, 2.1, 0.95, "f trong =\nΣF·m / Σm", "ours", fs=8)
    box(ax, 8.4, 6.9, 2.1, 0.95, "f ngoài =\nΣF·(1−m) / Σ(1−m)", "ours", fs=7.8)
    for x1 in (6.0, 8.4):
        for x2 in (6.0, 8.4):
            arrow(ax, x1, 8.0, x2, 7.38, color="#9a9a9a")
    box(ax, 7.2, 5.4, 3.4, 0.8, "[f trong ‖ f ngoài] → 2048 chiều", "ours", fs=8)
    arrow(ax, 6.0, 6.42, 6.8, 5.8)
    arrow(ax, 8.4, 6.42, 7.6, 5.8)
    ax.text(0.0, 4.2, "• Bác sĩ da liễu luôn so tổn thương với nền da xung quanh; GAP trộn chung hai vùng.\n"
            "• Cộng thêm 1 \"điểm ảnh ảo\" mang giá trị trung bình vào cả tử và mẫu: ảnh soi da kín khung\n"
            "  (không có da xung quanh) thì f ngoài tự lùi về trung bình toàn ảnh, không chia cho 0.",
            fontsize=8.5, color=INK, va="top")


def fig_details():
    fig, axes = plt.subplots(2, 2, figsize=(17, 12))
    p_stem(axes[0, 0])
    p_split(axes[0, 1])
    p_gate(axes[1, 0])
    p_pool(axes[1, 1])
    fig.add_artist(Line2D([0.5, 0.5], [0.06, 0.95], color="#e7e7e7", lw=1.2))
    fig.add_artist(Line2D([0.04, 0.96], [0.5, 0.5], color="#e7e7e7", lw=1.2))
    legend(fig.axes[2], anchor=(1.05, -0.08))
    fig.suptitle("Chi tiết các thay đổi: khối cũ (trái) và khối mới (phải)", fontsize=15, fontweight="bold",
                 color=INK, y=0.995)
    fig.savefig(OUT / "arch2_chi_tiet_thay_doi.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", OUT / "arch2_chi_tiet_thay_doi.png")


if __name__ == "__main__":
    fig_overview()
    fig_details()


# ------------------------------------------------------------------------------------------------------------------
# Hình 0: bản đơn giản cho người không chuyên — chỉ mô hình gốc vs mô hình của nhóm
# ------------------------------------------------------------------------------------------------------------------
def badge(ax, x, y, n):
    ax.add_patch(plt.Circle((x, y), 0.26, fc="#00b894", ec="white", lw=1.5, zorder=5))
    ax.text(x, y, str(n), ha="center", va="center", fontsize=11, fontweight="bold", color="white", zorder=6)


def lane(ax, y, items, title, sub, title_color, below=False):
    ty, sy = (y - 1.0, y - 1.4) if below else (y + 1.25, y + 0.85)
    ax.text(0.2, ty, title, fontsize=15, fontweight="bold", color=title_color)
    ax.text(0.2, sy, sub, fontsize=10, color=INK2)
    xs = []
    for i, (x, w, t, kind, num) in enumerate(items):
        box(ax, x, y, w, 1.15, t, kind, fs=9.6)
        if num:
            badge(ax, x - w / 2 + 0.05, y + 0.57, num)
        if i:
            px, pw = items[i - 1][0], items[i - 1][1]
            arrow(ax, px + pw / 2, y, x - w / 2, y, lw=1.8)
        xs.append(x)
    return xs


def fig_simple():
    fig, ax = plt.subplots(figsize=(18, 10.5))
    ax.set_xlim(0, 22)
    ax.set_ylim(-0.4, 12.4)
    ax.axis("off")
    ax.text(11, 11.95, "Mô hình gốc và mô hình của nhóm khác nhau ở đâu?", ha="center", fontsize=19,
            fontweight="bold", color=INK)
    ax.text(11, 11.45, "Cả hai đều nhìn ảnh da và đọc thông tin bệnh nhân để đoán 1 trong 8 loại tổn thương. "
            "Khác nhau ở 3 bước được đánh số.", ha="center", fontsize=11, color=INK2)

    # Làn 1: mô hình gốc
    y1 = 8.6
    g = [(1.6, 2.4, "Ảnh da\n(soi da hoặc\nchụp điện thoại)", "io", 0),
         (4.9, 2.9, "Nhìn sơ bộ\n(1 bộ lọc lớn,\nthu nhỏ ảnh)", "base", 0),
         (8.6, 3.2, "Trích đặc trưng\n(4 khối DenseNet\nchồng lên nhau)", "base", 0),
         (12.4, 3.0, "Tóm tắt cả ảnh\nthành 1 con số\ntrung bình", "base", 0),
         (16.0, 2.9, "Thêm thông tin\nbệnh nhân\n(tuổi, vị trí…)", "base", 0),
         (19.7, 3.0, "Kết luận\n8 loại tổn thương", "io", 0)]
    lane(ax, y1, g, "MÔ HÌNH GỐC: DenseNet-121", "Kiến trúc phổ biến (Huang et al., 2017), dùng làm mốc so sánh",
         INK)

    # Làn 2: mô hình của nhóm
    y2 = 5.2
    m = [(1.6, 2.4, "Ảnh da\n(soi da hoặc\nchụp điện thoại)", "io", 0),
         (4.9, 2.9, "Tách riêng\nMÀU và KẾT CẤU\nngay từ đầu", "ours", 1),
         (8.6, 3.2, "Trích đặc trưng\n+ đo độ \"loang lổ\"\nsau mỗi khối", "ours", 2),
         (12.4, 3.0, "Khoanh vùng\ntổn thương, so với\nda xung quanh", "ours", 3),
         (16.0, 2.9, "Thêm thông tin\nbệnh nhân\n(tuổi, vị trí…)", "base", 0),
         (19.7, 3.0, "Kết luận\n8 loại tổn thương", "io", 0)]
    lane(ax, y2, m, "MÔ HÌNH CỦA NHÓM: HMV-DenseNet", "Giữ khung DenseNet, thay 3 bước cho giống cách bác sĩ da liễu đọc ảnh",
         "#00805f", below=True)
    for x in (4.9, 8.6, 12.4):  # nối "bước cũ" -> "bước mới"
        arrow(ax, x, y1 - 0.62, x, y2 + 0.62, color="#00b894", ls=(0, (3, 3)), lw=1.4)
    for x in (4.9, 8.6, 12.4):
        ax.text(x + 0.12, (y1 + y2) / 2, "thay bằng", ha="left", fontsize=9, color="#00805f", style="italic")

    # Giải thích 3 thay đổi bằng lời thường
    notes = [(1, "Tách màu và kết cấu",
              "Màu sắc là dấu hiệu quan trọng nhất\n(ung thư hắc tố thường nhiều màu,\nu mạch máu màu đỏ tím).\n"
              "Mô hình xem màu riêng, hình dạng riêng."),
             (2, "Đo độ \"loang lổ\"",
              "Bác sĩ nghi ung thư da khi thấy 4 dấu hiệu\n\"ABCD\": hình dạng lệch (A), bờ nham nhở (B),\n"
              "màu loang lổ không đều (C), to hơn 6 mm (D).\n"
              "Mô hình học theo dấu hiệu C: đo xem màu có\nđều không, rồi chú ý hơn vào chỗ loang lổ."),
             (3, "So tổn thương với da xung quanh",
              "Mô hình tự khoanh vùng tổn thương,\nrồi so bên trong với da bình thường\n"
              "bên ngoài, thay vì trộn chung cả ảnh.\nDemo hiển thị được vùng khoanh này.")]
    for i, (n, t, d) in enumerate(notes):
        x0 = 0.4 + i * 7.25
        ax.add_patch(FancyBboxPatch((x0, 0.15), 6.85, 2.95, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc="#f6fbf9", ec="#bfe9dd", lw=1.2))
        badge(ax, x0 + 0.45, 2.7, n)
        ax.text(x0 + 0.9, 2.7, t, va="center", fontsize=11.5, fontweight="bold", color=INK)
        ax.text(x0 + 0.3, 2.2, d, va="top", fontsize=9.8, color=INK, linespacing=1.4)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "arch0_goc_vs_cai_tien_don_gian.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", OUT / "arch0_goc_vs_cai_tien_don_gian.png")


if __name__ == "__main__":
    fig_simple()
