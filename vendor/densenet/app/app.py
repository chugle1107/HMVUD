#!/usr/bin/env python
"""Demo web: tải ảnh tổn thương da (+ metadata tùy chọn) -> xác suất 8 lớp, nhóm nguy cơ, Grad-CAM.

    python app/app.py --ckpt-dir models/final      # thư mục chứa các best.pt (ensemble tất cả)
    python app/app.py --ckpt-dir models/final --tta 1 --port 7860
"""
import argparse
import sys
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hmvud.data import CLASSES, NAMES_VI, SITES  # noqa: E402
from hmvud.inference import Predictor  # noqa: E402

UNKNOWN = "Không rõ"
SITE_VI = {"anterior torso": "Thân trước", "posterior torso": "Lưng", "lateral torso": "Hông / thân bên",
           "head/neck": "Đầu / cổ", "upper extremity": "Tay", "lower extremity": "Chân",
           "palms/soles": "Lòng bàn tay / bàn chân", "oral/genital": "Miệng / sinh dục"}
SYMPTOMS_VI = {"itch": "Ngứa", "grew": "Lớn lên", "hurt": "Đau", "changed": "Thay đổi", "bleed": "Chảy máu",
               "elevation": "Gồ lên"}
DISCLAIMER = ("**Lưu ý:** đây là mô hình nghiên cứu (đồ án), train từ đầu trên ISIC 2019 + PAD-UFES-20. "
              "Kết quả **không thay thế chẩn đoán của bác sĩ da liễu**. Tổn thương nghi ngờ cần đi khám và sinh thiết.")


def overlay(rgb: np.ndarray, cam: np.ndarray, alpha=0.45) -> Image.Image:
    heat = (matplotlib.colormaps["jet"](cam)[..., :3] * 255).astype(np.float32)
    return Image.fromarray((rgb * (1 - alpha) + heat * alpha).clip(0, 255).astype(np.uint8))


def build_ui(pred: Predictor, tta: int):
    def run(img, modality, age, sex, site, fitz, symptoms_yes, symptoms_no):
        if img is None:
            raise gr.Error("Hãy tải ảnh lên.")
        meta = {}
        if modality != UNKNOWN:
            meta["modality"] = "dermoscopy" if modality.startswith("Soi") else "clinical"
        if age not in (None, ""):
            meta["age"] = float(age)
        if sex != UNKNOWN:
            meta["sex"] = "male" if sex == "Nam" else "female"
        if site != UNKNOWN:
            meta["site"] = {v: k for k, v in SITE_VI.items()}[site]
        if fitz != UNKNOWN:
            meta["fitzpatrick"] = int(fitz)
        for k, v in SYMPTOMS_VI.items():
            meta[k] = 1 if v in (symptoms_yes or []) else 0 if v in (symptoms_no or []) else -1
        probs = pred.predict(img, meta, tta)
        s = pred.summarize(probs)
        cam = pred.gradcam(img, meta, int(np.argmax(probs)))
        _, rgb = pred.preprocess(img)
        label = {f"{c} – {NAMES_VI[c]}": float(p) for c, p in zip(CLASSES, probs)}
        g = s["groups"]
        text = (f"### Dự đoán: **{s['top']} – {s['top_name']}** ({s['top_prob']:.0%})\n"
                f"- Ác tính (MEL + BCC + SCC): **{g['ác tính']:.0%}**\n"
                f"- Tiền ung thư (AK): **{g['tiền ung thư']:.0%}**\n"
                f"- Lành tính (NV + BKL + DF + VASC): **{g['lành tính']:.0%}**\n\n{DISCLAIMER}")
        return label, text, overlay(rgb.astype(np.float32), cam)

    with gr.Blocks(title="Phân loại tổn thương da") as demo:
        gr.Markdown("# Nhận diện và phân loại tổn thương da\nTải ảnh soi da hoặc ảnh chụp điện thoại. "
                    "Metadata không bắt buộc nhưng giúp ích nhiều với ảnh chụp thường.")
        with gr.Row():
            with gr.Column():
                img = gr.Image(type="pil", label="Ảnh tổn thương")
                modality = gr.Radio(["Soi da (dermoscopy)", "Chụp thường / điện thoại", UNKNOWN], value=UNKNOWN,
                                    label="Loại ảnh")
                with gr.Accordion("Thông tin bệnh nhân (tùy chọn)", open=False):
                    age = gr.Number(label="Tuổi", value=None, precision=0)
                    sex = gr.Radio(["Nam", "Nữ", UNKNOWN], value=UNKNOWN, label="Giới tính")
                    site = gr.Dropdown([UNKNOWN] + [SITE_VI[s] for s in SITES], value=UNKNOWN, label="Vị trí")
                    fitz = gr.Dropdown([UNKNOWN, "1", "2", "3", "4", "5", "6"], value=UNKNOWN,
                                       label="Loại da Fitzpatrick")
                    sy_yes = gr.CheckboxGroup(list(SYMPTOMS_VI.values()), label="Triệu chứng CÓ")
                    sy_no = gr.CheckboxGroup(list(SYMPTOMS_VI.values()), label="Triệu chứng KHÔNG (còn lại = không rõ)")
                btn = gr.Button("Phân tích", variant="primary")
            with gr.Column():
                out_text = gr.Markdown()
                out_label = gr.Label(num_top_classes=8, label="Xác suất 8 lớp")
                out_cam = gr.Image(label="Grad-CAM: vùng mô hình chú ý")
        btn.click(run, [img, modality, age, sex, site, fitz, sy_yes, sy_no], [out_label, out_text, out_cam])
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--tta", type=int, default=4)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="tạo link công khai tạm thời của Gradio")
    args = ap.parse_args()
    pred = Predictor.from_dir(args.ckpt_dir)
    print(f"Đã nạp {len(pred.models)} checkpoint")
    build_ui(pred, args.tta).launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
