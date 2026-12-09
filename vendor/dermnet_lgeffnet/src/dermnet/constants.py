"""Hằng số dùng chung cho toàn dự án: danh sách lớp, nhóm nguy cơ, ánh xạ nhãn."""

# Thứ tự lớp cố định — chỉ số (index) này là nhãn mô hình dự đoán.
CLASSES = ["MEL", "BCC", "SCC", "AK", "NV", "BKL", "DF", "VASC"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

CLASS_NAMES_VI = {
    "MEL": "U hắc tố ác tính (melanoma)",
    "BCC": "Ung thư biểu mô tế bào đáy",
    "SCC": "Ung thư biểu mô tế bào vảy",
    "AK": "Dày sừng quang hóa",
    "NV": "Nốt ruồi lành tính",
    "BKL": "Dày sừng lành tính",
    "DF": "U xơ da",
    "VASC": "Tổn thương mạch máu",
}

RISK_GROUP = {
    "MEL": "malignant", "BCC": "malignant", "SCC": "malignant",
    "AK": "precancerous",
    "NV": "benign", "BKL": "benign", "DF": "benign", "VASC": "benign",
}

# Nhãn PAD-UFES-20 -> nhãn chung
PAD_TO_CLASS = {"MEL": "MEL", "BCC": "BCC", "SCC": "SCC", "ACK": "AK",
                "NEV": "NV", "SEK": "BKL"}

MODALITIES = ["dermoscopy", "clinical"]

# Thống kê màu (RGB, thang 0-1) tính trên 3.000 ảnh train — dùng để chuẩn hóa đầu vào
IMG_MEAN = (0.6961, 0.5488, 0.5400)
IMG_STD = (0.1884, 0.1789, 0.1932)

SEXES = ["male", "female", "unknown"]
SYMPTOMS = ["itch", "grew", "hurt", "changed", "bleed", "elevation"]

# Vị trí tổn thương chuẩn hóa (theo ISIC); "unknown" khi thiếu
SITES = ["anterior torso", "posterior torso", "lateral torso", "head/neck",
         "upper extremity", "lower extremity", "palms/soles", "oral/genital",
         "unknown"]

PAD_REGION_TO_SITE = {
    "FACE": "head/neck", "NOSE": "head/neck", "EAR": "head/neck",
    "SCALP": "head/neck", "NECK": "head/neck", "LIP": "head/neck",
    "ARM": "upper extremity", "FOREARM": "upper extremity", "HAND": "upper extremity",
    "THIGH": "lower extremity", "FOOT": "lower extremity",
    "CHEST": "anterior torso", "ABDOMEN": "anterior torso",
    "BACK": "posterior torso",
}
