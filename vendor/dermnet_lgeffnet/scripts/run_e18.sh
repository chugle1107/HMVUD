#!/bin/bash
# E18 (LG-EffNet) trên EC2: với mỗi config, train 3 giai đoạn (256→320→384, bản 384) rồi chạy tiếp giai đoạn 4
# (448px, bản 512) bằng prep_stage3.py, như E16 của DermNet → đẩy kết quả lên Kaggle → tắt máy.
# Dùng:  bash scripts/run_e18.sh <RUN> e18_c e18_b ...      (config _448 tương ứng tự suy ra)
# Chạy lại an toàn (Spot bị thu hồi → autoresume.sh gọi lại): train.py resume từ last.pt, prep_stage3 bỏ qua nếu đã chuẩn bị.
RUN=$1; shift
source /opt/pytorch/bin/activate
cd ~/dermnet
export PYTHONIOENCODING=utf-8
mkdir -p logs/$RUN
sudo shutdown -c 2>/dev/null
sudo shutdown -h +${WATCHDOG_MIN:-$(( 600 * $# ))} "watchdog E18"   # tắt cứng; mặc định ~10h mỗi config (ước 5–7h)
name_of() { python -c "import yaml;d=yaml.safe_load(open('configs/$1.yaml',encoding='utf-8'));print(f\"{d['name']}_fold{d['data']['fold']}\")"; }
for c in "$@"; do
  hi=$(echo "$c" | sed -E 's/^(e(1[89]|2[0-9])_[a-z])(_s[0-9]+)?$/\1_448\3/')   # e18_c_s2 → e18_c_448_s2
  src=experiments/$RUN/$(name_of $c)
  if [ "$hi" = "$c" ] || [ ! -f configs/$hi.yaml ]; then   # không có bản 448 → chỉ sàng lọc 3 giai đoạn (≤384px)
    if [ ! -f "$src/summary.json" ]; then
      echo "$(date '+%F %T') start $c (chỉ 3 giai đoạn)" >> logs/$RUN/status.txt
      timeout 9h python scripts/train.py --config configs/$c.yaml data.num_workers=7 out_root=experiments/$RUN \
          >> logs/$RUN/$c.log 2>&1
      echo "$(date '+%F %T') end $c exit=$?" >> logs/$RUN/status.txt
    fi
    continue
  fi
  dst=experiments/$RUN/$(name_of $hi)
  if [ ! -f "$dst/summary.json" ]; then
    if [ ! -f "$dst/last.pt" ]; then
      echo "$(date '+%F %T') start $c" >> logs/$RUN/status.txt
      timeout 9h python scripts/train.py --config configs/$c.yaml data.num_workers=7 out_root=experiments/$RUN \
          >> logs/$RUN/$c.log 2>&1
      rc=$?; echo "$(date '+%F %T') end $c exit=$rc" >> logs/$RUN/status.txt
      [ -f "$src/summary.json" ] || { echo "$(date '+%F %T') $c chưa xong → bỏ qua 448" >> logs/$RUN/status.txt; continue; }
      python scripts/prep_stage3.py "$src" "$dst" >> logs/$RUN/$hi.log 2>&1
    fi
    echo "$(date '+%F %T') start $hi" >> logs/$RUN/status.txt
    timeout 4h python scripts/train.py --config configs/$hi.yaml data.num_workers=7 out_root=experiments/$RUN \
        >> logs/$RUN/$hi.log 2>&1
    rc=$?; echo "$(date '+%F %T') end $hi exit=$rc" >> logs/$RUN/status.txt
  fi
done
bash scripts/upload_results.sh "$RUN"
sudo shutdown -h now
