#!/bin/bash
# Chạy chuỗi thí nghiệm trên EC2 → đẩy kết quả lên Kaggle (dataset riêng tư) → tự tắt máy.
# Dùng:  bash scripts/run_aws.sh <tên-lượt> <config1> [config2 ...]
#        WAIT_PID=<pid> bash scripts/run_aws.sh ...   # chờ tiến trình khác chạy xong rồi mới bắt đầu
#        TIMEOUT=8h WATCHDOG_MIN=1080 bash scripts/run_aws.sh ...   # mô hình chậm (E18 EfficientNet-B2)
RUN=$1; shift
source /opt/pytorch/bin/activate
cd ~/dermnet
export PYTHONIOENCODING=utf-8
mkdir -p logs/$RUN
sudo shutdown -h +${WATCHDOG_MIN:-660} "watchdog"          # dự phòng: luôn tắt máy sau 11h dù có gì treo
if [ -n "$WAIT_PID" ]; then
  echo "$(date '+%F %T') chờ PID $WAIT_PID" >> logs/$RUN/status.txt
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
fi
for c in "$@"; do
  echo "$(date '+%F %T') start $c" >> logs/$RUN/status.txt
  timeout ${TIMEOUT:-5h} python scripts/train.py --config configs/$c.yaml data.num_workers=7 \
      out_root=experiments/$RUN > logs/$RUN/$c.log 2>&1
  rc=$?                                         # lấy mã thoát NGAY (trước khi gọi lệnh khác)
  echo "$(date '+%F %T') end $c exit=$rc" >> logs/$RUN/status.txt
done
bash scripts/upload_results.sh "$RUN"
sudo shutdown -h now
