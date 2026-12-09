#!/bin/bash
# Chạy TỪ LAPTOP: đẩy code mới (src, scripts, configs) lên máy EC2, kiểm tra dữ liệu, bật autoresume, bắt đầu hàng đợi E18.
# Dùng:  bash scripts/deploy_e18.sh <ssh-host> <RUN> <cfg1> [cfg2 ...]
#   vd:  bash scripts/deploy_e18.sh dermnet-aws e18m1 e18_c e18_b
#        WATCHDOG_MIN=540 bash scripts/deploy_e18.sh ...   # máy tự tắt cứng sau 9h (giới hạn chi phí mỗi đợt)
# <ssh-host> là tên trong ~/.ssh/config (nhớ cập nhật HostName khi máy đổi IP sau khi bật lại).
set -e
HOST=$1; RUN=$2; shift 2
cd "$(dirname "$0")/.."
tar czf - --exclude=__pycache__ src scripts configs | ssh "$HOST" "mkdir -p ~/dermnet && cd ~/dermnet && tar xzf -"
ssh "$HOST" bash -s -- "${WATCHDOG_MIN:-}" "$RUN" "$@" <<'REMOTE'
set -e
WATCHDOG_MIN=$1; RUN=$2; shift 2
cd ~/dermnet
for d in data/processed data/processed512; do
  [ -f $d/metadata.csv ] || { echo "THIẾU $d/metadata.csv — máy này chưa có dữ liệu"; exit 1; }
done
grep -q ",extra" data/processed/metadata.csv || { echo "THIẾU ảnh bổ sung (split=extra) trong metadata"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pgrep -f "[s]cripts/train.py" && { echo "Đang có lượt train chạy — dừng, không khởi động thêm"; exit 1; }
# autoresume.sh gọi run_aws.sh; E18 cần run_e18.sh → ghi RUNNER để autoresume dùng đúng script
printf 'RUN=%s\nCONFIGS="%s"\nRUNNER=run_e18.sh\nWATCHDOG_MIN=%s\n' "$RUN" "$*" "$WATCHDOG_MIN" > autoresume.conf
{ crontab -l 2>/dev/null | grep -v autoresume.sh || true; echo "@reboot bash $HOME/dermnet/scripts/autoresume.sh"; } | crontab -
crontab -l | grep -q autoresume.sh || { echo "KHÔNG cài được crontab autoresume"; exit 1; }  # set -e từng làm crontab rỗng
mkdir -p logs/$RUN
tmux kill-session -t train 2>/dev/null || true
tmux new -d -s train "WATCHDOG_MIN=$WATCHDOG_MIN bash scripts/run_e18.sh $RUN $*"
sleep 2; tmux ls; echo "đã bắt đầu $RUN: $*"
REMOTE
