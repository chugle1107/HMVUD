#!/bin/bash
# Chờ config đang chạy xong rồi đổi hàng đợi của máy sang lượt mới (bỏ các config còn lại của lượt cũ).
# Dùng (chạy nền, không trong tmux "train"):
#   setsid nohup bash scripts/switch_queue.sh <config-đang-chạy> <RUN-mới> <cfg1> [cfg2 ...] > logs/switch.log 2>&1 &
CUR=$1; RUN=$2; shift 2
cd ~/dermnet || exit 1
echo "$(date '+%F %T') chờ $CUR xong"
while pgrep -f "[c]onfigs/$CUR.yaml" >/dev/null; do sleep 5; done
echo "$(date '+%F %T') $CUR đã xong → dừng hàng đợi cũ"
tmux kill-session -t train 2>/dev/null
sleep 3
pkill -f "[s]cripts/train.py"; sleep 8; pkill -9 -f "[s]cripts/train.py"
# UPLOAD_PREV=<run>: đẩy kết quả lượt cũ lên Kaggle trước khi chuyển (vì runner cũ bị dừng trước bước upload)
[ -n "$UPLOAD_PREV" ] && bash scripts/upload_results.sh "$UPLOAD_PREV" && echo "$(date '+%F %T') đã đẩy $UPLOAD_PREV"
[ -f autoresume.conf ] && printf 'RUN=%s\nCONFIGS="%s"\n' "$RUN" "$*" > autoresume.conf
mkdir -p "logs/$RUN"
tmux new -d -s train "bash scripts/run_aws.sh $RUN $*"
echo "$(date '+%F %T') đã bắt đầu $RUN: $*"
