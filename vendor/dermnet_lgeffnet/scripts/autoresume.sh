#!/bin/bash
# Tự chạy tiếp lượt train sau khi máy Spot bị AWS thu hồi rồi khởi động lại.
# Cài:  (crontab -l 2>/dev/null; echo "@reboot bash $HOME/dermnet/scripts/autoresume.sh") | crontab -
# Lượt cần chạy ghi trong ~/dermnet/autoresume.conf, dạng:  RUN=e5spot  CONFIGS="cfg1 cfg2"
# train.py tự resume từ last.pt nên chạy lại cả chuỗi là an toàn (lượt đã xong chỉ đánh giá lại).
sleep 60
cd ~/dermnet || exit 0
[ -f autoresume.conf ] || exit 0
source autoresume.conf
grep -q "uploaded" "logs/$RUN/status.txt" 2>/dev/null && exit 0   # lượt này đã xong & đẩy kết quả → thôi
echo "$(date '+%F %T') autoresume sau khởi động lại" >> "logs/$RUN/status.txt"
tmux new -d -s train "WATCHDOG_MIN=$WATCHDOG_MIN bash scripts/${RUNNER:-run_aws.sh} $RUN $CONFIGS"   # RUNNER=run_e18.sh cho E18
