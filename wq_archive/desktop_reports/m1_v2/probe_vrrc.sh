set -e
cd /root/autodl-tmp/rankup_project
echo '== grep 0.166864 =='
grep -rl '0.166864\|0.169460' --include='*.json' --include='*.md' --include='*.txt' --include='*.csv' . 2>/dev/null | head -20
echo '== p2 calibration jsons =='
find . -name 'p2_calibration.json' | head -20
echo '== newest p2 =='
find . -name 'p2_calibration.json' -printf '%TY-%Tm-%Td %TH:%TM %p\n' | sort | tail -8
