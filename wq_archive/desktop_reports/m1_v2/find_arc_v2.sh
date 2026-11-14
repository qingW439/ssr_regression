cd /root/autodl-tmp/rankup_project
echo '== dirs with P2 =='
find . -maxdepth 2 -type d -iname '*P2*' | head -30
echo '== p0p1p2 dirs =='
find . -maxdepth 2 -type d -iname '*p0p1p2*' | head -20
echo '== result files with 0.186030 or P2 v2 =='
grep -rl '0.186030\|P2_v2\|P2v2' --include='*.json' --include='*.md' --include='*.csv' . 2>/dev/null | head -20
echo '== causal_v2 contents =='
find causal_v2 -maxdepth 2 -type f | head -30
echo '== any v2 ckpt =='
find . -maxdepth 3 -name '*v2*.pth' | head -20
echo '== M1 files =='
ls -la M1_ARC* M1_P0P1P2* 2>/dev/null
