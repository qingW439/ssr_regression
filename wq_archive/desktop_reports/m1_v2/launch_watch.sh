cd /root/autodl-tmp/rankup_project
command -v setsid
setsid nohup bash m1_v2/resume_formal_watch.sh 42402 </dev/null >> m1_v2_runs/resume_watch.log 2>&1 &
WPID=$!
echo "WATCH_PID=$WPID"
sleep 2
ps -o pid,ppid,sid,pgid,etime,cmd -p "$WPID" || true
echo '== scheduler =='
ps -o pid,ppid,sid,pgid,etime,cmd -p 42402 || true
echo '== current logs =='
for u in graph_s1_f4 raw_s2_f0 direct_s2_f0 graph_s2_f0; do
  echo "-- $u"
  tail -2 "m1_v2_runs/m1/${u}.log" 2>/dev/null
done
