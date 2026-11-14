#!/bin/bash
# Gated stage-5 launcher: waits for the five-arm analysis, reads the verdict from
# outputs/audit_e0/five_arm.json, and only starts the pre-registered candidate that matches
# the failure location.  If the criteria pass, it does nothing and records why.
set -u
R=/root/autodl-tmp/rankup_project/Semi-Supervised-Regression-comp2
PY=/root/autodl-tmp/rankup_project/envs/rankup/bin/python
cd $R || exit 1
LOG=outputs/auto_search/logs/stage5_gate.log

while pgrep -f post_grid_analyze.sh > /dev/null; do sleep 30; done
echo "=== gate opened $(date +%H:%M:%S) ===" >> $LOG

if [ ! -f outputs/audit_e0/five_arm.json ]; then
  echo "ABORT: five_arm.json missing" >> $LOG; exit 1
fi

DECISION=$($PY - <<'PYEOF'
import json
j = json.load(open("outputs/audit_e0/five_arm.json"))
c = j["contrasts"]
def pooled(k):
    return c[k]["pooled"]["d_mae"] if k in c else None
def dm(k, metric):
    return c[k]["mean_metrics"].get(metric) if k in c else None

e2_e1 = pooled("E2_jacf_minus_E1_sup96")
e3_e2 = pooled("E3_m1_minus_E2_jacf")
e3_e1 = pooled("E3_m1_minus_E1_sup96")
e4_e3 = pooled("E4_m1shuf_minus_E3_m1")
jacf_ok = (e2_e1 is not None) and (e2_e1 < 0) and (dm("E2_jacf_minus_E1_sup96", "d_ccc") >= 0.005)
acldp_ok = (e3_e2 is not None) and (e3_e2 <= 0.002) and (dm("E3_m1_minus_E2_jacf", "d_ccc") >= 0.005)
m1_ok = (e3_e1 is not None) and (e3_e1 <= 0.002) and (dm("E3_m1_minus_E1_sup96", "d_r2") >= -0.010)
shuffle_ok = (e4_e3 is not None) and (e4_e3 > 0)
if not jacf_ok:
    verdict = "CASE_A"
elif not acldp_ok:
    verdict = "CASE_B"
elif not m1_ok:
    verdict = "CASE_C"
else:
    verdict = "PASS"
print(json.dumps({"verdict": verdict, "E2-E1": e2_e1, "E3-E2": e3_e2, "E3-E1": e3_e1,
                  "E4-E3": e4_e3, "jacf_ok": jacf_ok, "acldp_ok": acldp_ok, "m1_ok": m1_ok,
                  "shuffle_ok": shuffle_ok}))
PYEOF
)
echo "$DECISION" >> $LOG
VERDICT=$($PY -c "import json,sys; print(json.loads(sys.argv[1])['verdict'])" "$DECISION")
echo "verdict=$VERDICT" >> $LOG

case "$VERDICT" in
  CASE_A)
    echo "launching candidate 1 (PLQ) on seed0" >> $LOG
    SEEDS=0 nohup bash run_stage5_plq.sh >> $LOG 2>&1 &
    echo "PLQ pid=$!" >> $LOG ;;
  CASE_B|CASE_C)
    echo "candidate matching not yet implemented for $VERDICT; recorded only" >> $LOG ;;
  PASS)
    echo "criteria met, no fallback needed" >> $LOG ;;
esac
echo "=== gate closed $(date +%H:%M:%S) ===" >> $LOG
