#!/usr/bin/env bash
set -eu
HERE=$(cd "$(dirname "$0")/../.." && pwd)
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
cat > "$T/fake_python" <<'FAKE'
#!/usr/bin/env bash
set -u
if [ "$1" = -c ]; then exit 0; fi
if [[ "$1" == *validate_unit.py ]]; then
  m=$2 b=$3 s=$4 f=$5
  d="$ROOT/matched/formal/lb$b/$m/${m}_b${b}_s${s}_f${f}"
  test -f "$d/VALID"
  exit $?
fi
if [ "${FAIL_TRAIN:-0}" = 1 ]; then exit 9; fi
if [ "${SLEEP_TRAIN:-0}" = 1 ]; then sleep 2; fi
b= s= f= d=
while [ "$#" -gt 0 ]; do
  case "$1" in
    --budget) b=$2; shift 2;;
    --seed) s=$2; shift 2;;
    --fold) f=$2; shift 2;;
    --out-dir) d=$2; shift 2;;
    *) shift;;
  esac
done
m=supervised_mlp
: "${d:=$ROOT/matched/formal/lb$b/$m/${m}_b${b}_s${s}_f${f}}"
mkdir -p "$d"
printf 'trained' > "$d/result.json"
if [ "${INVALID_OUTPUT:-0}" != 1 ]; then touch "$d/VALID"; fi
FAKE
chmod +x "$T/fake_python"
run_queue() {
  ROOT="$T" REPO="$HERE" PY="$T/fake_python" CHECK_GPU=0 MIN_FREE_G=0 \
  MODELS=supervised_mlp BUDGETS=250 SEEDS=0 FOLDS=0 RUN_HPL=0 \
  bash "$HERE/tools/queue/run_compare_250_1000.sh" > "$T/out" 2>&1
}
d="$T/matched/formal/lb250/supervised_mlp/supervised_mlp_b250_s0_f0"
mkdir -p "$d"; echo old > "$d/result.json"; touch "$d/VALID"
run_queue; grep -q SKIP_VALID "$T/out"; test "$(cat "$d/result.json")" = old
echo PASS_skip
rm "$d/VALID"
run_queue; grep -q ISOLATE "$T/out"; test "$(cat "$d/result.json")" = trained; test "$(find "$T/matched/quarantine" -name result.json | wc -l)" = 1
echo PASS_invalid_isolated_and_resumed
rm -rf "$d"
if FAIL_TRAIN=1 run_queue; then echo expected_failure >&2; exit 1; else rc=$?; fi
test "$rc" = 9; grep -q QUEUE_HALT "$T/out"
echo PASS_train_failure_nonzero
if INVALID_OUTPUT=1 run_queue; then echo expected_validation_failure >&2; exit 1; else rc=$?; fi
test "$rc" = 71; test "$(find "$T/matched/quarantine" -name result.json | wc -l)" = 2
echo PASS_postvalidation_failure_isolated
if MIN_FREE_G=999999 ROOT="$T" REPO="$HERE" PY="$T/fake_python" CHECK_GPU=0 MODELS=supervised_mlp BUDGETS=250 SEEDS=0 FOLDS=0 RUN_HPL=0 bash "$HERE/tools/queue/run_compare_250_1000.sh" > "$T/out" 2>&1; then echo expected_disk_halt >&2; exit 1; else rc=$?; fi
test "$rc" = 73
echo PASS_disk_halt_nonzero

SLEEP_TRAIN=1 ROOT="$T" REPO="$HERE" PY="$T/fake_python" CHECK_GPU=0 MIN_FREE_G=0 MODELS=supervised_mlp BUDGETS=250 SEEDS=0 FOLDS=0 RUN_HPL=0 bash "$HERE/tools/queue/run_compare_250_1000.sh" > "$T/out" 2>&1 &
pid=$!
sleep 0.3
kill -TERM "$pid"
set +e
wait "$pid"
rc=$?
set -e
test "$rc" = 130
echo PASS_interruption_nonzero
