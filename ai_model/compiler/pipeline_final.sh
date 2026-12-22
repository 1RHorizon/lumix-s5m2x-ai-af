#!/bin/bash
# Final package for one checkpoint: CLE export at the INT8-recalibrated obj shift -> 0x10014 NBG -> full INT8 check.
# Usage: pipeline_final.sh <name> <ckpt> <key> <obj_shift>     (resumable: RESUME=1 keeps finished INT8 chunks)
# Needs $LUMIX_ROOT/deploy/ containing flat deploy scripts + eval_in (from fw_sim.py --dump-inputs).
NAME=$1; CK=$2; KEY=$3; C=$4
L=${LUMIX_ROOT:-$HOME/lumix-acuity}
cd "$L/deploy"
exec > "$NAME.pipeline.log" 2>&1
set -uo pipefail
PY=${PY:-$L/.venv/bin/python}
if [ ! -f $NAME/${NAME}_timvx_0x10014.nb ]; then
  echo "== export $(date +%T)"; $PY -u export_deploy.py --ckpt $CK --key $KEY --obj-shift $C --cle --out-dir $NAME || exit 1
  echo "== build $(date +%T)"; bash build_nbg.sh $NAME $NAME || exit 1
fi
echo "== int8 $(date +%T)"; RESUME=1 bash int8_eval.sh $NAME v21/eval_in 250 > $NAME/int8_eval.log 2>&1 || { tail -3 $NAME/int8_eval.log; exit 1; }
echo "== fw_sim $(date +%T)"; $PY -u fw_sim.py --ckpt $CK --key $KEY --device cuda --fp-extra 0.05,0.2 --int8-dir $NAME/inf_eval --int8-c $C \
  --out $NAME/fw_sim_int8.json > $NAME/fw_sim_int8.log 2>&1
grep -E "recalibration|variant|deploy\)|INT8|C at|@HardNeg" $NAME/fw_sim_int8.log
md5sum $NAME/${NAME}_timvx_0x10014.nb
echo "FINAL_DONE $(date +%T)"
