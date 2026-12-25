#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=$1
DATA=${2:-data}
eval "$(python - "$RUN" <<'EOF'
import json, shlex, sys
r = json.load(open("configs/suite_plan.json"))["runs"][sys.argv[1]]
print(" ".join(f"{k.upper()}={shlex.quote(str(v))}" for k, v in r.items()))
EOF
)"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m tagger.train --name "$RUN" --out runs --data_dir "$DATA/packed" \
  --train stream:configs/atlas-160006_record.json --stream_dir "$DATA/stream" --stream_count "$SHARDS" \
  --resample configs/resample_c2.yaml --stream_pack_nproc 6 --val "${VAL:-val_197_1M_rs}" --num_val 490000 \
  --param "${PARAM:-completep}" --dim "$WIDTH" --heads "$HEADS" --hidden "$HIDDEN" --micro "$MICRO" --accum "$ACCUM" \
  --max_steps "$STEPS" --sched_steps "$STEPS" --lr_max "$LR" --lr_initial "${LR_INITIAL:-$(python -c "print($LR / 100)")}" \
  --lr_end "${LR_END:-$(python -c "print($LR / 10)")}" --pct_start "${PCT_START:-0.08}" --val_every "$VAL_EVERY" \
  ${CKPT_EVERY:+--ckpt_every "$CKPT_EVERY"} --log_every 100 --seed "${SEED:-11}" --compile true $EXTRA
if [ -n "${PAIRED_REF:-}" ]; then
  python -m tools.paired_eval "runs/$PAIRED_REF" "runs/$RUN" "runs/$RUN/paired_eval_$RUN.json"
fi
