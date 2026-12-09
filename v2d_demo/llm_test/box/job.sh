#!/bin/bash
# Self-hosted model runs for the LLM test (README "Models and repetitions"), on one rented GPU box.
# For each model:
#   - serve it with vLLM (the official FP8 weights);
#   - run the development rounds of all three tasks against it, in parallel;
#   - push llm_test/runs/local__* and the logs to the HF store.
# Then the box destroys itself. The final scenes are scored off the box: they need no model, only the CPU.
#
# Safety:
#   - stall watchdog: no new log output, run files or GPU use for 30 min -> push, then destroy;
#   - budget guard: MAX_HOURS from launch (default 4.0) -> push, then destroy, so results are saved before the
#     prepaid credit runs out;
#   - /workspace/HOLD (an epoch time) keeps the box up until then, for debugging.
# Settings (env, from launch.sh): MAX_HOURS=<h> MODELS=<comma list of keys below> TASKS=<comma list> REP=<k>
set -u
. /etc/job_env
export PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH
MAX_HOURS=${MAX_HOURS:-4.0}; MODELS=${MODELS:-qwen4,qwen38}; TASKS=${TASKS:-slot,lid,pour}; REP=${REP:-1}
HF_STORE=${HF_STORE:-aebatirel/v2d-store}
W=/workspace; D=$W/so101-viz/v2d_demo; OUT=$W/out; T0=$(date +%s)
mkdir -p $OUT
V=https://console.vast.ai/api/v0/instances/$CONTAINER_ID/; A="Authorization: Bearer $CONTAINER_API_KEY"
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
label() { curl -s -X PUT -H "$A" -H 'Content-Type: application/json' -d "{\"label\":\"$RUN_ID $1\"}" $V > /dev/null; }
push() {  # logs and run directories to the HF store, runs/<RUN_ID>/
  cp -f $W/job.log $OUT/ 2> /dev/null
  python3 - "$HF_STORE" "$RUN_ID" "$OUT" "$D/llm_test/runs" <<'PY' >> $OUT/push.log 2>&1 || log "push failed (see push.log)"
import os, sys
from huggingface_hub import HfApi
store, run, out, runs = sys.argv[1:]
api = HfApi()
api.upload_folder(repo_id=store, repo_type='dataset', folder_path=out, path_in_repo=f'runs/{run}/out',
                  commit_message=f'{run}: logs')
for d in sorted(os.listdir(runs)):
    if d.startswith('local__'):
        api.upload_folder(repo_id=store, repo_type='dataset', folder_path=f'{runs}/{d}',
                          path_in_repo=f'runs/{run}/runs/{d}', commit_message=f'{run}: {d}')
print('pushed', flush=True)
PY
}
held() { [ -e $W/HOLD ] && [ "$(date +%s)" -lt "$(cat $W/HOLD)" ]; }
finish() {  # push, label, destroy (after HOLD expires)
  log "finish: $1"; push; label "$1"
  while held; do sleep 60; done
  curl -s -X DELETE -H "$A" $V; exit 0
}

# --- watchdog: progress = job log, vLLM log, run files, GPU use
(
  last=$(date +%s); prev=""; lastpush=$(date +%s)
  while sleep 60; do
    now=$(date +%s)
    sig="$(stat -c %s $W/job.log $OUT/*.log 2> /dev/null | tr '\n' ' ')$(find $D/llm_test/runs -type f -printf '%T@\n' 2> /dev/null | sort -n | tail -1)"
    gpu=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2> /dev/null | head -1)
    if [ "$sig" != "$prev" ] || [ "${gpu:-0}" -ge 10 ]; then last=$now; prev=$sig; fi
    if [ $((now - last)) -gt 1800 ] && ! held; then log "watchdog: no progress for 30 min"; finish STALLED; fi
    if python3 -c "import sys; sys.exit(0 if ($now - $T0) / 3600 > $MAX_HOURS else 1)" && ! held; then
      log "watchdog: budget guard ($MAX_HOURS h) reached"; finish BUDGET-STOP
    fi
    if [ $((now - lastpush)) -gt 900 ]; then push; lastpush=$now; fi
  done
) &

label "setting up"
log "job start: run $RUN_ID, code $(git -C $W/so101-viz rev-parse --short HEAD), models $MODELS, tasks $TASKS, rep $REP"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python3 -c "import vllm, sys; print('vllm', vllm.__version__, 'python', sys.version.split()[0])"

# --- model weights: start all downloads now (public repos)
declare -A REPO=([qwen4]=Qwen/Qwen4-35B-A3B-FP8 [qwen38]=Qwen/Qwen3.8-27B-FP8)
declare -A NAME=([qwen4]=qwen4-35b-a3b-fp8 [qwen38]=qwen3.8-27b-fp8)
for m in ${MODELS//,/ }; do
  (hf download ${REPO[$m]} > $OUT/download_$m.log 2>&1 || huggingface-cli download ${REPO[$m]} >> $OUT/download_$m.log 2>&1
   echo "exit $?" >> $OUT/download_$m.log) &
done

# --- simulator environment (same package versions as the development machine; Mesa EGL as there)
log "simulator environment"
apt-get update -qq > /dev/null && apt-get install -y -qq libegl1 libegl-mesa0 libgl1-mesa-dri libgl1 libosmesa6 > /dev/null
command -v uv > /dev/null || pip install -q uv
unset UV_OVERRIDE                     # the image pins its own packages through it
uv venv -q --python 3.13 $W/simenv && uv pip install -q --python $W/simenv/bin/python mujoco==4.1.0 numpy==2.5.5 \
  scipy==1.18.1 opencv-python-headless==5.1.0.95 trimesh==5.2.2 imageio==2.38.2 robot_descriptions==3.4.0 \
  scikit-fmm==2025.6.23 pillow==13.0.0 PyYAML==6.0.4 matplotlib==3.11.2 > $OUT/simenv.log 2>&1 || finish SIMENV-FAIL
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
SIMPY=$W/simenv/bin/python
# self-test: the reference slot program on 2 seeds outside the test's seed ranges
(cd $D && $SIMPY -c "
import sys; sys.path.insert(0, 'llm_test')
from run_llm import run_trials
res, rc = run_trials('slot', 'programs/slot.py', 17000, 2, '$OUT/simcheck_slot')
print('simcheck', sum(r['success'] for r in res), len(res), rc)
assert len(res) == 2 and rc == 0
") > $OUT/simcheck.log 2>&1 || finish SIMCHECK-FAIL
log "$(tail -1 $OUT/simcheck.log)"
push

# --- serve each model, run the development rounds
serve() {  # $1 model key, $2 config index; returns 0 once healthy
  local m=$1 c=$2 args
  case $m:$c in
    qwen4:0) args="--trust-remote-code --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --reasoning-parser qwen4 --speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":3,\"index_share_for_mtp_iteration\":true}" ;;
    qwen4:1) args="--trust-remote-code --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 --reasoning-parser qwen4" ;;
    qwen4:2) args="--trust-remote-code --reasoning-parser qwen4" ;;
    qwen38:0) args="--kv-cache-dtype fp8 --reasoning-parser qwen3 --speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":3}" ;;
    qwen38:1) args="--kv-cache-dtype fp8 --reasoning-parser qwen3" ;;
    qwen38:2) args="--reasoning-parser qwen3" ;;
    *) return 2 ;;
  esac
  log "serving $m, config $c: $args"
  VLLM_USE_RUST_FRONTEND=1 VLLM_ENGINE_READY_TIMEOUT_S=3600 vllm serve ${REPO[$m]} --served-model-name ${NAME[$m]} \
    --host 127.0.0.1 --port 8000 --max-model-len 131072 --max-num-seqs 64 --enable-prefix-caching --gpu-memory-utilization 0.90 \
    $args > $OUT/vllm_${m}_c$c.log 2>&1 &
  VPID=$!
  for i in $(seq 1 360); do           # up to 60 min: first start downloads kernels and compiles
    sleep 10
    curl -sf http://127.0.0.1:8000/health > /dev/null && { log "$m healthy after $((i * 10)) s"; return 0; }
    kill -0 $VPID 2> /dev/null || { log "$m config $c: server exited"; tail -5 $OUT/vllm_${m}_c$c.log; return 1; }
  done
  kill $VPID; return 1
}
for m in ${MODELS//,/ }; do
  label "$m: waiting for weights"
  while ! grep -q '^exit' $OUT/download_$m.log 2> /dev/null; do sleep 15; done
  grep -q '^exit 0' $OUT/download_$m.log || { log "$m download failed"; tail -3 $OUT/download_$m.log; continue; }
  ok=""
  for c in 0 1 2; do serve $m $c && { ok=1; break; }; pkill -f "vllm serve" ; sleep 20; done
  [ -n "$ok" ] || { log "$m: no working server config"; label "$m SERVE-FAIL"; push; continue; }
  label "$m: dev rounds"
  pids=""
  for t in ${TASKS//,/ }; do
    (cd $D && LLM_BASE_URL=http://127.0.0.1:8000/v1 $SIMPY llm_test/run_llm.py dev --model local/${NAME[$m]} \
       --task $t --rep $REP > $OUT/${NAME[$m]}_${t}_rep$REP.log 2>&1; echo "exit $?" >> $OUT/${NAME[$m]}_${t}_rep$REP.log) &
    pids="$pids $!"
  done
  wait $pids                            # the three runners (the watchdog and the server keep running)
  for t in ${TASKS//,/ }; do log "$m $t: $(grep -E 'done:|exit' $OUT/${NAME[$m]}_${t}_rep$REP.log | tr '\n' ' ')"; done
  pkill -f "vllm serve"; sleep 20
  push
done
finish DONE
