#!/bin/bash
# Vast on-start for the self-hosted model runs (llm_test/box/launch.sh sends this file inline; limit 4048 chars).
# so101-viz is public: no token is needed to fetch the code. Per-instance env: RUN_ID, CODE_COMMIT and the job's
# settings (MAX_HOURS, MODELS, TASKS, REP).
# Account env (optional): HF_TOKEN with write access to the HF store. Vast adds CONTAINER_ID, CONTAINER_API_KEY.
for v in HF_TOKEN HF_STORE RUN_ID CODE_COMMIT MAX_HOURS MODELS TASKS REP CONTAINER_ID CONTAINER_API_KEY; do
  [ -n "${!v:-}" ] && declare -p $v | sed 's/^declare -x/export/'
done > /etc/job_env
chmod 600 /etc/job_env
. /etc/job_env
mkdir -p /workspace && cd /workspace
V=https://console.vast.ai/api/v0/instances/$CONTAINER_ID/; A="Authorization: Bearer $CONTAINER_API_KEY"
die() {  # label, then self-destroy in 20 min unless /workspace/HOLD exists
  echo "onstart: $1"
  curl -s -X PUT -H "$A" -H 'Content-Type: application/json' -d "{\"label\":\"${RUN_ID:-?} $1\"}" $V > /dev/null
  setsid nohup bash -c "sleep 1200; [ -e /workspace/HOLD ] || curl -s -X DELETE -H '$A' $V" > /dev/null 2>&1 < /dev/null &
  exit 1
}
command -v git > /dev/null || { apt-get update -qq && apt-get install -y -qq git > /dev/null; } || die NO-GIT
if [ ! -d so101-viz/.git ]; then
  git init -q so101-viz && git -C so101-viz remote add origin https://github.com/aebatirel/so101-viz.git
fi
git -C so101-viz fetch -q --depth 1 origin "$CODE_COMMIT" && git -C so101-viz checkout -q FETCH_HEAD || die CHECKOUT-FAIL
setsid nohup bash -c 'bash /workspace/so101-viz/v2d_demo/llm_test/box/job.sh 2>&1 | tee -a /workspace/job.log > /proc/1/fd/1' \
  > /dev/null 2>&1 < /dev/null &
echo "onstart: started job.sh for $RUN_ID at $(date -u +%FT%TZ)"
