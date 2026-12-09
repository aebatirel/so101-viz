#!/bin/bash
# Rent one Vast GPU box for the self-hosted model runs (job.sh). Run from the agent's session; the Vast key is added
# by the session's network proxy (or export VAST_API_KEY elsewhere). The code is fetched by the box at CODE_COMMIT,
# which must be pushed to github.com/aebatirel/so101-viz.
#
#   llm_test/box/launch.sh <offer_id> <run_id> [MAX_HOURS=4.0] [MODELS=qwen4,qwen38] [TASKS=slot,lid,pour] [REP=1]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OFFER=$1; RUN_ID=$2; shift 2
IMAGE=${IMAGE:-vllm/vllm-openai:qwen4}; DISK=${DISK:-160}
COMMIT=$(git -C "$HERE" rev-parse HEAD)
[ -n "$(git -C "$HERE" branch -r --contains "$COMMIT" 2> /dev/null)" ] || { echo "commit ${COMMIT:0:7} is not pushed"; exit 1; }
[ $(wc -c < "$HERE/onstart.sh") -le 4048 ] || { echo "onstart.sh > 4048 chars"; exit 1; }
BODY=$(python3 - "$IMAGE" "$DISK" "$RUN_ID" "$COMMIT" "$HERE/onstart.sh" "$@" <<'PY'
import json, sys
image, disk, run_id, commit, onstart, *kv = sys.argv[1:]
env = dict(RUN_ID=run_id, CODE_COMMIT=commit, HF_STORE='aebatirel/v2d-store')
for x in kv:
    k, v = x.split('=', 1)
    assert k in ('MAX_HOURS', 'MODELS', 'TASKS', 'REP'), k
    env[k] = v
for k, v in env.items():
    assert all(c not in v for c in " '\"\;$`"), f'{k} must not contain spaces, quotes or shell characters'
print(json.dumps({"client_id": "me", "image": image, "disk": float(disk), "label": run_id, "runtype": "ssh",
                  "env": " ".join(f"-e {k}={v}" for k, v in env.items()), "onstart": open(onstart).read(),
                  "cancel_unavail": True}))
PY
)
echo "creating $RUN_ID on offer $OFFER (image $IMAGE, disk $DISK GB, code ${COMMIT:0:7})" >&2
curl -sS ${VAST_API_KEY:+-H "Authorization: Bearer $VAST_API_KEY"} -H 'Content-Type: application/json' \
  -X PUT "https://console.vast.ai/api/v0/asks/$OFFER/" -d "$BODY"; echo
