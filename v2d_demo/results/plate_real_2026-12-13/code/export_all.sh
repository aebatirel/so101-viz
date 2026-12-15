#!/bin/zsh
# Rebuild everything in this folder from the run logs (read-only: no hardware, no program parameter changed).
#   REPO=~/Documents/Code/so101-viz RUNS=$REPO/v2d_demo/home_calib/runs ./export_all.sh <out>
# (WORK: scratch folder for the extracted code; default a new private mktemp folder)
# Needs the LeRobot venv (mujoco) for the re-plans and a python3 with matplotlib for the plots.
set -e
OUT=${1:?out dir}; OUT=${OUT:A}
HERE=${0:A:h}
REPO=${REPO:-$HOME/Documents/Code/so101-viz}
RUNS=${RUNS:-$REPO/v2d_demo/home_calib/runs}
WORK=${WORK:-$(mktemp -d -t plate_export)}       # private (0700) scratch; the code is extracted afresh every time
PY=${KIT_PY:-$HOME/Documents/Code/lerobot/.venv/bin/python}
JM_OLD="$REPO/v2d_demo/home_calib/old/20261208_215636_joint_map.json"   # identity map, before the 00:19 note
JM_NEW="$REPO/v2d_demo/home_calib/joint_map.json"                       # identity map + gripper_empty note (00:19)
mkdir -p "$WORK" "$OUT"
# the code each run used: never reuse an existing tree
for c in d16216b 0ff62ec; do
  rm -rf "$WORK/code_$c" && mkdir -p "$WORK/code_$c"
  git -C "$REPO" archive "$c" | tar -x -C "$WORK/code_$c"
done
for r in rec_2115 rec_2139; do
  rm -rf "$WORK/code_$r" && cp -R "$WORK/code_0ff62ec" "$WORK/code_$r"
  (cd "$WORK/code_$r" && patch -p1 -s < "$HERE/0ff62ec_to_$r.patch")
done
for spec in 20261212_224539:d16216b:old 20261212_230613:d16216b:old 20261212_232042:d16216b:old \
            20261213_001523:rec_2115:old 20261213_002036:rec_2115:new 20261213_003942:rec_2139:new \
            20261213_004659:0ff62ec:new 20261213_004945:0ff62ec:new; do
  r=${spec%%:*}; rest=${spec#*:}; c=${rest%%:*}; which=${rest#*:}
  if [[ $which == old ]]; then jm=$JM_OLD; else jm=$JM_NEW; fi
  "$PY" -W ignore "$HERE/export_run.py" --code "$WORK/code_$c" --log "$RUNS/${r}_plate.json" \
      --captions "$RUNS/${r}_plate/captions.json" --joint-map "$jm" --out "$OUT" --tag "$c" > /dev/null
done
python3 "$HERE/summarize.py" --runs "$RUNS" --out "$OUT"
