#!/bin/zsh
# Rebuild everything in this folder from the run logs (read-only: no hardware, no program parameter changed).
#   REPO=~/Documents/Code/so101-viz RUNS=$REPO/v2d_demo/home_calib/runs WORK=/tmp/plate_export ./export_all.sh <out>
# Needs the LeRobot venv (mujoco) for the re-plans and a python3 with matplotlib for the plots.
set -e
OUT=${1:?out dir}; OUT=${OUT:A}
HERE=${0:A:h}
REPO=${REPO:-$HOME/Documents/Code/so101-viz}
RUNS=${RUNS:-$REPO/v2d_demo/home_calib/runs}
WORK=${WORK:-/tmp/plate_export}
PY=${KIT_PY:-$HOME/Documents/Code/lerobot/.venv/bin/python}
JM_OLD=$REPO/v2d_demo/home_calib/old/20261208_215636_joint_map.json   # identity map, before the 00:19 note
JM_NEW=$REPO/v2d_demo/home_calib/joint_map.json                       # identity map + gripper_empty note (00:19)
mkdir -p $WORK $OUT
# the code each run used
for c in d16216b 0ff62ec; do
  [[ -d $WORK/code_$c ]] || { mkdir -p $WORK/code_$c && git -C $REPO archive $c | tar -x -C $WORK/code_$c; }
done
for r in rec_2115 rec_2139; do
  if [[ ! -d $WORK/code_$r ]]; then
    cp -R $WORK/code_0ff62ec $WORK/code_$r
    (cd $WORK/code_$r && patch -p1 -s < $HERE/0ff62ec_to_$r.patch)
  fi
done
for spec in 20261212_224539:d16216b:$JM_OLD 20261212_230613:d16216b:$JM_OLD 20261212_232042:d16216b:$JM_OLD \
            20261213_001523:rec_2115:$JM_OLD 20261213_002036:rec_2115:$JM_NEW 20261213_003942:rec_2139:$JM_NEW \
            20261213_004659:0ff62ec:$JM_NEW 20261213_004945:0ff62ec:$JM_NEW; do
  r=${spec%%:*}; rest=${spec#*:}; c=${rest%%:*}; jm=${rest#*:}
  $PY -W ignore $HERE/export_run.py --code $WORK/code_$c --log $RUNS/${r}_plate.json \
      --captions $RUNS/${r}_plate/captions.json --joint-map $jm --out $OUT --tag $c > /dev/null
done
python3 $HERE/summarize.py --runs $RUNS --out $OUT
