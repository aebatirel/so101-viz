#!/bin/bash
# one clip: kind task seed name
V=/tmp/claude-0/-home-user/d9cce413-e3e3-5635-ac3a-7a04ce38e5d7/scratchpad/simvids
cd /home/user/so101-viz/v2d_demo
export MUJOCO_GL=egl LP_NUM_THREADS=1 OMP_NUM_THREADS=1
kind=$1; task=$2; seed=$3; name=$4
t0=$(date +%s)
if [ "$kind" = home ]; then
  python3 -m home.kit_video --task $task --seed $seed --out $V/$name.mp4 > $V/$name.log 2>&1
else
  prog=programs/v2/${task%_lib}.py
  [ "$task" = rack_lib ] && prog=programs/v2/rack.py
  python3 -m sim.run_trials --task $task --n 1 --seed0 $seed --workers 1 --videos $seed --out $V/tt/$name --opt program="\"$prog\"" api='"v2"' > $V/$name.log 2>&1
  mv $V/tt/$name/trial_$(printf %03d $seed).mp4 $V/$name.mp4 2>/dev/null
fi
echo "$name rc=$? $(( $(date +%s) - t0 ))s" >> $V/done.txt
