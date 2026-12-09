# Library v2 (actions2): reference programs and the held-out task

All runs on CPU in the cloud container, MuJoCo sim, 4 workers. Command pattern:

    MUJOCO_GL=egl PYTHONPATH=. python -m sim.run_trials --task <t>_lib --n N --seed0 S --workers 4 \
        --out results/library_v2/<name> --opt program='"programs/v2/<t>.py"' api='"v2"' [--opt strict=true for lid]

## Seeds

| use | pour | lid | slot | mug (held-out) |
|---|---|---|---|---|
| dev | 50000- | 51000- | 52000- | 56000- |
| fresh, code c5f8179 (once) | 53000-53099 | 54000-54099 | 55000-55099 | 57000-57099 |

## Results at code c5f8179 (library frozen before the mug task was defined)

| run | result | failures |
|---|---|---|
| dev_pour_50000 | 50/50 | |
| dev_lid_51000 / _b | 49/50, then 50/50 after the later-pose IK retry | |
| dev_slot_52000 | 49/50 | 52019 twisted (v1 fails it the same way) |
| fresh_pour_53000 | **100/100** | |
| fresh_lid_54000 | **98/100** | 54036, 54074 grasp_miss on the second grasp (lid on the table) |
| fresh_slot_55000 | **99/100** | 55017 twisted |
| dev_mug_56000 (program after one fix, below) | 50/50 | |
| fresh_mug_57000 | **98/100** | 57010, 57065 "dropped": false alarms by check_holding, the mug ended upright in the basket |

v1 on its own fresh seeds: pour 100, lid 98, slot 99 (results/library).

## What the fresh runs found (two library defects, fixed in v2.1, confirmed on new seeds)

1. **plan_grasp(flip=True) did not swap the jaws** (lid 54036, 54074). v1 retried a missed grasp from the other side
   (jaws swapped); v2's flip only put the swapped directions first in a list that also held the unswapped ones, and
   the wrist-roll cost picked the unswapped direction again. On the table the lid slides along the closing axis, so
   three grasps from the same side all missed. v1 passes both seeds (2nd and 3rd attempt, from -87 deg).
2. **check_holding false alarms** (mug 57010, 57065). Its threshold was the grasp's own "closed" test (gap 1.5 mm
   over the empty-jaw target). Over all 150 mug trials the gap creeps 1.0-2.0 mm during the carry, so the margin
   fell to 1.4 mm in these two. Misses read 0.2-1.2 mm over the target.

The mug program itself needed one task-side fix on dev: the arm above the basket joined it into one object in
objects() (56003), so the program keeps only points below 10 cm. This is a weakness of objects() that a program
writer has to know about.

## Library v2.1 (so101-viz 3a88298): the two fixes

- `plan_grasp(flip=True)`: with the default azimuths, an unswapped direction carries +5 cost. A reachable swapped
  direction therefore always wins.
- `check_holding`: ok while the gap is more than half-way from the empty-jaw target back to the gap at the grasp,
  and at least 0.5 mm over the target.

Lid 54036 and 54074 pass with v2.1 (diagnostic re-run after the fact; 54036 from -87 deg as v1, 54074 on attempt 3).

| run | result | notes |
|---|---|---|
| v21_dev_lid_51000 | 50/50 | the same as c5f8179; only 51039 and 51047 changed: their 2nd grasp is now from the swapped side |
| v21_dev_mug_56000 | 50/50 | every outcome and metric identical; lowest check_holding margin 1.8 mm |
| v21_fresh_lid_58000 (new range, once) | **99/100** | 58059 unreachable |
| v21_fresh_mug_59000 (new range, once) | **100/100** | place error median 12.7 mm (max 26.1), handle error median 1.2° (max 5.2°) |

Pour and slot pass `az` explicitly and never call check_holding, so v2.1 does not change them; their c5f8179 fresh
results stand.
