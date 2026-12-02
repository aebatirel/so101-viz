# Slot assembly (cross-lap joint, skill from V2D ep24 Planter_Stand): development runs

All runs: `MUJOCO_GL=egl python -m sim.run_trials --task slot --n <n> --seed0 <seed0> --workers 4 --out results/slot/<dir>`,
cloud-session container CPU (about 0.75 s wall per trial with 4 workers), no cost. Runs a-d used working-tree states
before the slot commit; the final code is the slot commit (see git log), whose defaults equal run e.

Success = B seated (bottom < 2.5 mm above the table), B upright (< 5 deg), B's slot within 6 mm of A's slot and the
two boards crossing at 90 +- 5 deg. "twisted" = seated but crossing 5-20 deg off.

| run | seeds | code state | success | failures |
|---|---|---|---|---|
| a | 7500-7529 | first full version: depth detection, centring grasp, carry with wrist roll, second look (shift along A only), video descent profile with admittance and side search, release with the command following the encoders every tick | 23/30 | 3 twisted, 1 not seated, 1 jammed, 1 perception, 1 dropped |
| b | 7500-7529 | a + options ranked by the camera's view of B at the second look + along-B shift (far end, 98th percentile) | 18/30 | 10 twisted, 2 perception |
| c | 7500-7529 | b + release: relax once to the measured horizontal position at the commanded height, then open (the per-tick relax let the arm sag 6 mm and dragged the seated B round by ~13 deg) | 27/30 | 1 twisted, 2 perception (7529: false 4 mm gap in B's edge read as a slot; 7519: the pad came down on B, across error 6.2 mm > 6 mm clearance) |
| d | 7500-7529 | c + A = the board with the widest gap (> 6 mm); pad clearance 6 -> 9 mm | 30/30 | - |
| d | 7530-7599 (new dev seeds) | same as d | 64/70 | 2 perception (B next to the arm merged with its depth cluster), 3 twisted (2: integral term wound up against the parts still pushed B at release; 1: B pivoted in the grasp), 1 jammed |
| e | 7500-7529 | d + boards clustered below 7.5 cm + integral term restored to its free-air value before the release + far end at the 96th percentile (only B's far half is seen, so this matches the 98th percentile of the whole edge used for B's length) | 30/30 | - |
| e | 7530-7599 | same as e | 69/70 | 1 twisted (7560, 5.3 deg: B pivoted 4.8 deg in the grasp as its slot met A, then turned as it dropped in) |

Second-look error (measured minus true offset of B from A's slot, before the correction, all trials that reached it):

| run | along A: mean, sd, max abs (mm) | along B: mean, sd, max abs (mm) |
|---|---|---|
| d, 7500-7529 | 0.07, 1.17, 2.76 | 1.08, 0.69, 2.41 |
| d, 7530-7599 | -0.52, 0.91, 2.62 | 1.20, 0.77, 3.65 |
| e, 7500-7529 | 0.07, 1.17, 2.76 | 0.47, 0.67, 1.75 |
| e, 7530-7599 | -0.50, 0.92, 2.62 | 0.55, 0.74, 3.02 |

Crossing error of successes, run e: median 0.7 / 0.5 deg, max 3.4 / 3.6 deg. The slots have 1 mm clearance per side,
so a seated B can turn by up to about 16 deg in the play; the release is what holds it square.

## Fresh test (seeds 17000-17099, never used in development)

`MUJOCO_GL=egl python -m sim.run_trials --task slot --n 100 --seed0 17000 --workers 4 --out results/slot/fresh_17000`,
code at commit c596add (default options, identical to dev run e), cloud-session container CPU, wall time 71.9 s, no cost.

| run | success | Wilson 95% | failures | metrics of successes |
|---|---|---|---|---|
| fresh_17000 | 99/100 | [0.946, 0.998] | 1 perception (17046) | crossing error median 0.6 deg, p95 1.7, max 2.3; slot offset median 0.8 mm, max 1.1; B tilt max 0.3 deg; no grasp retries, no jams (no side search needed) |

17046: the first look was off by 10.5 mm at B (8.5 mm at A's slot; a large camera calibration draw), more than the 9 mm
pad clearance, so the fixed pad came down on B's top edge and knocked it over; B then lay flat and was no longer found.
Same mode as dev 7519 before the clearance change. Untested idea (hypothesis): stop the descent to the grasp when the
encoders show the gripper held up (as the insertion already does) and re-look, instead of pushing on.
