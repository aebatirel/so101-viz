# Simulation videos rendered on 2026-12-13 (records only; the videos are not in git)

16 clips for the owner's "everything" package (`v2d_everything_2026-12-13_3_new_sim_clips.zip`, a copy in the HF
store under `media/everything_2026-12-13/` if the upload worked; see the work log). This folder keeps what each clip
ran and how it ended.

- Home kit (12 clips): `python -m home.kit_video --task T --seed S --out <name>.mp4`, with `MUJOCO_GL=egl` and
  `LP_NUM_THREADS=1`, 4 at a time (`one.sh`, `jobs.txt`). Code: `code_version.txt`. Each `<name>.json` holds the
  outcome and the scored run's outcome; all 12 match (`matches_scored_run: true`).
- Table-top (4 clips): `python -m sim.run_trials --task rack_lib|mug_lib --n 1 --seed0 S --videos S --opt
  program='"programs/v2/<task>.py"' api='"v2"'`. `<name>.trials.jsonl` is the trial record. Rack 21002 (ok) and
  21043 (perception), mug 57000 (ok, same numbers as the scored run) match their fresh runs. Mug 57010 succeeds
  here: its fresh-run failure (v2.0, c5f8179) was a false "dropped" alarm of check_holding that library v2.1
  (3a88298) fixed, and today's code is v2.1.
- Machine: this cloud container, 4 CPU cores, CPU EGL rendering; $0. Wall time per home-kit clip 6-33 min
  (about 1 s per frame with 4 in parallel); refusals under 30 s.
- `done.txt`: clip, exit code, wall seconds.
