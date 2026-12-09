# Simulating the real SO-101's motion and wiggle (2026-12-09)

**Question:** can the simulator reproduce how the owner's real SO-101 follower moves, including the small wiggle you
can see in the bowl runs? (Data: 10 bowl pick-and-place runs from 2026-12-08, `--backend raw`, and a side-view
phone video of run 224859.)

**Answer: mostly yes.** On five held-out runs:

- **Tracking:** simulated joint angles are within 0.21° RMS of the encoders. The official MJCF model is off by
  1.44°.
- **Height wiggle:** the simulated gripper wiggles 0.36 mm RMS in height, against 0.37 mm on the real arm. Height is
  what the phone video sees.
- **3-D wiggle:** 0.45 mm in sim against 0.54 mm real. The missing part is faster buzz at 3.5-7.5 Hz. Shoulder pan
  buzzes the most, but lift, elbow and wrist buzz too (see "The fast buzz", added later on 2026-12-09).

All numbers below are measured. The split was fixed before any fitting. Cost: CPU only, $0.

## What the wiggle is

- **It is servo stick-slip, not camera shake or a loose part.**
  - In run 224859 the gripper height from the encoders matches the gripper height tracked in the phone video
    (correlation 0.83 during the carry).
  - The gripper moves about ±1 mm at 2-6 Hz. The bowl swings about 3 mm in the jaws.
- **It comes from the joints.** While a joint moves slowly, it advances in uneven jumps of 2-3 encoder ticks
  (1 tick = 0.088°). This is mainly shoulder lift, then elbow.
- **It needs motion.** It is present while the arm moves and absent at rest.

## The model

Scripts:

- `home/replay_real.py` replays each run's recorded command stream (`rec.json`, 30 Hz) through the simulated arm. It
  uses the same chain as the real executor: integral sag correction, 8° step clip, and encoder quantisation to
  ticks.
- `home/fit_servo.py` fits the model's parameters.

The model is built in three layers:

1. **Servo speed and acceleration caps, as configured on the real servos** (`--model caps`). Without them, the sim
   arm moves faster than the real one. This alone takes held-out RMS from 1.44° to 0.25°.
2. **Fit v1 (tracking).**
   - Fitted values:
     - stiffness scales per joint: pan 0.94, lift 0.94, elbow 0.98, wrist flex 1.18, wrist roll 0.92;
     - damping: 0.61;
     - friction loss: 0.057 Nm;
     - payload: 11 g;
     - speed-cap scale: 1.41;
     - acceleration-cap scale: 0.97.
   - Score: joint RMS.
   - Held-out RMS: 0.21°.
   - Files: `fit_v1.json`, `fit_v1.log`. Code version 4d413fa.
   - Command: `--stage tracking --maxfev 400`.
3. **Fit v2 (stick-slip).**
   - Change: friction switches from kinetic to a static value while a joint is nearly still (|q̇| < v_stick).
   - Fitted static friction (Nm): pan 0.123, lift 0.106, elbow 0.104, wrist flex 0.081, wrist roll 0.079.
   - Fitted v_stick: 0.043 rad/s.
   - Score: tracking RMS / 0.2° + shake mismatch / 0.07°.
   - Files: `fit_v2_stickslip.json`, `fit_v2_stickslip.log`. Code version fd2dc1a.
   - Command:

     ```
     python -m home.fit_servo --stage stickslip --base results/servo_fit/fit_v1.json --runs-dir RUNS \
       --fit 20261208_213903 20261208_215926 20261208_224859 20261208_225933 20261208_233458 \
       --test 20261208_225243 20261208_230745 20261208_233617 20261208_224421 20261208_230038 \
       --maxfev 300 --out results/servo_fit/fit_v2_stickslip.json
     ```

**Split:**

- Fit runs: 213903, 215926, 224859 (the phone-video run), 225933, 233458.
- Held-out runs: 225243, 230745, 233617, 224421 (grasp miss), 230038 (stopped early).
- Run 230038 has no stretch of motion long enough for the wiggle measures, so wiggle numbers use the other 4.

## Results (held-out runs)

| model | joint tracking RMS (5 runs) | joint shake mismatch (4 runs) | gripper wiggle 3-D | gripper wiggle, height only |
|---|---|---|---|---|
| real arm | – | – | **0.535 mm** | **0.371 mm** |
| official MJCF | 1.44° | 0.040° | 0.241 mm | 0.191 mm |
| + servo caps | 0.247° | 0.024° | 0.326 mm | 0.267 mm |
| fit v1 (tracking) | 0.210° | 0.021° | 0.346 mm | 0.279 mm |
| **fit v2 (+ stick-slip)** | **0.211°** | **0.013°** | **0.453 mm** | **0.358 mm** |

Definitions:

- **Shake:** per joint, the standard deviation of the angle minus its own 1 s smooth fit, while the plan moves that
  joint.
- **Mismatch:** the mean of |sim − real| over the arm joints.
- **Gripper wiggle:** the RMS of the 3-D gripper position (from the joint angles) minus its 1 s smooth fit, while
  the planned gripper moves faster than 5 mm/s.

Source files: `wiggle_v2.json` and `wiggle_v2.log` (`home/wiggle_eval.py`). Joint numbers for the fit runs are in the
fit JSONs.

![wiggle](wiggle_v2.png)

What the figure shows:

- **A:** one stretch of held-out run 230745. The sim wiggles with the same size and character, but not at the same
  instants. Stick-slip timing depends on tiny differences, so the comparison is statistical.
- **B:** the spectrum. Below 3 Hz, sim v2 and the real arm match. Fit v1, without stick-slip, has too little power
  at 1.5-3 Hz. The real arm has extra power at 3.5-7.5 Hz that no model has.
- **C:** wiggle size per held-out run.

## What is not yet modelled

**The real arm's extra 3.5-7.5 Hz content is in the shoulder pan.**

- On the fit runs, the real pan's 3.5-7.5 Hz band is about 0.058° RMS while pan moves. That is 0.6 tick, about 0.25 mm
  sideways at a 25 cm reach.
- The sim's pan band is about 0.018°, which is what tick quantisation alone gives.
- The sim's pan instead slips too slowly: too much power below 3 Hz.
- The buzz is present only while pan itself moves:

  | condition | pan band RMS |
  |---|---|
  | pan moving | 0.054° |
  | pan still, other joints moving | 0.014° |
  | whole arm still | 0.017° |

  So it is not hunting at rest.
- A 1-2 tick dead band in the simulated servo does not produce it. Tested on two fit runs; no change.

**Hypotheses, each with the experiment that would falsify it:**

- **H1: pan stick-slips in smaller, faster steps than the shared v_stick allows.** Pan has no gravity load, so its
  friction regime differs from lift and elbow.
  - Experiment: give pan its own v_stick and kinetic friction, and fit them on the fit runs against the shake split
    into below-3 Hz and 3.5-7.5 Hz bands.
  - Falsified if the best fit still leaves the high band at about 0.02°.
- **H2: gear backlash in the pan servo.** The encoder is on the output shaft, so the motor crosses a free gap on
  each direction change or speed change. Pan has no gravity preload to keep the gap closed.
  - Experiment: model the servo as motor + gap + link, with feedback from the link angle. The gap would be needed as
    a second fitted parameter.
  - Falsified if no gap within a plausible size (under 1°) adds the 3.5-7.5 Hz band.

The bowl's own swing in the jaws (about 3 mm) is also not modelled. The sim holds the bowl rigidly.

## The fast buzz: what it is (later on 2026-12-09)

**Finding:** the pan buzz is real motion at about 5 Hz. It is strongest while pan moves slowly, and it is locked
to time, not to the joint angle. That fits a lightly damped pan resonance rung by friction. A stiffer pan with more
rotor inertia (fit v3c) reproduces the buzz's frequency and most of its size. It costs pan tracking accuracy and
closes only part of the gripper's fast wiggle, because the other joints buzz too. The simulator default stays fit
v2. Fit v3c is available as `servo='pan_buzz'`. CPU only, $0.

**The real arm, measured on all 9 runs with motion, no model involved** (`probes/cause_probe.py`,
`probes/spatial_probe.py`; outputs in `probes/*.log`):

- Pan's 3.5-7.5 Hz band (RMS) by planned pan speed:

  | planned pan speed | under 1°/s | 1-5°/s | 5-10°/s | 10-20°/s | 20-40°/s |
  |---|---|---|---|---|---|
  | pan band RMS | 0.017° | 0.072° | 0.051° | 0.035° | 0.025° |

- Within 0.3 s of a planned pan reversal: 0.022°. Elsewhere while pan moves: 0.054°.
- Reading intervals: median 33.4 ms, 5th-95th percentile 29.3-37.3 ms. Band power hardly correlates with speed
  (r = 0.07) or with interval jitter times speed (r = 0.07).
- Twelve constant-direction stretches at 3-9°/s:
  - In time, the per-stretch spectral peaks are mostly 5-6 Hz. The mean spectrum peaks at 5.1-5.2 Hz.
  - Against the joint angle, the peaks scatter from 0.7 to 5.5 cycles per degree, with no common peak. One motor
    turn through the 1:345 gearbox would give 0.96 cycles per degree.
- The other arm joints buzz too. At a planned speed of 1-5°/s: lift 0.044°, elbow 0.038°, wrist flex 0.041°. The
  v2 sim gives about 0.016-0.02° on every joint.

**Hypotheses and outcomes:**

| hypothesis | test | outcome |
|---|---|---|
| H3 (new): reading-time artefact; a late reading of a moving joint looks like a jump | band power should grow with speed and with interval jitter | **falsified**: the band falls with speed; r = 0.07 |
| H2: backlash in the pan gears | buzz should gather at direction reversals; a 1-3 tick dead band in the sim servo | **against**: the band is weaker near reversals (0.022° vs 0.054°); a dead band gives 0.020-0.030° at 1-5°/s (`probes/sim_bins.py`). The full motor + gap + link model was not built |
| H5 (new): ripple once per motor turn or gear tooth | a common peak in cycles per degree | **falsified**: the peak is common in time (5-6 Hz), not in angle |
| H1: pan friction and dynamics differ from the other joints | fit pan's own stiffness, damping, rotor inertia and friction on the fit runs | **supported, as a resonance**; details below |

**Fitting H1 took three tries:**

| version | how | pan buzz, fit runs | frequency |
|---|---|---|---|
| v3 (`fit_v3_pan.json`) | Powell from the v2 values, loss = pan tracking + both bands | 0.015° (unchanged) | 3.9 Hz |
| v3b (`fit_v3b_pan_grid.json`) | same loss, started from the best of an 80-point grid | right size | 3.7 Hz |
| v3c (`fit_v3c_pan_resonance.json`) | `pan_resonance.py`: 20-point grid scored on size per speed bin, frequency and pan tracking | right size | 5.0 Hz |

- v3 settled on heavily damped pan (damping 0.74). It returned a point with loss 2.86 although it had evaluated
  one at 1.96. `fit_servo.py` now keeps the best evaluated point.
- v3c changes pan only. Every other value is fit v2's.

  | pan parameter | official | fit v2 | fit v3c |
  |---|---|---|---|
  | stiffness scale | 1.0 | 0.94 | 4 |
  | damping (Nms/rad) | 0.6 | 0.61 | 0.4 |
  | rotor inertia (kg m²) | 0.028 | 0.028 | 0.05 |

**Held-out runs** (the same 4 runs with motion as above):

| measure | real | fit v2 | fit v3c |
|---|---|---|---|
| pan band at 1-5°/s | 0.082° | 0.018° | 0.048° |
| pan band at 5-10°/s | 0.038° | 0.018° | 0.042° |
| pan band above 10°/s | 0.023° | 0.014° | 0.021° |
| peak frequency | 5.2 Hz | 3.1 Hz | 5.5 Hz |
| pan tracking RMS | n/a | 0.12° | 0.28° |
| tracking RMS, mean of 5 joints | n/a | 0.211° | 0.242° |
| gripper 3-D wiggle | 0.535 mm | 0.453 mm | 0.442 mm |
| its 3.5-7.5 Hz part (Welch, rough) | 0.21 mm | 0.09 mm | 0.12 mm |
| gripper height wiggle | 0.371 mm | 0.358 mm | 0.358 mm |

![Gripper wiggle with the pan-buzz model](wiggle_v3c.png)

- A sim buzz with the right statistics still raises tracking RMS, because its phase cannot match the real one.
  Independent buzzes of this size would add only about 0.02°, though. The rise to 0.28° means the stiff pan also
  tracks worse in other ways.
- So the pan resonance explains the pan's buzz, but only about a fifth of the gripper's missing 3.5-7.5 Hz power. The
  rest comes from lift, elbow and wrist.
- Next experiment, not run: the same frequency-matched grid for lift, elbow and wrist flex. A cleaner alternative
  is a servo model that includes the STS3215's own control loop instead of an ideal stiff spring. The hypothesis is
  that this loop sets the 5 Hz on every joint. It would be falsified if the other joints' buzz peaks at frequencies
  that do not follow each joint's load.

## Using the model in the home kit's simulator

- `SimRig(seed, servo='fitted')`, or `python -m home.test_in_sim --servo fitted`, swaps the ideal position servos
  for this model:
  - the speed and acceleration caps;
  - the fit v2 stiffness, damping and friction;
  - stick-slip.
- `servo='pan_buzz'` uses fit v3c instead: the same model with the stiff, lightly damped pan described above. It
  buzzes like the real pan but tracks pan less closely. Check, seeds 1000-1002: 3/3 placed, median placement error
  2.7 mm (fit v2: 3/3, 2.9 mm).
- The default stays the ideal servos. The fitted payload term is left out, because the rig carries real objects.
- **Check** (2026-12-09), 8° pan step, time to 90%:

  | servos | time to 90% |
  |---|---|
  | ideal | 0.10 s |
  | fitted | 0.37 s (the acceleration cap) |

- `test_in_sim --trials 10` (seeds 1000-1009), median placement error:

  | servos | success | median placement error |
  |---|---|---|
  | ideal | 10/10 | 3.4 mm |
  | fitted | 10/10 | 3.1 mm |

  The executor's integral correction and windowed stall check absorb the lag.

## Reproduce

Scripts (run from `v2d_demo`, with `MUJOCO_GL=egl`):

- `python -m home.replay_real RUN --model official|caps|fitted --params results/servo_fit/fit_v2_stickslip.json`:
  replay one run.
- `python -m home.wiggle_eval --runs-dir RUNS --runs ... --v1 ... --v2 ... [--v3 fit_v3c_pan_resonance.json] --out ...
  --plot ...`: the table and the figure.
- `python -m home.fit_servo --stage pan [--grid] --base fit_v2_stickslip.json ...`: fits v3 and v3b.
- `python -m home.pan_resonance --base results/servo_fit/fit_v2_stickslip.json --runs-dir RUNS --fit ... --test ...
  --out results/servo_fit/fit_v3c_pan_resonance.json`: v3c.

`RUNS` is `results/owner_arm_2026-12-08/runs` (the recorded commands and encoder readings, in git since 2026-12-09).
The phone video and webcam frames are not in git.
