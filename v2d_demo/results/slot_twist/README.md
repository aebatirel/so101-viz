# Slot: why board B ends up twisted, and two fixes (2026-12-08, dev seeds only, CPU)

**"Twisted"** means B is seated and engaged, but crosses A more than 5° off square. It was the main slot failure:
- 3 of the 4 failures on the fresh range 17100-17199;
- 4 of 500 on dev seeds 7500-7999.

All work below is on dev seeds. The fresh confirmation is a separate, single run, at the end.

## Diagnosis (dev seeds 7500-7999, the program at 1672a6b)

The harness logs B's true pose at each phase of the program, for diagnosis only. The program itself never sees it.

| | |
|---|---|
| Run | `dev_7500_500`: 495/500; 7560, 7685, 7735, 7797 twisted; 7864 perception |
| Per-phase analysis | `analyse_twist.py`, output in `analysis_dev_7500_500.txt` |
| Tick traces | `trace_descent.py` (the descent), `trace_contacts.py` (B's contacts) |

**Change of the crossing error per phase**, in degrees:

| Step | Successes: abs median / p95 / max | Twisted seeds |
|---|---|---|
| aligned → descended | 0.14 / 0.46 / 4.43 | -0.4, -0.2, -0.8, +0.4 |
| relaxed → opened (jaw opens) | 0.17 / 1.22 / 5.80 | **-4.0, +6.5, -4.8**, -0.7 |
| stepped_off → lifted | 0.00 / 0.02 / 0.10 | 0, 0, 0, **-12.0** |

### Mechanism 1: B pivots in the jaws on the way down and turns when released (7560, 7685, 7735)

- **Trigger:** the along-A error left after the second look.
  - It is median 0.8 mm, p90 1.9 mm, max 3.8 mm; the slot's clearance is 1 mm per side.
  - Beyond 1 mm, B's solid upper half lands on the 45° lead-in of A's slot.
  - With a residual under 0.5 mm (166 seeds), no seed was held up or turned more than 2°.
- **The push:**
  - The descent follows the video's height profile. It pauses about 18-20 mm above the seat, then goes on down.
  - With B held on the lead-in, the command goes on to 5-12 mm below the gripper. The arm pushes, and
    `descend_compliant` reports it as tracking error.
  - Jam detection does not catch it in time: it needs 5 mm for 0.25 s.
- **The pivot:** the contact is 2.4 cm along B from the grip, which is off centre to clear A. The push turns B about
  the jaws' closing axis.
  - Tracking error against B's pitch at 'descended': r = 0.67 over 499 seeds.
  - Twisted seeds: pitch 2.0-9.2°, tracking error 5.8-10.9 mm. The tracking error's p90 over all seeds is 3.7 mm.
- **The turn:** B slips past the lead-in and ends the descent pitched and short of its seat. When the jaw opens, B
  falls flat and seats, and the settling turns it 4-6.5°.
  - The slots' play allows about ±15° of turn: 9 mm slots on 7 mm boards, over 7 mm of contact. So nothing but the
    release sets the final angle.
  - |Turn at opening| against |pitch at 'descended'|: r = 0.61.
  - Below 2 mm of tracking error (382 seeds), the largest turn at opening is 1.8°.

### Mechanism 2: the fixed pad drags B on the way up (7797)

- The release steps the fixed pad 2 mm off B's face, then lifts.
- In 7797 the pad touches B's face during the lift: 2.4 N at t = 16.87 s.
- B turns from 1.4° to 13.4°.

## Fixes tried (options on the program, defaults unchanged until decided)

| Option | Idea | Result on the twisted seeds |
|---|---|---|
| `push_max=0.002` (library: `descend_compliant`, `insert`) | guarded descent: the command never goes more than 2 mm below the gripper, so a part that is held up is pressed with a bounded force | 7735 fixed; 7560 still twisted (B pivots even at 2 mm); 7685 becomes `not_seated` (without the push B stays on the lead-in and the search fails) |
| `verify=True` | after the release, measure B's crossing from its top edge (camera, arm at home); above 2.5°, grip B again and turn it back about the joint; at most 2 corrections | measured vs true: 5.12/5.27, 5.88/6.98, 5.33/5.46, 13.76/13.4°; 7560, 7685, 7735 fixed (final 1.2, 0.6, 1.7°); 7797 not fixed (B does not turn when gripped) |
| `step_off=0.005` | move the fixed pad 5 mm off B's face before lifting, centring the open jaws (17 mm) on the 7 mm board, instead of 2 mm | 7797 fixed (1.4°; 2.3° with 4 mm) |

The dev runs over all 500 seeds and the decision follow below.

## Dev runs over all 500 seeds (7500-7999)

### Guarded descent, `push_max=0.002`: rejected (code a1f8a9b, `dev_7500_push2`, `compare_push2.txt`)

| run | success | failures |
|---|---|---|
| default | 495/500 (Wilson 95 % 0.977-0.996) | twisted 7560, 7685, 7735, 7797; perception 7864 |
| `push_max=0.002` | 492/500 (0.969-0.992) | twisted 7560, 7636, 7701, 7797; not_seated 7685, 7741, 7919; perception 7864 |

- 6 seeds changed outcome:
  - one twisted seed fixed (7735);
  - one twisted seed and two good seeds now not seated (7685, 7741, 7919);
  - two good seeds now twisted (7636, 7701).
- So bounding the push does not stop the pivot, and B needs the push to get past the lead-in. The hypothesis "the
  push size causes the twist" is falsified as a fix. The pivot happens at small forces too.

### Release step-off 5 mm, `step_off=0.005` (code b2c78a0, `dev_7500_step5`, `compare_step5.txt`)

| run | success | failures |
|---|---|---|
| default | 495/500 (0.977-0.996) | twisted 7560, 7685, 7735, 7797; perception 7864 |
| `step_off=0.005` | 496/500 (0.980-0.997) | twisted 7560, 7685, 7735; perception 7864 |

- Only one seed changed outcome: 7797, twisted 13.4° → OK 1.4°.
- No other outcome changed. The crossing error over successes is unchanged: median 0.50°, max 4.5°.

### Step-off 5 mm plus `verify` at 2.5° (code b2c78a0, `dev_7500_step5_verify`, `compare_step5_verify.txt`)

| run | success | failures | corrections |
|---|---|---|---|
| `step_off=0.005` | 496/500 | twisted 7560, 7685, 7735; perception 7864 | 0 |
| `step_off=0.005` + `verify` (2.5°) | 496/500 | twisted 7519, 7716, 7820; perception 7864 | 16 seeds |

**Effect:**
- It fixed all three twisted seeds of mechanism 1 (final 1.2, 0.6, 1.2°).
- It broke three seeds that were inside tolerance: 7519 went 3.4 → 12.3°, 7716 4.5 → 8.7°, 7820 4.0 → 14.1°.

**Why the correction can make it worse:** the per-event log of the 16 corrections shows it.
- The measurement is good: within about 0.5° of the truth, typically.
- The turn itself works: B is at 0-3° while gripped.
- But the re-grip, a centring close on a seated board, pushes B's top sideways, tilting it 2-3.8° in the slot play.
- On release B tips back and turns again, by up to 10° (7519, 7820). That is mechanism 1 again, started by the re-grip.
- Near 12-14° B wedges in the play, and further corrections do not move it, as in 7797 earlier.

So a correction is itself a risk, and it pays only where B is clearly out of tolerance.

**Next variant:** correct only above 4°, the 5° tolerance minus the about 1° measurement error (`verify_deg=4.0`,
code 8c20678).
- Prediction from the logged decisions: every seed is identical up to the check, and below the threshold nothing
  moves.
- So it should fix 7560, 7685, 7735 (measured 5.0-5.9°) and still break 7716 (measured 4.6°): 498/500.
- Running it to check: `dev_7500_step5_verify4`.

### Step-off 5 mm plus `verify` at 4° (code 8c20678, `dev_7500_step5_verify4`, `compare_all_dev.txt`)

| run | success | failures | corrections | crossing error of successes: median / p95 / max |
|---|---|---|---|---|
| default | 495/500 (0.977-0.996) | twisted 7560, 7685, 7735, 7797; perception 7864 | 0 | 0.50 / 2.00 / 4.50° |
| `step_off=0.005` | 496/500 (0.980-0.997) | twisted 7560, 7685, 7735; perception 7864 | 0 | 0.50 / 1.92 / 4.50° |
| + `verify` 2.5° | 496/500 (0.980-0.997) | twisted 7519, 7716, 7820; perception 7864 | 16 | 0.50 / 1.70 / 4.20° |
| **+ `verify` 4°** | **498/500 (0.986-0.999)** | twisted 7716; perception 7864 | 4 | 0.50 / 1.90 / 4.00° |

- **As predicted:** 7560, 7685, 7735 and 7797 are fixed. 7716 breaks: measured 4.6°, true 4.5°, so it was corrected,
  and it ends at 8.7°.
- **Simulated time:** unchanged, median 20.4 s. The check is one look from home; a correction adds a few seconds on the
  4 seeds that need it.
- **Decision:** adopt `step_off=0.005` with `verify=True`, `verify_deg=4.0`. It is the best dev arm, and its effect was
  predicted before the run.
- **Known risk:** a correction can itself twist B, as in 7716. The re-grip tilts the seated board.
  - Hypothesis for a next fix, untested: turn B by pushing its top edge with the open jaw instead of gripping it.
  - The test that would falsify it: run on the 16 seeds that `verify` at 2.5° corrected and count the ones that end
    beyond 5°.
- **Fresh confirmation, once:** seeds 17200-17399, never used. The default and the fix both run on them, code a22340b,
  `fresh_17200_default`, `fresh_17200_fix`, `compare_fresh.txt`.

## Fresh confirmation, once (seeds 17200-17399, code a22340b)

| run | success | failures | corrections |
|---|---|---|---|
| default (`step_off=0.002`, no check) | 197/200 (Wilson 95 % 0.957-0.995) | perception 17343, not_seated 17374, jammed 17375 | 0 |
| fix (`step_off=0.005`, `verify`, 4°) | 198/200 (0.964-0.997) | perception 17343, jammed 17375 | 1 |

**What it confirms, and what it does not:**
- **No regression:** no seed got worse, and the crossing error of successes is unchanged (median 0.50°, max 4.4°).
  Simulated time is unchanged too (median 20.4 s).
- **The twist itself:** neither arm had a twisted seed on these 200 fresh seeds (the expected count at the dev rate
  was about 1.6). So the fresh run cannot show the twist fix working. That evidence is the dev runs: 4 of 4 twisted
  seeds fixed, one new failure.
- **The one changed seed, 17374, a partial rescue by the check:**
  - The search could not get B past A's lead-in, and after the release B leaned about 45°.
  - The check misread the lean as a 6.5° crossing error: the top edge of a leaning board is not where the line fit
    assumes. The true error was 3.7°.
  - The re-grip pushed B into its seat, twisted 8.5°. The second correction brought it to 3.6°: OK.
  - So the check rescued a `not_seated` seed, partly by chance. It was designed for twist only.
- **Unchanged failures:** 17343 (perception) and 17375 (jammed) fail the same way in both arms.

## Decision (2026-12-08)

- **Adopted as the program's defaults** (`programs/slot.py`): `step_off=0.005`, `verify=True`, `verify_deg=4.0`.
  - The new defaults reproduce the fix arm exactly: seeds 17374 and 7685, run with no options, give the recorded
    results.
  - The old behaviour stays available as `step_off=0.002, verify=False`.
- **Open:**
  - 7716-type cases: a correction that twists a board inside tolerance.
  - The check's misreading of a leaning board: it could test B's lean first and skip the line fit.
  - The step-off after a correction is still 2 mm (`straighten`); it was tested only that way.
