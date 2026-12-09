# Diagnostic: is Qwen 4's lid `not_seated` failure the grip-offset estimate? (2026-12-09; not a model result)

Context: Qwen 4 35B-A3B's lid program (`runs/local__qwen4-35b-a3b-fp8/lid/rep1/program_4.py`) scored 50/100 on the
final seeds. 45 of the failures are `not_seated`. Analysis after scoring, with ground truth read only here:

- **Not perception.** Its open-pot centre estimate is as good as the reference program's. Median error is 2.9 mm
  (90th percentile 5.4 mm), against 2.6 mm (4.8 mm) for the reference on the same 100 final scenes. Successes and
  failures have the same pot error: 3.3 mm vs 2.6 mm.
- **The seat tolerance is small.** The skirt has 3 mm radial clearance, so a few millimetres of misalignment lands it
  on the rim. The large final offsets of failed scenes (median 18 mm) come after that, as the lid settles tilted.
- **Not the knob-size estimate.** Seat offset vs knob-radius underestimate: r = 0.1.

**Tested here:** the program puts the knob's position, as seen before the grasp, under the gripper. The reference
uses the measured jaw gap instead: the knob sits half the gap from the fixed pad.

- `program_4_gapoff.py` is the model's program with that one line added.
- Run on the 20 dev seeds 41000-41019: **10/20** (not_seated 9, grasp_miss 1). The unchanged program scored 8/20 on
  the same seeds in its round 4.
- Within noise. The grip-offset estimate is **not** the main cause.

**Still open, a hypothesis:** the difference is in the final descent. The model drives the seat 3 mm below nominal
with an admittance descent. The reference hovers and comes down slowly to 0.5 mm above the seat, keeping the skirt
above the rim until the lid is over the pot. Falsifying experiment: swap only the final descent on the dev seeds; no
gain falsifies it.

Command: `run_llm.run_trials('lid', '<this dir>/program_4_gapoff.py', 41000, 20, out)`, so101-viz 6fded52, CPU, $0.
