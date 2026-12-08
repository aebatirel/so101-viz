# How much does the demonstration matter? (2026-12-08)

Each section-5 skill takes a few numbers from the human video. This test replaces every one of them with a round
value an engineer could pick without the video (`make_generic_skills.py`, values fixed before any run), and reruns
the published fresh seeds. Everything else is unchanged:
- the code (commit 7e3926f);
- the grip model, which is the original one: jaw pads at friction 1.0, torsion 0.01;
- the scenes.

Command, for each task (seeds pour 16000, lid 15100, slot 17000):

```bash
MUJOCO_GL=egl python -m sim.run_trials --task <task> --n 100 --seed0 <seed> --workers 4 --out results/demo_effect/<task>_generic --opt "skill=$(cat demos_generic/skill_<task>_generic.json)"
```

Cloud-session CPU, about 2-3 minutes per task, no cost.

| task | replaced | with the video | without | same failed seeds? | accuracy, video vs without (medians) |
|---|---|---|---|---|---|
| pour | tilt shape and duration (2.5 s) | 100/100 | 100/100 | yes (none) | poured 1.0 vs 1.0, spilled 0 vs 0 |
| lid | set-aside distance, lift, hover, final descent speed, both path shapes, timings | 98/100 | 98/100 | 1 of 2 (15189 in both; 15155 vs 15136) | seat offset 2.0 vs 2.2 mm (p95 2.9 vs 2.9) |
| slot | line-up height, descent shape, descent time | 99/100 | 99/100 | yes (17046, perception) | crossing 0.6 vs 0.6°, slot offset 0.8 vs 0.7 mm |

Only the task durations moved: pour -0.9 s, lid +2.2 s, slot -2.9 s (simulated time, medians). They follow from the
chosen durations.

**Conclusion.** In these three tasks the video's numbers have no measurable effect on success or accuracy. The
results come from the task programs written for each skill: perception, grasp, checks, retries, admittance. The
video sets the style and timing of the motion and named the task, but none of its numbers is needed. Two of the
numbers had to be overridden because they were harmful:
- the pour's peak tilt: 81° poured nothing in a straight cup (0/40, `results/pour/README.md`, run j);
- the pour's lip height: it spilled over the near rim.

Earlier evidence agrees. For the cup pick-and-place (README section 4), Roman's planner and the motion learned from
the video both placed 98/100. Edited demonstrations changed the robot's path shape and timing as intended, with
success unchanged. Copying the human's hand path literally placed 21/100.

Limits:
- one set of generic values per task, so a different engineer's choices could do better or worse;
- 100 seeds per task;
- simulation only, with the original grip model.
