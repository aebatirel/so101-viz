# arm4r_solver (Rust)

Standalone solver module for the 4R arm on a planar base. It consumes the
**mechanical dynamic model** produced by the Python side (`output/model.json`,
extracted from the URDF that also drives Gazebo) and is intended to run the
planning pipeline fast enough for the 2–5 s online re-planning loop.

## Layout

```
arm4r_solver/
  Cargo.toml                 # workspace
  crates/
    model/                   # model.json -> typed model (links/joints/limits/damping)
    planner/                 # FK (kin), SDF grid, FMM, dynamics (M/g, joint_dynamics)
    solver_cli/              # `arm4r_solver show|fk|dyn|jdyn|compare|solve` binary
```

`crates/model` and `crates/planner` (kinematics, SDF grid, FMM travel time, and
arm dynamics `M(q)`/`g(q)`/`joint_dynamics`) are implemented and tested; `solve`
(FMM/DS reference + potentials + Fourier optimiser) is the next milestone.
The planner code is **configuration-agnostic** (walks the model tree for `n`
joints), so it is not limited to the 4R + planar-base example.

## Build

Inside the dev container (the image installs `cargo`/`rustc` + `maturin`):

```bash
cd /workspace/arm4r_solver
cargo build --release
```

## Use

First produce the model with the Python side (writes `output/model.json`):

```bash
ros2 run arm4r_gazebo plan_offline --scenario easy
# or: ros2 run arm4r_gazebo urdf_tools model output/arm4r_gazebo.urdf --out output/model.json
```

Then:

```bash
cd /workspace/arm4r_solver
cargo run --release --bin arm4r_solver -- show --model /workspace/output/model.json
# generic FK: TCP + arm joint origins for a given joint vector
cargo run --release --bin arm4r_solver -- fk --model /workspace/output/model.json --q "1.7179 -0.7864 1.6599 -1.0071"
```

`show` prints the links (mass/com), the arm joints (axis, limits, effort,
damping) — a quick parity check that the Rust side reads the same model the
simulator/planner use. `fk` evaluates the model's forward kinematics for any
configuration (TCP pose + joint origins). `dyn` prints `M(q)` and `g(q)`; `jdyn`
prints the coupled arm dynamics `(M4, bias, g)` for a base state. `solve` is the
planner entry point (stub for now).

### Compare both results (Rust vs Python)

`compare` recomputes the same quantities with the Python reference (`arm_model`
+ `plan_offline`) and reports the maximum difference, so every port can be
checked with one command:

```bash
cd /workspace/arm4r_solver
cargo run --release --bin arm4r_solver -- compare \
  --model /workspace/output/model.json \
  --q "0.3 -0.4 0.5 -0.6" \
  --qd "0.7 -0.2 0.1 0.3" \
  --psi 0.25 --psid -0.4 --psidd 0.6 --vx 0.15 --vy -0.08 --ax 0.3 --ay 0.2 \
  --tol 1e-9
```

Compared keys: `M`, `g`, `tcp`, `fk_dq`, `dqlog_fk`, `taskjac`, and `pot`
(`Vdh`/`Vs`/`Vf`/`V`/`rho`/`w`/`xi`/`tcp_w`/`gs`/`ge`/`gl`/`gb`) always, plus
`M4`, `bias`, `g4` when `--qd` is given. `pot` uses a fixed synthetic task
(`off`/`psi`/`a_b`/`ref_phi` and a `q+Δ` desired pose) and an SDF built over the
`BOX`/`RES` grid; pass `--obstacles "x y z r; x y z r"` to include spheres
(otherwise the environment is ground-only). It exits 0 on `MATCH (within tol)`,
1 with the list of mismatched entries, and 3 if the Python reference cannot be
imported. `--py-path` (or `ARM4R_PY_PATH`) is the directory containing the
`arm4r_gazebo` package; it defaults to `/workspace/ros2_ws/src/arm4r_gazebo`. Use
`--tol 1e-9` for stiffness with the finite-difference `bias` term (its own
conditioning is ~1e-10; the other quantities match to ~1e-15).

### Compare the optimiser objective / gradient

Dump a Python reference for a scenario, then check the Rust objective and
structured gradient against it:

```bash
cd /workspace
PYTHONPATH=/workspace/ros2_ws/src/arm4r_gazebo \
  python3 -m arm4r_gazebo.opt_ref --scenario easy --out output/opt_ref_easy.json
cd arm4r_solver
cargo run --release --bin arm4r_solver -- opt \
  --model /workspace/output/model.json --ref /workspace/output/opt_ref_easy.json
```

`opt` reports `|Δ|` for `J`, `J(vg)`, and the gradient (max absolute + relative,
gated relative to ‖grad‖ since the reference gradient is a forward difference).
The DS reference (`x_ref`/`phi_ref`) and SDF are taken from the dump and the
model, so this is independent of the FMM port.

### FMM (exact scikit-fmm parity)

The Fast Marching Method is not reimplemented: the scikit-fmm C++ core is
vendored verbatim under `vendor/skfmm/` (tag matching the installed wheel) and
wrapped by `crates/fmm` (`cc` build). Check it against Python:

```bash
cd /workspace
PYTHONPATH=/workspace/ros2_ws/src/arm4r_gazebo \
  python3 -m arm4r_gazebo.fmm_ref --scenario easy --out output/fmm_ref_easy.json
cd arm4r_solver
cargo run --release --bin arm4r_solver -- fmm --ref /workspace/output/fmm_ref_easy.json
```

`fmm` reports the max |Δ| over finite cells and mask-mismatch count; it matches
`skfmm.travel_time` to ~1e-13 with identical masks.

### DS reference (`plan_reference`)

The full DS reference (FMM → gaussian smoothing → EDT nearest-finite fill →
`np.gradient` → DS rollout) is ported. Check it against Python:

```bash
cd /workspace
PYTHONPATH=/workspace/ros2_ws/src/arm4r_gazebo \
  python3 -m arm4r_gazebo.plan_ref --scenario easy --out output/plan_ref_easy.json
cd arm4r_solver
cargo run --release --bin arm4r_solver -- plan \
  --model /workspace/output/model.json --ref /workspace/output/plan_ref_easy.json
```

`plan` reports the `x_ref`/`phi_ref` lengths and max |Δ|; it matches
`plan_reference` to ~1e-13 with identical rollout lengths.

### Optimiser (`min`)

The bounded Fourier-coefficient optimiser (projected L-BFGS) is functional
parity with scipy's L-BFGS-B — same basin, not bit-for-bit:

```bash
cd /workspace
PYTHONPATH=/workspace/ros2_ws/src/arm4r_gazebo \
  python3 -m arm4r_gazebo.opt_ref --scenario easy --out output/opt_ref_easy.json
cd arm4r_solver
cargo run --release --bin arm4r_solver -- min \
  --model /workspace/output/model.json --ref /workspace/output/opt_ref_easy.json
```

`min` reports `J1` (rust vs scipy) with the relative gap and the coefficient
difference; it passes when the relative objective agreement is ≤1e-4 (same
basin, typically ≤1e-5). It may descend slightly further than scipy's earlier
stop.

### Plan assembly / end-to-end (`solve`)

```bash
cd /workspace/arm4r_solver
cargo run --release --bin arm4r_solver -- solve \
  --model /workspace/output/model.json --ref /workspace/output/opt_ref_easy.json
```

`solve` builds the plan (`Q_d`, `T_real`, `bd_off`, `bd_psi`, `tcp_w`) two ways:
from the scipy coefficients (assembly parity, exact to ~1e-14) and from our
optimiser (functional; plan differs ~1e-3–1e-2 because the coefficients differ
in a flat valley).

### Speed benchmark

`bench` times the online budget (plan_reference / optimise / assemble) on a
`plan_ref.json`; compare with Python `arm4r_gazebo.bench`:

```bash
cd /workspace
PYTHONPATH=/workspace/ros2_ws/src/arm4r_gazebo python3 -m arm4r_gazebo.bench --scenario all --reps 3
cd arm4r_solver && cargo build --release -p arm4r_solver_cli
for s in easy medium hard; do
  ./target/release/arm4r_solver bench --model /workspace/output/model.json --ref /workspace/output/plan_ref_$s.json --reps 3
done
```

Measured (reps=3, release): Rust TOTAL **1.97 / 2.10 / 2.06 s** vs Python
**3.27 / 4.19 / 3.57 s** (easy/medium/hard) → **1.66× / 2.00× / 1.74×**.
`plan_reference` is 3.6–4.5× faster in Rust; the optimiser dominates both
(~85–92% of TOTAL) and is the limiter.

## Roadmap

1. `planner` crate: SDF/EDT, FMM+DS reference, dual-quaternion potentials,
   barriers, Fourier optimiser (bounded L-BFGS), rho time-dilation.
2. `solve` in `solver_cli` (+ state/map JSON in, plan JSON out).
3. `ffi` crate: PyO3 wheel so the ROS 2 Python nodes can call the Rust kernels
   directly (and a faster RT controller).
4. Optional `rclrs` node: subscribe `/joint_states`, `/odom`, lidar obstacles;
   publish the plan.

## Parity

The `model` crate parses exactly the schema emitted by
`urdf_tools.URDF.to_model()`; the `show` output should match the URDF. The
planner milestone must reproduce the Python plan (`Q_d`, `bd_off`/`psi`,
`tcp_w`, `x_ref`) within ~1e-6.
