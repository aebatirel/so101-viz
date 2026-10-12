//! Standalone CLI for the arm solver.
//!
//!   arm4r_solver show  --model model.json
//!   arm4r_solver fk    --model model.json --q "q0 q1 q2 q3"
//!   arm4r_solver dyn   --model model.json --q "q0 q1 q2 q3"
//!   arm4r_solver jdyn  --model model.json --q ".." --qd ".." [--psi ..] [base rates]
//!   arm4r_solver compare --model model.json --q ".." [--qd ".."] [--tol 1e-10] [--py-path DIR]
//!   arm4r_solver opt    --model model.json --ref opt_ref.json [--tol 1e-8]
//!   arm4r_solver fmm    --ref fmm_ref.json
//!   arm4r_solver plan   --model model.json --ref plan_ref.json
//!   arm4r_solver min    --model model.json --ref opt_ref.json
//!   arm4r_solver solve --model model.json [--state state.json] [--map map.json] --out plan.json
//!
//! `show` loads and summarizes the mechanical model, `fk`/`dyn`/`jdyn` give
//! forward kinematics, the mass matrix + gravity, and the coupled arm dynamics
//! `(M4, bias, g)`. `compare` runs the same quantities through the Python
//! `arm_model` reference and reports the max difference (parity gate). `solve`
//! is the planner entry point (not implemented yet).

use std::collections::HashMap;
use std::process::{exit, Command};
use std::time::Instant;

use serde_json::{json, Value};

use arm4r_model::Model;
use arm4r_planner::{
    arm_lengths, assemble_plan, dq_log, fk_dq, gravity, joint_dynamics, joint_origins_world,
    lbfgs, mass_matrix, objective, potentials, scenario_sdf, scene_sdf, task_jac, tcp_pose_arm,
    value_and_grad, BaseState, Bounds, Ctx, Params, Vec3,
};

fn arg_value(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1).cloned())
}

fn arg_f64(args: &[String], flag: &str, default: f64) -> f64 {
    arg_value(args, flag).and_then(|s| s.parse::<f64>().ok()).unwrap_or(default)
}

fn show(m: &Model) {
    println!("model '{}'  base_link='{}'  tool={:?}", m.name, m.base_link, m.tool);
    println!("base: {} {:?} origin {:?}", m.base.kind, m.base.dof, m.base.origin);
    println!("links ({}):", m.links.len());
    for l in &m.links {
        println!("  {:<14} m={:9.3} com={:?} parent_joint={:?}",
                 l.name, l.mass, l.com, l.parent_joint);
    }
    println!("arm joints ({}):", m.arm_joints.len());
    for n in &m.arm_joints {
        if let Some(j) = m.joint(n) {
            println!("  {:<20} type={:<8} axis={:?} limits=[{:?}, {:?}] effort={:?} damping={}",
                     j.name, j.jtype, j.axis, j.limits.lower, j.limits.upper,
                     j.limits.effort, j.dynamics.damping);
        } else {
            println!("  {:<20} *** not found in joints", n);
        }
    }
}

fn fk(m: &Model, qv: &[f64]) {
    let mut q = HashMap::new();
    for (i, n) in m.arm_joints.iter().enumerate() {
        if i < qv.len() {
            q.insert(n.clone(), qv[i]);
        }
    }
    match tcp_pose_arm(m, qv) {
        Some(p) => {
            let b = m.base.origin;
            println!("tcp body : [{:9.5}, {:9.5}, {:9.5}]", p.p[0], p.p[1], p.p[2]);
            println!("tcp world: [{:9.5}, {:9.5}, {:9.5}]  (base {:?})",
                     b[0] + p.p[0], b[1] + p.p[1], b[2] + p.p[2], b);
        }
        None => println!("no tool link in model"),
    }
    let jo = joint_origins_world(m, &q);
    for n in &m.arm_joints {
        if let Some(p) = jo.get(n) {
            println!("  {:<20} origin=[{:9.4}, {:9.4}, {:9.4}]", n, p[0], p[1], p[2]);
        }
    }
}

fn dyn_cmd(m: &Model, qv: &[f64]) {
    let q: Vec<f64> = m
        .arm_joints
        .iter()
        .enumerate()
        .map(|(i, _)| if i < qv.len() { qv[i] } else { 0.0 })
        .collect();
    let mm = mass_matrix(m, &q);
    let g = gravity(m, &q);
    println!("M(q)  [{} joints]:", mm.len());
    for row in &mm {
        let s: Vec<String> = row.iter().map(|v| format!("{:+.12e}", v)).collect();
        println!("  [{}]", s.join(", "));
    }
    let gs: Vec<String> = g.iter().map(|v| format!("{:+.12e}", v)).collect();
    println!("g(q) = [{}]", gs.join(", "));
}

fn jdyn_cmd(m: &Model, args: &[String]) {
    let q = q_from(args);
    let qd = qd_from(args);
    if q.is_empty() || qd.len() != 4 {
        eprintln!(
            "usage: arm4r_solver jdyn --model <model.json> --q \"q0..q3\" --qd \"qd0..qd3\" \
             [--psi p] [--psid d] [--psidd dd] [--vx ..] [--vy ..] [--ax ..] [--ay ..]"
        );
        exit(2);
    }
    let bs = BaseState {
        psi: arg_f64(args, "--psi", 0.0),
        psid: arg_f64(args, "--psid", 0.0),
        psidd: arg_f64(args, "--psidd", 0.0),
        v: (arg_f64(args, "--vx", 0.0), arg_f64(args, "--vy", 0.0)),
        a: (arg_f64(args, "--ax", 0.0), arg_f64(args, "--ay", 0.0)),
    };
    let (m4, bias, g) = joint_dynamics(m, &q, &qd, &bs);
    println!("M4:");
    for row in &m4 {
        let s: Vec<String> = row.iter().map(|v| format!("{:+.12e}", v)).collect();
        println!("  [{}]", s.join(", "));
    }
    let fmt = |v: &[f64]| {
        v.iter().map(|x| format!("{:+.12e}", x)).collect::<Vec<_>>().join(", ")
    };
    println!("bias = [{}]", fmt(&bias));
    println!("g    = [{}]", fmt(&g));
}

fn fmm_cmd(args: &[String]) {
    let path = match arg_value(args, "--ref") {
        Some(p) => p,
        None => {
            eprintln!("usage: arm4r_solver fmm --ref <fmm_ref.json>");
            exit(2);
        }
    };
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        eprintln!("cannot read {path}: {e}");
        exit(2);
    });
    let v: Value = serde_json::from_str(&txt).expect("bad fmm ref JSON");
    let shape: Vec<usize> = v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    let res = v["res"].as_f64().unwrap();
    let order = v["order"].as_i64().unwrap_or(2) as i32;
    let dx = vec![res; shape.len()];
    let phi: Vec<f64> = v["phi"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
    let mask: Vec<bool> = v["mask"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() != 0).collect();
    let exp: Vec<Option<f64>> = v["expected_u"].as_array().unwrap().iter().map(|x| x.as_f64()).collect();

    let tt = match arm4r_fmm::travel_time(&phi, &mask, &shape, &dx, order) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("fmm failed: {e}");
            exit(1);
        }
    };
    let mut maxd = 0.0f64;
    let mut mask_bad = 0usize;
    let mut n_finite = 0usize;
    for i in 0..tt.u.len().min(exp.len()) {
        match exp[i] {
            None => {
                if tt.u[i].is_finite() {
                    mask_bad += 1;
                }
            }
            Some(e) => {
                if tt.u[i].is_finite() {
                    n_finite += 1;
                    let d = (tt.u[i] - e).abs();
                    if d > maxd {
                        maxd = d;
                    }
                } else {
                    mask_bad += 1;
                }
            }
        }
    }
    println!("fmm compare  (order={order}, {} cells, res={res})", tt.u.len());
    println!("  max |Δ| over {n_finite} finite cells: {maxd:.3e}");
    println!("  mask mismatches: {mask_bad}  (python masked {}, rust masked {})", exp.iter().filter(|x| x.is_none()).count(), tt.masked);
    if mask_bad == 0 && maxd <= 1e-9 {
        println!("  MATCH (within tol)");
    } else {
        println!("  MISMATCH");
        exit(1);
    }
}

fn f64_vec(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn f64_at(v: &Value, key: &str, d: f64) -> f64 {
    v.get("cfg").and_then(|c| c.get(key)).and_then(|x| x.as_f64()).unwrap_or(d)
}

fn walls_from(v: &Value) -> Vec<[f64; 4]> {
    v.get("walls")
        .and_then(|w| w.as_array())
        .map(|a| {
            a.iter()
                .map(|r| {
                    let x = r.as_array().unwrap();
                    [x[0].as_f64().unwrap(), x[1].as_f64().unwrap(), x[2].as_f64().unwrap(), x[3].as_f64().unwrap()]
                })
                .collect()
        })
        .unwrap_or_default()
}

fn obstacles_ref(v: &Value) -> Vec<(Vec3, f64)> {
    v["obstacles"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| {
            let a = o.as_array().unwrap();
            ([a[0].as_f64().unwrap(), a[1].as_f64().unwrap(), a[2].as_f64().unwrap()], a[3].as_f64().unwrap())
        })
        .collect()
}

fn targets_from(v: &Value) -> Vec<Vec3> {
    v.get("targets")
        .and_then(|t| t.as_array())
        .map(|a| a.iter().map(arr3).collect())
        .unwrap_or_default()
}

/// Objective params incl. the scene's walls/spheres (base clearance) + cfg.
fn params_from(v: &Value) -> Params {
    let mut p = Params::default();
    p.off_max = f64_at(v, "off_max", p.off_max);
    p.yaw_max = f64_at(v, "yaw_max", p.yaw_max);
    p.g_inf_base_t = f64_at(v, "g_inf_base_t", p.g_inf_base_t);
    p.g_inf_base_yaw = f64_at(v, "g_inf_base_yaw", p.g_inf_base_yaw);
    p.walls = walls_from(v);
    p.spheres = obstacles_ref(v);
    p
}

fn make_bounds(k_modes: usize, k_base: usize, v: &Value) -> Bounds {
    let km = k_modes + 1; // + smoothstep settle column
    let bt = f64_at(v, "a_bound_base_t", 0.15);
    let byaw = f64_at(v, "a_bound_base_yaw", 20.0f64.to_radians());
    let off_max = f64_at(v, "off_max", 0.20);
    let yaw_max = f64_at(v, "yaw_max", 20.0f64.to_radians());
    let mut lo = Vec::new();
    let mut hi = Vec::new();
    for _ in 0..4 * km {
        lo.push(-1.5);
        hi.push(1.5);
    }
    for _ in 0..k_base {
        lo.push(-bt);
        hi.push(bt);
    }
    lo.push(-off_max);
    hi.push(off_max);
    for _ in 0..k_base {
        lo.push(-bt);
        hi.push(bt);
    }
    lo.push(-off_max);
    hi.push(off_max);
    for _ in 0..k_base {
        lo.push(-byaw);
        hi.push(byaw);
    }
    lo.push(-yaw_max);
    hi.push(yaw_max);
    Bounds { lo, hi }
}

/// Max |Δ| over q_d, t_real, bd_off, bd_psi, tcp_w between a plan and the
/// Python-expected arrays (JSON).
fn plan_diffs(p: &arm4r_planner::Plan, plan: &Value) -> [f64; 5] {
    let dep_qd = plan["plan_Qd"].as_array().unwrap();
    let dep_tr = f64_vec(&plan["plan_treal"]);
    let dep_bo = plan["plan_bd_off"].as_array().unwrap();
    let dep_bp = f64_vec(&plan["plan_bd_psi"]);
    let dep_tw = plan["plan_tcp_w"].as_array().unwrap();
    let n = p.q_d.len();
    let (mut dq, mut dt, mut dbo, mut dbp, mut dtw): (f64, f64, f64, f64, f64) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..n.min(dep_qd.len()) {
        let e = dep_qd[i].as_array().unwrap();
        for k in 0..4 {
            dq = dq.max((p.q_d[i][k] - e[k].as_f64().unwrap()).abs());
        }
        let eb = dep_bo[i].as_array().unwrap();
        for k in 0..2 {
            dbo = dbo.max((p.bd_off[i][k] - eb[k].as_f64().unwrap()).abs());
        }
        let et = dep_tw[i].as_array().unwrap();
        for k in 0..3 {
            dtw = dtw.max((p.tcp_w[i][k] - et[k].as_f64().unwrap()).abs());
        }
    }
    for i in 0..n.min(dep_tr.len()) {
        dt = dt.max((p.t_real[i] - dep_tr[i]).abs());
    }
    for i in 0..n.min(dep_bp.len()) {
        dbp = dbp.max((p.bd_psi[i] - dep_bp[i]).abs());
    }
    [dq, dt, dbo, dbp, dtw]
}

fn solve_cmd(m: &Model, args: &[String]) {
    let path = match arg_value(args, "--ref") {
        Some(p) => p,
        None => {
            eprintln!("usage: arm4r_solver solve --model <model.json> --ref <opt_ref.json>");
            exit(2);
        }
    };
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&path).expect("read ref")).expect("bad JSON");
    let obstacles = obstacles_ref(&v);
    let x_ref: Vec<Vec3> = v["x_ref"].as_array().unwrap().iter().map(arr3).collect();
    let phi_ref = f64_vec(&v["phi_ref"]);
    let n_samp = v["n_samp"].as_u64().unwrap() as usize;
    let k_modes = v["k_modes"].as_u64().unwrap() as usize;
    let k_base = v["k_base"].as_u64().unwrap() as usize;
    let x0 = f64_vec(&v["x0"]);
    let sol_x = f64_vec(&v["sol_x"]);
    let n_tau = v["plan_tau_d"].as_array().unwrap().len();

    let params = params_from(&v);
    let sdf = scene_sdf(&obstacles, &params.walls);
    let ctx = Ctx::new(m, x_ref, phi_ref, n_samp, k_modes, k_base);

    // Assembly parity: plan from the scipy coefficients.
    let p_py = assemble_plan(m, &ctx, &sdf, &params, &sol_x, n_tau);
    let d_py = plan_diffs(&p_py, &v);

    // Our optimiser's plan.
    let bounds = make_bounds(k_modes, k_base, &v);
    let (xopt, _j, iters) = lbfgs(&x0, &bounds, 500, 1e-12, |x| value_and_grad(m, &ctx, &sdf, &params, x));
    let p_rs = assemble_plan(m, &ctx, &sdf, &params, &xopt, n_tau);
    let d_rs = plan_diffs(&p_rs, &v);

    println!("solve compare  (n_tau = {n_tau}; rust optimiser iters = {iters})");
    println!("  assembly (scipy coeffs):  Qd {:.3e}  T_real {:.3e}  bd_off {:.3e}  bd_psi {:.3e}  tcp_w {:.3e}",
             d_py[0], d_py[1], d_py[2], d_py[3], d_py[4]);
    println!("  our optimiser coeffs:     Qd {:.3e}  T_real {:.3e}  bd_off {:.3e}  bd_psi {:.3e}  tcp_w {:.3e}",
             d_rs[0], d_rs[1], d_rs[2], d_rs[3], d_rs[4]);
    if d_py.iter().cloned().fold(0.0, f64::max) <= 1e-9 {
        println!("  ASSEMBLY MATCH (plan build is exact)");
    } else {
        println!("  assembly MISMATCH");
        exit(1);
    }
}

fn bench_cmd(m: &Model, args: &[String]) {
    let path = match arg_value(args, "--ref") {
        Some(p) => p,
        None => {
            eprintln!("usage: arm4r_solver bench --model <model.json> --ref <plan_ref.json> [--reps N]");
            exit(2);
        }
    };
    let reps = arg_value(args, "--reps").and_then(|s| s.parse::<usize>().ok()).unwrap_or(3);
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&path).expect("read ref")).expect("bad JSON");
    let obstacles = obstacles_ref(&v);
    let start = arr3(&v["start"]);
    let goal = arr3(&v["goal"]);
    let x0 = f64_vec(&v["x0"]);
    let walls = walls_from(&v);
    let targets = targets_from(&v);

    let n_samp = 161usize;
    let k_modes = 12usize;
    let k_base = 4usize;
    let bounds = make_bounds(k_modes, k_base, &v);
    let params = params_from(&v);

    let (mut t_ref, mut t_opt, mut t_plan) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..reps {
        let t = Instant::now();
        let r = if targets.len() >= 2 {
            arm4r_planner::plan_reference_multi(m, &obstacles, &walls, &start, &targets)
        } else {
            arm4r_planner::plan_reference(m, &obstacles, &walls, &start, &goal)
        };
        t_ref.push(t.elapsed().as_secs_f64());
        let sdf = scene_sdf(&obstacles, &walls);
        let ctx = Ctx::new(m, r.x_ref, r.phi_ref, n_samp, k_modes, k_base);
        let t = Instant::now();
        let (x, _j, _it) = lbfgs(&x0, &bounds, 200, 1e-10, |xx| value_and_grad(m, &ctx, &sdf, &params, xx));
        t_opt.push(t.elapsed().as_secs_f64());
        let t = Instant::now();
        let _p = assemble_plan(m, &ctx, &sdf, &params, &x, 2001);
        t_plan.push(t.elapsed().as_secs_f64());
    }
    let mean = |v: &Vec<f64>| v.iter().sum::<f64>() / v.len() as f64;
    let (a, b, c) = (mean(&t_ref), mean(&t_opt), mean(&t_plan));
    println!("bench (reps={reps})");
    println!("  plan_reference  mean {a:.3} s");
    println!("  optimise        mean {b:.3} s");
    println!("  assemble_plan   mean {c:.3} s");
    println!("  TOTAL           mean {:.3} s", a + b + c);
}

fn min_cmd(m: &Model, args: &[String]) {
    let path = match arg_value(args, "--ref") {
        Some(p) => p,
        None => {
            eprintln!("usage: arm4r_solver min --model <model.json> --ref <opt_ref.json>");
            exit(2);
        }
    };
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&path).expect("read ref")).expect("bad JSON");
    let obstacles = obstacles_ref(&v);
    let x_ref: Vec<Vec3> = v["x_ref"].as_array().unwrap().iter().map(arr3).collect();
    let phi_ref = f64_vec(&v["phi_ref"]);
    let n_samp = v["n_samp"].as_u64().unwrap() as usize;
    let k_modes = v["k_modes"].as_u64().unwrap() as usize;
    let k_base = v["k_base"].as_u64().unwrap() as usize;
    let x0 = f64_vec(&v["x0"]);
    let sol_x = f64_vec(&v["sol_x"]);
    let exp_j1 = v["expected_J1"].as_f64().unwrap();

    let params = params_from(&v);
    let sdf = scene_sdf(&obstacles, &params.walls);
    let ctx = Ctx::new(m, x_ref, phi_ref, n_samp, k_modes, k_base);

    let bounds = make_bounds(k_modes, k_base, &v);
    let (xopt, fopt, iters) = lbfgs(&x0, &bounds, 500, 1e-12, |x| value_and_grad(m, &ctx, &sdf, &params, x));
    let mut dx = 0.0f64;
    let mut xi = 0usize;
    for i in 0..xopt.len().min(sol_x.len()) {
        let d = (xopt[i] - sol_x[i]).abs();
        if d > dx {
            dx = d;
            xi = i;
        }
    }
    let dj = (fopt - exp_j1).abs();
    let relj = dj / exp_j1.abs().max(1.0);
    println!("min compare");
    println!("  iters rust={iters}");
    println!("  J1   rust={fopt:+.10e} py={exp_j1:+.10e}  |Δ|={dj:.3e}  rel={relj:.2e}");
    println!("  coeff max |Δ| = {dx:.3e} at [{xi}]");
    if relj <= 1e-4 {
        println!("  SAME BASIN (relative objective agreement <= 1e-4)");
    } else {
        println!("  DIFFERENT MINIMUM / not converged");
        exit(1);
    }
}

fn plan_cmd(m: &Model, args: &[String]) {
    let path = match arg_value(args, "--ref") {
        Some(p) => p,
        None => {
            eprintln!("usage: arm4r_solver plan --model <model.json> --ref <plan_ref.json>");
            exit(2);
        }
    };
    let txt = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        eprintln!("cannot read {path}: {e}");
        exit(2);
    });
    let v: Value = serde_json::from_str(&txt).expect("bad plan ref JSON");
    let obstacles = obstacles_ref(&v);
    let start = arr3(&v["start"]);
    let goal = arr3(&v["goal"]);
    let exp_x: Vec<Vec3> = v["x_ref"].as_array().unwrap().iter().map(arr3).collect();
    let exp_phi: Vec<f64> = v["phi_ref"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();

    let walls = walls_from(&v);
    let targets = targets_from(&v);
    let r = if targets.len() >= 2 {
        arm4r_planner::plan_reference_multi(m, &obstacles, &walls, &start, &targets)
    } else {
        arm4r_planner::plan_reference(m, &obstacles, &walls, &start, &goal)
    };
    let mut maxx = 0.0f64;
    let mut maxp = 0.0f64;
    let nn = r.x_ref.len().min(exp_x.len());
    for i in 0..nn {
        for k in 0..3 {
            let d = (r.x_ref[i][k] - exp_x[i][k]).abs();
            if d > maxx {
                maxx = d;
            }
        }
        let d = (r.phi_ref[i] - exp_phi[i]).abs();
        if d > maxp {
            maxp = d;
        }
    }
    println!("plan compare");
    println!("  x_ref len: rust {} vs py {}", r.x_ref.len(), exp_x.len());
    println!("  max |Δ| x_ref ({} pts): {maxx:.3e}", nn);
    println!("  max |Δ| phi_ref:        {maxp:.3e}");
    println!("  endpoint: rust {:?} py {:?}", r.x_ref.last(), exp_x.last());
    if r.x_ref.len() == exp_x.len() && r.phi_ref.len() == exp_phi.len() && maxx <= 1e-3 && maxp <= 1e-3 {
        println!("  MATCH (within tol)");
    } else {
        println!("  MISMATCH");
        exit(1);
    }
}

fn arr3(v: &Value) -> Vec3 {
    let a = v.as_array().unwrap();
    [a[0].as_f64().unwrap(), a[1].as_f64().unwrap(), a[2].as_f64().unwrap()]
}

fn opt_cmd(m: &Model, args: &[String]) {
    let path = match arg_value(args, "--ref") {
        Some(p) => p,
        None => {
            eprintln!("usage: arm4r_solver opt --model <model.json> --ref <opt_ref.json> [--tol 1e-8]");
            exit(2);
        }
    };
    let tol = arg_f64(args, "--tol", 1e-8);
    let txt = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("cannot read {path}: {e}");
            exit(2);
        }
    };
    let v: Value = serde_json::from_str(&txt).expect("bad ref JSON");
    let obstacles = obstacles_ref(&v);
    let x_ref: Vec<Vec3> = v["x_ref"].as_array().unwrap().iter().map(arr3).collect();
    let phi_ref: Vec<f64> = v["phi_ref"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
    let x_test: Vec<f64> = v["x_test"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
    let n_samp = v["n_samp"].as_u64().unwrap() as usize;
    let k_modes = v["k_modes"].as_u64().unwrap() as usize;
    let k_base = v["k_base"].as_u64().unwrap() as usize;
    let exp_j = v["expected_J"].as_f64().unwrap();
    let exp_g: Vec<f64> =
        v["expected_grad"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();

    let params = params_from(&v);
    let sdf = scene_sdf(&obstacles, &params.walls);
    let ctx = Ctx::new(m, x_ref, phi_ref, n_samp, k_modes, k_base);
    let j = objective(m, &ctx, &sdf, &params, &x_test);
    let (j2, g) = value_and_grad(m, &ctx, &sdf, &params, &x_test);

    let dj = (j - exp_j).abs();
    let dj2 = (j2 - exp_j).abs();
    let mut dg = 0.0f64;
    let mut gi = 0usize;
    for i in 0..g.len().min(exp_g.len()) {
        let d = (g[i] - exp_g[i]).abs();
        if d > dg {
            dg = d;
            gi = i;
        }
    }
    // The gradient is defined as a forward difference of the integrand (h=1e-6),
    // so its conditioning is relative; gate it against the reference magnitude.
    let gscale = exp_g.iter().fold(0.0f64, |m, &x| m.max(x.abs())).max(1.0);
    let g_rel = dg / gscale;
    println!("opt compare  (tol = {tol:.1e})");
    println!("  J      rust={j:+.10e} py={exp_j:+.10e}  |Δ|={dj:.3e}");
    println!("  J(vg)  rust={j2:+.10e} py={exp_j:+.10e}  |Δ|={dj2:.3e}");
    println!("  grad   max |Δ|={dg:.3e} at [{gi}]  rel={g_rel:.2e}  (len {} vs {})", g.len(), exp_g.len());
    if g.len() != exp_g.len() {
        println!("  *** gradient length mismatch ***");
        exit(1);
    }
    let j_ok = dj <= tol && dj2 <= tol;
    let g_ok = g_rel <= tol;
    if j_ok && g_ok {
        println!("  MATCH (J abs <= tol, grad rel <= tol)");
    } else {
        println!("  MISMATCH: J_ok={j_ok} grad_ok={g_ok}");
        exit(1);
    }
}

fn q_from(args: &[String]) -> Vec<f64> {
    arg_value(args, "--q")
        .unwrap_or_default()
        .split_whitespace()
        .filter_map(|s| s.parse::<f64>().ok())
        .collect()
}

fn qd_from(args: &[String]) -> Vec<f64> {
    arg_value(args, "--qd")
        .unwrap_or_default()
        .split_whitespace()
        .filter_map(|s| s.parse::<f64>().ok())
        .collect()
}

fn obstacles_from(args: &[String]) -> Vec<(Vec3, f64)> {
    arg_value(args, "--obstacles")
        .map(|s| {
            s.split(';')
                .filter_map(|part| {
                    let v: Vec<f64> =
                        part.split_whitespace().filter_map(|x| x.parse::<f64>().ok()).collect();
                    if v.len() >= 4 { Some(([v[0], v[1], v[2]], v[3])) } else { None }
                })
                .collect()
        })
        .unwrap_or_default()
}

fn bs_from(args: &[String]) -> BaseState {
    BaseState {
        psi: arg_f64(args, "--psi", 0.0),
        psid: arg_f64(args, "--psid", 0.0),
        psidd: arg_f64(args, "--psidd", 0.0),
        v: (arg_f64(args, "--vx", 0.0), arg_f64(args, "--vy", 0.0)),
        a: (arg_f64(args, "--ax", 0.0), arg_f64(args, "--ay", 0.0)),
    }
}

/// Python reference: recompute the same quantities from `arm_model`, as JSON.
const PY_REF: &str = r#"
import json, sys
import numpy as np
from arm4r_gazebo.arm_model import (
    ARM, mass_matrix, gravity, joint_dynamics, tcp_pos, task_jac_batch,
)
from arm4r_gazebo.plan_offline import fk_dq, dq_log, SDFGrid, potentials
q = np.array(json.loads(sys.argv[1]))
out = {
    "M": mass_matrix(q, ARM).tolist(),
    "g": gravity(q, ARM).tolist(),
    "tcp": (tcp_pos(q, ARM) - ARM["base"]).tolist(),
}
if len(q) >= 4:
    fk = fk_dq(q[None], ARM)
    out["fk_dq"] = fk[0].tolist()
    out["dqlog_fk"] = dq_log(fk)[0].tolist()
    out["taskjac"] = task_jac_batch(q[None], ARM)[0].tolist()
if len(sys.argv) > 2 and sys.argv[2] != "":
    qd = np.array(json.loads(sys.argv[2]))
    bs = dict(psi=float(sys.argv[3]), psid=float(sys.argv[4]), psidd=float(sys.argv[5]),
              v=(float(sys.argv[6]), float(sys.argv[7])), a=(float(sys.argv[8]), float(sys.argv[9])))
    M, bias, g = joint_dynamics(q, qd, bs, ARM)
    out["M4"] = M.tolist()
    out["bias"] = bias.tolist()
    out["g4"] = g.tolist()
obs = json.loads(sys.argv[10]) if len(sys.argv) > 10 and sys.argv[10] else []
def occ(X, Y, Z):
    O = np.zeros_like(X, dtype=bool)
    for row in obs:
        c, r = row[:3], row[3]
        O |= ((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) < r * r
    return O
SDF = SDFGrid(occ)
ref_p = tcp_pos(q + np.array([0.1, -0.05, 0.08, -0.03]), ARM)
R = potentials(q[None], ref_p, np.array([0.2]),
               np.array([[0.05, -0.03, 0.0]]), np.array([0.15]),
               np.array([[0.12, -0.07, 0.03]]), SDF)
out["pot"] = {
    "Vdh": float(R["Vdh"][0]), "Vs": float(R["Vs"][0]), "Vf": float(R["Vf"][0]),
    "V": float(R["V"][0]), "rho": float(R["rho"][0]), "w": float(R["w"][0]),
    "xi": R["xi"][0].tolist(), "tcp_w": R["tcp_w"][0].tolist(),
    "gs": R["gs"][:, 0].tolist(), "ge": R["ge"][:, 0].tolist(),
    "gl": R["gl"][:, 0].tolist(), "gb": R["gb"][:, 0].tolist(),
}
print(json.dumps(out))
"#;

/// Fixed synthetic task for the potentials comparison (must match `PY_REF`).
const P_OFF: [f64; 3] = [0.05, -0.03, 0.0];
const P_PSI: f64 = 0.15;
const P_AB: [f64; 3] = [0.12, -0.07, 0.03];
const P_REF_PHI: f64 = 0.2;
const P_QDES: [f64; 4] = [0.1, -0.05, 0.08, -0.03];

fn rust_ref(m: &Model, q: &[f64], qd: &[f64], bs: &BaseState, obstacles: &[(Vec3, f64)]) -> Value {
    let mut out = serde_json::Map::new();
    out.insert("M".into(), json!(mass_matrix(m, q)));
    out.insert("g".into(), json!(gravity(m, q)));
    if let Some(p) = tcp_pose_arm(m, q) {
        out.insert("tcp".into(), json!(p.p));
    }
    if q.len() >= 4 {
        if let Some(fk) = fk_dq(m, q) {
            out.insert("fk_dq".into(), json!(fk));
            out.insert("dqlog_fk".into(), json!(dq_log(&fk)));
        }
        let (l2, l3, l4) = arm_lengths(m);
        out.insert("taskjac".into(), json!(task_jac(q, l2, l3, l4)));
    }
    if qd.len() == 4 {
        let (m4, bias, g) = joint_dynamics(m, q, qd, bs);
        out.insert("M4".into(), json!(m4));
        out.insert("bias".into(), json!(bias));
        out.insert("g4".into(), json!(g));
    }
    if q.len() >= 4 {
        let q_des: Vec<f64> = (0..4).map(|i| q[i] + P_QDES[i]).collect();
        if let Some(t) = tcp_pose_arm(m, &q_des) {
            let b = m.base.origin;
            let ref_p = [b[0] + t.p[0], b[1] + t.p[1], b[2] + t.p[2]];
            let sdf = scenario_sdf(obstacles);
            if let Some(tt) =
                potentials(m, q, &ref_p, P_REF_PHI, &P_OFF, P_PSI, &P_AB, &sdf, &Params::default())
            {
                out.insert(
                    "pot".into(),
                    json!({
                        "Vdh": tt.vdh, "Vs": tt.vs, "Vf": tt.vf, "V": tt.v,
                        "rho": tt.rho, "w": tt.w, "xi": tt.xi, "tcp_w": tt.tcp_w,
                        "gs": tt.gs, "ge": tt.ge, "gl": tt.gl, "gb": tt.gb,
                    }),
                );
            }
        }
    }
    Value::Object(out)
}

fn python_ref(
    q: &[f64],
    qd: &[f64],
    bs: &BaseState,
    obstacles_json: &str,
    py_path: Option<String>,
) -> Result<Value, String> {
    let qs = serde_json::to_string(q).unwrap();
    let qd_arg = if qd.len() == 4 { serde_json::to_string(qd).unwrap() } else { String::new() };
    // Always pass the 7 base values so `sys.argv` indices stay stable.
    let extras = vec![
        bs.psi.to_string(), bs.psid.to_string(), bs.psidd.to_string(),
        bs.v.0.to_string(), bs.v.1.to_string(), bs.a.0.to_string(), bs.a.1.to_string(),
    ];
    let mut cmd = Command::new("python3");
    cmd.arg("-c").arg(PY_REF).arg(&qs).arg(&qd_arg).args(&extras).arg(obstacles_json);
    if let Some(p) = py_path {
        let prev = std::env::var("PYTHONPATH").unwrap_or_default();
        let joined = if prev.is_empty() { p } else { format!("{p}:{prev}") };
        cmd.env("PYTHONPATH", joined);
    }
    let out = cmd.output().map_err(|e| format!("failed to run python3: {e}"))?;
    if !out.status.success() {
        return Err(format!("python reference failed:\n{}", String::from_utf8_lossy(&out.stderr)));
    }
    serde_json::from_slice(&out.stdout).map_err(|e| format!("bad reference JSON: {e}"))
}

fn diff(key: &str, a: &Value, b: &Value, tol: f64, worst: &mut f64, fails: &mut Vec<String>) {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            let (x, y) = (x.as_f64().unwrap_or(f64::NAN), y.as_f64().unwrap_or(f64::NAN));
            let d = (x - y).abs();
            if d > *worst {
                *worst = d;
            }
            if d > tol {
                fails.push(format!("  {key}: |Δ| = {d:.3e}  (rust={x:+.15e} py={y:+.15e})"));
            }
        }
        (Value::Array(xa), Value::Array(ya)) => {
            if xa.len() != ya.len() {
                fails.push(format!("  {key}: length {} vs {}", xa.len(), ya.len()));
                return;
            }
            for i in 0..xa.len() {
                diff(&format!("{key}[{i}]"), &xa[i], &ya[i], tol, worst, fails);
            }
        }
        (Value::Object(xo), Value::Object(yo)) => {
            for (k, xv) in xo {
                match yo.get(k) {
                    Some(yv) => diff(&format!("{key}.{k}"), xv, yv, tol, worst, fails),
                    None => fails.push(format!("  {key}.{k}: missing in python reference")),
                }
            }
        }
        _ => fails.push(format!("  {key}: shape/type mismatch")),
    }
}

fn compare_cmd(m: &Model, args: &[String]) {
    let q = q_from(args);
    if q.is_empty() {
        eprintln!("usage: arm4r_solver compare --model <model.json> --q \"q0..q3\" \
                   [--qd \"..\"] [--psi .. --psid .. --psidd .. --vx .. --vy .. --ax .. --ay ..] \
                   [--tol 1e-10] [--obstacles \"x y z r; x y z r\"] \
                   [--py-path <dir containing the arm4r_gazebo package>]");
        exit(2);
    }
    let qd = qd_from(args);
    let bs = bs_from(args);
    let tol = arg_f64(args, "--tol", 1e-10);
    let py_path = arg_value(args, "--py-path")
        .or_else(|| std::env::var("ARM4R_PY_PATH").ok())
        .or_else(|| Some("/workspace/ros2_ws/src/arm4r_gazebo".to_string()));

    let obstacles = obstacles_from(args);
    let obstacles_json = serde_json::to_string(
        &obstacles.iter().map(|(c, r)| [c[0], c[1], c[2], *r]).collect::<Vec<[f64; 4]>>(),
    )
    .unwrap();
    let rust = rust_ref(m, &q, &qd, &bs, &obstacles);
    println!("rust (arm4r_solver): {}", serde_json::to_string(&rust).unwrap());
    let py = match python_ref(&q, &qd, &bs, &obstacles_json, py_path) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}\nhint: set --py-path <dir containing the arm4r_gazebo package> or ARM4R_PY_PATH");
            exit(3);
        }
    };
    println!("python (arm_model) : {}", serde_json::to_string(&py).unwrap());

    let mut worst = 0.0f64;
    let mut fails = Vec::new();
    diff("", &rust, &py, tol, &mut worst, &mut fails);
    println!("\ncompare rust vs python  (tol = {tol:.1e})");
    println!("  max |Δ| over all entries: {worst:.3e}");
    if fails.is_empty() {
        println!("  MATCH (within tol)");
    } else {
        println!("  {} mismatch(es):", fails.len());
        for f in fails {
            println!("{f}");
        }
        exit(1);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).cloned().unwrap_or_else(|| "show".to_string());
    if cmd == "fmm" {
        fmm_cmd(&args);
        return;
    }
    let model_path = match arg_value(&args, "--model") {
        Some(p) => p,
        None => {
            eprintln!("usage: arm4r_solver <show|fk|dyn|jdyn|compare|opt|plan|min|solve|bench> --model <model.json> \
                       [--q \"q0 q1 ..\"] [--state state.json] [--map map.json] [--out plan.json]");
            exit(2);
        }
    };
    let model = match Model::from_path(&model_path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("failed to load {}: {}", model_path, e);
            exit(1);
        }
    };
    match cmd.as_str() {
        "show" => show(&model),
        "fk" => {
            let qv = q_from(&args);
            if qv.is_empty() {
                eprintln!("usage: arm4r_solver fk --model <model.json> --q \"q0 q1 ...\"");
                exit(2);
            }
            fk(&model, &qv);
        }
        "dyn" => {
            let qv = q_from(&args);
            if qv.is_empty() {
                eprintln!("usage: arm4r_solver dyn --model <model.json> --q \"q0 q1 ...\"");
                exit(2);
            }
            dyn_cmd(&model, &qv);
        }
        "jdyn" => jdyn_cmd(&model, &args),
        "compare" => compare_cmd(&model, &args),
        "opt" => opt_cmd(&model, &args),
        "plan" => plan_cmd(&model, &args),
        "min" => min_cmd(&model, &args),
        "bench" => bench_cmd(&model, &args),
        "solve" => solve_cmd(&model, &args),
        other => {
            eprintln!("unknown command '{}'", other);
            exit(2);
        }
    }
}
