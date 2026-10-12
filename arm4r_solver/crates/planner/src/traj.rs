//! Fourier trajectory parameterisation + optimiser objective / structured
//! gradient, matching `plan_offline.run_scenario`. The DS reference
//! (`x_ref`/`phi_ref`) and SDF are inputs, so this is independent of FMM.

use arm4r_model::Model;

use crate::grid::SdfGrid;
use crate::lin::{Vec3};
use crate::potential::{potentials, Params};

pub const MU_SMOOTH_ARM: f64 = 1e-4;
pub const MU_SMOOTH_BASE: f64 = 1e-2;
pub const MU_AMP_BASE: f64 = 1e-1;
pub const DT_REF: f64 = 0.01;

/// Inverse kinematics (`plan_offline.ik`).
pub fn ik(model: &Model, p_kin: &Vec3, phi: f64) -> [f64; 4] {
    let base = model.base.origin;
    let rel = [p_kin[0] - base[0], p_kin[1] - base[1], p_kin[2] - base[2]];
    let l1 = model.joint("j1_shoulder_pitch").map(|j| j.origin_xyz[2]).unwrap_or(1.0);
    let (l2, l3, l4) = crate::dq::arm_lengths(model);
    let q1 = rel[1].atan2(rel[0]);
    let r_w = (rel[0] * rel[0] + rel[1] * rel[1]).sqrt() - l4 * phi.cos();
    let h_w = rel[2] - l1 - l4 * phi.sin();
    let d_raw = (r_w * r_w + h_w * h_w - l2 * l2 - l3 * l3) / (2.0 * l2 * l3);
    let q3 = d_raw.clamp(-1.0, 1.0).acos();
    let q2 = h_w.atan2(r_w) - (l3 * q3.sin()).atan2(l2 + l3 * q3.cos());
    [q1, q2, q3, phi - q2 - q3]
}

/// Fourier base basis at a scalar `tau` (`plan_offline.base_basis`).
pub fn base_basis(tau: f64, tau_f: f64, k: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    // k integer sine modes (vanish at s=0 and s=1) + one smoothstep settle mode
    // (0 at s=0, 1 at s=1, zero velocity at both ends) -> k+1 columns.
    let s = (tau / tau_f).clamp(0.0, 1.0);
    let mut b = vec![0.0; k + 1];
    let mut db = vec![0.0; k + 1];
    let mut ddb = vec![0.0; k + 1];
    for i in 0..k {
        let m = (i + 1) as f64;
        let w = std::f64::consts::PI * s * m;
        let wd = std::f64::consts::PI * m / tau_f;
        b[i] = w.sin();
        db[i] = wd * w.cos();
        ddb[i] = -(wd * wd) * w.sin();
    }
    let inr = if s > 0.0 && s < 1.0 { 1.0 } else { 0.0 };
    b[k] = s * s * (3.0 - 2.0 * s);
    db[k] = inr * 6.0 * s * (1.0 - s) / tau_f;
    ddb[k] = inr * (6.0 - 12.0 * s) / (tau_f * tau_f);
    (b, db, ddb)
}

/// `np.interp` for an increasing `t` grid (clamped at both ends).
pub fn interp(tau: f64, t: &[f64], y: &[f64]) -> f64 {
    if tau <= t[0] {
        return y[0];
    }
    let n = t.len();
    if tau >= t[n - 1] {
        return y[n - 1];
    }
    // binary search for the interval
    let mut lo = 0usize;
    let mut hi = n - 1;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if t[mid] <= tau {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let f = (tau - t[lo]) / (t[hi] - t[lo]);
    y[lo] + f * (y[hi] - y[lo])
}

/// Trapezoidal integral (`np.trapezoid(y, x)`).
pub fn trap(y: &[f64], x: &[f64]) -> f64 {
    let mut s = 0.0;
    for i in 0..y.len() - 1 {
        s += 0.5 * (y[i] + y[i + 1]) * (x[i + 1] - x[i]);
    }
    s
}

/// Everything the objective needs that is not the candidate coefficients.
pub struct Ctx {
    pub t_ref: Vec<f64>,
    pub x_ref: Vec<Vec3>,
    pub phi_ref: Vec<f64>,
    pub tau_f: f64,
    pub n_samp: usize,
    pub k_modes: usize,
    pub k_base: usize,
    pub s_grid: Vec<f64>,
    pub tau_s: Vec<f64>,
    pub b_arm: Vec<Vec<f64>>, // (n_samp, k_modes)
    pub ref_p_s: Vec<Vec3>,
    pub ref_phi_s: Vec<f64>,
    pub q_start: [f64; 4],
    pub q_goal: [f64; 4],
}

impl Ctx {
    pub fn new(model: &Model, x_ref: Vec<Vec3>, phi_ref: Vec<f64>, n_samp: usize, k_modes: usize, k_base: usize) -> Ctx {
        let t_ref: Vec<f64> = (0..x_ref.len()).map(|i| i as f64 * DT_REF).collect();
        let tau_f = (x_ref.len() - 1) as f64 * DT_REF;
        let s_grid: Vec<f64> = (0..n_samp).map(|i| i as f64 / (n_samp - 1) as f64).collect();
        let tau_s: Vec<f64> = s_grid.iter().map(|s| s * tau_f).collect();
        let b_arm: Vec<Vec<f64>> = s_grid
            .iter()
            .map(|s| {
                // k_modes sine modes + one smoothstep settle column
                let mut row: Vec<f64> = (0..k_modes)
                    .map(|m| (std::f64::consts::PI * s * (m + 1) as f64).sin())
                    .collect();
                row.push(s * s * (3.0 - 2.0 * s));
                row
            })
            .collect();
        let ref_p_s: Vec<Vec3> = tau_s
            .iter()
            .map(|&t| {
                [0, 1, 2].map(|k| interp(t, &t_ref, &x_ref.iter().map(|p| p[k]).collect::<Vec<_>>()))
            })
            .collect();
        let ref_phi_s: Vec<f64> = tau_s.iter().map(|&t| interp(t, &t_ref, &phi_ref)).collect();
        let q_start = ik(model, &x_ref[0], phi_ref[0]);
        let q_goal = ik(model, &x_ref[x_ref.len() - 1], phi_ref[phi_ref.len() - 1]);
        Ctx { t_ref, x_ref, phi_ref, tau_f, n_samp, k_modes, k_base, s_grid, tau_s, b_arm, ref_p_s, ref_phi_s, q_start, q_goal }
    }

    pub fn ramp(&self, i: usize) -> [f64; 4] {
        let s = self.s_grid[i];
        let mut q = [0.0; 4];
        for k in 0..4 {
            q[k] = self.q_start[k] + s * (self.q_goal[k] - self.q_start[k]);
        }
        q
    }
}

fn unpack(x: &[f64], k_modes: usize, k_base: usize) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let km = k_modes + 1;              // + smoothstep settle column
    let kp = k_base + 1;
    let mut a = vec![vec![0.0; km]; 4];
    for i in 0..4 {
        for m in 0..km {
            a[i][m] = x[i * km + m];
        }
    }
    let mut ab = vec![vec![0.0; kp]; 3];
    for c in 0..3 {
        for b in 0..kp {
            ab[c][b] = x[4 * km + c * kp + b];
        }
    }
    (a, ab)
}

fn wk_arm(ctx: &Ctx) -> Vec<f64> {
    let mut v: Vec<f64> = (1..=ctx.k_modes)
        .map(|m| (m as f64 * std::f64::consts::PI / ctx.tau_f).powi(4))
        .collect();
    v.push(0.0);
    v
}
fn wk_base(ctx: &Ctx) -> Vec<f64> {
    let mut v: Vec<f64> = (1..=ctx.k_base)
        .map(|m| (m as f64 * std::f64::consts::PI / ctx.tau_f).powi(4))
        .collect();
    v.push(0.0);
    v
}

fn pen(a: &[Vec<f64>], ab: &[Vec<f64>], ctx: &Ctx) -> (f64, f64, f64) {
    let wka = wk_arm(ctx);
    let wkb = wk_base(ctx);
    let mut pa = 0.0;
    for i in 0..4 {
        for m in 0..a[i].len() {
            pa += wka[m] * a[i][m] * a[i][m];
        }
    }
    let mut pb = 0.0;
    let mut pc = 0.0;
    for c in 0..3 {
        for b in 0..ab[c].len() {
            pb += wkb[b] * ab[c][b] * ab[c][b];
            pc += ab[c][b] * ab[c][b];
        }
    }
    (MU_SMOOTH_ARM * pa, MU_SMOOTH_BASE * pb, MU_AMP_BASE * pc)
}

/// `V * rho` for one sample (potentials wrapper).
#[allow(clippy::too_many_arguments)]
fn v_rho(
    model: &Model,
    q: &[f64],
    ref_p: &Vec3,
    ref_phi: f64,
    off: &Vec3,
    psi: f64,
    acc: &[f64; 3],
    sdf: &SdfGrid,
    params: &Params,
) -> f64 {
    let t = potentials(model, q, ref_p, ref_phi, off, psi, acc, sdf, params).expect("potentials");
    t.v * t.rho
}

fn eval_integrand(
    model: &Model,
    ctx: &Ctx,
    a: &[Vec<f64>],
    ab: &[Vec<f64>],
    sdf: &SdfGrid,
    params: &Params,
) -> Vec<f64> {
    let mut i = vec![0.0; ctx.n_samp];
    for k in 0..ctx.n_samp {
        let (bb, _db, ddb) = base_basis(ctx.tau_s[k], ctx.tau_f, ctx.k_base);
        let mut q = ctx.ramp(k);
        for j in 0..4 {
            let mut s = 0.0;
            for m in 0..a[j].len() {
                s += ctx.b_arm[k][m] * a[j][m];
            }
            q[j] += s;
        }
        let dot = |v: &[f64], row: &[f64]| -> f64 { v.iter().zip(row).map(|(x, y)| x * y).sum() };
        let off = [dot(&bb, &ab[0]), dot(&bb, &ab[1]), 0.0];
        let psi = dot(&bb, &ab[2]);
        let acc = [dot(&ddb, &ab[0]), dot(&ddb, &ab[1]), 0.0];
        i[k] = v_rho(model, &q, &ctx.ref_p_s[k], ctx.ref_phi_s[k], &off, psi, &acc, sdf, params);
    }
    i
}

/// Objective `J` (`plan_offline.objective`).
pub fn objective(model: &Model, ctx: &Ctx, sdf: &SdfGrid, params: &Params, x: &[f64]) -> f64 {
    let (a, ab) = unpack(x, ctx.k_modes, ctx.k_base);
    let i = eval_integrand(model, ctx, &a, &ab, sdf, params);
    let j_act = trap(&i, &ctx.tau_s);
    let (pa, pb, pc) = pen(&a, &ab, ctx);
    j_act + pa + pb + pc
}

/// Objective and structured gradient (`plan_offline.value_and_grad`).
pub fn value_and_grad(
    model: &Model,
    ctx: &Ctx,
    sdf: &SdfGrid,
    params: &Params,
    x: &[f64],
) -> (f64, Vec<f64>) {
    let h = 1e-6;
    let n = ctx.n_samp;
    let (a, ab) = unpack(x, ctx.k_modes, ctx.k_base);

    // base 5-row stack: [Bb@Ab0, Bb@Ab1, Bb@Ab2, ddBb@Ab0, ddBb@Ab1] per sample
    let mut bv = vec![[0.0f64; 5]; n];
    let mut q0 = vec![[0.0f64; 4]; n];
    for k in 0..n {
        let (bb, _db, ddb) = base_basis(ctx.tau_s[k], ctx.tau_f, ctx.k_base);
        let dot = |v: &[f64], row: &[f64]| -> f64 { v.iter().zip(row).map(|(x, y)| x * y).sum() };
        bv[k] = [
            dot(&bb, &ab[0]),
            dot(&bb, &ab[1]),
            dot(&bb, &ab[2]),
            dot(&ddb, &ab[0]),
            dot(&ddb, &ab[1]),
        ];
        let mut q = ctx.ramp(k);
        for j in 0..4 {
            let mut s = 0.0;
            for m in 0..a[j].len() {
                s += ctx.b_arm[k][m] * a[j][m];
            }
            q[j] += s;
        }
        q0[k] = q;
    }

    // 10 batch states
    let mut i_batch = vec![vec![0.0f64; n]; 10];
    for k in 0..n {
        let state_i = |q: &[f64; 4], bvi: &[f64; 5]| -> f64 {
            let off = [bvi[0], bvi[1], 0.0];
            let acc = [bvi[3], bvi[4], 0.0];
            v_rho(model, q, &ctx.ref_p_s[k], ctx.ref_phi_s[k], &off, bvi[2], &acc, sdf, params)
        };
        i_batch[0][k] = state_i(&q0[k], &bv[k]);
        for j in 0..4 {
            let mut qj = q0[k];
            qj[j] += h;
            i_batch[1 + j][k] = state_i(&qj, &bv[k]);
        }
        for r in 0..5 {
            let mut b = bv[k];
            b[r] += h;
            i_batch[5 + r][k] = state_i(&q0[k], &b);
        }
    }

    let wt: Vec<f64> = {
        let d = ctx.tau_s[1] - ctx.tau_s[0];
        let mut w = vec![d; n];
        w[0] *= 0.5;
        w[n - 1] *= 0.5;
        w
    };
    let d_i = |row: usize| -> Vec<f64> { (0..n).map(|k| (i_batch[row][k] - i_batch[0][k]) / h).collect() };
    let wka = wk_arm(ctx);
    let wkb = wk_base(ctx);
    let km = a[0].len();
    let kp = ab[0].len();
    let mut grad = vec![0.0; 4 * km + 3 * kp];
    for j in 0..4 {
        let dj = d_i(1 + j);
        for m in 0..km {
            let mut s = 0.0;
            for k in 0..n {
                s += dj[k] * wt[k] * ctx.b_arm[k][m];
            }
            grad[j * km + m] = s + 2.0 * MU_SMOOTH_ARM * wka[m] * a[j][m];
        }
    }
    // base columns
    // Base perturbation states are batch rows 5..9 (rows 1..4 are the arm).
    let (d4, d5, d6, d7, d8) = (d_i(5), d_i(6), d_i(7), d_i(8), d_i(9));
    for b in 0..kp {
        let mut g0 = 0.0;
        let mut g1 = 0.0;
        let mut g2 = 0.0;
        for k in 0..n {
            let (bb, _db, ddb) = base_basis(ctx.tau_s[k], ctx.tau_f, ctx.k_base);
            g0 += d4[k] * wt[k] * bb[b] + d7[k] * wt[k] * ddb[b];
            g1 += d5[k] * wt[k] * bb[b] + d8[k] * wt[k] * ddb[b];
            g2 += d6[k] * wt[k] * bb[b];
        }
        let add = 2.0 * (MU_SMOOTH_BASE * wkb[b] + MU_AMP_BASE);
        grad[4 * km + b] = g0 + add * ab[0][b];
        grad[4 * km + kp + b] = g1 + add * ab[1][b];
        grad[4 * km + 2 * kp + b] = g2 + add * ab[2][b];
    }

    let j_act = {
        let i0: Vec<f64> = i_batch[0].clone();
        trap(&i0, &ctx.tau_s)
    };
    let (pa, pb, pc) = pen(&a, &ab, ctx);
    (j_act + pa + pb + pc, grad)
}

/// The replayed plan (subset of `trajectory_<scenario>.npz`).
pub struct Plan {
    pub tau_d: Vec<f64>,
    pub t_real: Vec<f64>,
    pub q_d: Vec<[f64; 4]>,
    pub bd_off: Vec<[f64; 2]>,
    pub bd_psi: Vec<f64>,
    pub tcp_w: Vec<Vec3>,
}

/// Build `Q_d`/`T_real`/base plan/TCP for a coefficient vector `x`, exactly as
/// `plan_offline.run_scenario` does after the optimiser (`tau_d = linspace(0,
/// TAU_F, n_tau)`).
pub fn assemble_plan(
    model: &Model,
    ctx: &Ctx,
    sdf: &SdfGrid,
    params: &Params,
    x: &[f64],
    n_tau: usize,
) -> Plan {
    let (a, ab) = unpack(x, ctx.k_modes, ctx.k_base);
    let tau_f = ctx.tau_f;
    let tau_d: Vec<f64> = (0..n_tau).map(|i| i as f64 / (n_tau - 1) as f64 * tau_f).collect();
    let xr_cols: [Vec<f64>; 3] =
        [0, 1, 2].map(|k| ctx.x_ref.iter().map(|p| p[k]).collect::<Vec<_>>());

    let mut q_d = Vec::with_capacity(n_tau);
    let mut bd_off = vec![[0.0f64; 2]; n_tau];
    let mut bd_psi = vec![0.0f64; n_tau];
    let mut tcp_w = vec![[0.0f64; 3]; n_tau];
    let mut rho = vec![0.0f64; n_tau];
    for i in 0..n_tau {
        let s = tau_d[i] / tau_f;
        let (bb, _db, ddb) = base_basis(tau_d[i], tau_f, ctx.k_base);
        let dot = |v: &[f64], row: &[f64]| -> f64 { v.iter().zip(row).map(|(x, y)| x * y).sum() };
        let off = [dot(&bb, &ab[0]), dot(&bb, &ab[1]), 0.0];
        let psi = dot(&bb, &ab[2]);
        let acc = [dot(&ddb, &ab[0]), dot(&ddb, &ab[1]), 0.0];
        let mut q = [0.0f64; 4];
        for k in 0..4 {
            q[k] = ctx.q_start[k] + s * (ctx.q_goal[k] - ctx.q_start[k]);
        }
        let sig = s * s * (3.0 - 2.0 * s);
        for m in 0..a[0].len() {
            let b = if m < ctx.k_modes {
                (std::f64::consts::PI * s * (m + 1) as f64).sin()
            } else {
                sig
            };
            for k in 0..4 {
                q[k] += b * a[k][m];
            }
        }
        let refp = [
            interp(tau_d[i], &ctx.t_ref, &xr_cols[0]),
            interp(tau_d[i], &ctx.t_ref, &xr_cols[1]),
            interp(tau_d[i], &ctx.t_ref, &xr_cols[2]),
        ];
        let refphi = interp(tau_d[i], &ctx.t_ref, &ctx.phi_ref);
        let t = potentials(model, &q, &refp, refphi, &off, psi, &acc, sdf, params).expect("potentials");
        q_d.push(q);
        bd_off[i] = [off[0], off[1]];
        bd_psi[i] = psi;
        tcp_w[i] = t.tcp_w;
        rho[i] = t.rho;
    }
    let mut t_real = vec![0.0f64; n_tau];
    for i in 1..n_tau {
        t_real[i] = t_real[i - 1] + 0.5 * (rho[i] + rho[i - 1]) * (tau_d[i] - tau_d[i - 1]);
    }
    Plan { tau_d, t_real, q_d, bd_off, bd_psi, tcp_w }
}
