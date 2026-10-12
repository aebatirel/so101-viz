//! Objective terms of the planner (`clearance_gaps` + `barrier` + `potentials`),
//! matching `plan_offline`. The environment term needs an `SdfGrid`; all other
//! terms are pure functions of the model + arm/base state.

use std::collections::HashMap;

use arm4r_model::Model;

use crate::dq::{dq_conj, dq_from_rt, dq_log, dq_mul, fk_dq, quat_zy, task_jac};
use crate::grid::SdfGrid;
use crate::kin::{joint_origins_world, tcp_pose_arm};
use crate::lin::{mat3_t, mat3_vec, rot_z, vadd, vdot, vnorm, vscale, vsub, Vec3};

/// Base-footprint clearance radius and barrier horizon (2-D, vs walls/spheres).
pub const R_BASE_SAFE: f64 = 0.22;
pub const G_INF_BASE_CLR: f64 = 0.10;

/// Constants from `plan_offline` / `arm_model` used by the objective.
#[derive(Clone, Debug)]
pub struct Params {
    pub w_r: f64,
    pub w_p: f64,
    pub k_sing: f64,
    pub eps_sing: f64,
    pub k_clr: f64,
    pub g_inf_self: f64,
    pub g_inf_env: f64,
    pub g_inf_lim: f64,
    pub g_inf_base_t: f64,
    pub g_inf_base_yaw: f64,
    pub d_safe_self: f64,
    pub d_safe_env: f64,
    pub b_lin: f64,
    pub alpha_t: f64,
    pub beta_t: f64,
    pub c_base_acc: f64,
    pub rho_max: f64,
    pub off_max: f64,
    pub yaw_max: f64,
    pub r_link: f64,
    pub r_ped: f64,
    pub n_link_samples: usize,
    pub q_min: [f64; 4],
    pub q_max: [f64; 4],
    /// 2-D base-clearance geometry (shelf scenes): wall rectangles and spheres.
    pub walls: Vec<[f64; 4]>,
    pub spheres: Vec<([f64; 3], f64)>,
}

fn deg(d: f64) -> f64 {
    d * std::f64::consts::PI / 180.0
}

impl Default for Params {
    fn default() -> Self {
        Params {
            w_r: 1.0,
            w_p: 1.0 / 0.05f64.powi(2),
            k_sing: 0.002,
            eps_sing: 0.02,
            k_clr: 2e-4,
            g_inf_self: 0.12,
            g_inf_env: 0.12,
            g_inf_lim: 0.25,
            g_inf_base_t: 0.10,
            g_inf_base_yaw: deg(10.0),
            d_safe_self: 0.03,
            d_safe_env: 0.0,
            b_lin: 2.0,
            alpha_t: 20.0,
            beta_t: 5.0,
            c_base_acc: 0.05,
            rho_max: 25.0,
            off_max: 0.20,
            yaw_max: deg(20.0),
            r_link: 0.04,
            r_ped: 0.07,
            n_link_samples: 8,
            q_min: [deg(-170.0), deg(-100.0), deg(-150.0), deg(-120.0)],
            q_max: [deg(170.0), deg(100.0), deg(150.0), deg(120.0)],
            walls: Vec::new(),
            spheres: Vec::new(),
        }
    }
}

/// 2-D base-footprint clearance (walls + spheres), `plan_offline.base_clearance`.
fn base_clearance(p_b: &Vec3, walls: &[[f64; 4]], spheres: &[([f64; 3], f64)], r_base: f64) -> f64 {
    let (px, py) = (p_b[0], p_b[1]);
    let mut d = f64::INFINITY;
    for w in walls {
        let dx = (w[0] - px).max(px - w[2]).max(0.0);
        let dy = (w[1] - py).max(py - w[3]).max(0.0);
        d = d.min((dx * dx + dy * dy).sqrt());
    }
    for (c, r) in spheres {
        d = d.min(((px - c[0]).powi(2) + (py - c[1]).powi(2)).sqrt() - r);
    }
    d - r_base
}

/// Scalar `barrier` from `plan_offline.barrier`.
pub fn barrier(g: f64, k: f64, g_inf: f64, g_min: f64, b_lin: f64) -> f64 {
    if g >= g_inf {
        return 0.0;
    }
    let gc = g.clamp(g_min, g_inf);
    let u = 1.0 / gc - 1.0 / g_inf;
    let b0 = k * u * u;
    let b1 = -2.0 * k * u / (gc * gc);
    let b2 = k * (2.0 / (gc * gc * gc * gc) + 4.0 * u / (gc * gc * gc));
    let d = (g - g_min).min(0.0);
    let v = b0 + b1 * d + 0.5 * b2 * d * d;
    if v <= b_lin {
        v
    } else {
        b_lin * (1.0 + (v.max(1e-30) / b_lin).ln())
    }
}

/// Closest distance between two segments (`plan_offline.seg_seg_dist_batch`, N=1).
pub fn seg_seg_dist(p1: &Vec3, q1: &Vec3, p2: &Vec3, q2: &Vec3) -> f64 {
    let d1 = vsub(q1, p1);
    let d2 = vsub(q2, p2);
    let r = vsub(p1, p2);
    let a = vdot(&d1, &d1);
    let e = vdot(&d2, &d2);
    let f = vdot(&d2, &r);
    let c = vdot(&d1, &r);
    let b = vdot(&d1, &d2);
    let eps = 1e-12;
    let den = a * e - b * b;
    let mut s = if den > eps { ((b * f - c * e) / den.max(eps)).clamp(0.0, 1.0) } else { 0.0 };
    let t0 = (b * s + f) / e.max(eps);
    s = if t0 < 0.0 {
        (-c / a.max(eps)).clamp(0.0, 1.0)
    } else if t0 > 1.0 {
        ((b - c) / a.max(eps)).clamp(0.0, 1.0)
    } else {
        s
    };
    let t = t0.clamp(0.0, 1.0);
    let pa = vadd(p1, &vscale(&d1, s));
    let pb = vadd(p2, &vscale(&d2, t));
    vnorm(&vsub(&pa, &pb))
}

fn det4(m: &[[f64; 4]; 4]) -> f64 {
    let a = m;
    let m00 = a[1][1] * (a[2][2] * a[3][3] - a[2][3] * a[3][2])
        - a[1][2] * (a[2][1] * a[3][3] - a[2][3] * a[3][1])
        + a[1][3] * (a[2][1] * a[3][2] - a[2][2] * a[3][1]);
    let m01 = a[1][0] * (a[2][2] * a[3][3] - a[2][3] * a[3][2])
        - a[1][2] * (a[2][0] * a[3][3] - a[2][3] * a[3][0])
        + a[1][3] * (a[2][0] * a[3][2] - a[2][2] * a[3][0]);
    let m02 = a[1][0] * (a[2][1] * a[3][3] - a[2][3] * a[3][1])
        - a[1][1] * (a[2][0] * a[3][3] - a[2][3] * a[3][0])
        + a[1][3] * (a[2][0] * a[3][1] - a[2][1] * a[3][0]);
    let m03 = a[1][0] * (a[2][1] * a[3][2] - a[2][2] * a[3][1])
        - a[1][1] * (a[2][0] * a[3][2] - a[2][2] * a[3][0])
        + a[1][2] * (a[2][0] * a[3][1] - a[2][1] * a[3][0]);
    a[0][0] * m00 - a[0][1] * m01 + a[0][2] * m02 - a[0][3] * m03
}

pub struct Terms {
    pub vdh: f64,
    pub vs: f64,
    pub vf: f64,
    pub v: f64,
    pub rho: f64,
    pub w: f64,
    pub xi: [f64; 6],
    pub tcp_w: Vec3,
    pub gs: [f64; 3],
    pub ge: Vec<f64>,
    pub gl: [f64; 8],
    pub gb: [f64; 2],
}

/// Full objective term set for a single config `q`, desired TCP `ref_p` and
/// orientation `ref_phi`, base offset `off` and yaw `psi`, base acceleration
/// `a_b`, and environment `sdf` (built from the scenario obstacles).
#[allow(clippy::too_many_arguments)]
pub fn potentials(
    model: &Model,
    q: &[f64],
    ref_p: &Vec3,
    ref_phi: f64,
    off: &Vec3,
    psi: f64,
    a_b: &[f64; 3],
    sdf: &SdfGrid,
    p: &Params,
) -> Option<Terms> {
    let base = model.base.origin;
    let p_b = [base[0] + off[0], base[1] + off[1], base[2] + off[2]];
    let r_wb = rot_z(psi);
    let diff = vsub(ref_p, &p_b);
    let rel = mat3_vec(&mat3_t(&r_wb), &diff);
    let p_kin = [base[0] + rel[0], base[1] + rel[1], base[2] + rel[2]];

    let xd = dq_from_rt(&quat_zy(rel[1].atan2(rel[0]), ref_phi), &p_kin);
    let fk = fk_dq(model, q)?;
    let xi = dq_log(&dq_mul(&dq_conj(&xd), &fk));
    let s_rot: f64 = xi[..3].iter().map(|v| (0.5 * v).powi(2)).sum();
    let s_tra: f64 = xi[3..].iter().map(|v| (0.5 * v).powi(2)).sum();
    let vdh = 0.5 * (p.w_r * s_rot + p.w_p * s_tra);

    let (l2, l3, l4) = crate::dq::arm_lengths(model);
    let jac = task_jac(q, l2, l3, l4);
    let w = det4(&jac).abs();
    let vs = p.k_sing / (w + p.eps_sing);

    // Arm points (base frame -> world), matching `pts_batch` + `to_world`.
    let mut qmap = HashMap::new();
    for (i, n) in model.arm_joints.iter().enumerate() {
        if i < q.len() {
            qmap.insert(n.clone(), q[i]);
        }
    }
    let jo = joint_origins_world(model, &qmap);
    let tcp_rel = tcp_pose_arm(model, q)?.p;
    let to_world = |pr: &Vec3| vadd(&p_b, &mat3_vec(&r_wb, pr));
    let p_sh = to_world(jo.get("j1_shoulder_pitch")?);
    let p_el = to_world(jo.get("j2_elbow")?);
    let p_wr = to_world(jo.get("j3_wrist")?);
    let tcp_w = to_world(&tcp_rel);

    // Self-collision gaps (SELF_PAIRS = [L2/L4, PED/L3, PED/L4]).
    let gs = [
        seg_seg_dist(&p_sh, &p_el, &p_wr, &tcp_w) - p.r_link - p.r_link - p.d_safe_self,
        seg_seg_dist(&p_b, &p_sh, &p_el, &p_wr) - p.r_ped - p.r_link - p.d_safe_self,
        seg_seg_dist(&p_b, &p_sh, &p_wr, &tcp_w) - p.r_ped - p.r_link - p.d_safe_self,
    ];

    // Environment gaps: 8 samples per segment (PED, L2, L3, L4).
    let segs = [(&p_b, &p_sh, p.r_ped), (&p_sh, &p_el, p.r_link), (&p_el, &p_wr, p.r_link), (&p_wr, &tcp_w, p.r_link)];
    let mut ge = Vec::with_capacity(4 * p.n_link_samples);
    for (a, b, r_use) in segs {
        for i in 1..=p.n_link_samples {
            let s = i as f64 / p.n_link_samples as f64;
            let pt = vadd(a, &vscale(&vsub(b, a), s));
            ge.push(sdf.sample(&pt) - r_use - p.d_safe_env);
        }
    }

    let mut gl = [0.0f64; 8];
    for i in 0..4 {
        gl[i] = q[i] - p.q_min[i];
        gl[4 + i] = p.q_max[i] - q[i];
    }
    let gb = [
        p.off_max - (off[0] * off[0] + off[1] * off[1]).sqrt(),
        p.yaw_max - psi.abs(),
    ];

    let sum_barrier = |g: &[f64], gi: f64| -> f64 {
        g.iter().map(|&x| barrier(x, p.k_clr, gi, 0.01, p.b_lin)).sum()
    };
    let mut vf = sum_barrier(&gs, p.g_inf_self)
        + sum_barrier(&ge, p.g_inf_env)
        + sum_barrier(&gl, p.g_inf_lim)
        + barrier(gb[0], p.k_clr, p.g_inf_base_t, 0.01, p.b_lin)
        + barrier(gb[1], p.k_clr, p.g_inf_base_yaw, 0.01, p.b_lin);
    if !p.walls.is_empty() || !p.spheres.is_empty() {
        let gclr = base_clearance(&p_b, &p.walls, &p.spheres, R_BASE_SAFE);
        vf += barrier(gclr, p.k_clr, G_INF_BASE_CLR, 0.01, p.b_lin);
    }

    let rho = (1.0 + p.alpha_t * vs + p.beta_t * vf + p.c_base_acc * (a_b[0].powi(2) + a_b[1].powi(2)))
        .clamp(1.0, p.rho_max);

    Some(Terms {
        vdh,
        vs,
        vf,
        v: vdh + vs + vf,
        rho,
        w,
        xi,
        tcp_w,
        gs,
        ge,
        gl,
        gb,
    })
}

fn default_bbox() -> (Vec3, Vec3) {
    ([-1.8, -1.3, -0.2], [1.3, 1.3, 1.6])
}

/// Scene bbox: default `BOX`, or (walls extent + 0.2) for wall scenes.
pub fn bbox_for(walls: &[[f64; 4]]) -> (Vec3, Vec3) {
    if walls.is_empty() {
        return default_bbox();
    }
    let mn = |f: fn(&[f64; 4]) -> f64, d: f64| walls.iter().map(f).fold(d, f64::min) - 0.2;
    let mx = |f: fn(&[f64; 4]) -> f64, d: f64| walls.iter().map(f).fold(d, f64::max) + 0.2;
    ([mn(|w| w[0], f64::INFINITY), mn(|w| w[1], f64::INFINITY), -0.2],
     [mx(|w| w[2], f64::NEG_INFINITY), mx(|w| w[3], f64::NEG_INFINITY), 1.6])
}

/// Reusable SDF for a scenario: `BOX`/`RES` from `plan_offline`, plus spheres.
pub fn scenario_sdf(obstacles: &[(Vec3, f64)]) -> SdfGrid {
    SdfGrid::new(obstacles, default_bbox(), 0.05)
}

/// Scene SDF incl. full-height wall rectangles (shelf / room-map scenes).
pub fn scene_sdf(obstacles: &[(Vec3, f64)], walls: &[[f64; 4]]) -> SdfGrid {
    SdfGrid::new_with_walls(obstacles, walls, bbox_for(walls), 0.05)
}
