//! Dual-quaternion kinematics for the arm, matching `plan_offline`'s
//! `qmul`/`dq_mul`/`dq_from_rt`/`quat_zy`/`fk_dq`/`dq_log` and `arm_model`'s
//! `task_jac_batch` (the 4x4 task Jacobian used by `potentials`).
//!
//! Quaternions are `[w, x, y, z]`; dual quaternions are `[real(4), dual(4)]`.

use arm4r_model::Model;

use crate::kin::tcp_pose_arm;
use crate::lin::{vcross, Vec3};

pub type Quat = [f64; 4];
pub type Dq = [f64; 8];

pub fn qmul(a: &Quat, b: &Quat) -> Quat {
    let (aw, ax, ay, az) = (a[0], a[1], a[2], a[3]);
    let (bw, bx, by, bz) = (b[0], b[1], b[2], b[3]);
    [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ]
}

pub fn qconj(a: &Quat) -> Quat {
    [a[0], -a[1], -a[2], -a[3]]
}

fn combine(r: &Quat, d: &Quat) -> Dq {
    [r[0], r[1], r[2], r[3], d[0], d[1], d[2], d[3]]
}

fn split(a: &Dq) -> (Quat, Quat) {
    ([a[0], a[1], a[2], a[3]], [a[4], a[5], a[6], a[7]])
}

pub fn dq_mul(a: &Dq, b: &Dq) -> Dq {
    let (ar, ad) = split(a);
    let (br, bd) = split(b);
    let r = qmul(&ar, &br);
    let d1 = qmul(&ar, &bd);
    let d2 = qmul(&ad, &br);
    combine(&r, &[d1[0] + d2[0], d1[1] + d2[1], d1[2] + d2[2], d1[3] + d2[3]])
}

pub fn dq_conj(a: &Dq) -> Dq {
    let (r, d) = split(a);
    combine(&qconj(&r), &qconj(&d))
}

pub fn dq_from_rt(r: &Quat, p: &Vec3) -> Dq {
    let t: Quat = [0.0, p[0], p[1], p[2]];
    let dr = qmul(&t, r);
    combine(r, &[0.5 * dr[0], 0.5 * dr[1], 0.5 * dr[2], 0.5 * dr[3]])
}

/// Yaw `yaw` about z, then elevation `elev` about y (arm_model's `quat_zy`).
pub fn quat_zy(yaw: f64, elev: f64) -> Quat {
    let qz = [(yaw / 2.0).cos(), 0.0, 0.0, (yaw / 2.0).sin()];
    let qy = [(elev / 2.0).cos(), 0.0, -(elev / 2.0).sin(), 0.0];
    qmul(&qz, &qy)
}

pub fn dq_trans(a: &Dq) -> Vec3 {
    let (r, d) = split(a);
    let q = qmul(&d, &qconj(&r));
    [2.0 * q[1], 2.0 * q[2], 2.0 * q[3]]
}

/// Dual-quaternion logarithm -> twist `[om(3), t'(3)]` (plan_offline `dq_log`).
pub fn dq_log(e: &Dq) -> [f64; 6] {
    let s = if e[0] < 0.0 { -1.0 } else { 1.0 };
    let e: Dq = [e[0] * s, e[1] * s, e[2] * s, e[3] * s, e[4] * s, e[5] * s, e[6] * s, e[7] * s];
    let w = e[0];
    let vec = [e[1], e[2], e[3]];
    let sn = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]).sqrt();
    let th = 2.0 * sn.atan2(w);
    let k = if sn > 1e-9 { th / sn.max(1e-12) } else { 2.0 / w.max(1e-12) };
    let om = [k * vec[0], k * vec[1], k * vec[2]];
    let t = dq_trans(&e);
    let thc = th.min(std::f64::consts::PI - 1e-3);
    let c = if th > 1e-4 {
        1.0 / (thc * thc) - (1.0 + thc.cos()) / (2.0 * thc * thc.sin())
    } else {
        1.0 / 12.0 + th * th / 720.0
    };
    let omxt = vcross(&om, &t);
    let omomxt = vcross(&om, &omxt);
    [
        om[0],
        om[1],
        om[2],
        t[0] - 0.5 * omxt[0] + c * omomxt[0],
        t[1] - 0.5 * omxt[1] + c * omomxt[1],
        t[2] - 0.5 * omxt[2] + c * omomxt[2],
    ]
}

/// `fk_dq` for an arm config: dual quaternion of the TCP in the base frame
/// (base at `model.base.origin`), matching `plan_offline.fk_dq`.
pub fn fk_dq(model: &Model, q: &[f64]) -> Option<Dq> {
    if q.len() < 4 {
        return None;
    }
    let p = tcp_pose_arm(model, q)?;
    let b = model.base.origin;
    let pabs = [b[0] + p.p[0], b[1] + p.p[1], b[2] + p.p[2]];
    let r = quat_zy(q[0], q[1] + q[2] + q[3]);
    Some(dq_from_rt(&r, &pabs))
}

/// Link lengths `(L2, L3, L4)` from the model's serial joint origins.
pub fn arm_lengths(model: &Model) -> (f64, f64, f64) {
    let get = |n: &str, d: f64| model.joint(n).map(|j| j.origin_xyz[0]).unwrap_or(d);
    (get("j2_elbow", 0.85), get("j3_wrist", 0.65), get("wrist_to_tcp", 0.35))
}

/// 4x4 task Jacobian (planar COM/TCP + orientation row), `arm_model.task_jac_batch`.
pub fn task_jac(q: &[f64], l2: f64, l3: f64, l4: f64) -> [[f64; 4]; 4] {
    let q1 = q[0];
    let a = q[1];
    let b = a + q[2];
    let c = b + q[3];
    let er = [q1.cos(), q1.sin(), 0.0];
    let et = [-q1.sin(), q1.cos(), 0.0];
    let ez = [0.0, 0.0, 1.0];
    let rr = l2 * a.cos() + l3 * b.cos() + l4 * c.cos();
    let hh = l2 * a.sin() + l3 * b.sin() + l4 * c.sin();
    let r3 = l3 * b.cos() + l4 * c.cos();
    let h3 = l3 * b.sin() + l4 * c.sin();
    let mut j = [[0.0f64; 4]; 4];
    for i in 0..3 {
        j[i][0] = rr * et[i];
        j[i][1] = -hh * er[i] + rr * ez[i];
        j[i][2] = -h3 * er[i] + r3 * ez[i];
        j[i][3] = l4 * (-c.sin() * er[i] + c.cos() * ez[i]);
    }
    j[3] = [0.0, 1.0, 1.0, 1.0];
    j
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quat_zy_is_unit() {
        let q = quat_zy(0.7, -0.4);
        let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        assert!((n - 1.0).abs() < 1e-12, "|q| = {n}");
    }

    #[test]
    fn dq_log_of_identity_is_zero() {
        let e = dq_from_rt(&[1.0, 0.0, 0.0, 0.0], &[0.0, 0.0, 0.0]);
        let xi = dq_log(&e);
        for v in xi {
            assert!(v.abs() < 1e-12, "xi = {xi:?}");
        }
    }
}
