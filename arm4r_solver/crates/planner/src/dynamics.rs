//! Rigid-body dynamics of the arm (mass matrix + gravity) from the
//! URDF-derived `model.json`.
//!
//! Formulated exactly like `arm_model.mass_matrix`/`gravity`: world-frame
//! geometric Jacobians of each link COM, `M = Σ m JvᵀJv + Jwᵀ (R I Rᵀ) Jw`
//! and `g = GRAV · Σ m Jv_z`. Everything is translation-invariant, so the base
//! origin does not affect M or g.

use std::collections::HashMap;

use arm4r_model::Model;

use crate::kin::{link_poses_arm, origin_pose};
use crate::lin::{mat3_mul, mat3_t, mat3_vec, rot_z, rpy_to_mat, vcross, Mat3, Pose, Vec3};

/// Gravity magnitude (matches `arm_model`'s `ARM['g']`).
pub const GRAV: f64 = 9.81;

const EX: Vec3 = [1.0, 0.0, 0.0];
const EY: Vec3 = [0.0, 1.0, 0.0];
const EZ: Vec3 = [0.0, 0.0, 1.0];

/// Planar-base state, matching `arm_model`'s `bs` dict.
#[derive(Clone, Copy, Debug, Default)]
pub struct BaseState {
    pub psi: f64,
    pub psid: f64,
    pub psidd: f64,
    pub v: (f64, f64),
    pub a: (f64, f64),
}

struct JointWorld {
    origin: Vec3,
    axis: Vec3,
}

struct LinkJac {
    name: String,
    mass: f64,
    /// Link COM in the base frame (base at the origin).
    com: Vec3,
    /// Position Jacobian columns: `jv[joint][xyz]`.
    jv: Vec<[f64; 3]>,
    /// Angular Jacobian columns: `jw[joint][xyz]`.
    jw: Vec<[f64; 3]>,
    /// Link inertia in world orientation: `R_link · R_com_rpy · I · (…)ᵀ`.
    i_world: Mat3,
}

/// Symmetric 3x3 from a URDF `[ixx, ixy, ixz, iyy, iyz, izz]` vector.
fn inertia_mat(v: [f64; 6]) -> Mat3 {
    [[v[0], v[1], v[2]], [v[1], v[3], v[4]], [v[2], v[4], v[5]]]
}

fn joint_world(model: &Model, poses: &HashMap<String, Pose>, name: &str) -> Option<JointWorld> {
    let j = model.joint(name)?;
    let pp = poses.get(&j.parent)?;
    let jf = pp.compose(&origin_pose(j));
    Some(JointWorld { origin: jf.p, axis: mat3_vec(&jf.r, &j.axis) })
}

/// Indices (into `model.arm_joints`) of the arm joints on the path from `link`
/// up to the base link, i.e. the joints that move this link.
fn arm_ancestors(model: &Model, link: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let mut cur = link.to_string();
    loop {
        let parent = {
            let j = match model.joints.iter().find(|j| j.child == cur) {
                Some(j) => j,
                None => break,
            };
            if let Some(k) = model.arm_joints.iter().position(|n| n == &j.name) {
                out.push(k);
            }
            j.parent.clone()
        };
        if parent == model.base_link {
            break;
        }
        cur = parent;
    }
    out
}

/// Per-link world Jacobians (columns over `model.arm_joints`) and world inertia.
fn link_jacobians(model: &Model, q: &[f64]) -> Vec<LinkJac> {
    let poses = link_poses_arm(model, q);
    let n = model.arm_joints.len();
    let joints: Vec<JointWorld> = model
        .arm_joints
        .iter()
        .map(|nm| {
            joint_world(model, &poses, nm)
                .unwrap_or(JointWorld { origin: [0.0; 3], axis: [0.0; 3] })
        })
        .collect();

    let mut out = Vec::new();
    for l in &model.links {
        if l.mass == 0.0 {
            continue;
        }
        let pose = match poses.get(&l.name) {
            Some(p) => *p,
            None => continue,
        };
        let com_w = pose.transform(&l.com);
        let mut jv = vec![[0.0f64; 3]; n];
        let mut jw = vec![[0.0f64; 3]; n];
        for &k in &arm_ancestors(model, &l.name) {
            let a = joints[k].axis;
            let o = joints[k].origin;
            let r = [com_w[0] - o[0], com_w[1] - o[1], com_w[2] - o[2]];
            jv[k] = vcross(&a, &r);
            jw[k] = a;
        }
        let r_ci = rpy_to_mat(l.com_rpy);
        let i_link = mat3_mul(&mat3_mul(&r_ci, &inertia_mat(l.inertia)), &mat3_t(&r_ci));
        let i_world = mat3_mul(&mat3_mul(&pose.r, &i_link), &mat3_t(&pose.r));
        out.push(LinkJac { name: l.name.clone(), mass: l.mass, com: com_w, jv, jw, i_world });
    }
    out
}

/// Full `7x7` mass matrix over `[q0..q3, base_x, base_y, base_yaw]`, matching
/// `arm_model.mass7`. The base link (platform) is excluded; its role is the
/// base translation/yaw coordinates (`x, y, ψ`).
pub fn mass7(model: &Model, q: &[f64], psi: f64) -> [[f64; 7]; 7] {
    let r_psi = rot_z(psi);
    let mut m7 = [[0.0f64; 7]; 7];
    for l in &link_jacobians(model, q) {
        if l.name == model.base_link {
            continue;
        }
        let rrel = mat3_vec(&r_psi, &l.com);
        let mut jvw = [[0.0f64; 7]; 3];
        let mut jww = [[0.0f64; 7]; 3];
        for k in 0..l.jv.len() {
            let rjv = mat3_vec(&r_psi, &l.jv[k]);
            let rjw = mat3_vec(&r_psi, &l.jw[k]);
            for i in 0..3 {
                jvw[i][k] = rjv[i];
                jww[i][k] = rjw[i];
            }
        }
        let c = vcross(&EZ, &rrel);
        for i in 0..3 {
            jvw[i][4] = EX[i];
            jvw[i][5] = EY[i];
            jvw[i][6] = c[i];
            jww[i][6] = EZ[i];
        }
        let i_tot = mat3_mul(&mat3_mul(&r_psi, &l.i_world), &mat3_t(&r_psi));
        for a in 0..7 {
            for b in 0..7 {
                let mut s = 0.0;
                for i in 0..3 {
                    s += l.mass * jvw[i][a] * jvw[i][b];
                }
                for i in 0..3 {
                    for j in 0..3 {
                        s += jww[i][a] * i_tot[i][j] * jww[j][b];
                    }
                }
                m7[a][b] += s;
            }
        }
    }
    m7
}

/// `(M4, bias, gravity)` for the arm joints given a base state, matching
/// `arm_model.joint_dynamics` (finite-difference Coriolis/centrifugal terms).
pub fn joint_dynamics(
    model: &Model,
    q: &[f64],
    qd: &[f64],
    bs: &BaseState,
) -> ([[f64; 4]; 4], [f64; 4], [f64; 4]) {
    let eps = 1e-6;
    let m7 = mass7(model, q, bs.psi);
    let mut dm = [[[0.0f64; 7]; 7]; 7];
    for i in 0..4 {
        let mut qp = q.to_vec();
        let mut qm = q.to_vec();
        qp[i] += eps;
        qm[i] -= eps;
        let mp = mass7(model, &qp, bs.psi);
        let mm = mass7(model, &qm, bs.psi);
        for j in 0..7 {
            for k in 0..7 {
                dm[i][j][k] = (mp[j][k] - mm[j][k]) / (2.0 * eps);
            }
        }
    }
    let mp = mass7(model, q, bs.psi + eps);
    let mm = mass7(model, q, bs.psi - eps);
    for j in 0..7 {
        for k in 0..7 {
            dm[6][j][k] = (mp[j][k] - mm[j][k]) / (2.0 * eps);
        }
    }

    let mut xd = [0.0f64; 7];
    for i in 0..4 {
        xd[i] = qd[i];
    }
    xd[4] = bs.v.0;
    xd[5] = bs.v.1;
    xd[6] = bs.psid;

    let mut h7 = [0.0f64; 7];
    for j in 0..7 {
        let mut a = 0.0;
        let mut b = 0.0;
        for i in 0..7 {
            for k in 0..7 {
                a += dm[i][j][k] * xd[i] * xd[k];
                b += dm[j][i][k] * xd[i] * xd[k];
            }
        }
        h7[j] = a - 0.5 * b;
    }

    let mut m4 = [[0.0f64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            m4[i][j] = m7[i][j];
        }
    }
    let base_acc = [bs.a.0, bs.a.1, bs.psidd];
    let mut bias = [0.0f64; 4];
    for i in 0..4 {
        let mut s = h7[i];
        for k in 0..3 {
            s += m7[i][4 + k] * base_acc[k];
        }
        bias[i] = s;
    }

    let g = gravity(model, q);
    let mut g4 = [0.0f64; 4];
    for i in 0..4 {
        g4[i] = g[i];
    }
    (m4, bias, g4)
}

/// Joint-space mass matrix `M(q)`, `n x n` (`n = model.arm_joints.len()`).
pub fn mass_matrix(model: &Model, q: &[f64]) -> Vec<Vec<f64>> {
    let n = model.arm_joints.len();
    let mut m = vec![vec![0.0f64; n]; n];
    for l in &link_jacobians(model, q) {
        for a in 0..n {
            for b in 0..n {
                let mut s = 0.0;
                for i in 0..3 {
                    s += l.mass * l.jv[a][i] * l.jv[b][i];
                }
                for i in 0..3 {
                    for j in 0..3 {
                        s += l.jw[a][i] * l.i_world[i][j] * l.jw[b][j];
                    }
                }
                m[a][b] += s;
            }
        }
    }
    m
}

/// Gravity generalised force `g(q)` (`n`), matching `arm_model.gravity`.
pub fn gravity(model: &Model, q: &[f64]) -> Vec<f64> {
    let n = model.arm_joints.len();
    let mut g = vec![0.0f64; n];
    for l in &link_jacobians(model, q) {
        for k in 0..n {
            g[k] += GRAV * l.mass * l.jv[k][2];
        }
    }
    g
}

#[cfg(test)]
mod tests {
    use super::*;

    const YAW_Z: &str = r#"{
      "name":"m","base_link":"base_link",
      "links":[
        {"name":"base_link","mass":0.0,"com":[0,0,0],"inertia":[0,0,0,0,0,0]},
        {"name":"l1","mass":2.0,"com":[1,0,0],"inertia":[0,0,0,0,0,0.5]}],
      "joints":[
        {"name":"j0","type":"revolute","parent":"base_link","child":"l1","origin_xyz":[0,0,0],"axis":[0,0,1]}],
      "arm_joints":["j0"],
      "base":{"type":"planar"}}"#;

    const PITCH_Y: &str = r#"{
      "name":"m","base_link":"base_link",
      "links":[
        {"name":"base_link","mass":0.0,"com":[0,0,0],"inertia":[0,0,0,0,0,0]},
        {"name":"l1","mass":2.0,"com":[1,0,0],"inertia":[0,0,0,0.5,0,0]}],
      "joints":[
        {"name":"j0","type":"revolute","parent":"base_link","child":"l1","origin_xyz":[0,0,0],"axis":[0,1,0]}],
      "arm_joints":["j0"],
      "base":{"type":"planar"}}"#;

    #[test]
    fn yaw_axis_mass_and_gravity() {
        let m = Model::from_str(YAW_Z).unwrap();
        let mm = mass_matrix(&m, &[0.0]);
        // m |r|^2 + Izz = 2*1 + 0.5
        assert!((mm[0][0] - 2.5).abs() < 1e-12, "M = {}", mm[0][0]);
        let g = gravity(&m, &[0.0]);
        assert!(g[0].abs() < 1e-12, "g = {}", g[0]);
    }

    #[test]
    fn pitch_axis_mass_and_gravity() {
        let m = Model::from_str(PITCH_Y).unwrap();
        let mm = mass_matrix(&m, &[0.0]);
        // m |a×r|^2 + Iyy = 2*1 + 0.5
        assert!((mm[0][0] - 2.5).abs() < 1e-12, "M = {}", mm[0][0]);
        let g = gravity(&m, &[0.0]);
        // Jv_z = -1  =>  g = 9.81 * 2 * (-1)
        assert!((g[0] + 19.62).abs() < 1e-12, "g = {}", g[0]);
    }

    #[test]
    fn mass7_arm_block_matches_mass_matrix() {
        // The `arm_model` identity: mass7(q, psi)[:4,:4] == mass_matrix(q),
        // independent of psi (verified here for the 1-joint samples).
        for src in [YAW_Z, PITCH_Y] {
            let m = Model::from_str(src).unwrap();
            let q = [0.3];
            let m1 = mass_matrix(&m, &q)[0][0];
            for psi in [0.0, 0.4, -1.1] {
                let m7 = mass7(&m, &q, psi);
                assert!((m7[0][0] - m1).abs() < 1e-12, "psi={} m7={} m={}", psi, m7[0][0], m1);
            }
        }
    }
}
