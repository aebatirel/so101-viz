//! Generic forward kinematics over the model tree (any serial/branched URDF,
//! any number of joints, revolute/prismatic/fixed).

use std::collections::HashMap;

use arm4r_model::{Joint, Model};

use crate::lin::{axis_angle, mat3_mul, mat3_vec, rpy_to_mat, vadd, vscale, Pose, Vec3};

fn joint_value(q: &HashMap<String, f64>, name: &str) -> f64 {
    *q.get(name).unwrap_or(&0.0)
}

pub fn origin_pose(j: &Joint) -> Pose {
    Pose::from_rt(rpy_to_mat(j.origin_rpy), j.origin_xyz)
}

/// World poses of all links for a joint-value map.
pub fn link_poses(model: &Model, q: &HashMap<String, f64>) -> HashMap<String, Pose> {
    let mut poses: HashMap<String, Pose> = HashMap::new();
    poses.insert(model.base_link.clone(), Pose::identity());
    let mut stack = vec![model.base_link.clone()];
    while let Some(parent) = stack.pop() {
        let pp = match poses.get(&parent) {
            Some(p) => *p,
            None => continue,
        };
        for j in &model.joints {
            if j.parent != parent {
                continue;
            }
            let mut cp = pp.compose(&origin_pose(j));
            let val = joint_value(q, &j.name);
            match j.jtype.as_str() {
                "revolute" | "continuous" => {
                    cp.r = mat3_mul(&cp.r, &axis_angle(&j.axis, val));
                }
                "prismatic" => {
                    cp.p = vadd(&cp.p, &mat3_vec(&cp.r, &vscale(&j.axis, val)));
                }
                _ => {}
            }
            poses.insert(j.child.clone(), cp);
            stack.push(j.child.clone());
        }
    }
    poses
}

/// Same, with joint values given in `model.arm_joints` order (other joints = 0).
pub fn link_poses_arm(model: &Model, qv: &[f64]) -> HashMap<String, Pose> {
    let mut q = HashMap::new();
    for (i, n) in model.arm_joints.iter().enumerate() {
        if i < qv.len() {
            q.insert(n.clone(), qv[i]);
        }
    }
    link_poses(model, &q)
}

/// World positions of every joint origin.
pub fn joint_origins_world(model: &Model, q: &HashMap<String, f64>) -> HashMap<String, Vec3> {
    let poses = link_poses(model, q);
    let mut out = HashMap::new();
    for j in &model.joints {
        if let Some(pp) = poses.get(&j.parent) {
            out.insert(j.name.clone(), pp.compose(&origin_pose(j)).p);
        }
    }
    out
}

pub fn tcp_pose(model: &Model, q: &HashMap<String, f64>) -> Option<Pose> {
    let poses = link_poses(model, q);
    model.tool.as_ref().and_then(|t| poses.get(t).copied())
}

pub fn tcp_pose_arm(model: &Model, qv: &[f64]) -> Option<Pose> {
    let mut q = HashMap::new();
    for (i, n) in model.arm_joints.iter().enumerate() {
        if i < qv.len() {
            q.insert(n.clone(), qv[i]);
        }
    }
    tcp_pose(model, &q)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lin::Vec3;
    use arm4r_model::Model;

    const PLANAR_2R: &str = r#"{
      "name":"m","base_link":"base_link","tool":"tcp",
      "links":[
        {"name":"base_link","mass":1.0,"com":[0,0,0],"com_rpy":[0,0,0],"inertia":[0,0,0,0,0,0],"parent_joint":null},
        {"name":"l1","mass":1.0,"com":[0,0,0],"com_rpy":[0,0,0],"inertia":[0,0,0,0,0,0],"parent_joint":"j0"},
        {"name":"l2","mass":1.0,"com":[0,0,0],"com_rpy":[0,0,0],"inertia":[0,0,0,0,0,0],"parent_joint":"j1"},
        {"name":"tcp","mass":0.0,"com":[0,0,0],"com_rpy":[0,0,0],"inertia":[0,0,0,0,0,0],"parent_joint":"jt"}],
      "joints":[
        {"name":"j0","type":"revolute","parent":"base_link","child":"l1","origin_xyz":[0,0,0],"origin_rpy":[0,0,0],"axis":[0,0,1],"limits":{},"dynamics":{}},
        {"name":"j1","type":"revolute","parent":"l1","child":"l2","origin_xyz":[1,0,0],"origin_rpy":[0,0,0],"axis":[0,0,1],"limits":{},"dynamics":{}},
        {"name":"jt","type":"fixed","parent":"l2","child":"tcp","origin_xyz":[1,0,0],"origin_rpy":[0,0,0],"axis":[0,0,1],"limits":{},"dynamics":{}}],
      "arm_joints":["j0","j1"],
      "base":{"type":"planar","dof":["x","y","yaw"],"origin":[0,0,0]}
    }"#;

    fn approx(a: Vec3, b: Vec3, tol: f64) -> bool {
        (0..3).all(|i| (a[i] - b[i]).abs() < tol)
    }

    #[test]
    fn fk_straight() {
        let m = Model::from_str(PLANAR_2R).unwrap();
        let p = tcp_pose_arm(&m, &[0.0, 0.0]).unwrap();
        assert!(approx(p.p, [2.0, 0.0, 0.0], 1e-12), "tcp = {:?}", p.p);
    }

    #[test]
    fn fk_quarter_turn() {
        let m = Model::from_str(PLANAR_2R).unwrap();
        let p = tcp_pose_arm(&m, &[std::f64::consts::FRAC_PI_2, 0.0]).unwrap();
        assert!(approx(p.p, [0.0, 2.0, 0.0], 1e-12), "tcp = {:?}", p.p);
    }
}
