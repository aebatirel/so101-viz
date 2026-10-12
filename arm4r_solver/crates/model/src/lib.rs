//! Mechanical dynamic model for the 4R arm on a planar base.
//!
//! This crate deserializes the `model.json` produced by the Python side
//! (extracted from the URDF that also drives Gazebo), so the solver and the
//! simulator share one model definition.
//!
//! Schema (see `arm4r_gazebo/urdf_tools.py::URDF.to_model`):
//! ```json
//! { "name", "base_link", "tool",
//!   "links":[{"name","mass","com":[3],"com_rpy":[3],"inertia":[6],"parent_joint"}],
//!   "joints":[{"name","type","parent","child","origin_xyz":[3],"origin_rpy":[3],
//!              "axis":[3],"limits":{"lower","upper","effort","velocity"},
//!              "dynamics":{"damping","friction"}}],
//!   "arm_joints":[4], "base":{"type","dof":[3],"origin":[3]} }
//! ```

use std::path::Path;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Link {
    pub name: String,
    pub mass: f64,
    pub com: [f64; 3],
    #[serde(default)]
    pub com_rpy: [f64; 3],
    /// [ixx, ixy, ixz, iyy, iyz, izz]
    pub inertia: [f64; 6],
    #[serde(default)]
    pub parent_joint: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Limits {
    #[serde(default)]
    pub lower: Option<f64>,
    #[serde(default)]
    pub upper: Option<f64>,
    #[serde(default)]
    pub effort: Option<f64>,
    #[serde(default)]
    pub velocity: Option<f64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct JointDynamics {
    #[serde(default)]
    pub damping: f64,
    #[serde(default)]
    pub friction: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Joint {
    pub name: String,
    #[serde(rename = "type")]
    pub jtype: String,
    pub parent: String,
    pub child: String,
    pub origin_xyz: [f64; 3],
    #[serde(default)]
    pub origin_rpy: [f64; 3],
    pub axis: [f64; 3],
    #[serde(default)]
    pub limits: Limits,
    #[serde(default)]
    pub dynamics: JointDynamics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BaseSpec {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub dof: Vec<String>,
    #[serde(default)]
    pub origin: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Model {
    pub name: String,
    pub base_link: String,
    #[serde(default)]
    pub tool: Option<String>,
    pub links: Vec<Link>,
    pub joints: Vec<Joint>,
    #[serde(default)]
    pub arm_joints: Vec<String>,
    pub base: BaseSpec,
}

impl Model {
    pub fn from_str(s: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(s)
    }

    pub fn from_path<P: AsRef<Path>>(path: P) -> Result<Self, Box<dyn std::error::Error>> {
        let text = std::fs::read_to_string(path)?;
        Ok(Self::from_str(&text)?)
    }

    pub fn joint(&self, name: &str) -> Option<&Joint> {
        self.joints.iter().find(|j| j.name == name)
    }

    pub fn link(&self, name: &str) -> Option<&Link> {
        self.links.iter().find(|l| l.name == name)
    }

    /// Effort limits for the arm joints, in `arm_joints` order.
    pub fn arm_tau_max(&self) -> Vec<f64> {
        self.arm_joints
            .iter()
            .map(|n| self.joint(n).and_then(|j| j.limits.effort).unwrap_or(0.0))
            .collect()
    }

    /// Joint-limit positions for the arm joints: (lower, upper) in order.
    pub fn arm_position_limits(&self) -> Vec<(f64, f64)> {
        self.arm_joints
            .iter()
            .map(|n| {
                let j = self.joint(n);
                (
                    j.and_then(|j| j.limits.lower).unwrap_or(f64::NAN),
                    j.and_then(|j| j.limits.upper).unwrap_or(f64::NAN),
                )
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"{
      "name":"arm4r","base_link":"base_link","tool":"tcp",
      "links":[{"name":"base_link","mass":2000.0,"com":[0,0,0.05],"com_rpy":[0,0,0],
                "inertia":[1000,0,0,1000,0,20000],"parent_joint":null}],
      "joints":[{"name":"j0_yaw","type":"revolute","parent":"base_link","child":"pedestal",
                 "origin_xyz":[0,0,0],"origin_rpy":[0,0,0],"axis":[0,0,1],
                 "limits":{"lower":-2.967,"upper":2.967,"effort":150.0,"velocity":3.0},
                 "dynamics":{"damping":2.0,"friction":0.0}}],
      "arm_joints":["j0_yaw"],
      "base":{"type":"planar","dof":["x","y","yaw"],"origin":[-1.5,-0.45,0.0]}
    }"#;

    #[test]
    fn parses_sample() {
        let m = Model::from_str(SAMPLE).expect("parse");
        assert_eq!(m.name, "arm4r");
        assert_eq!(m.base_link, "base_link");
        assert_eq!(m.arm_joints.len(), 1);
        assert_eq!(m.joint("j0_yaw").unwrap().axis, [0.0, 0.0, 1.0]);
        assert_eq!(m.arm_tau_max(), vec![150.0]);
        let (lo, hi) = m.arm_position_limits()[0];
        assert!((lo + 2.967).abs() < 1e-9 && (hi - 2.967).abs() < 1e-9);
        assert_eq!(m.base.dof, vec!["x".to_string(), "y".to_string(), "yaw".to_string()]);
    }
}
