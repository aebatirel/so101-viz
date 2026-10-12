//! Planner core for the arm solver.
//!
//! Currently: generic forward kinematics (`kin`), the signed-distance grid
//! (`grid`), FMM travel time (`fmm`), and arm rigid-body dynamics
//! (`dynamics`: mass matrix + gravity). Next: DS reference, dual-quaternion
//! potentials/barriers, `rho` time-dilation, bounded Fourier optimiser over
//! the model's joints.

pub mod dq;
pub mod dynamics;
pub mod fmm;
pub mod grid;
pub mod kin;
pub mod lin;
pub mod optim;
pub mod potential;
pub mod reference;
pub mod traj;

pub use dq::{arm_lengths, dq_log, fk_dq, task_jac};
pub use optim::{lbfgs, Bounds};
pub use potential::{barrier, bbox_for, potentials, scenario_sdf, scene_sdf, seg_seg_dist, Params, Terms};
pub use reference::{plan_reference, plan_reference_multi, Reference};
pub use traj::{assemble_plan, base_basis, ik, interp, objective, trap, value_and_grad, Ctx, Plan};
pub use dynamics::{gravity, joint_dynamics, mass_matrix, BaseState, GRAV};
pub use fmm::travel_time;
pub use grid::SdfGrid;
pub use kin::{joint_origins_world, link_poses, link_poses_arm, tcp_pose, tcp_pose_arm};
pub use lin::{Mat3, Pose, Vec3};
