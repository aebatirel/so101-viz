//! Minimal 3D linear algebra (no external deps): vectors, rotation matrices,
//! and rigid poses. Row-major 3x3 matrices.

pub type Vec3 = [f64; 3];
/// Row-major 3x3 matrix: `m[row][col]`.
pub type Mat3 = [[f64; 3]; 3];

pub const EYE3: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

pub fn vadd(a: &Vec3, b: &Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn vsub(a: &Vec3, b: &Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn vscale(a: &Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub fn vdot(a: &Vec3, b: &Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn vcross(a: &Vec3, b: &Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn vnorm(a: &Vec3) -> f64 {
    vdot(a, a).sqrt()
}

pub fn mat3_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0;
            for k in 0..3 {
                s += a[i][k] * b[k][j];
            }
            c[i][j] = s;
        }
    }
    c
}

pub fn mat3_vec(a: &Mat3, v: &Vec3) -> Vec3 {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

pub fn mat3_t(a: &Mat3) -> Mat3 {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

pub fn rot_x(t: f64) -> Mat3 {
    let (c, s) = (t.cos(), t.sin());
    [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]
}

pub fn rot_y(t: f64) -> Mat3 {
    let (c, s) = (t.cos(), t.sin());
    [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
}

pub fn rot_z(t: f64) -> Mat3 {
    let (c, s) = (t.cos(), t.sin());
    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
}

/// URDF fixed-axis rpy: `Rz(y) * Ry(p) * Rx(r)`.
pub fn rpy_to_mat(rpy: [f64; 3]) -> Mat3 {
    mat3_mul(&mat3_mul(&rot_z(rpy[2]), &rot_y(rpy[1])), &rot_x(rpy[0]))
}

/// Rodrigues rotation about a (not necessarily unit) axis by `th`.
pub fn axis_angle(axis: &Vec3, th: f64) -> Mat3 {
    let n = vnorm(axis);
    if n < 1e-15 {
        return EYE3;
    }
    let u = [axis[0] / n, axis[1] / n, axis[2] / n];
    let (c, s) = (th.cos(), th.sin());
    let k = [[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]];
    let k2 = mat3_mul(&k, &k);
    let mut r = EYE3;
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = EYE3[i][j] + s * k[i][j] + (1.0 - c) * k2[i][j];
        }
    }
    r
}

#[derive(Clone, Copy, Debug)]
pub struct Pose {
    pub r: Mat3,
    pub p: Vec3,
}

impl Pose {
    pub fn identity() -> Pose {
        Pose { r: EYE3, p: [0.0, 0.0, 0.0] }
    }

    pub fn from_rt(r: Mat3, p: Vec3) -> Pose {
        Pose { r, p }
    }

    /// Rigid composition: `self` (parent) then `child`.
    pub fn compose(&self, child: &Pose) -> Pose {
        Pose {
            r: mat3_mul(&self.r, &child.r),
            p: vadd(&self.p, &mat3_vec(&self.r, &child.p)),
        }
    }

    pub fn transform(&self, v: &Vec3) -> Vec3 {
        vadd(&self.p, &mat3_vec(&self.r, v))
    }
}
