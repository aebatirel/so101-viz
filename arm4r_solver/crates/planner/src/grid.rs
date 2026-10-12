//! Signed-distance voxel grid + Euclidean distance transform (separable
//! Felzenszwalb), for sphere obstacles. Configuration-agnostic.

use crate::lin::Vec3;

/// A signed-distance grid over a box: negative inside obstacles, positive
/// outside, values in metres.
pub struct SdfGrid {
    pub res: f64,
    pub min: Vec3,
    pub dims: [usize; 3],
    pub sdf: Vec<f64>,
}

fn edt_1d(f: &[f64]) -> Vec<f64> {
    let n = f.len();
    let mut d = vec![0.0; n];
    if n == 0 {
        return d;
    }
    let mut v = vec![0usize; n];
    let mut z = vec![0.0f64; n + 1];
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;
    for q in 1..n {
        let mut s = ((f[q] + (q * q) as f64) - (f[v[k]] + (v[k] * v[k]) as f64))
            / (2.0 * (q as f64 - v[k] as f64));
        while s <= z[k] && k > 0 {
            k -= 1;
            s = ((f[q] + (q * q) as f64) - (f[v[k]] + (v[k] * v[k]) as f64))
                / (2.0 * (q as f64 - v[k] as f64));
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }
    k = 0;
    for q in 0..n {
        while z[k + 1] < q as f64 {
            k += 1;
        }
        let dq = q as f64 - v[k] as f64;
        d[q] = dq * dq + f[v[k]];
    }
    d
}

fn edt_along(d_in: &[f64], dims: [usize; 3], axis: usize) -> Vec<f64> {
    let s = [dims[1] * dims[2], dims[2], 1usize];
    let n = dims[axis];
    let mut out = vec![0.0; d_in.len()];
    let others: Vec<usize> = (0..3).filter(|&a| a != axis).collect();
    let (a1, a2) = (others[0], others[1]);
    let mut line = vec![0.0; n];
    for u1 in 0..dims[a1] {
        for u2 in 0..dims[a2] {
            let base = u1 * s[a1] + u2 * s[a2];
            for t in 0..n {
                line[t] = d_in[base + t * s[axis]];
            }
            let r = edt_1d(&line);
            for t in 0..n {
                out[base + t * s[axis]] = r[t];
            }
        }
    }
    out
}

fn edt3d(init: &[f64], dims: [usize; 3]) -> Vec<f64> {
    let mut d = init.to_vec();
    for axis in 0..3 {
        d = edt_along(&d, dims, axis);
    }
    d
}

impl SdfGrid {
    pub fn new(obstacles: &[(Vec3, f64)], bbox: (Vec3, Vec3), res: f64) -> SdfGrid {
        Self::build(obstacles, &[], bbox, res)
    }

    /// Like `new` but also marks XY wall rectangles `[x0,y0,x1,y1]` as occupied
    /// at every z (full-height walls, e.g. Moving AI room-map scenes).
    pub fn new_with_walls(
        obstacles: &[(Vec3, f64)],
        walls: &[[f64; 4]],
        bbox: (Vec3, Vec3),
        res: f64,
    ) -> SdfGrid {
        Self::build(obstacles, walls, bbox, res)
    }

    fn build(obstacles: &[(Vec3, f64)], walls: &[[f64; 4]], bbox: (Vec3, Vec3), res: f64) -> SdfGrid {
        let (lo, hi) = bbox;
        // Match numpy `arange(lo, hi + 1e-9, res)` length: ceil((hi-lo+1e-9)/res).
        let n = |a: f64, b: f64| (((b - a) + 1e-9) / res).ceil().max(2.0) as usize;
        let dims = [n(lo[0], hi[0]), n(lo[1], hi[1]), n(lo[2], hi[2])];
        let (nx, ny, nz) = (dims[0], dims[1], dims[2]);
        let idx = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
        let total = nx * ny * nz;
        // numpy `arange` accumulates `start += step` for floats, so the exact
        // node values (and the z<0 ground test near z=0) differ from `lo + i*res`.
        let coords = |a: f64, m: usize| {
            let mut v = vec![0.0f64; m];
            let mut c = a;
            for x in v.iter_mut() {
                *x = c;
                c += res;
            }
            v
        };
        let (xs, ys, zs) = (coords(lo[0], nx), coords(lo[1], ny), coords(lo[2], nz));
        let mut occ = vec![false; total];
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    let x = xs[i];
                    let y = ys[j];
                    let z = zs[k];
                    let mut o = z < 0.0;
                    for (c, r) in obstacles {
                        let d2 = (x - c[0]).powi(2) + (y - c[1]).powi(2) + (z - c[2]).powi(2);
                        if d2 < r * r {
                            o = true;
                            break;
                        }
                    }
                    if !o {
                        for w in walls {
                            if x >= w[0] && x <= w[2] && y >= w[1] && y <= w[3] {
                                o = true;
                                break;
                            }
                        }
                    }
                    occ[idx(i, j, k)] = o;
                }
            }
        }
        let inf = 1e18f64;
        let mut d_occ = vec![inf; total]; // sources = occupied
        let mut d_free = vec![inf; total]; // sources = free
        for t in 0..total {
            if occ[t] {
                d_occ[t] = 0.0;
            } else {
                d_free[t] = 0.0;
            }
        }
        let e_occ = edt3d(&d_occ, dims);
        let e_free = edt3d(&d_free, dims);
        let sdf = (0..total)
            .map(|t| (e_occ[t].sqrt() - e_free[t].sqrt()) * res)
            .collect();
        SdfGrid { res, min: lo, dims, sdf }
    }

    /// Trilinear sample of the signed distance at a world point.
    pub fn sample(&self, p: &Vec3) -> f64 {
        self.interp(&self.sdf, p)
    }

    /// Trilinear interpolation of an arbitrary per-cell field at a world point
    /// (matches `plan_offline.SDFGrid.interp`).
    pub fn interp(&self, field: &[f64], p: &Vec3) -> f64 {
        let d = self.dims;
        let ny = d[1];
        let nz = d[2];
        let idx = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
        let mut i0 = [0usize; 3];
        let mut a = [0.0f64; 3];
        for c in 0..3 {
            let fc = (p[c] - self.min[c]) / self.res;
            let icl = fc.floor().max(0.0).min((d[c] - 2) as f64);
            i0[c] = icl as usize;
            a[c] = (fc - icl).max(0.0).min(1.0);
        }
        let (i, j, k) = (i0[0], i0[1], i0[2]);
        let (x, y, z) = (a[0], a[1], a[2]);
        let s = field;
        let c000 = s[idx(i, j, k)];
        let c100 = s[idx(i + 1, j, k)];
        let c010 = s[idx(i, j + 1, k)];
        let c110 = s[idx(i + 1, j + 1, k)];
        let c001 = s[idx(i, j, k + 1)];
        let c101 = s[idx(i + 1, j, k + 1)];
        let c011 = s[idx(i, j + 1, k + 1)];
        let c111 = s[idx(i + 1, j + 1, k + 1)];
        let c00 = c000 * (1.0 - x) + c100 * x;
        let c10 = c010 * (1.0 - x) + c110 * x;
        let c01 = c001 * (1.0 - x) + c101 * x;
        let c11 = c011 * (1.0 - x) + c111 * x;
        let c0 = c00 * (1.0 - y) + c10 * y;
        let c1 = c01 * (1.0 - y) + c11 * y;
        c0 * (1.0 - z) + c1 * z
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_sign_and_magnitude() {
        // Box lifted off the ground (z>=0) so z<0 (ground) does not dominate.
        let g = SdfGrid::new(&[([0.0, 0.0, 1.0], 0.5)],
                             ([-1.0, -1.0, 0.0], [1.0, 1.0, 2.0]), 0.1);
        let c = g.sample(&[0.0, 0.0, 1.0]);
        assert!(c < -0.3, "center sdf = {}", c);
        let o = g.sample(&[0.9, 0.0, 1.0]);
        assert!(o > 0.2, "outside sdf = {}", o);
    }
}
