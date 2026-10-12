//! DS reference field + rollout (`plan_offline.plan_reference`), using the
//! vendored FMM for exact travel times.
//!
//! Pipeline: SDF -> `skfmm.travel_time` (arm4r_fmm) -> gaussian smoothing ->
//! nearest-finite fill (EDT with indices) -> `np.gradient` -> DS rollout
//! (`f_ds` with CBF + `a_desired`).

use arm4r_model::Model;

use crate::grid::SdfGrid;
use crate::lin::Vec3;
use crate::potential::scene_sdf;

pub const RES: f64 = 0.05;
pub const M_SAFE: f64 = 0.07;
pub const SEED_R: f64 = 1.5 * RES;
pub const SMOOTH: f64 = 0.6;
pub const V_DS: f64 = 0.6;
pub const R_SLOW: f64 = 0.30;
pub const R_BLEND: f64 = 0.50;
pub const CART_W: f64 = 0.20;
pub const ALPHA_CBF: f64 = 5.0;
pub const R_ORI: f64 = 0.60;
pub const DT_REF: f64 = 0.01;
pub const T_DWELL: f64 = 0.75;

/// Symmetric-reflect index (scipy `mode='reflect'`, i.e. numpy `symmetric`).
fn reflect(mut i: isize, n: isize) -> usize {
    loop {
        if i < 0 {
            i = -1 - i;
        } else if i >= n {
            i = 2 * n - 1 - i;
        } else {
            return i as usize;
        }
    }
}

fn gaussian_axis(field: &mut [f64], dims: [usize; 3], axis: usize, kernel: &[f64], lw: usize) {
    let sizes = [dims[0], dims[1], dims[2]];
    let n = sizes[axis];
    let (ny, nz) = (dims[1], dims[2]);
    let idx = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
    let others: Vec<usize> = (0..3).filter(|&x| x != axis).collect();
    let mut line = vec![0.0; n];
    let mut out = vec![0.0; n];
    for u in 0..sizes[others[0]] {
        for w in 0..sizes[others[1]] {
            let mut c = [0usize; 3];
            c[others[0]] = u;
            c[others[1]] = w;
            for t in 0..n {
                c[axis] = t;
                line[t] = field[idx(c[0], c[1], c[2])];
            }
            for t in 0..n {
                let mut acc = 0.0;
                for (kk, &wt) in kernel.iter().enumerate() {
                    let off = kk as isize - lw as isize;
                    acc += wt * line[reflect(t as isize + off, n as isize)];
                }
                out[t] = acc;
            }
            for t in 0..n {
                c[axis] = t;
                field[idx(c[0], c[1], c[2])] = out[t];
            }
        }
    }
}

/// Separable gaussian filter (`scipy.ndimage.gaussian_filter`, truncate=4.0).
pub fn gaussian_filter3d(field: &[f64], dims: [usize; 3], sigma: f64) -> Vec<f64> {
    let lw = (4.0 * sigma + 0.5) as usize;
    let mut kernel = vec![0.0f64; 2 * lw + 1];
    let mut s = 0.0;
    for (i, off) in (-(lw as isize)..=(lw as isize)).enumerate() {
        let w = (-0.5 * (off as f64 / sigma).powi(2)).exp();
        kernel[i] = w;
        s += w;
    }
    for w in kernel.iter_mut() {
        *w /= s;
    }
    let mut out = field.to_vec();
    for axis in 0..3 {
        gaussian_axis(&mut out, dims, axis, &kernel, lw);
    }
    out
}

/// 1D squared-distance transform returning the source offset per position.
fn edt1d(f: &[f64]) -> (Vec<f64>, Vec<usize>) {
    let n = f.len();
    let mut d = vec![0.0f64; n];
    let mut src = vec![0usize; n];
    if n == 0 {
        return (d, src);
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
        while s <= z[k] {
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
        src[q] = v[k];
    }
    (d, src)
}

/// Nearest finite-feature index per cell (flat), `scipy distance_transform_edt`
/// with `return_indices=True` over `~fin`. Large finite sentinel used in place
/// of INF so the lower-envelope arithmetic stays finite (features are always
/// closer than the sentinel, so the result is exact).
pub fn edt_nearest(fin: &[bool], dims: [usize; 3]) -> Vec<usize> {
    let (nx, ny, nz) = (dims[0], dims[1], dims[2]);
    let n = nx * ny * nz;
    let idx = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
    let big = 1e18f64;
    let mut f = vec![big; n];
    let mut arg = vec![usize::MAX; n];
    for i in 0..n {
        if fin[i] {
            f[i] = 0.0;
            arg[i] = i;
        }
    }
    let sizes = [nx, ny, nz];
    for axis in 0..3 {
        let na = sizes[axis];
        let others: Vec<usize> = (0..3).filter(|&x| x != axis).collect();
        for u in 0..sizes[others[0]] {
            for w in 0..sizes[others[1]] {
                let mut c = [0usize; 3];
                c[others[0]] = u;
                c[others[1]] = w;
                let mut fl = vec![0.0f64; na];
                let mut al = vec![usize::MAX; na];
                for t in 0..na {
                    c[axis] = t;
                    let fi = idx(c[0], c[1], c[2]);
                    fl[t] = f[fi];
                    al[t] = arg[fi];
                }
                let (dl, sl) = edt1d(&fl);
                for t in 0..na {
                    c[axis] = t;
                    let fi = idx(c[0], c[1], c[2]);
                    f[fi] = dl[t];
                    arg[fi] = al[sl[t]];
                }
            }
        }
    }
    arg
}

/// `np.gradient(field, h)` with `edge_order=1`.
pub fn gradient3d(field: &[f64], dims: [usize; 3], h: f64) -> Vec<[f64; 3]> {
    let (nx, ny, nz) = (dims[0], dims[1], dims[2]);
    let n = nx * ny * nz;
    let idx = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
    let mut out = vec![[0.0f64; 3]; n];
    let sizes = [nx, ny, nz];
    for axis in 0..3 {
        let na = sizes[axis];
        let others: Vec<usize> = (0..3).filter(|&x| x != axis).collect();
        for u in 0..sizes[others[0]] {
            for w in 0..sizes[others[1]] {
                let mut c = [0usize; 3];
                c[others[0]] = u;
                c[others[1]] = w;
                let mut line = vec![0.0f64; na];
                for t in 0..na {
                    c[axis] = t;
                    line[t] = field[idx(c[0], c[1], c[2])];
                }
                for t in 0..na {
                    let g = if t == 0 {
                        (line[1] - line[0]) / h
                    } else if t == na - 1 {
                        (line[na - 1] - line[na - 2]) / h
                    } else {
                        (line[t + 1] - line[t - 1]) / (2.0 * h)
                    };
                    c[axis] = t;
                    out[idx(c[0], c[1], c[2])][axis] = g;
                }
            }
        }
    }
    out
}

pub struct Reference {
    pub x_ref: Vec<Vec3>,
    pub phi_ref: Vec<f64>,
}

/// Full `plan_reference` for a scenario (obstacles as spheres).
pub fn plan_reference(
    model: &Model,
    obstacles: &[(Vec3, f64)],
    walls: &[[f64; 4]],
    start: &Vec3,
    goal: &Vec3,
) -> Reference {
    let sdf: SdfGrid = scene_sdf(obstacles, walls);
    let (nx, ny, nz) = (sdf.dims[0], sdf.dims[1], sdf.dims[2]);
    let n = nx * ny * nz;
    let idx = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;

    let coords = |axis: usize, m: usize| -> Vec<f64> {
        let mut v = vec![0.0f64; m];
        let mut c = sdf.min[axis];
        for x in v.iter_mut() {
            *x = c;
            c += RES;
        }
        v
    };
    let (xs, ys, zs) = (coords(0, nx), coords(1, ny), coords(2, nz));

    let mut phi0 = vec![0.0f64; n];
    let mut mask = vec![false; n];
    let mut free = vec![false; n];
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let t = idx(i, j, k);
                let dg = ((xs[i] - goal[0]).powi(2)
                    + (ys[j] - goal[1]).powi(2)
                    + (zs[k] - goal[2]).powi(2))
                .sqrt();
                phi0[t] = dg - SEED_R;
                free[t] = sdf.sdf[t] > M_SAFE;
                mask[t] = !free[t];
            }
        }
    }

    let tt = arm4r_fmm::travel_time(&phi0, &mask, &[nx, ny, nz], &[RES, RES, RES], 2)
        .expect("fmm solve");
    let mut uraw = vec![f64::INFINITY; n];
    for t in 0..n {
        if free[t] {
            uraw[t] = tt.u[t];
        }
    }
    let mut fin = vec![false; n];
    let mut u0 = vec![0.0f64; n];
    for t in 0..n {
        fin[t] = uraw[t].is_finite();
        if fin[t] {
            u0[t] = uraw[t].max(0.0);
        }
    }
    let gs = gaussian_filter3d(&u0, [nx, ny, nz], SMOOTH);
    let finf: Vec<f64> = fin.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
    let gf = gaussian_filter3d(&finf, [nx, ny, nz], SMOOTH);
    let us: Vec<f64> = (0..n).map(|t| gs[t] / gf[t].max(1e-9)).collect();
    let nearest = edt_nearest(&fin, [nx, ny, nz]);
    let uf: Vec<f64> = (0..n)
        .map(|t| if nearest[t] == usize::MAX { us[t] } else { us[nearest[t]] })
        .collect();
    let grad = gradient3d(&uf, [nx, ny, nz], RES);
    let gufx: Vec<f64> = grad.iter().map(|g| g[0]).collect();
    let gufy: Vec<f64> = grad.iter().map(|g| g[1]).collect();
    let gufz: Vec<f64> = grad.iter().map(|g| g[2]).collect();

    let base = model.base.origin;
    let phi_goal = (-17.0f64).to_radians();
    let psi_g = (goal[1] - base[1]).atan2(goal[0] - base[0]);
    let a_goal = [phi_goal.cos() * psi_g.cos(), phi_goal.cos() * psi_g.sin(), phi_goal.sin()];

    let f_ds = |x: &Vec3| -> (Vec3, Vec3) {
        let g = [sdf.interp(&gufx, x), sdf.interp(&gufy, x), sdf.interp(&gufz, x)];
        let gn = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
        let d = [goal[0] - x[0], goal[1] - x[1], goal[2] - x[2]];
        let dg = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let mut dirn = if gn > 1e-3 {
            [-g[0] / gn, -g[1] / gn, -g[2] / gn]
        } else {
            [d[0] / (dg + 1e-9), d[1] / (dg + 1e-9), d[2] / (dg + 1e-9)]
        };
        let mut w = CART_W * (1.0 - dg / R_BLEND).max(0.0);
        let r_s = 2.0 * SEED_R;
        if dg < r_s {
            w = w.max((1.0 - dg / r_s).powi(2));
        }
        if w > 0.0 {
            for k in 0..3 {
                dirn[k] = (1.0 - w) * dirn[k] + w * d[k] / dg.max(1e-9);
            }
        }
        let sc = V_DS * (dg / R_SLOW).min(1.0);
        let mut v = [sc * dirn[0], sc * dirn[1], sc * dirn[2]];
        // control-barrier function correction
        let b = sdf.sample(x) - M_SAFE;
        let mut gb = [0.0f64; 3];
        for k in 0..3 {
            let mut xp = *x;
            let mut xm = *x;
            xp[k] += RES;
            xm[k] -= RES;
            gb[k] = (sdf.sample(&xp) - sdf.sample(&xm)) / (2.0 * RES);
        }
        let gbn2 = gb[0] * gb[0] + gb[1] * gb[1] + gb[2] * gb[2];
        if gbn2.sqrt() > 1e-6 {
            let viol = -(gb[0] * v[0] + gb[1] * v[1] + gb[2] * v[2] + ALPHA_CBF * b);
            if viol > 0.0 {
                let den = gbn2.max(1e-9);
                for k in 0..3 {
                    v[k] += viol / den * gb[k];
                }
            }
        }
        (v, dirn)
    };

    let a_desired = |x: &Vec3, dirn: &Vec3| -> Vec3 {
        let dg = ((goal[0] - x[0]).powi(2) + (goal[1] - x[1]).powi(2) + (goal[2] - x[2]).powi(2)).sqrt();
        let u = (dg / R_ORI).clamp(0.0, 1.0);
        let s = u * u * (3.0 - 2.0 * u);
        let dn = (dirn[0] * dirn[0] + dirn[1] * dirn[1] + dirn[2] * dirn[2]).sqrt().max(1e-9);
        let a = [
            s * dirn[0] / dn + (1.0 - s) * a_goal[0],
            s * dirn[1] / dn + (1.0 - s) * a_goal[1],
            s * dirn[2] / dn + (1.0 - s) * a_goal[2],
        ];
        let an = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-9);
        [a[0] / an, a[1] / an, a[2] / an]
    };

    let mut x = *start;
    let mut xs = vec![x];
    let mut ds: Vec<Vec3> = Vec::new();
    let cap = (30.0 / DT_REF) as usize;
    for _ in 0..cap {
        let (v, dirn) = f_ds(&x);
        ds.push(dirn);
        for k in 0..3 {
            x[k] += DT_REF * v[k];
        }
        xs.push(x);
        let dg = ((x[0] - goal[0]).powi(2) + (x[1] - goal[1]).powi(2) + (x[2] - goal[2]).powi(2)).sqrt();
        if dg < 0.01 {
            break;
        }
    }
    ds.push(f_ds(&x).1);
    let phi_ref: Vec<f64> = xs
        .iter()
        .zip(ds.iter())
        .map(|(p, d)| a_desired(p, d)[2].clamp(-1.0, 1.0).asin())
        .collect();

    Reference { x_ref: xs, phi_ref }
}

/// Two-phase DS reference: start -> targets[0] (dwell) -> targets[1] (dwell),
/// matching `plan_offline.plan_reference_multi`.
pub fn plan_reference_multi(
    model: &Model,
    obstacles: &[(Vec3, f64)],
    walls: &[[f64; 4]],
    start: &Vec3,
    targets: &[Vec3],
) -> Reference {
    let a = plan_reference(model, obstacles, walls, start, &targets[0]);
    let b = plan_reference(model, obstacles, walls, &targets[0], &targets[1]);
    let n_dwell = ((T_DWELL / DT_REF).round() as usize).max(1);
    let mut x_ref = a.x_ref.clone();
    let mut phi_ref = a.phi_ref.clone();
    let (la, lfa) = (*a.x_ref.last().unwrap(), *a.phi_ref.last().unwrap());
    for _ in 0..n_dwell {
        x_ref.push(la);
        phi_ref.push(lfa);
    }
    x_ref.extend(b.x_ref.iter().cloned());
    phi_ref.extend(b.phi_ref.iter().cloned());
    let (lb, lfb) = (*b.x_ref.last().unwrap(), *b.phi_ref.last().unwrap());
    for _ in 0..n_dwell {
        x_ref.push(lb);
        phi_ref.push(lfb);
    }
    Reference { x_ref, phi_ref }
}
