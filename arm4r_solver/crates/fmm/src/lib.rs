//! Exact FFI to scikit-fmm's Fast Marching Method.
//!
//! The C++ core (`heap`, `base_marcher`, `distance_marcher`,
//! `travel_time_marcher`) is vendored verbatim under `arm4r_solver/vendor/skfmm`
//! at the version installed by the Python side (scikit-fmm 2025.06.23, BSD-3),
//! and wrapped by `shim.cpp` with a small C ABI. This gives byte-for-byte
//! parity with `skfmm.travel_time(phi, speed=1, dx=..., order=2)`.

use std::os::raw::c_int;

extern "C" {
    fn arm4r_travel_time(
        phi: *mut f64,
        flag: *mut i64,
        speed: *mut f64,
        distance: *mut f64,
        ndim: c_int,
        shape: *const c_int,
        dx: *const f64,
        order: c_int,
    ) -> c_int;
}

/// Travel-time solution.
pub struct TravelTime {
    /// Travel time per cell (row-major over `shape`); masked/unreached cells are `f64::INFINITY`.
    pub u: Vec<f64>,
    /// Number of cells that stayed masked or unreached.
    pub masked: usize,
}

/// `skfmm.travel_time(phi, speed=1, dx=dx, order=order, periodic=False)`.
///
/// `phi` is the initial condition; `mask[i]` excludes cell `i` from the solve
/// (scikit-fmm's `Mask` flag). `shape` is C-order; `dx` is per-dimension.
pub fn travel_time(
    phi: &[f64],
    mask: &[bool],
    shape: &[usize],
    dx: &[f64],
    order: i32,
) -> Result<TravelTime, String> {
    let n: usize = shape.iter().product();
    if phi.len() != n || mask.len() != n {
        return Err(format!("size mismatch: {n} cells, phi {}, mask {}", phi.len(), mask.len()));
    }
    if dx.len() != shape.len() {
        return Err(format!("dx len {} != ndim {}", dx.len(), shape.len()));
    }
    let mut phi_v = phi.to_vec();
    let mut flag: Vec<i64> = mask.iter().map(|&m| if m { 3 } else { 0 }).collect();
    let mut speed = vec![1.0f64; n];
    let mut dist = vec![0.0f64; n];
    let sh: Vec<c_int> = shape.iter().map(|&s| s as c_int).collect();
    let code = unsafe {
        arm4r_travel_time(
            phi_v.as_mut_ptr(),
            flag.as_mut_ptr(),
            speed.as_mut_ptr(),
            dist.as_mut_ptr(),
            shape.len() as c_int,
            sh.as_ptr(),
            dx.as_ptr(),
            order,
        )
    };
    if code != 0 {
        return Err(format!("fmm error code {code}"));
    }
    let mut masked = 0usize;
    for v in dist.iter_mut() {
        if *v == f64::MAX {
            *v = f64::INFINITY;
            masked += 1;
        }
    }
    Ok(TravelTime { u: dist, masked })
}
