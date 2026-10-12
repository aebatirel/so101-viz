//! Bounded L-BFGS (memory 10) with projected gradient, for the planner's
//! Fourier coefficients. Not a bit-for-bit port of scipy's L-BFGS-B, but it
//! minimises the same objective/gradient on the same box.

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub struct Bounds {
    pub lo: Vec<f64>,
    pub hi: Vec<f64>,
}

/// `minimize(f, x0, jac=True, method="L-BFGS-B")`-style bounded minimisation.
/// `f(x) -> (value, gradient)`. Returns `(x, f, iters)`.
pub fn lbfgs<F>(x0: &[f64], b: &Bounds, maxiter: usize, ftol: f64, mut f: F) -> (Vec<f64>, f64, usize)
where
    F: FnMut(&[f64]) -> (f64, Vec<f64>),
{
    let n = x0.len();
    let m = 10usize;
    let mut x = x0.to_vec();
    let (mut fx, mut g) = f(&x);
    let mut s_h: Vec<Vec<f64>> = Vec::new();
    let mut y_h: Vec<Vec<f64>> = Vec::new();
    let mut rho: Vec<f64> = Vec::new();
    let mut iters = 0usize;

    for it in 0..maxiter {
        iters = it + 1;
        let k = s_h.len();
        // two-loop recursion
        let mut q = g.clone();
        let mut alpha = vec![0.0f64; k];
        for i in (0..k).rev() {
            let a = rho[i] * dot(&s_h[i], &q);
            alpha[i] = a;
            for j in 0..n {
                q[j] -= a * y_h[i][j];
            }
        }
        let gamma = if k > 0 {
            let sy = dot(&s_h[k - 1], &y_h[k - 1]);
            let yy = dot(&y_h[k - 1], &y_h[k - 1]);
            if yy > 0.0 {
                sy / yy
            } else {
                1.0
            }
        } else {
            1.0
        };
        let mut r: Vec<f64> = q.iter().map(|v| gamma * v).collect();
        for i in 0..k {
            let bta = rho[i] * dot(&y_h[i], &r);
            for j in 0..n {
                r[j] += s_h[i][j] * (alpha[i] - bta);
            }
        }
        let mut d: Vec<f64> = r.iter().map(|v| -v).collect();

        let project = |d: &mut Vec<f64>, x: &[f64]| {
            for j in 0..n {
                if (x[j] <= b.lo[j] && d[j] < 0.0) || (x[j] >= b.hi[j] && d[j] > 0.0) {
                    d[j] = 0.0;
                }
            }
        };
        project(&mut d, &x);
        if dot(&g, &d) >= 0.0 {
            // fall back to projected steepest descent
            for j in 0..n {
                d[j] = -g[j];
            }
            project(&mut d, &x);
            if dot(&g, &d) >= 0.0 {
                break; // at a constrained optimum
            }
        }
        let gd = dot(&g, &d);

        // Armijo backtracking with box projection
        let mut a = 1.0;
        let mut xn = x.clone();
        let (mut fn_, mut gn);
        loop {
            for j in 0..n {
                xn[j] = (x[j] + a * d[j]).clamp(b.lo[j], b.hi[j]);
            }
            let (fv, gv) = f(&xn);
            fn_ = fv;
            gn = gv;
            if fn_ <= fx + 1e-4 * a * gd {
                break;
            }
            a *= 0.5;
            if a < 1e-12 {
                break;
            }
        }

        let mut s = vec![0.0f64; n];
        let mut y = vec![0.0f64; n];
        for j in 0..n {
            s[j] = xn[j] - x[j];
            y[j] = gn[j] - g[j];
        }
        let sy = dot(&s, &y);
        if sy > 1e-12 {
            if s_h.len() == m {
                s_h.remove(0);
                y_h.remove(0);
                rho.remove(0);
            }
            s_h.push(s);
            y_h.push(y);
            rho.push(1.0 / sy);
        }

        let df = (fx - fn_).abs();
        x = xn;
        fx = fn_;
        g = gn;
        if df <= ftol * fx.abs().max(1.0) {
            break;
        }
    }
    (x, fx, iters)
}
