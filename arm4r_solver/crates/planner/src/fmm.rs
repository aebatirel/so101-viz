//! Travel-time field to a goal, on the signed-distance grid.
//!
//! A Dijkstra wavefront with 26-neighbour Euclidean weights (a robust, simple
//! approximation of the Eikonal `|grad U| = 1`, which is what the FMM reference
//! needs). Blocked cells (`sdf <= margin`) are excluded; `INF` marks unreachable
//! cells.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::grid::SdfGrid;
use crate::lin::Vec3;

#[derive(Copy, Clone)]
struct Node {
    cost: f64,
    idx: usize,
}

impl PartialEq for Node {
    fn eq(&self, o: &Self) -> bool {
        self.cost == o.cost
    }
}
impl Eq for Node {}
impl PartialOrd for Node {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Node {
    /// Reverse ordering so `BinaryHeap` (a max-heap) pops the smallest cost.
    fn cmp(&self, o: &Self) -> Ordering {
        o.cost.total_cmp(&self.cost)
    }
}

fn clamp_cell(v: f64, n: usize) -> usize {
    if v < 0.0 {
        0
    } else if v >= (n - 1) as f64 {
        n - 1
    } else {
        v as usize
    }
}

/// Travel time (metres) from every cell to `goal` over free space.
pub fn travel_time(grid: &SdfGrid, goal: &Vec3, margin: f64) -> Vec<f64> {
    let (nx, ny, nz) = (grid.dims[0], grid.dims[1], grid.dims[2]);
    let total = nx * ny * nz;
    let idx = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
    let free = |t: usize| grid.sdf[t] > margin;

    let gi = clamp_cell((goal[0] - grid.min[0]) / grid.res, nx);
    let gj = clamp_cell((goal[1] - grid.min[1]) / grid.res, ny);
    let gk = clamp_cell((goal[2] - grid.min[2]) / grid.res, nz);
    let gidx = idx(gi, gj, gk);

    let mut dist = vec![f64::INFINITY; total];
    dist[gidx] = 0.0;
    let mut heap = BinaryHeap::new();
    heap.push(Node { cost: 0.0, idx: gidx });

    let mut offs: Vec<(isize, isize, isize, f64)> = Vec::with_capacity(26);
    for di in -1isize..=1 {
        for dj in -1isize..=1 {
            for dk in -1isize..=1 {
                if di == 0 && dj == 0 && dk == 0 {
                    continue;
                }
                let w = grid.res * ((di * di + dj * dj + dk * dk) as f64).sqrt();
                offs.push((di, dj, dk, w));
            }
        }
    }

    while let Some(Node { cost, idx: u }) = heap.pop() {
        if cost > dist[u] {
            continue;
        }
        let k = u % nz;
        let j = (u / nz) % ny;
        let i = u / (nz * ny);
        for &(di, dj, dk, w) in &offs {
            let (ni, nj, nk) = (i as isize + di, j as isize + dj, k as isize + dk);
            if ni < 0 || nj < 0 || nk < 0 || ni >= nx as isize || nj >= ny as isize || nk >= nz as isize {
                continue;
            }
            let v = idx(ni as usize, nj as usize, nk as usize);
            if !free(v) {
                continue;
            }
            let nd = cost + w;
            if nd < dist[v] {
                dist[v] = nd;
                heap.push(Node { cost: nd, idx: v });
            }
        }
    }
    dist
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn straight_line_travel_time() {
        // Empty box (no obstacles, no ground since z>=0): free everywhere.
        let g = SdfGrid::new(&[], ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]), 0.1);
        let dist = travel_time(&g, &[0.0, 0.0, 0.0], 0.05);
        let (nx, ny, nz) = (g.dims[0], g.dims[1], g.dims[2]);
        let at = |i: usize, j: usize, k: usize| dist[(i * ny + j) * nz + k];
        assert!((at(nx - 1, 0, 0) - 1.0).abs() < 1e-9, "u = {}", at(nx - 1, 0, 0));
        assert!(at(nx - 1, nz - 1, 0).is_finite());
    }

    #[test]
    fn blocked_cells_are_infinite() {
        // Single big obstacle fills the box centre; a far pocket stays finite,
        // a cell inside the obstacle is unreachable (INF).
        let g = SdfGrid::new(&[([0.5, 0.5, 0.5], 0.3)], ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]), 0.1);
        let dist = travel_time(&g, &[0.0, 0.0, 0.0], 0.05);
        let (ny, nz) = (g.dims[1], g.dims[2]);
        let center = dist[(5 * ny + 5) * nz + 5];
        assert!(center.is_infinite(), "center should be blocked, got {}", center);
    }
}
