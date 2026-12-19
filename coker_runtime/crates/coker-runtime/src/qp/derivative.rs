use crate::RuntimeError;
const ACTIVE_UPPER_BOUND_BIT: usize = 1usize << (usize::BITS - 1);
#[derive(Debug)]
#[allow(dead_code)]
pub(crate) struct ActiveSetQp<'a> {
    pub n: usize,
    pub equality_count: usize,
    pub mi: usize,
    pub p_indptr: &'a [u32],
    pub p_indices: &'a [u32],
    pub p: &'a [f32],
    pub q: &'a [f32],
    pub e_indptr: &'a [u32],
    pub e_indices: &'a [u32],
    pub e: &'a [f32],
    pub g_indptr: &'a [u32],
    pub g_indices: &'a [u32],
    pub g: &'a [f32],
    pub x: &'a [f32],
    pub y: &'a [f32],
    pub d: &'a [f32],
    pub h: &'a [f32],
    pub active_tolerance: f32,
    pub pivot_tolerance: f32,
}
#[allow(dead_code)]
pub(crate) struct QpJvpDirection<'a> {
    pub dp: &'a [f32],
    pub dq: &'a [f32],
    pub de: &'a [f32],
    pub dg: &'a [f32],
    pub dd: &'a [f32],
    pub dh: &'a [f32],
    pub dr: f32,
}
pub(crate) struct QpJvpOutput<'a> {
    pub dx: &'a mut [f32],
    pub dobj: &'a mut f32,
}
pub(crate) struct QpVjpCotangent<'a> {
    pub objective: f32,
    pub x: &'a [f32],
}
pub(crate) struct QpParameterCotangent<'a> {
    pub p: &'a mut [f32],
    pub q: &'a mut [f32],
    pub e: &'a mut [f32],
    pub g: &'a mut [f32],
    pub d: &'a mut [f32],
    pub h: &'a mut [f32],
    pub r: &'a mut f32,
}
#[allow(dead_code)]
pub(crate) struct QpDerivativeScratch<'a> {
    pub kkt: &'a mut [f32],
    pub rhs: &'a mut [f32],
    pub active_rows: &'a mut [usize],
    pub active_index: &'a mut [usize],
    pub ax: &'a mut [f32],
    pub px: &'a mut [f32],
}
fn matvec(i: &[u32], r: &[u32], v: &[f32], x: &[f32], o: &mut [f32]) {
    o.fill(0.0);
    for c in 0..x.len() {
        for z in i[c] as usize..i[c + 1] as usize {
            o[r[z] as usize] += v[z] * x[c]
        }
    }
}
fn solve(a: &mut [f32], b: &mut [f32], n: usize, t: f32) -> Result<(), RuntimeError> {
    for k in 0..n {
        let mut q = k;
        for r in k + 1..n {
            if a[r * n + k].abs() > a[q * n + k].abs() {
                q = r
            }
        }
        if a[q * n + k].abs() <= t {
            return Err(RuntimeError::QpSolver("singular active-set KKT"));
        }
        if q != k {
            for c in k..n {
                a.swap(k * n + c, q * n + c)
            }
            b.swap(k, q)
        }
        for r in k + 1..n {
            let f = a[r * n + k] / a[k * n + k];
            for c in k + 1..n {
                a[r * n + c] -= f * a[k * n + c]
            }
            b[r] -= f * b[k]
        }
    }
    for i in (0..n).rev() {
        let mut v = b[i];
        for c in i + 1..n {
            v -= a[i * n + c] * b[c]
        }
        b[i] = v / a[i * n + i]
    }
    Ok(())
}
fn active(q: &ActiveSetQp<'_>, s: &mut QpDerivativeScratch<'_>) -> usize {
    let (e, g) = s.ax.split_at_mut(q.equality_count);
    matvec(q.e_indptr, q.e_indices, q.e, q.x, e);
    matvec(q.g_indptr, q.g_indices, q.g, q.x, g);
    s.active_index[..q.equality_count + q.mi].fill(usize::MAX);
    let mut n = 0;
    for r in 0..q.equality_count {
        s.active_rows[n] = r;
        s.active_index[r] = n;
        n += 1
    }
    for (r, &value) in g.iter().enumerate() {
        if (value - q.h[r]).abs() <= q.active_tolerance {
            s.active_rows[n] = (q.equality_count + r) | ACTIVE_UPPER_BOUND_BIT;
            s.active_index[q.equality_count + r] = n;
            n += 1
        }
    }
    n
}
pub(crate) fn solve_active_set_jvp(
    q: ActiveSetQp<'_>,
    d: QpJvpDirection<'_>,
    mut s: QpDerivativeScratch<'_>,
    o: QpJvpOutput<'_>,
) -> Result<(), RuntimeError> {
    let ac = active(&q, &mut s);
    let z = q.n + ac;
    s.kkt[..z * z].fill(0.0);
    s.rhs[..z].fill(0.0);
    for r in 0..q.equality_count {
        s.rhs[q.n + s.active_index[r]] = d.dd[r];
    }
    for r in 0..q.mi {
        let active = q.equality_count + r;
        if s.active_index[active] != usize::MAX {
            s.rhs[q.n + s.active_index[active]] = d.dh[r];
        }
    }
    for c in 0..q.n {
        s.rhs[c] = -d.dq[c];
    }
    for c in 0..q.n {
        for k in q.p_indptr[c] as usize..q.p_indptr[c + 1] as usize {
            let r = q.p_indices[k] as usize;
            s.kkt[r * z + c] += q.p[k];
            s.rhs[r] -= d.dp[k] * q.x[c];
            if r != c {
                s.kkt[c * z + r] += q.p[k];
                s.rhs[c] -= d.dp[k] * q.x[r];
            }
        }
    }
    for c in 0..q.n {
        for k in q.e_indptr[c] as usize..q.e_indptr[c + 1] as usize {
            let r = q.e_indices[k] as usize;
            if s.active_index[r] != usize::MAX {
                let j = s.active_index[r];
                s.rhs[q.n + j] -= d.de[k] * q.x[c];
                s.rhs[c] -= d.de[k] * q.y[r];
                s.kkt[c * z + q.n + j] = q.e[k];
                s.kkt[(q.n + j) * z + c] = q.e[k];
            }
        }
        for k in q.g_indptr[c] as usize..q.g_indptr[c + 1] as usize {
            let r = q.equality_count + q.g_indices[k] as usize;
            if s.active_index[r] != usize::MAX {
                let j = s.active_index[r];
                s.rhs[q.n + j] -= d.dg[k] * q.x[c];
                s.rhs[c] -= d.dg[k] * q.y[r];
                s.kkt[c * z + q.n + j] = q.g[k];
                s.kkt[(q.n + j) * z + c] = q.g[k];
            }
        }
    }
    solve(&mut s.kkt[..z * z], &mut s.rhs[..z], z, q.pivot_tolerance)?;
    o.dx.copy_from_slice(&s.rhs[..q.n]);
    // Differentiate the full objective, including its dependence on the
    // optimal decision. The latter is essential for constrained optima.
    *o.dobj = d.dr;
    for c in 0..q.n {
        *o.dobj += d.dq[c] * q.x[c] + q.q[c] * o.dx[c];
        for k in q.p_indptr[c] as usize..q.p_indptr[c + 1] as usize {
            let r = q.p_indices[k] as usize;
            let weight = if r == c { 0.5 } else { 1.0 };
            *o.dobj += weight
                * (d.dp[k] * q.x[r] * q.x[c] + q.p[k] * (o.dx[r] * q.x[c] + q.x[r] * o.dx[c]));
        }
    }
    Ok(())
}
pub(crate) fn solve_active_set_vjp(
    q: ActiveSetQp<'_>,
    c: QpVjpCotangent<'_>,
    mut s: QpDerivativeScratch<'_>,
    o: QpParameterCotangent<'_>,
) -> Result<(), RuntimeError> {
    let ac = active(&q, &mut s);
    let z = q.n + ac;
    s.kkt[..z * z].fill(0.0);
    s.rhs[..z].fill(0.0);
    s.px[..q.n].copy_from_slice(q.q);
    for col in 0..q.n {
        for k in q.p_indptr[col] as usize..q.p_indptr[col + 1] as usize {
            let r = q.p_indices[k] as usize;
            s.kkt[r * z + col] += q.p[k];
            s.px[r] += q.p[k] * q.x[col];
            if r != col {
                s.kkt[col * z + r] += q.p[k];
                s.px[col] += q.p[k] * q.x[r];
            }
        }
    }
    for col in 0..q.n {
        s.rhs[col] = c.x[col] + c.objective * s.px[col];
    }
    for col in 0..q.n {
        for k in q.e_indptr[col] as usize..q.e_indptr[col + 1] as usize {
            let r = q.e_indices[k] as usize;
            if s.active_index[r] != usize::MAX {
                let j = s.active_index[r];
                s.kkt[col * z + q.n + j] = q.e[k];
                s.kkt[(q.n + j) * z + col] = q.e[k]
            }
        }
        for k in q.g_indptr[col] as usize..q.g_indptr[col + 1] as usize {
            let r = q.equality_count + q.g_indices[k] as usize;
            if s.active_index[r] != usize::MAX {
                let j = s.active_index[r];
                s.kkt[col * z + q.n + j] = q.g[k];
                s.kkt[(q.n + j) * z + col] = q.g[k]
            }
        }
    }
    solve(&mut s.kkt[..z * z], &mut s.rhs[..z], z, q.pivot_tolerance)?;
    o.p.fill(0.0);
    o.q.fill(0.0);
    o.e.fill(0.0);
    o.g.fill(0.0);
    o.d.fill(0.0);
    o.h.fill(0.0);
    *o.r = c.objective;
    for col in 0..q.n {
        o.q[col] = c.objective * q.x[col] - s.rhs[col];
        for k in q.p_indptr[col] as usize..q.p_indptr[col + 1] as usize {
            let row = q.p_indices[k] as usize;
            o.p[k] = if row == col {
                0.5 * c.objective * q.x[col] * q.x[col] - s.rhs[col] * q.x[col]
            } else {
                c.objective * q.x[row] * q.x[col] - s.rhs[row] * q.x[col] - s.rhs[col] * q.x[row]
            };
        }
    }
    for col in 0..q.n {
        for k in q.e_indptr[col] as usize..q.e_indptr[col + 1] as usize {
            let row = q.e_indices[k] as usize;
            if s.active_index[row] != usize::MAX {
                let j = s.active_index[row];
                o.e[k] -= s.rhs[col] * q.y[row] + s.rhs[q.n + j] * q.x[col];
            }
        }
        for k in q.g_indptr[col] as usize..q.g_indptr[col + 1] as usize {
            let row = q.g_indices[k] as usize;
            let ri = q.equality_count + row;
            if s.active_index[ri] != usize::MAX {
                let j = s.active_index[ri];
                o.g[k] -= s.rhs[col] * q.y[ri] + s.rhs[q.n + j] * q.x[col];
            }
        }
    }
    for r in 0..q.equality_count {
        o.d[r] = s.rhs[q.n + s.active_index[r]]
    }
    for r in 0..q.mi {
        let ri = q.equality_count + r;
        if s.active_index[ri] != usize::MAX {
            o.h[r] = s.rhs[q.n + s.active_index[ri]]
        }
    }
    Ok(())
}
