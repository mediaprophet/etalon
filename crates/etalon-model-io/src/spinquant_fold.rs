// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

/// Matches `etalon_train::abi::tape_entry::TAPE_FLAG_SPINQUANT_PREFOLDED` (`ADV-08`, bit 19).
pub const TAPE_FLAG_SPINQUANT_PREFOLDED: u32 = 1 << 19;
pub const META_KEY_SPINQUANT_PREFOLDED: &str = "spinquant_prefolded";
pub const META_VAL_SPINQUANT_PREFOLDED_TRUE: &str = "true";
pub const GGUF_KEY_SPINQUANT_PREFOLDED: &str = "qualia.spinquant.prefolded";

#[inline]
pub const fn runtime_rht_prologue_permitted(op_flags: u32) -> bool {
    (op_flags & TAPE_FLAG_SPINQUANT_PREFOLDED) == 0
}

#[derive(Debug, PartialEq, Eq)]
pub enum SpinQuantError {
    InvalidDimension,
    InvalidBlockSize,
    InvalidSkewParameterCount { expected: usize, actual: usize },
    ShapeMismatch { expected: usize, actual: usize },
    NonFiniteInput,
    SingularCayleySystem,
    OrthogonalityCheckFailed,
    AlreadyPrefolded,
}

impl std::fmt::Display for SpinQuantError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SpinQuant fold error: {:?}", self)
    }
}
impl std::error::Error for SpinQuantError {}

#[derive(Clone, Debug)]
enum RotationBackend {
    WalshHadamard {
        block_size: usize,
        signs: Vec<f64>,
    },
    CayleyBlock {
        block_size: usize,
        /// Row-major `block_size * block_size` orthogonal matrix `R`.
        matrix: Vec<f64>,
    },
}

#[derive(Clone, Debug)]
pub struct SpinQuantTransform {
    dim: usize,
    backend: RotationBackend,
}

impl SpinQuantTransform {
    pub fn walsh_hadamard(dim: usize, block_size: usize, seed: u64) -> Result<Self, SpinQuantError> {
        if dim == 0 {
            return Err(SpinQuantError::InvalidDimension);
        }
        if block_size == 0 || !block_size.is_power_of_two() || dim % block_size != 0 {
            return Err(SpinQuantError::InvalidBlockSize);
        }
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut signs = Vec::with_capacity(dim);
        for _ in 0..dim {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            signs.push(if (z & 1) == 0 { 1.0 } else { -1.0 });
        }
        Ok(Self {
            dim,
            backend: RotationBackend::WalshHadamard { block_size, signs },
        })
    }

    /// Builds `R = (I - A)^{-1} (I + A)` from the `B * (B - 1) / 2` strict upper-triangular
    /// angles of skew-symmetric `A = -A^T`, applied block-diagonally across `dim`.
    pub fn from_cayley_skew_upper(
        dim: usize,
        block_size: usize,
        upper_angles: &[f32],
    ) -> Result<Self, SpinQuantError> {
        if dim == 0 {
            return Err(SpinQuantError::InvalidDimension);
        }
        if block_size == 0 || dim % block_size != 0 {
            return Err(SpinQuantError::InvalidBlockSize);
        }
        let expected = block_size * (block_size - 1) / 2;
        if upper_angles.len() != expected {
            return Err(SpinQuantError::InvalidSkewParameterCount {
                expected,
                actual: upper_angles.len(),
            });
        }
        if upper_angles.iter().any(|v| !v.is_finite()) {
            return Err(SpinQuantError::NonFiniteInput);
        }

        let b = block_size;
        let mut lhs = vec![0.0f64; b * b];
        let mut rhs = vec![0.0f64; b * b];
        for i in 0..b {
            lhs[i * b + i] = 1.0;
            rhs[i * b + i] = 1.0;
        }
        let mut k = 0usize;
        for i in 0..b {
            for j in (i + 1)..b {
                let a = f64::from(upper_angles[k]);
                k += 1;
                // A[i, j] = a, A[j, i] = -a; lhs = I - A, rhs = I + A
                lhs[i * b + j] = -a;
                lhs[j * b + i] = a;
                rhs[i * b + j] = a;
                rhs[j * b + i] = -a;
            }
        }

        let matrix = solve_linear_matrix_f64(b, &mut lhs, &mut rhs)?;
        verify_orthogonal_f64(b, &matrix)?;
        Ok(Self {
            dim,
            backend: RotationBackend::CayleyBlock {
                block_size,
                matrix,
            },
        })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn apply_f32(&self, x: &[f32]) -> Result<Vec<f32>, SpinQuantError> {
        if x.len() != self.dim {
            return Err(SpinQuantError::ShapeMismatch {
                expected: self.dim,
                actual: x.len(),
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(SpinQuantError::NonFiniteInput);
        }
        let mut buf: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        self.apply_in_place_f64(&mut buf);
        Ok(buf.into_iter().map(|v| v as f32).collect())
    }

    fn apply_in_place_f64(&self, v: &mut [f64]) {
        match &self.backend {
            RotationBackend::WalshHadamard { block_size, signs } => {
                for (val, &s) in v.iter_mut().zip(signs.iter()) {
                    *val *= s;
                }
                let scale = 1.0 / (*block_size as f64).sqrt();
                for block in v.chunks_exact_mut(*block_size) {
                    fwht_in_place(block);
                    for elem in block.iter_mut() {
                        *elem *= scale;
                    }
                }
            }
            RotationBackend::CayleyBlock { block_size, matrix } => {
                let b = *block_size;
                let mut tmp = vec![0.0f64; b];
                for block in v.chunks_exact_mut(b) {
                    for i in 0..b {
                        let mut acc = 0.0f64;
                        let row = &matrix[i * b..(i + 1) * b];
                        for j in 0..b {
                            acc += row[j] * block[j];
                        }
                        tmp[i] = acc;
                    }
                    block.copy_from_slice(&tmp);
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct SpinQuantFoldedLinear {
    pub weights: Vec<f32>,
    pub unit_rmsnorm_gamma: Option<Vec<f32>>,
    pub tape_op_flags_mask: u32,
}

pub fn mark_metadata_spinquant_prefolded(
    metadata: &mut BTreeMap<String, String>,
) -> Result<u32, SpinQuantError> {
    if metadata
        .get(META_KEY_SPINQUANT_PREFOLDED)
        .is_some_and(|v| v == META_VAL_SPINQUANT_PREFOLDED_TRUE)
    {
        return Err(SpinQuantError::AlreadyPrefolded);
    }
    metadata.insert(
        META_KEY_SPINQUANT_PREFOLDED.to_string(),
        META_VAL_SPINQUANT_PREFOLDED_TRUE.to_string(),
    );
    Ok(TAPE_FLAG_SPINQUANT_PREFOLDED)
}

/// Fuses RMSNorm scale `gamma` into linear weights `W_tilde = W * diag(gamma)` prior to
/// orthogonal rotation (`W' = R_out * W_tilde * R_in^T`).
pub fn fold_linear_with_rmsnorm(
    weights: &[f32],
    out_features: usize,
    in_features: usize,
    rmsnorm_gamma: Option<&[f32]>,
    r_out: Option<&SpinQuantTransform>,
    r_in: Option<&SpinQuantTransform>,
) -> Result<SpinQuantFoldedLinear, SpinQuantError> {
    if out_features == 0 || in_features == 0 {
        return Err(SpinQuantError::InvalidDimension);
    }
    let expected = out_features
        .checked_mul(in_features)
        .ok_or(SpinQuantError::InvalidDimension)?;
    if weights.len() != expected {
        return Err(SpinQuantError::ShapeMismatch {
            expected,
            actual: weights.len(),
        });
    }
    if weights.iter().any(|w| !w.is_finite()) {
        return Err(SpinQuantError::NonFiniteInput);
    }
    if let Some(ro) = r_out {
        if ro.dim() != out_features {
            return Err(SpinQuantError::ShapeMismatch {
                expected: out_features,
                actual: ro.dim(),
            });
        }
    }
    if let Some(ri) = r_in {
        if ri.dim() != in_features {
            return Err(SpinQuantError::ShapeMismatch {
                expected: in_features,
                actual: ri.dim(),
            });
        }
    }

    let mut work: Vec<f64> = weights.iter().map(|&w| f64::from(w)).collect();
    let unit_gamma = if let Some(gamma) = rmsnorm_gamma {
        if gamma.len() != in_features {
            return Err(SpinQuantError::ShapeMismatch {
                expected: in_features,
                actual: gamma.len(),
            });
        }
        if gamma.iter().any(|g| !g.is_finite()) {
            return Err(SpinQuantError::NonFiniteInput);
        }
        for r in 0..out_features {
            let row = &mut work[r * in_features..(r + 1) * in_features];
            for c in 0..in_features {
                row[c] *= f64::from(gamma[c]);
            }
        }
        Some(vec![1.0f32; in_features])
    } else {
        None
    };

    // Right-multiply by `R_in^T`: row_i <- (R_in * row_i^T)^T.
    if let Some(ri) = r_in {
        for r in 0..out_features {
            ri.apply_in_place_f64(&mut work[r * in_features..(r + 1) * in_features]);
        }
    }

    // Left-multiply by `R_out`: col_j <- R_out * col_j.
    if let Some(ro) = r_out {
        let mut col = vec![0.0f64; out_features];
        for c in 0..in_features {
            for r in 0..out_features {
                col[r] = work[r * in_features + c];
            }
            ro.apply_in_place_f64(&mut col);
            for r in 0..out_features {
                work[r * in_features + c] = col[r];
            }
        }
    }

    Ok(SpinQuantFoldedLinear {
        weights: work.into_iter().map(|v| v as f32).collect(),
        unit_rmsnorm_gamma: unit_gamma,
        tape_op_flags_mask: TAPE_FLAG_SPINQUANT_PREFOLDED,
    })
}

fn fwht_in_place(buf: &mut [f64]) {
    let n = buf.len();
    let mut len = 1usize;
    while len < n {
        let step = len * 2;
        let mut start = 0usize;
        while start < n {
            for i in 0..len {
                let u = buf[start + i];
                let v = buf[start + i + len];
                buf[start + i] = u + v;
                buf[start + i + len] = u - v;
            }
            start += step;
        }
        len = step;
    }
}

fn solve_linear_matrix_f64(
    n: usize,
    a: &mut [f64],
    b: &mut [f64],
) -> Result<Vec<f64>, SpinQuantError> {
    for col in 0..n {
        let mut piv = col;
        let mut max_abs = a[col * n + col].abs();
        for row in (col + 1)..n {
            let val = a[row * n + col].abs();
            if val > max_abs {
                max_abs = val;
                piv = row;
            }
        }
        if max_abs < 1e-12 {
            return Err(SpinQuantError::SingularCayleySystem);
        }
        if piv != col {
            for j in 0..n {
                a.swap(col * n + j, piv * n + j);
                b.swap(col * n + j, piv * n + j);
            }
        }
        let inv_diag = 1.0 / a[col * n + col];
        for j in 0..n {
            a[col * n + j] *= inv_diag;
            b[col * n + j] *= inv_diag;
        }
        for row in 0..n {
            if row != col {
                let factor = a[row * n + col];
                if factor != 0.0 {
                    for j in 0..n {
                        a[row * n + j] -= factor * a[col * n + j];
                        b[row * n + j] -= factor * b[col * n + j];
                    }
                }
            }
        }
    }
    Ok(b.to_vec())
}

fn verify_orthogonal_f64(n: usize, r: &[f64]) -> Result<(), SpinQuantError> {
    for i in 0..n {
        for j in 0..n {
            let mut dot = 0.0f64;
            for k in 0..n {
                dot += r[k * n + i] * r[k * n + j];
            }
            let target = if i == j { 1.0 } else { 0.0 };
            if (dot - target).abs() > 1e-6 {
                return Err(SpinQuantError::OrthogonalityCheckFailed);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }

    fn rmsnorm(x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
        let ms = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
        let inv = 1.0 / (ms + eps).sqrt();
        x.iter().zip(gamma.iter()).map(|(v, g)| v * inv * g).collect()
    }

    #[test]
    fn spinquant_hadamard_and_cayley_preserve_inner_product_and_rmsnorm_within_1e5() {
        let d_in = 64usize;
        let d_out = 32usize;
        let x: Vec<f32> = (0..d_in).map(|i| ((i as f32) * 0.13 - 2.1).sin()).collect();
        let w_vec: Vec<f32> = (0..d_in).map(|i| ((i as f32) * 0.29 + 0.7).cos()).collect();

        let r_had = SpinQuantTransform::walsh_hadamard(d_in, 32, 0xCAFE_BABE).unwrap();
        let rx_h = r_had.apply_f32(&x).unwrap();
        let rw_h = r_had.apply_f32(&w_vec).unwrap();
        assert!((dot(&rx_h, &rw_h) - dot(&x, &w_vec)).abs() < 1e-5);

        let skew_len = 16 * 15 / 2;
        let angles: Vec<f32> = (0..skew_len).map(|i| (i as f32 - 40.0) * 0.01).collect();
        let r_cay = SpinQuantTransform::from_cayley_skew_upper(d_in, 16, &angles).unwrap();
        let rx_c = r_cay.apply_f32(&x).unwrap();
        let rw_c = r_cay.apply_f32(&w_vec).unwrap();
        assert!((dot(&rx_c, &rw_c) - dot(&x, &w_vec)).abs() < 1e-5);

        let r_out = SpinQuantTransform::walsh_hadamard(d_out, 16, 0x1234_5678).unwrap();
        let gamma: Vec<f32> = (0..d_in).map(|i| 0.5 + (i as f32) * 0.02).collect();
        let weights: Vec<f32> = (0..d_out * d_in)
            .map(|i| ((i as f32) * 0.07 - 1.3).sin() * 0.5)
            .collect();

        let normed = rmsnorm(&x, &gamma, 1e-5);
        let y_orig: Vec<f32> = (0..d_out)
            .map(|r| dot(&weights[r * d_in..(r + 1) * d_in], &normed))
            .collect();
        let ry_expected = r_out.apply_f32(&y_orig).unwrap();

        let folded = fold_linear_with_rmsnorm(
            &weights,
            d_out,
            d_in,
            Some(&gamma),
            Some(&r_out),
            Some(&r_cay),
        )
        .unwrap();
        let unit_g = folded.unit_rmsnorm_gamma.as_ref().unwrap();
        let normed_rot = rmsnorm(&rx_c, unit_g, 1e-5);
        let y_folded: Vec<f32> = (0..d_out)
            .map(|r| dot(&folded.weights[r * d_in..(r + 1) * d_in], &normed_rot))
            .collect();

        for (a, b) in ry_expected.iter().zip(y_folded.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }

        let mut meta = BTreeMap::new();
        let flag = mark_metadata_spinquant_prefolded(&mut meta).unwrap();
        assert_eq!(flag, TAPE_FLAG_SPINQUANT_PREFOLDED);
        assert!(!runtime_rht_prologue_permitted(flag));
        assert_eq!(
            mark_metadata_spinquant_prefolded(&mut meta),
            Err(SpinQuantError::AlreadyPrefolded)
        );
    }
}
