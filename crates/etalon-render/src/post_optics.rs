//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//!
//! WP-SOTA-16: Optical Post-Stack contracts & deterministic CPU reference kernels:
//! Halton (2,3) TAA jitter, 5-tap Jimenez/Filmic Catmull-Rom + 3x3 variance clip + AMD CAS,
//! thin-lens physical CoC DOF, 256-bin [5%, 95%] trimmed auto-exposure histogram, and 32^3
//! tetrahedral 3D LUT interpolation.

use bytemuck::{Pod, Zeroable};

pub const POST_OPTICS_WGSL: &str = include_str!("shaders/post_optics.wgsl");
pub const AUTO_EXPOSURE_HISTOGRAM_WGSL: &str = include_str!("shaders/auto_exposure_histogram.wgsl");

pub const POST_OPTICS_FLAG_DOF: u32 = 1 << 0;
pub const POST_OPTICS_FLAG_MOTION_BLUR: u32 = 1 << 1;
pub const POST_OPTICS_FLAG_BLOOM: u32 = 1 << 2;
pub const POST_OPTICS_FLAG_LUT_3D: u32 = 1 << 3;
pub const POST_OPTICS_FLAG_CAS: u32 = 1 << 4;
pub const POST_OPTICS_KNOWN_FLAGS: u32 = POST_OPTICS_FLAG_DOF
    | POST_OPTICS_FLAG_MOTION_BLUR
    | POST_OPTICS_FLAG_BLOOM
    | POST_OPTICS_FLAG_LUT_3D
    | POST_OPTICS_FLAG_CAS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PostOpticsError {
    InvalidHaltonPhaseCount(u32),
    NonFiniteField,
    InvalidDofParams,
    InvalidDepthRange,
    InvalidMotionOrBloomParams,
    InvalidLutOrCasParams,
    InvalidViewport,
    UnknownFlags(u32),
    InvalidHistogramRange,
    InvalidPercentileTrim,
    InvalidExposureBounds,
    InvalidLutSize,
}

#[inline]
pub fn halton_radical_inverse(mut index: u32, base: u32) -> f32 {
    if base < 2 {
        return 0.0;
    }
    let inv = 1.0 / (base as f64);
    let (mut f, mut r) = (inv, 0.0f64);
    while index > 0 {
        r += f * ((index % base) as f64);
        index /= base;
        f *= inv;
    }
    r as f32
}

/// Halton (2, 3) 8- or 16-phase sub-pixel TAA jitter centered in `[-0.5, +0.5]` pixels.
pub fn halton_jitter_2_3(frame_index: u32, phase_count: u32) -> Result<[f32; 2], PostOpticsError> {
    if phase_count != 8 && phase_count != 16 {
        return Err(PostOpticsError::InvalidHaltonPhaseCount(phase_count));
    }
    let idx = (frame_index % phase_count) + 1;
    Ok([
        (halton_radical_inverse(idx, 2) - 0.5).clamp(-0.5, 0.5),
        (halton_radical_inverse(idx, 3) - 0.5).clamp(-0.5, 0.5),
    ])
}

#[inline]
pub fn apply_subpixel_jitter_to_projection(
    mut proj: [[f32; 4]; 4],
    jitter_px: [f32; 2],
    viewport_w: f32,
    viewport_h: f32,
) -> [[f32; 4]; 4] {
    proj[2][0] += (2.0 * jitter_px[0]) / viewport_w.max(1.0);
    proj[2][1] -= (2.0 * jitter_px[1]) / viewport_h.max(1.0);
    proj
}

#[inline]
pub fn unjitter_projection(
    proj: [[f32; 4]; 4],
    jitter_px: [f32; 2],
    viewport_w: f32,
    viewport_h: f32,
) -> [[f32; 4]; 4] {
    apply_subpixel_jitter_to_projection(
        proj,
        [-jitter_px[0], -jitter_px[1]],
        viewport_w,
        viewport_h,
    )
}

#[inline]
pub fn cas_sharpness_for_tier(requested: f32, tier_level: u8) -> f32 {
    if tier_level >= 6 || !requested.is_finite() {
        0.0
    } else {
        requested.clamp(0.0, 0.5)
    }
}

/// Frozen 96-byte GPU uniform matching `PostOpticsUniform` in `post_optics.wgsl`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct PostOpticsUniform {
    pub dof_params: [f32; 4],
    pub dof_limits_and_near_far: [f32; 4],
    pub motion_bloom_params: [f32; 4],
    pub lut_cas_params: [f32; 4],
    pub viewport_inv: [f32; 4],
    pub flags_and_aov: [u32; 4],
}

const _: [(); 96] = [(); core::mem::size_of::<PostOpticsUniform>()];
const _: [(); 16] = [(); core::mem::align_of::<PostOpticsUniform>()];

impl PostOpticsUniform {
    pub fn default_for_viewport(width: u32, height: u32, tier_level: u8) -> Self {
        let (w, h) = (width.max(1) as f32, height.max(1) as f32);
        Self {
            dof_params: [8.0, 2.8, 0.050, 0.024],
            dof_limits_and_near_far: [12.0, 1.0, 0.1, 1000.0],
            motion_bloom_params: [0.5, 16.0, 0.08, 1.0],
            lut_cas_params: [1.0, 32.0, cas_sharpness_for_tier(0.35, tier_level), 0.0],
            viewport_inv: [w, h, 1.0 / w, 1.0 / h],
            flags_and_aov: [POST_OPTICS_KNOWN_FLAGS, 0, 0xFFFF_FFFF, 0],
        }
    }

    pub fn validate(&self) -> Result<(), PostOpticsError> {
        let finite = self.dof_params.iter().all(|v| v.is_finite())
            && self.dof_limits_and_near_far.iter().all(|v| v.is_finite())
            && self.motion_bloom_params.iter().all(|v| v.is_finite())
            && self.lut_cas_params.iter().all(|v| v.is_finite())
            && self.viewport_inv.iter().all(|v| v.is_finite());
        if !finite {
            return Err(PostOpticsError::NonFiniteField);
        }
        if self.dof_params[0] <= self.dof_params[2]
            || self.dof_params[1] <= 0.0
            || self.dof_params[2] <= 0.0
            || self.dof_params[3] <= 0.0
            || self.dof_limits_and_near_far[0] < 0.0
            || !(0.0..=1.0).contains(&self.dof_limits_and_near_far[1])
        {
            return Err(PostOpticsError::InvalidDofParams);
        }
        if self.dof_limits_and_near_far[2] <= 0.0
            || self.dof_limits_and_near_far[3] <= self.dof_limits_and_near_far[2]
        {
            return Err(PostOpticsError::InvalidDepthRange);
        }
        if self.motion_bloom_params[0] < 0.0
            || self.motion_bloom_params[1] < 0.0
            || self.motion_bloom_params[2] < 0.0
            || self.motion_bloom_params[3] <= 0.0
        {
            return Err(PostOpticsError::InvalidMotionOrBloomParams);
        }
        if !(0.0..=1.0).contains(&self.lut_cas_params[0])
            || self.lut_cas_params[1] < 2.0
            || !(0.0..=0.5).contains(&self.lut_cas_params[2])
        {
            return Err(PostOpticsError::InvalidLutOrCasParams);
        }
        if self.viewport_inv[0] < 1.0 || self.viewport_inv[1] < 1.0 {
            return Err(PostOpticsError::InvalidViewport);
        }
        if (self.flags_and_aov[0] & !POST_OPTICS_KNOWN_FLAGS) != 0 {
            return Err(PostOpticsError::UnknownFlags(
                self.flags_and_aov[0] & !POST_OPTICS_KNOWN_FLAGS,
            ));
        }
        Ok(())
    }
}

/// Frozen 48-byte GPU uniform matching `AutoExposureUniform` in `auto_exposure_histogram.wgsl`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct AutoExposureUniform {
    pub log2_range_and_trim: [f32; 4],
    pub adapt_and_clamp: [f32; 4],
    pub exposure_bounds: [f32; 4],
}

const _: [(); 48] = [(); core::mem::size_of::<AutoExposureUniform>()];
const _: [(); 16] = [(); core::mem::align_of::<AutoExposureUniform>()];

impl Default for AutoExposureUniform {
    fn default() -> Self {
        Self {
            log2_range_and_trim: [-8.0, 12.0, 0.05, 0.95],
            adapt_and_clamp: [1.0 / 60.0, 1.5, 3.0, 0.18],
            exposure_bounds: [0.0625, 16.0, 1.0, 1.0e-5],
        }
    }
}

impl AutoExposureUniform {
    pub fn validate(&self) -> Result<(), PostOpticsError> {
        let finite = self.log2_range_and_trim.iter().all(|v| v.is_finite())
            && self.adapt_and_clamp.iter().all(|v| v.is_finite())
            && self.exposure_bounds.iter().all(|v| v.is_finite());
        if !finite {
            return Err(PostOpticsError::NonFiniteField);
        }
        if self.log2_range_and_trim[1] <= self.log2_range_and_trim[0] {
            return Err(PostOpticsError::InvalidHistogramRange);
        }
        let (lo, hi) = (self.log2_range_and_trim[2], self.log2_range_and_trim[3]);
        if !(0.0..0.5).contains(&lo) || !(0.5..=1.0).contains(&hi) || hi <= lo {
            return Err(PostOpticsError::InvalidPercentileTrim);
        }
        if self.adapt_and_clamp[0] < 0.0
            || self.adapt_and_clamp[1] < 0.0
            || self.adapt_and_clamp[2] < 0.0
            || self.adapt_and_clamp[3] <= 0.0
            || self.exposure_bounds[0] <= 0.0
            || self.exposure_bounds[1] < self.exposure_bounds[0]
            || self.exposure_bounds[2] <= 0.0
            || self.exposure_bounds[3] <= 0.0
        {
            return Err(PostOpticsError::InvalidExposureBounds);
        }
        Ok(())
    }
}

/// Frozen 16-byte GPU auto-exposure reduction matching `ReadbackStagingPool`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct AutoExposureSummaryGpu {
    pub log2_luma_sum: f32,
    pub weight_sum: f32,
    pub exposure_scale: f32,
    pub sample_count: u32,
}

const _: [(); 16] = [(); core::mem::size_of::<AutoExposureSummaryGpu>()];
const _: [(); 16] = [(); core::mem::align_of::<AutoExposureSummaryGpu>()];

#[inline]
pub fn compute_coc_px(
    depth_m: f32,
    focus_m: f32,
    aperture_f_stop: f32,
    focal_len_m: f32,
    sensor_height_m: f32,
    viewport_h_px: f32,
    max_coc_px: f32,
) -> f32 {
    let (d, f) = (depth_m.max(0.01), focal_len_m.max(0.004));
    let (s, n) = (focus_m.max(f + 1.0e-3), aperture_f_stop.max(0.7));
    let coc_m = (f * f / (n * (s - f))) * (d - s).abs() / d;
    (coc_m * (viewport_h_px.max(1.0) / sensor_height_m.max(0.004))).clamp(0.0, max_coc_px.max(0.0))
}

/// 5-tap Jimenez/Filmic Catmull-Rom bicubic weights & offsets (partition of unity).
pub fn catmull_rom_5tap_weights(f: [f32; 2]) -> ([f32; 5], [[f32; 2]; 5]) {
    let axis = |t_in: f32| -> ([f32; 3], [f32; 3]) {
        let t = t_in.clamp(0.0, 1.0);
        let (t2, t3) = (t * t, t * t * t);
        let (w0, w1) = (-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0);
        let (w2, w3) = (-1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2);
        let w12 = w1 + w2;
        ([w0, w12, w3], [-1.0, w2 / w12.max(1.0e-6), 2.0])
    };
    let ((wx, ox), (wy, oy)) = (axis(f[0]), axis(f[1]));
    let raw = [
        wx[1] * wy[0],
        wx[0] * wy[1],
        wx[1] * wy[1],
        wx[2] * wy[1],
        wx[1] * wy[2],
    ];
    let inv = 1.0 / raw.iter().sum::<f32>().max(1.0e-6);
    (
        raw.map(|w| w * inv),
        [
            [ox[1], oy[0]],
            [ox[0], oy[1]],
            [ox[1], oy[1]],
            [ox[2], oy[1]],
            [ox[1], oy[2]],
        ],
    )
}

/// 3x3 statistical variance clipping (`gamma in [1.25, 1.5]`) clamping TAA history.
pub fn variance_clip_3x3(neighbors: &[[f32; 3]; 9], history: [f32; 3], gamma: f32) -> [f32; 3] {
    let g = gamma.clamp(1.0, 2.0);
    let (mut m1, mut m2) = ([0.0f32; 3], [0.0f32; 3]);
    for p in neighbors {
        for c in 0..3 {
            m1[c] += p[c];
            m2[c] += p[c] * p[c];
        }
    }
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let mean = m1[c] / 9.0;
        let sigma = (m2[c] / 9.0 - mean * mean).max(0.0).sqrt();
        out[c] = history[c].clamp(mean - g * sigma, mean + g * sigma);
    }
    out
}

/// Single-pass AMD CAS 5-tap cross sharpening (`sharpness in [0.0, 0.5]`, bounded overshoot).
pub fn amd_cas_sharpen_5tap(
    center: [f32; 3],
    n: [f32; 3],
    s: [f32; 3],
    e: [f32; 3],
    w: [f32; 3],
    sharpness: f32,
) -> [f32; 3] {
    let sh = sharpness.clamp(0.0, 0.5);
    if sh <= 1.0e-5 {
        return center;
    }
    let peak = -1.0 / (8.0 + (5.0 - 8.0) * (sh * 2.0));
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let mn = center[c].min(n[c].min(s[c]).min(e[c].min(w[c])));
        let mx = center[c].max(n[c].max(s[c]).max(e[c].max(w[c])));
        let amp = (mn.min(1.0 - mx.min(1.0)) / mx.max(1.0e-4))
            .clamp(0.0, 1.0)
            .sqrt();
        let wt = amp * peak;
        out[c] = ((center[c] + (n[c] + s[c] + e[c] + w[c]) * wt) / (1.0 + 4.0 * wt).max(0.25))
            .clamp(mn, mx);
    }
    out
}

/// CPU reference matching `auto_exposure_histogram.wgsl` (256 bins, `[5%, 95%]` trim, EMA).
pub fn evaluate_auto_exposure_histogram_cpu(
    uniform: &AutoExposureUniform,
    hdr_pixels: &[[f32; 3]],
) -> Result<AutoExposureSummaryGpu, PostOpticsError> {
    uniform.validate()?;
    let [min_l2, max_l2, lo_pct, hi_pct] = uniform.log2_range_and_trim;
    let [dt_s, speed_up, speed_dn, target_key] = uniform.adapt_and_clamp;
    let [min_exp, max_exp, prev_in, eps] = uniform.exposure_bounds;
    let prev_exp = prev_in.clamp(min_exp, max_exp);
    let span = (max_l2 - min_l2).max(1.0e-3);

    let mut hist = [0u32; 256];
    for px in hdr_pixels {
        let luma = 0.2126 * px[0].max(0.0) + 0.7152 * px[1].max(0.0) + 0.0722 * px[2].max(0.0);
        let bin = if !luma.is_finite() || luma <= eps {
            0usize
        } else {
            let t = ((luma.log2() - min_l2) / span).clamp(0.0, 1.0);
            (1 + (t * 254.0 + 0.5).floor() as usize).clamp(1, 255)
        };
        hist[bin] = hist[bin].saturating_add(1);
    }
    let total_nz: u32 = hist[1..].iter().copied().sum();
    let total_all = total_nz.saturating_add(hist[0]);
    if total_nz == 0 {
        return Ok(AutoExposureSummaryGpu {
            log2_luma_sum: 0.0,
            weight_sum: 0.0,
            exposure_scale: prev_exp,
            sample_count: total_all,
        });
    }
    let (lo_rank, hi_rank) = ((total_nz as f32) * lo_pct, (total_nz as f32) * hi_pct);
    let (mut cum, mut w_sum, mut l2_sum) = (0.0f32, 0.0f32, 0.0f32);
    for (b, &cnt) in hist.iter().enumerate().skip(1) {
        let c = cnt as f32;
        if c > 0.0 {
            let next = cum + c;
            let take = (next.min(hi_rank) - cum.max(lo_rank)).max(0.0);
            if take > 0.0 {
                l2_sum += take * (min_l2 + span * ((b as f32 - 1.0) / 254.0));
                w_sum += take;
            }
            cum = next;
        }
    }
    let avg_luma = (if w_sum > 0.0 { l2_sum / w_sum } else { min_l2 })
        .clamp(-16.0, 16.0)
        .exp2();
    let target_exp = (target_key / avg_luma.max(1.0e-4)).clamp(min_exp, max_exp);
    let alpha = 1.0
        - (-dt_s
            * if target_exp > prev_exp {
                speed_up
            } else {
                speed_dn
            })
        .exp();
    let adapted = (prev_exp + (target_exp - prev_exp) * alpha).clamp(min_exp, max_exp);
    Ok(AutoExposureSummaryGpu {
        log2_luma_sum: l2_sum,
        weight_sum: w_sum,
        exposure_scale: adapted,
        sample_count: total_all,
    })
}

/// Exact 6-simplex tetrahedral 3D LUT interpolation on a `dim^3` RGB LUT.
pub fn sample_lut_3d_tetrahedral(
    lut: &[[f32; 3]],
    dim: usize,
    rgb: [f32; 3],
) -> Result<[f32; 3], PostOpticsError> {
    if dim < 2 || lut.len() != dim * dim * dim {
        return Err(PostOpticsError::InvalidLutSize);
    }
    let sc = (dim - 1) as f32;
    let coords = rgb.map(|v| {
        (if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.0
        }) * sc
    });
    let i0 = coords.map(|c| (c.floor() as usize).min(dim - 2));
    let f = [
        coords[0] - i0[0] as f32,
        coords[1] - i0[1] as f32,
        coords[2] - i0[2] as f32,
    ];
    let at = |r: usize, g: usize, b: usize| lut[(b * dim + g) * dim + r];
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let (c000, c111) = (at(i0[0], i0[1], i0[2]), at(i0[0] + 1, i0[1] + 1, i0[2] + 1));

    let (da, db, dc) = if f[0] >= f[1] {
        if f[1] >= f[2] {
            let (c100, c110) = (at(i0[0] + 1, i0[1], i0[2]), at(i0[0] + 1, i0[1] + 1, i0[2]));
            (sub(c100, c000), sub(c110, c100), sub(c111, c110))
        } else if f[0] >= f[2] {
            let (c100, c101) = (at(i0[0] + 1, i0[1], i0[2]), at(i0[0] + 1, i0[1], i0[2] + 1));
            (sub(c100, c000), sub(c111, c101), sub(c101, c100))
        } else {
            let (c001, c101) = (at(i0[0], i0[1], i0[2] + 1), at(i0[0] + 1, i0[1], i0[2] + 1));
            (sub(c101, c001), sub(c111, c101), sub(c001, c000))
        }
    } else if f[2] >= f[1] {
        let (c001, c011) = (at(i0[0], i0[1], i0[2] + 1), at(i0[0], i0[1] + 1, i0[2] + 1));
        (sub(c111, c011), sub(c011, c001), sub(c001, c000))
    } else if f[2] >= f[0] {
        let (c010, c011) = (at(i0[0], i0[1] + 1, i0[2]), at(i0[0], i0[1] + 1, i0[2] + 1));
        (sub(c111, c011), sub(c010, c000), sub(c011, c010))
    } else {
        let (c010, c110) = (at(i0[0], i0[1] + 1, i0[2]), at(i0[0] + 1, i0[1] + 1, i0[2]));
        (sub(c110, c010), sub(c010, c000), sub(c111, c110))
    };
    Ok([
        c000[0] + da[0] * f[0] + db[0] * f[1] + dc[0] * f[2],
        c000[1] + da[1] * f[0] + db[1] * f[1] + dc[1] * f[2],
        c000[2] + da[2] * f[0] + db[2] * f[1] + dc[2] * f[2],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halton_coc_catmull_rom_cas_lut_and_trimmed_auto_exposure() {
        assert!(halton_jitter_2_3(0, 7).is_err());
        let (mut sx, mut sy) = (0.0f32, 0.0f32);
        for i in 0..16 {
            let j = halton_jitter_2_3(i, 16).unwrap();
            assert!((-0.5..=0.5).contains(&j[0]) && (-0.5..=0.5).contains(&j[1]));
            sx += j[0];
            sy += j[1];
        }
        assert!((sx / 16.0).abs() < 0.08 && (sy / 16.0).abs() < 0.08);
        let id = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let j0 = halton_jitter_2_3(3, 8).unwrap();
        let unj = unjitter_projection(
            apply_subpixel_jitter_to_projection(id, j0, 1280.0, 720.0),
            j0,
            1280.0,
            720.0,
        );
        assert!((unj[2][0] - id[2][0]).abs() < 1.0e-6 && (unj[2][1] - id[2][1]).abs() < 1.0e-6);

        // Uniform fail-closed validation.
        let mut opt = PostOpticsUniform::default_for_viewport(1920, 1080, 3);
        assert!(opt.validate().is_ok());
        opt.lut_cas_params[2] = 0.75;
        assert_eq!(opt.validate(), Err(PostOpticsError::InvalidLutOrCasParams));
        assert_eq!(cas_sharpness_for_tier(0.45, 6), 0.0);

        // CoC zero at focus & monotonic with defocus.
        assert_eq!(
            compute_coc_px(8.0, 8.0, 2.8, 0.05, 0.024, 1080.0, 16.0),
            0.0
        );
        assert!(
            compute_coc_px(16.0, 8.0, 2.8, 0.05, 0.024, 1080.0, 16.0)
                > compute_coc_px(10.0, 8.0, 2.8, 0.05, 0.024, 1080.0, 16.0)
        );

        // Catmull-Rom 5-tap weights partition unity.
        let (w5, _) = catmull_rom_5tap_weights([0.37, 0.61]);
        assert!((w5.iter().sum::<f32>() - 1.0).abs() < 1.0e-5);

        // AMD CAS lifts Laplacian sharpness >= +10% with overshoot <= 2%.
        let sharp_mid =
            amd_cas_sharpen_5tap([0.66; 3], [0.40; 3], [0.80; 3], [0.40; 3], [0.60; 3], 0.45);
        let lap_before = (0.66_f32 - 0.25 * (0.40 + 0.80 + 0.40 + 0.60)).abs();
        let lap_after = (sharp_mid[0] - 0.25 * (0.40 + 0.80 + 0.40 + 0.60)).abs();
        assert!(lap_after >= lap_before * 1.10 && sharp_mid[0] <= 0.80 + 0.02);

        // 256-bin [5%, 95%] trimmed histogram rejects 2% bright outlier glare spikes.
        let mut ae = AutoExposureUniform::default();
        ae.adapt_and_clamp[0] = 10.0;
        let mut pixels = vec![[0.18f32; 3]; 980];
        let base = evaluate_auto_exposure_histogram_cpu(&ae, &pixels).unwrap();
        pixels.extend(std::iter::repeat_n([5000.0f32; 3], 20));
        let spiked = evaluate_auto_exposure_histogram_cpu(&ae, &pixels).unwrap();
        assert!((spiked.exposure_scale - base.exposure_scale).abs() / base.exposure_scale < 0.02);

        // 32^3 tetrahedral identity LUT exactness.
        let dim = 32usize;
        let mut lut = Vec::with_capacity(dim * dim * dim);
        for b in 0..dim {
            for g in 0..dim {
                for r in 0..dim {
                    lut.push([r as f32 / 31.0, g as f32 / 31.0, b as f32 / 31.0]);
                }
            }
        }
        let s = sample_lut_3d_tetrahedral(&lut, dim, [0.27, 0.63, 0.84]).unwrap();
        assert!(
            (s[0] - 0.27).abs() < 1.0e-5
                && (s[1] - 0.63).abs() < 1.0e-5
                && (s[2] - 0.84).abs() < 1.0e-5
        );
    }

    #[test]
    fn wgsl_post_optics_and_auto_exposure_validate_with_prism_and_abi() {
        let post_mod = prism::front::wgsl::parse_str(POST_OPTICS_WGSL).unwrap();
        prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        )
        .validate(&post_mod)
        .unwrap();
        let (mut tus, mut ubo_bytes, mut post_abi) = (0usize, 0u32, false);
        for (_, ty) in post_mod.types.iter() {
            if ty.name.as_deref() == Some("PostOpticsUniform") {
                if let prism::TypeInner::Struct { span, .. } = &ty.inner {
                    assert_eq!(*span as usize, core::mem::size_of::<PostOpticsUniform>());
                    post_abi = true;
                }
            }
        }
        for (_, gv) in post_mod.global_variables.iter() {
            match &post_mod.types[gv.ty].inner {
                prism::TypeInner::Image { .. } => tus += 1,
                prism::TypeInner::Struct { span, .. }
                    if gv.space == prism::AddressSpace::Uniform =>
                {
                    ubo_bytes += *span
                }
                _ => {}
            }
        }
        assert!(post_abi && tus <= 5 && ubo_bytes < 1024);

        let ae_mod = prism::front::wgsl::parse_str(AUTO_EXPOSURE_HISTOGRAM_WGSL).unwrap();
        prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        )
        .validate(&ae_mod)
        .unwrap();
        let (mut ae_u, mut ae_s) = (false, false);
        for (_, ty) in ae_mod.types.iter() {
            if let prism::TypeInner::Struct { span, .. } = &ty.inner {
                match ty.name.as_deref() {
                    Some("AutoExposureUniform") => {
                        assert_eq!(*span as usize, core::mem::size_of::<AutoExposureUniform>());
                        ae_u = true;
                    }
                    Some("AutoExposureSummaryGpu") => {
                        assert_eq!(
                            *span as usize,
                            core::mem::size_of::<AutoExposureSummaryGpu>()
                        );
                        ae_s = true;
                    }
                    _ => {}
                }
            }
        }
        assert!(ae_u && ae_s);
    }
}
