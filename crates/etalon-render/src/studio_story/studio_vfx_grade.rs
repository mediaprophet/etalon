use super::studio_pathtrace_3dgs::linear_rec2020_to_cie_xyz;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeepExrSample {
    pub z_front: f32,
    pub z_back: f32,
    pub premult_rgb: [f32; 3],
    pub alpha: f32,
    pub is_holdout: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OklabShotStats {
    pub mean_lab: [f32; 3],
    pub std_lab: [f32; 3],
}

#[derive(Clone, Debug, PartialEq)]
pub struct VideoScopesReport {
    pub bins: usize,
    pub luma_waveform: Vec<u32>,
    pub cie_xy_vectorscope: Vec<u32>,
    pub peak_nit_equiv: f32,
}

pub fn composite_deep_exr_holdout(samples: &mut [DeepExrSample]) -> [f32; 4] {
    samples.sort_by(|a, b| {
        a.z_front
            .partial_cmp(&b.z_front)
            .unwrap_or(core::cmp::Ordering::Equal)
    });
    let mut accum = [0.0f32; 3];
    let mut transmittance = 1.0f32;

    for s in samples.iter() {
        if transmittance <= 1.0e-4 {
            break;
        }
        let a = s.alpha.clamp(0.0, 1.0);
        if !s.is_holdout {
            accum[0] += transmittance * s.premult_rgb[0].max(0.0);
            accum[1] += transmittance * s.premult_rgb[1].max(0.0);
            accum[2] += transmittance * s.premult_rgb[2].max(0.0);
        }
        transmittance *= 1.0 - a;
    }

    [accum[0], accum[1], accum[2], 1.0 - transmittance]
}

pub fn linear_srgb_to_oklab(rgb: [f32; 3]) -> [f32; 3] {
    let r = rgb[0].max(0.0);
    let g = rgb[1].max(0.0);
    let b = rgb[2].max(0.0);
    let l = (0.41222147 * r + 0.53633254 * g + 0.05144599 * b).cbrt();
    let m = (0.21190350 * r + 0.68069955 * g + 0.10739696 * b).cbrt();
    let s = (0.08830246 * r + 0.28171884 * g + 0.62997870 * b).cbrt();
    [
        0.21045426 * l + 0.79361779 * m - 0.00407205 * s,
        1.97799850 * l - 2.42859221 * m + 0.45059371 * s,
        0.02590404 * l + 0.78277177 * m - 0.80867577 * s,
    ]
}

pub fn oklab_to_linear_srgb(lab: [f32; 3]) -> [f32; 3] {
    let l_ = lab[0] + 0.39633778 * lab[1] + 0.21580376 * lab[2];
    let m_ = lab[0] - 0.10556135 * lab[1] - 0.06385417 * lab[2];
    let s_ = lab[0] - 0.08948418 * lab[1] - 1.29148555 * lab[2];
    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;
    [
        (4.07674166 * l - 3.30771159 * m + 0.23096993 * s).max(0.0),
        (-1.26843800 * l + 2.60975740 * m - 0.34131940 * s).max(0.0),
        (-0.00419609 * l - 0.70341861 * m + 1.70761470 * s).max(0.0),
    ]
}

pub fn compute_oklab_shot_stats(pixels_linear_rgb: &[[f32; 4]]) -> OklabShotStats {
    if pixels_linear_rgb.is_empty() {
        return OklabShotStats {
            mean_lab: [0.5, 0.0, 0.0],
            std_lab: [0.15, 0.05, 0.05],
        };
    }
    let n = pixels_linear_rgb.len() as f32;
    let mut sum = [0.0f32; 3];
    let mut labs = Vec::with_capacity(pixels_linear_rgb.len());
    for px in pixels_linear_rgb {
        let lab = linear_srgb_to_oklab([px[0], px[1], px[2]]);
        sum[0] += lab[0];
        sum[1] += lab[1];
        sum[2] += lab[2];
        labs.push(lab);
    }
    let mean = [sum[0] / n, sum[1] / n, sum[2] / n];
    let mut var = [0.0f32; 3];
    for lab in &labs {
        for c in 0..3 {
            let d = lab[c] - mean[c];
            var[c] += d * d;
        }
    }
    OklabShotStats {
        mean_lab: mean,
        std_lab: [
            (var[0] / n).sqrt().max(1.0e-4),
            (var[1] / n).sqrt().max(1.0e-4),
            (var[2] / n).sqrt().max(1.0e-4),
        ],
    }
}

pub fn harmonize_shot_continuity_oklab(
    shot_pixels: &[[f32; 4]],
    reference_stats: &OklabShotStats,
    strength: f32,
) -> Vec<[f32; 4]> {
    let src_stats = compute_oklab_shot_stats(shot_pixels);
    let blend = strength.clamp(0.0, 1.0);
    let mut out = Vec::with_capacity(shot_pixels.len());

    for px in shot_pixels {
        let lab = linear_srgb_to_oklab([px[0], px[1], px[2]]);
        let mut matched = [0.0f32; 3];
        for c in 0..3 {
            let norm = (lab[c] - src_stats.mean_lab[c]) / src_stats.std_lab[c].max(1.0e-4);
            let target = norm * reference_stats.std_lab[c] + reference_stats.mean_lab[c];
            matched[c] = lab[c] + (target - lab[c]) * blend;
        }
        let rgb = oklab_to_linear_srgb(matched);
        out.push([rgb[0], rgb[1], rgb[2], px[3]]);
    }

    out
}

fn xyz_to_cielab_d65(xyz: [f32; 3]) -> [f32; 3] {
    let f = |t: f32| -> f32 {
        let delta = 6.0 / 29.0;
        if t > delta * delta * delta {
            t.cbrt()
        } else {
            t / (3.0 * delta * delta) + 4.0 / 29.0
        }
    };
    let fx = f((xyz[0] / 0.95047).max(0.0));
    let fy = f((xyz[1] / 1.00000).max(0.0));
    let fz = f((xyz[2] / 1.08883).max(0.0));
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

pub fn ciede2000_delta_e_linear_rgb(rgb_a: [f32; 3], rgb_b: [f32; 3]) -> f32 {
    let lab1 = xyz_to_cielab_d65(linear_rec2020_to_cie_xyz(rgb_a));
    let lab2 = xyz_to_cielab_d65(linear_rec2020_to_cie_xyz(rgb_b));

    let (l1, a1, b1) = (lab1[0], lab1[1], lab1[2]);
    let (l2, a2, b2) = (lab2[0], lab2[1], lab2[2]);

    let c1 = (a1 * a1 + b1 * b1).sqrt();
    let c2 = (a2 * a2 + b2 * b2).sqrt();
    let c_bar = 0.5 * (c1 + c2);
    let c_bar7 = c_bar.powi(7);
    let g = 0.5 * (1.0 - (c_bar7 / (c_bar7 + 25.0f32.powi(7))).sqrt());

    let a1p = (1.0 + g) * a1;
    let a2p = (1.0 + g) * a2;
    let c1p = (a1p * a1p + b1 * b1).sqrt();
    let c2p = (a2p * a2p + b2 * b2).sqrt();

    let h_deg = |ap: f32, b: f32| -> f32 {
        if ap.abs() < 1.0e-7 && b.abs() < 1.0e-7 {
            0.0
        } else {
            let deg = b.atan2(ap).to_degrees();
            if deg >= 0.0 {
                deg
            } else {
                deg + 360.0
            }
        }
    };
    let h1p = h_deg(a1p, b1);
    let h2p = h_deg(a2p, b2);

    let dlp = l2 - l1;
    let dcp = c2p - c1p;
    let dhp_deg = if c1p * c2p < 1.0e-8 {
        0.0
    } else if (h2p - h1p).abs() <= 180.0 {
        h2p - h1p
    } else if h2p - h1p > 180.0 {
        h2p - h1p - 360.0
    } else {
        h2p - h1p + 360.0
    };
    let d_hp = 2.0 * (c1p * c2p).sqrt() * (0.5 * dhp_deg.to_radians()).sin();

    let l_bar_p = 0.5 * (l1 + l2);
    let c_bar_p = 0.5 * (c1p + c2p);
    let h_bar_p = if c1p * c2p < 1.0e-8 {
        h1p + h2p
    } else if (h1p - h2p).abs() <= 180.0 {
        0.5 * (h1p + h2p)
    } else if h1p + h2p < 360.0 {
        0.5 * (h1p + h2p + 360.0)
    } else {
        0.5 * (h1p + h2p - 360.0)
    };

    let t = 1.0 - 0.17 * (h_bar_p - 30.0).to_radians().cos()
        + 0.24 * (2.0 * h_bar_p).to_radians().cos()
        + 0.32 * (3.0 * h_bar_p + 6.0).to_radians().cos()
        - 0.20 * (4.0 * h_bar_p - 63.0).to_radians().cos();

    let dt = 30.0 * (-(((h_bar_p - 275.0) / 25.0).powi(2))).exp();
    let c_bar_p7 = c_bar_p.powi(7);
    let rc = 2.0 * (c_bar_p7 / (c_bar_p7 + 25.0f32.powi(7))).sqrt();
    let l50_2 = (l_bar_p - 50.0).powi(2);
    let sl = 1.0 + (0.015 * l50_2) / (20.0 + l50_2).sqrt();
    let sc = 1.0 + 0.045 * c_bar_p;
    let sh = 1.0 + 0.015 * c_bar_p * t;
    let rt = -(2.0 * dt).to_radians().sin() * rc;

    let kl = dlp / sl;
    let kc = dcp / sc;
    let kh = d_hp / sh;
    (kl * kl + kc * kc + kh * kh + rt * kc * kh).max(0.0).sqrt()
}

pub fn compute_vertical_9x16_salience_crop(
    prev_center_x: f32,
    prev_vel_x: f32,
    target_salience_x: f32,
    dt_sec: f32,
    omega: f32,
    src_aspect: f32,
) -> (f32, f32, [f32; 2]) {
    let crop_half_w = (0.5 * (9.0 / 16.0) / src_aspect.max(9.0 / 16.0)).clamp(0.1, 0.5);
    let clamped_target = target_salience_x.clamp(crop_half_w, 1.0 - crop_half_w);
    let w = omega.max(0.5);
    let dt = dt_sec.clamp(0.0, 0.25);
    let exp_term = (-w * dt).exp();
    let delta = prev_center_x - clamped_target;
    let temp = (prev_vel_x + w * delta) * dt;
    let next_x = (clamped_target + (delta + temp) * exp_term).clamp(crop_half_w, 1.0 - crop_half_w);
    let next_v = (prev_vel_x - w * temp) * exp_term;
    (next_x, next_v, [next_x - crop_half_w, next_x + crop_half_w])
}

pub fn composite_counterfactual_branch_ab_wipe(
    width: usize,
    height: usize,
    branch_a: &[[f32; 4]],
    branch_b: &[[f32; 4]],
    wipe_norm_x: f32,
) -> Vec<[f32; 4]> {
    assert_eq!(branch_a.len(), width * height);
    assert_eq!(branch_b.len(), width * height);
    let mut out = Vec::with_capacity(width * height);
    let w_f = (width.max(1)) as f32;
    let feather = (2.0 / w_f).max(0.002);

    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let u = ((x as f32) + 0.5) / w_f;
            let t = ((u - (wipe_norm_x - feather)) / (2.0 * feather)).clamp(0.0, 1.0);
            let s = t * t * (3.0 - 2.0 * t);
            let divider = (-(((u - wipe_norm_x).abs() / feather).powi(2))).exp() * 0.65;
            let a = branch_a[idx];
            let b = branch_b[idx];
            out.push([
                a[0] * (1.0 - s) + b[0] * s + divider,
                a[1] * (1.0 - s) + b[1] * s + divider,
                a[2] * (1.0 - s) + b[2] * s + divider,
                a[3] * (1.0 - s) + b[3] * s,
            ]);
        }
    }
    out
}

pub fn compute_waveform_and_cie_xy_vectorscope(
    width: usize,
    height: usize,
    frame_linear_rec2020: &[[f32; 4]],
    bins: usize,
) -> VideoScopesReport {
    let b = bins.max(8);
    let mut luma_waveform = vec![0u32; b * b];
    let mut cie_xy_vectorscope = vec![0u32; b * b];
    let mut peak_luma = 0.0f32;

    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            if idx >= frame_linear_rec2020.len() {
                break;
            }
            let px = frame_linear_rec2020[idx];
            let xyz = linear_rec2020_to_cie_xyz([px[0].max(0.0), px[1].max(0.0), px[2].max(0.0)]);
            let y_luma = xyz[1].max(0.0);
            peak_luma = peak_luma.max(y_luma);

            let col = ((x * b) / width.max(1)).min(b - 1);
            let l_norm = (y_luma / (1.0 + y_luma)).clamp(0.0, 0.9999);
            let row = ((l_norm * (b as f32)) as usize).min(b - 1);
            luma_waveform[row * b + col] = luma_waveform[row * b + col].saturating_add(1);

            let sum_xyz = (xyz[0] + xyz[1] + xyz[2]).max(1.0e-5);
            let cx = (xyz[0] / sum_xyz).clamp(0.0, 0.85) / 0.85;
            let cy = (xyz[1] / sum_xyz).clamp(0.0, 0.90) / 0.90;
            let vx = ((cx * (b as f32)) as usize).min(b - 1);
            let vy = ((cy * (b as f32)) as usize).min(b - 1);
            cie_xy_vectorscope[vy * b + vx] = cie_xy_vectorscope[vy * b + vx].saturating_add(1);
        }
    }

    VideoScopesReport {
        bins: b,
        luma_waveform,
        cie_xy_vectorscope,
        peak_nit_equiv: peak_luma * 100.0,
    }
}
