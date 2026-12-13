use super::studio_previs::{octa_decode_unit_normal, PrevisPixelGuide64};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeroWavelengthMisSample {
    pub wavelengths_nm: [f32; 4],
    pub radiance_lanes: [f32; 4],
    pub pdf_bsdf: [f32; 4],
    pub pdf_nee: [f32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianSurfel3dgs {
    pub center_ndc_xy: [f32; 2],
    pub depth_m: f32,
    pub cov2d_xx_xy_yy: [f32; 3],
    pub linear_cie_xyz: [f32; 3],
    pub opacity: f32,
}

pub fn wyman_cie1931_xyz(lambda_nm: f32) -> [f32; 3] {
    let t1 = (lambda_nm - 442.0) * if lambda_nm < 442.0 { 0.0624 } else { 0.0374 };
    let t2 = (lambda_nm - 599.8) * if lambda_nm < 599.8 { 0.0264 } else { 0.0323 };
    let t3 = (lambda_nm - 501.1) * if lambda_nm < 501.1 { 0.0490 } else { 0.0382 };
    let x = 0.362 * (-0.5 * t1 * t1).exp() + 1.056 * (-0.5 * t2 * t2).exp()
        - 0.065 * (-0.5 * t3 * t3).exp();

    let y1 = (lambda_nm - 568.8) * if lambda_nm < 568.8 { 0.0213 } else { 0.0247 };
    let y2 = (lambda_nm - 530.9) * if lambda_nm < 530.9 { 0.0613 } else { 0.0322 };
    let y = 0.821 * (-0.5 * y1 * y1).exp() + 0.286 * (-0.5 * y2 * y2).exp();

    let z1 = (lambda_nm - 437.0) * if lambda_nm < 437.0 { 0.0845 } else { 0.0278 };
    let z2 = (lambda_nm - 459.0) * if lambda_nm < 459.0 { 0.0385 } else { 0.0725 };
    let z = 1.217 * (-0.5 * z1 * z1).exp() + 0.681 * (-0.5 * z2 * z2).exp();

    [x.max(0.0), y.max(0.0), z.max(0.0)]
}

pub fn stratified_r2_hero_wavelengths(frame_idx: u32, pixel_x: u32, pixel_y: u32) -> [f32; 4] {
    let u = ((pixel_x as f32) * 0.75487766
        + (pixel_y as f32) * 0.56984029
        + (frame_idx as f32) * 0.61803399)
        .fract();
    let mut out = [0.0f32; 4];
    for (i, slot) in out.iter_mut().enumerate() {
        let stratum_u = (u + (i as f32) * 0.25).fract();
        *slot = 380.0 + stratum_u * 400.0;
    }
    out
}

pub fn evaluate_hero_wavelength_mis_cie_xyz(sample: &HeroWavelengthMisSample) -> [f32; 3] {
    let p_b0 = sample.pdf_bsdf[0].max(1.0e-6);
    let mut sum_p2 = 0.0f32;
    for i in 0..4 {
        let pb = sample.pdf_bsdf[i].max(0.0);
        let pdf_n = sample.pdf_nee[i].max(0.0);
        sum_p2 += pb * pb + pdf_n * pdf_n;
    }
    let mis_weight = (p_b0 * p_b0) / sum_p2.max(1.0e-12);
    let mut xyz = [0.0f32; 3];
    for i in 0..4 {
        let cmf = wyman_cie1931_xyz(sample.wavelengths_nm[i]);
        let rad = sample.radiance_lanes[i].max(0.0) * mis_weight;
        xyz[0] += rad * cmf[0];
        xyz[1] += rad * cmf[1];
        xyz[2] += rad * cmf[2];
    }
    xyz
}

pub fn cie_xyz_to_linear_rec2020(xyz: [f32; 3]) -> [f32; 3] {
    let r = 1.7166512 * xyz[0] - 0.3556708 * xyz[1] - 0.2533663 * xyz[2];
    let g = -0.6666844 * xyz[0] + 1.6164812 * xyz[1] + 0.0157685 * xyz[2];
    let b = 0.0176399 * xyz[0] - 0.0427706 * xyz[1] + 0.9421031 * xyz[2];
    [r.max(0.0), g.max(0.0), b.max(0.0)]
}

pub fn linear_rec2020_to_cie_xyz(rgb: [f32; 3]) -> [f32; 3] {
    let x = 0.6369580 * rgb[0] + 0.1446169 * rgb[1] + 0.1688810 * rgb[2];
    let y = 0.2627002 * rgb[0] + 0.6779981 * rgb[1] + 0.0593017 * rgb[2];
    let z = 0.0000000 * rgb[0] + 0.0280727 * rgb[1] + 1.0609851 * rgb[2];
    [x.max(0.0), y.max(0.0), z.max(0.0)]
}

pub fn splat_3dgs_ewa_linear_xyz(
    pixel_ndc_xy: [f32; 2],
    sorted_front_to_back: &[GaussianSurfel3dgs],
    background_xyz: [f32; 3],
) -> [f32; 4] {
    let mut accum_xyz = [0.0f32; 3];
    let mut transmittance = 1.0f32;

    for s in sorted_front_to_back {
        if transmittance < 1.0e-3 {
            break;
        }
        let dx = pixel_ndc_xy[0] - s.center_ndc_xy[0];
        let dy = pixel_ndc_xy[1] - s.center_ndc_xy[1];
        let a = s.cov2d_xx_xy_yy[0].max(1.0e-6);
        let b = s.cov2d_xx_xy_yy[1];
        let c = s.cov2d_xx_xy_yy[2].max(1.0e-6);
        let det = (a * c - b * b).max(1.0e-9);
        let inv_xx = c / det;
        let inv_xy = -b / det;
        let inv_yy = a / det;
        let power = 0.5 * (dx * dx * inv_xx + 2.0 * dx * dy * inv_xy + dy * dy * inv_yy);
        if power > 12.0 {
            continue;
        }
        let alpha = (s.opacity.clamp(0.0, 0.995) * (-power).exp()).clamp(0.0, 0.995);
        let weight = transmittance * alpha;
        accum_xyz[0] += weight * s.linear_cie_xyz[0].max(0.0);
        accum_xyz[1] += weight * s.linear_cie_xyz[1].max(0.0);
        accum_xyz[2] += weight * s.linear_cie_xyz[2].max(0.0);
        transmittance *= 1.0 - alpha;
    }

    [
        accum_xyz[0] + transmittance * background_xyz[0].max(0.0),
        accum_xyz[1] + transmittance * background_xyz[1].max(0.0),
        accum_xyz[2] + transmittance * background_xyz[2].max(0.0),
        1.0 - transmittance,
    ]
}

pub fn denoise_aov_guided_svgf_xyz(
    width: usize,
    height: usize,
    noisy_xyz: &[[f32; 3]],
    guides: &[PrevisPixelGuide64],
    sigma_depth: f32,
    normal_power: f32,
    sigma_luma: f32,
) -> Vec<[f32; 3]> {
    assert_eq!(noisy_xyz.len(), width * height);
    assert_eq!(guides.len(), width * height);

    let inv_sd = 1.0 / sigma_depth.max(1.0e-3);
    let inv_sl = 1.0 / sigma_luma.max(1.0e-3);
    let mut out = vec![[0.0f32; 3]; width * height];

    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let c_xyz = noisy_xyz[idx];
            let c_guide = &guides[idx];
            if c_guide.is_sanctuary_scrubbed() {
                out[idx] = [0.0, 0.0, 0.0];
                continue;
            }
            let z0 = c_guide.depth_normal_octa[0];
            let n0 = octa_decode_unit_normal([
                c_guide.depth_normal_octa[1],
                c_guide.depth_normal_octa[2],
            ]);
            let l0 = c_xyz[1].max(0.0);

            let mut sum = [0.0f32; 3];
            let mut w_sum = 0.0f32;

            let y_min = y.saturating_sub(1);
            let y_max = (y + 1).min(height - 1);
            let x_min = x.saturating_sub(1);
            let x_max = (x + 1).min(width - 1);

            for ny in y_min..=y_max {
                for nx in x_min..=x_max {
                    let nidx = ny * width + nx;
                    let ng = &guides[nidx];
                    if ng.is_sanctuary_scrubbed() {
                        continue;
                    }
                    let z1 = ng.depth_normal_octa[0];
                    let n1 =
                        octa_decode_unit_normal([ng.depth_normal_octa[1], ng.depth_normal_octa[2]]);
                    let nxyz = noisy_xyz[nidx];
                    let l1 = nxyz[1].max(0.0);

                    let wz = (-((z0 - z1).abs() * inv_sd)).exp();
                    let ndot = (n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2]).clamp(0.0, 1.0);
                    let wn = ndot.powf(normal_power.max(1.0));
                    let wl = (-((l0 - l1).abs() * inv_sl)).exp();
                    let w = (wz * wn * wl).max(1.0e-5);

                    sum[0] += w * nxyz[0];
                    sum[1] += w * nxyz[1];
                    sum[2] += w * nxyz[2];
                    w_sum += w;
                }
            }

            if w_sum > 0.0 {
                out[idx] = [sum[0] / w_sum, sum[1] / w_sum, sum[2] / w_sum];
            } else {
                out[idx] = c_xyz;
            }
        }
    }

    out
}
