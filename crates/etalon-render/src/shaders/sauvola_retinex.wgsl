// Multi-Scale Retinex + local Sauvola quotient canceling foxing, water rings, and sun-fade gradients.

struct EmfCellRecord64 {
    // (Ex, Ey, Ez, Bx)
    lane0: vec4<f32>,
    // (By, Bz, poynting_flux, wavelength_nm)
    lane1: vec4<f32>,
    // (refractive_n, extinction_k, coherence_phase, stokes_q)
    lane2: vec4<f32>,
    // (stokes_u, stokes_v, spectral_sigma, confidence_alpha)
    lane3: vec4<f32>,
};

struct SauvolaRetinexParams {
    width: u32,
    height: u32,
    radius_small: u32,
    radius_medium: u32,
    radius_large: u32,
    sauvola_radius: u32,
    sauvola_k: f32,
    dynamic_range_r: f32,
    sigma_floor: f32,
    log_eps: f32,
    retinex_gain: f32,
    b_star_gain: f32,
};

@group(0) @binding(0) var<uniform> params: SauvolaRetinexParams;
@group(0) @binding(1) var<storage, read> emf_in: array<EmfCellRecord64>;
@group(0) @binding(2) var<storage, read> opponent_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> emf_out: array<EmfCellRecord64>;
@group(0) @binding(4) var<storage, read_write> norm_out: array<vec4<f32>>;

fn is_finite_f32(x: f32) -> bool {
    return (x == x) && (abs(x) < 1.0e30);
}

fn extract_luma_b_conf(idx: u32) -> vec3<f32> {
    let cell = emf_in[idx];
    let opp = opponent_in[idx];
    if (is_finite_f32(opp.w) && opp.w > 0.0) {
        return vec3<f32>(max(opp.x, 0.0), opp.y, clamp(opp.w, 0.0, 1.0));
    }
    let e = cell.lane0.xyz;
    let rgb_luma = 0.2126729 * max(e.x, 0.0) + 0.7151522 * max(e.y, 0.0) + 0.0721750 * max(e.z, 0.0);
    let flux = select(0.0, max(cell.lane1.z, 0.0), is_finite_f32(cell.lane1.z));
    let luma = select(rgb_luma, flux, flux > 0.0);
    let b_chan = select(0.0, cell.lane3.z, is_finite_f32(cell.lane3.z));
    let conf = select(0.0, clamp(cell.lane3.w, 0.0, 1.0), is_finite_f32(cell.lane3.w));
    return vec3<f32>(luma, b_chan, conf);
}

fn gaussian_local_mean(cx: i32, cy: i32, radius_u: u32) -> vec2<f32> {
    let r = i32(min(radius_u, 12u));
    let sigma = max(f32(r) * 0.5, 0.65);
    let inv_two_sigma2 = 1.0 / (2.0 * sigma * sigma);
    let stride = select(1, 2, r > 6);

    var sum_l = 0.0;
    var sum_b = 0.0;
    var sum_w = 0.0;

    for (var dy = -r; dy <= r; dy = dy + stride) {
        let ny = u32(clamp(cy + dy, 0, i32(params.height) - 1));
        for (var dx = -r; dx <= r; dx = dx + stride) {
            let nx = u32(clamp(cx + dx, 0, i32(params.width) - 1));
            let s = extract_luma_b_conf(ny * params.width + nx);
            let d2 = f32(dx * dx + dy * dy);
            let w = exp(-d2 * inv_two_sigma2) * s.z;
            sum_l = sum_l + w * s.x;
            sum_b = sum_b + w * s.y;
            sum_w = sum_w + w;
        }
    }

    if (sum_w <= 1.0e-6) {
        return vec2<f32>(0.0, 0.0);
    }
    return vec2<f32>(sum_l / sum_w, sum_b / sum_w);
}

@compute @workgroup_size(8, 8, 1)
fn cs_sauvola_retinex(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let idx = gid.y * params.width + gid.x;
    var cell = emf_in[idx];
    let center = extract_luma_b_conf(idx);
    if (center.z <= 0.0) {
        emf_out[idx] = cell;
        norm_out[idx] = vec4<f32>(0.0);
        return;
    }

    let cx = i32(gid.x);
    let cy = i32(gid.y);
    let eps = max(params.log_eps, 1.0e-4);

    let m0 = gaussian_local_mean(cx, cy, max(params.radius_small, 1u));
    let m1 = gaussian_local_mean(cx, cy, max(params.radius_medium, 2u));
    let m2 = gaussian_local_mean(cx, cy, max(params.radius_large, 4u));

    let log_l = log(center.x + eps);
    let r0 = log_l - log(max(m0.x, 0.0) + eps);
    let r1 = log_l - log(max(m1.x, 0.0) + eps);
    let r2 = log_l - log(max(m2.x, 0.0) + eps);
    let msr_luma = ((r0 + r1 + r2) / 3.0) * params.retinex_gain;

    // Subtract multi-scale yellow-brown foxing bias in b*.
    let mean_b_bias = 0.5 * (m1.y + m2.y);
    let detrended_b = (center.y - mean_b_bias) * params.b_star_gain;

    // Local Sauvola mean and variance.
    let sr = i32(min(params.sauvola_radius, 8u));
    var sum_l = 0.0;
    var sum_l2 = 0.0;
    var sum_w = 0.0;

    for (var dy = -sr; dy <= sr; dy = dy + 1) {
        let ny = u32(clamp(cy + dy, 0, i32(params.height) - 1));
        for (var dx = -sr; dx <= sr; dx = dx + 1) {
            let nx = u32(clamp(cx + dx, 0, i32(params.width) - 1));
            let s = extract_luma_b_conf(ny * params.width + nx);
            let w = s.z;
            sum_l = sum_l + w * s.x;
            sum_l2 = sum_l2 + w * s.x * s.x;
            sum_w = sum_w + w;
        }
    }

    var sauvola_q = 0.0;
    if (sum_w > 1.0e-6) {
        let mu = sum_l / sum_w;
        let var_l = max((sum_l2 / sum_w) - mu * mu, 0.0);
        let sigma = sqrt(var_l);
        let dyn_r = max(params.dynamic_range_r, 1.0e-3);
        let rel_sigma = sigma / max(mu, params.sigma_floor);
        let threshold = mu * (1.0 + params.sauvola_k * ((rel_sigma / dyn_r) - 1.0));
        sauvola_q = (center.x / max(threshold, eps)) - 1.0;
    }

    cell.lane1.z = max(0.0, 0.5 + 0.5 * tanh(msr_luma));
    cell.lane3.z = clamp(detrended_b, -1.0, 1.0);
    cell.lane3.w = center.z;

    emf_out[idx] = cell;
    norm_out[idx] = vec4<f32>(msr_luma, sauvola_q, detrended_b, center.z);
}
