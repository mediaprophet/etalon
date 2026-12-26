// Anisotropic Huber/Tukey scratch-erasure clamping (LLR = 0.0) orthogonal to LH2/HL2 + S4 azimuthal Sobel subtraction.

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

struct HuberErasureParams {
    width: u32,
    height: u32,
    slot_count: u32,
    crest_sectors: u32,
    huber_delta: f32,
    tukey_cutoff: f32,
    anisotropy_thresh: f32,
    max_llr: f32,
    scale_floor: f32,
    crest_center_x: f32,
    crest_center_y: f32,
    erasure_deadband: f32,
    macro_grad_x: f32,
    macro_grad_y: f32,
    llr_gain: f32,
    reserved: f32,
};

@group(0) @binding(0) var<uniform> params: HuberErasureParams;
@group(0) @binding(1) var<storage, read> emf_in: array<EmfCellRecord64>;
@group(0) @binding(2) var<storage, read> raw_llrs: array<f32>;
@group(0) @binding(3) var<storage, read_write> clamped_llrs: array<f32>;
@group(0) @binding(4) var<storage, read_write> s4_sobel_out: array<vec4<f32>>;

fn is_finite_f32(x: f32) -> bool {
    return (x == x) && (abs(x) < 1.0e30);
}

fn cell_scalar(ix: i32, iy: i32) -> vec2<f32> {
    let cx = u32(clamp(ix, 0, i32(params.width) - 1));
    let cy = u32(clamp(iy, 0, i32(params.height) - 1));
    let cell = emf_in[cy * params.width + cx];
    let conf = select(0.0, clamp(cell.lane3.w, 0.0, 1.0), is_finite_f32(cell.lane3.w));
    if (conf <= 0.0) {
        return vec2<f32>(0.0, 0.0);
    }
    let e = cell.lane0.xyz;
    let rgb_luma = 0.2126729 * e.x + 0.7151522 * e.y + 0.0721750 * e.z;
    let flux = select(0.0, cell.lane1.z, is_finite_f32(cell.lane1.z));
    let base_v = select(rgb_luma, flux, abs(flux) > 0.0);
    let sq = select(0.0, cell.lane2.w, is_finite_f32(cell.lane2.w));
    return vec2<f32>(base_v + 0.1 * sq, conf);
}

fn load_llr_clamped(ix: i32, iy: i32) -> f32 {
    let cx = u32(clamp(ix, 0, i32(params.width) - 1));
    let cy = u32(clamp(iy, 0, i32(params.height) - 1));
    let idx = cy * params.width + cx;
    if (idx >= params.slot_count) {
        return 0.0;
    }
    let v = raw_llrs[idx];
    return select(0.0, v, is_finite_f32(v));
}

fn huber_tukey_weight_u(u: f32, delta: f32, tukey_c: f32) -> f32 {
    if (u >= tukey_c) {
        return 0.0;
    }
    if (u <= delta) {
        return 1.0;
    }
    let w_huber = delta / max(u, 1.0e-6);
    let span = max(tukey_c - delta, 1.0e-4);
    let ratio = (u - delta) / span;
    let t = 1.0 - ratio * ratio;
    return w_huber * t * t;
}

fn median8(vals_in: array<f32, 8>) -> f32 {
    var a = vals_in;
    for (var i = 1u; i < 8u; i = i + 1u) {
        let key = a[i];
        var j = i;
        while (j > 0u && a[j - 1u] > key) {
            a[j] = a[j - 1u];
            j = j - 1u;
        }
        a[j] = key;
    }
    return 0.5 * (a[3] + a[4]);
}

@compute @workgroup_size(64, 1, 1)
fn cs_huber_scratch_erasure(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.slot_count || params.width == 0u || params.height == 0u) {
        return;
    }

    let raw = raw_llrs[idx];
    let cell = emf_in[idx];
    if (!is_finite_f32(raw) || !is_finite_f32(cell.lane3.w) || cell.lane3.w <= 0.0) {
        clamped_llrs[idx] = 0.0;
        return;
    }

    let x = i32(idx % params.width);
    let y = i32(idx / params.width);

    // Orthogonal to LH2/HL2: diagonal HH residual + directional gradient anisotropy.
    let v_nw = cell_scalar(x - 1, y - 1).x;
    let v_n = cell_scalar(x, y - 1).x;
    let v_ne = cell_scalar(x + 1, y - 1).x;
    let v_w = cell_scalar(x - 1, y).x;
    let v_e = cell_scalar(x + 1, y).x;
    let v_sw = cell_scalar(x - 1, y + 1).x;
    let v_s = cell_scalar(x, y + 1).x;
    let v_se = cell_scalar(x + 1, y + 1).x;

    let grad_h = abs(v_e - v_w);
    let grad_v = abs(v_s - v_n);
    let hh_orth = abs(0.25 * (v_se - v_sw - v_ne + v_nw));
    let v_abs_nb = array<f32, 8>(
        abs(v_nw), abs(v_n), abs(v_ne), abs(v_w), abs(v_e), abs(v_sw), abs(v_s), abs(v_se)
    );
    let local_v_scale = max(median8(v_abs_nb), params.scale_floor);
    let hh_z = hh_orth / local_v_scale;
    let aniso_ratio = max(grad_h, grad_v) / (min(grad_h, grad_v) + params.scale_floor);

    // Robust neighborhood LLR magnitude baseline across 8 neighbors via median + MAD.
    let nb_abs = array<f32, 8>(
        abs(load_llr_clamped(x - 1, y - 1)),
        abs(load_llr_clamped(x, y - 1)),
        abs(load_llr_clamped(x + 1, y - 1)),
        abs(load_llr_clamped(x - 1, y)),
        abs(load_llr_clamped(x + 1, y)),
        abs(load_llr_clamped(x - 1, y + 1)),
        abs(load_llr_clamped(x, y + 1)),
        abs(load_llr_clamped(x + 1, y + 1))
    );
    let nb_med = median8(nb_abs);
    let nb_dev = array<f32, 8>(
        abs(nb_abs[0] - nb_med),
        abs(nb_abs[1] - nb_med),
        abs(nb_abs[2] - nb_med),
        abs(nb_abs[3] - nb_med),
        abs(nb_abs[4] - nb_med),
        abs(nb_abs[5] - nb_med),
        abs(nb_abs[6] - nb_med),
        abs(nb_abs[7] - nb_med)
    );
    let nb_mad = 1.4826 * median8(nb_dev);
    let local_scale = max(nb_mad + 0.25 * nb_med, params.scale_floor);

    let mag_residual = max(abs(raw) - nb_med, 0.0);
    let u = max(mag_residual / local_scale, hh_z);
    let w = huber_tukey_weight_u(u, params.huber_delta, params.tukey_cutoff);

    // Explicitly clamp scratched/anisotropic outlier slots to LLR = 0.0 (known erasure).
    let is_anisotropic_scratch = (aniso_ratio > params.anisotropy_thresh) && (abs(raw) > nb_med + params.tukey_cutoff * local_scale * 0.5);
    if (w <= 0.0 || is_anisotropic_scratch || abs(raw) < params.erasure_deadband) {
        clamped_llrs[idx] = 0.0;
        return;
    }

    let out_llr = clamp(raw * w * params.llr_gain, -params.max_llr, params.max_llr);
    clamped_llrs[idx] = out_llr;
}

fn sobel_grad_at(ix: i32, iy: i32) -> vec2<f32> {
    let tl = cell_scalar(ix - 1, iy - 1).x;
    let tc = cell_scalar(ix, iy - 1).x;
    let tr = cell_scalar(ix + 1, iy - 1).x;
    let ml = cell_scalar(ix - 1, iy).x;
    let mr = cell_scalar(ix + 1, iy).x;
    let bl = cell_scalar(ix - 1, iy + 1).x;
    let bc = cell_scalar(ix, iy + 1).x;
    let br = cell_scalar(ix + 1, iy + 1).x;

    let gx = ((tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)) * 0.125;
    let gy = ((bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)) * 0.125;
    return vec2<f32>(gx, gy);
}

@compute @workgroup_size(8, 8, 1)
fn cs_s4_azimuthal_sobel_subtract(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let ix = i32(gid.x);
    let iy = i32(gid.y);
    let idx = gid.y * params.width + gid.x;

    let grad = sobel_grad_at(ix, iy);
    let gx_detrended = grad.x - params.macro_grad_x;
    let gy_detrended = grad.y - params.macro_grad_y;

    let rx = f32(gid.x) - params.crest_center_x;
    let ry = f32(gid.y) - params.crest_center_y;
    let r = sqrt(rx * rx + ry * ry);
    let er = select(vec2<f32>(1.0, 0.0), vec2<f32>(rx / r, ry / r), r > 1.0e-4);
    let et = vec2<f32>(-er.y, er.x);

    // Adjacent outer bevel Sobel subtraction cancels any residual linear lighting plane identically.
    let ox = i32(round(f32(gid.x) + er.x));
    let oy = i32(round(f32(gid.y) + er.y));
    let grad_outer = sobel_grad_at(ox, oy);
    let grad_diff = grad - grad_outer;

    let radial_diff = dot(grad_diff, er);
    let azimuthal_diff = dot(grad_diff, et);

    s4_sobel_out[idx] = vec4<f32>(gx_detrended, gy_detrended, radial_diff, azimuthal_diff);
}
