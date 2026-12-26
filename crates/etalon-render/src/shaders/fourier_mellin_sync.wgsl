// Borderless log-polar Fourier-Mellin autocorrelation lattice estimator for scale, rotation, and weft/warp stretch.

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

struct FourierMellinParams {
    width: u32,
    height: u32,
    num_rho: u32,
    num_theta: u32,
    roi_center_x: f32,
    roi_center_y: f32,
    roi_radius: f32,
    min_freq_cycles: f32,
    max_freq_cycles: f32,
    ref_lattice_freq: f32,
    sample_stride: u32,
    reserved: u32,
};

@group(0) @binding(0) var<uniform> params: FourierMellinParams;
@group(0) @binding(1) var<storage, read> emf_in: array<EmfCellRecord64>;
@group(0) @binding(2) var<storage, read_write> log_polar_spectrum: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> lattice_estimate_out: array<vec4<f32>>;

const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;

fn is_finite_f32(x: f32) -> bool {
    return (x == x) && (abs(x) < 1.0e30);
}

fn cell_signal(idx: u32) -> vec2<f32> {
    let cell = emf_in[idx];
    let alpha = select(0.0, clamp(cell.lane3.w, 0.0, 1.0), is_finite_f32(cell.lane3.w));
    if (alpha <= 0.0) {
        return vec2<f32>(0.0, 0.0);
    }
    let e = cell.lane0.xyz;
    let rgb_luma = 0.2126729 * max(e.x, 0.0) + 0.7151522 * max(e.y, 0.0) + 0.0721750 * max(e.z, 0.0);
    let flux = select(0.0, max(cell.lane1.z, 0.0), is_finite_f32(cell.lane1.z));
    let signal = select(rgb_luma, flux, flux > 0.0) + 0.25 * select(0.0, cell.lane3.z, is_finite_f32(cell.lane3.z));
    return vec2<f32>(signal, alpha);
}

@compute @workgroup_size(8, 8, 1)
fn cs_log_polar_spectrum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let rho_idx = gid.x;
    let theta_idx = gid.y;
    if (rho_idx >= params.num_rho || theta_idx >= params.num_theta) {
        return;
    }

    let r_roi = max(params.roi_radius, 4.0);
    let stride = max(params.sample_stride, 1u);
    let x_min = u32(max(i32(floor(params.roi_center_x - r_roi)), 0));
    let x_max = u32(min(i32(ceil(params.roi_center_x + r_roi)), i32(params.width) - 1));
    let y_min = u32(max(i32(floor(params.roi_center_y - r_roi)), 0));
    let y_max = u32(min(i32(ceil(params.roi_center_y + r_roi)), i32(params.height) - 1));

    // Pass 1: borderless circular Hann-windowed DC mean.
    var sum_v = 0.0;
    var sum_w = 0.0;
    for (var py = y_min; py <= y_max; py = py + stride) {
        let dy = f32(py) - params.roi_center_y;
        for (var px = x_min; px <= x_max; px = px + stride) {
            let dx = f32(px) - params.roi_center_x;
            let dist = sqrt(dx * dx + dy * dy);
            if (dist <= r_roi) {
                let hann = 0.5 * (1.0 + cos(PI * dist / r_roi));
                let s = cell_signal(py * params.width + px);
                let w = hann * s.y;
                sum_v = sum_v + w * s.x;
                sum_w = sum_w + w;
            }
        }
    }

    let mean_v = select(0.0, sum_v / sum_w, sum_w > 1.0e-6);

    let f_min = max(params.min_freq_cycles, 0.5);
    let f_max = max(params.max_freq_cycles, f_min * 1.1);
    let log_f_min = log(f_min);
    let log_f_max = log(f_max);
    let t_rho = select(0.0, f32(rho_idx) / f32(params.num_rho - 1u), params.num_rho > 1u);
    let radial_freq = exp(mix(log_f_min, log_f_max, t_rho));

    // Real-valued autocorrelation power spectrum is pi-periodic in angle.
    let theta = (f32(theta_idx) / f32(max(params.num_theta, 1u))) * PI;
    let kx = (TWO_PI * radial_freq / (2.0 * r_roi)) * cos(theta);
    let ky = (TWO_PI * radial_freq / (2.0 * r_roi)) * sin(theta);

    // Pass 2: direct Fourier evaluation at log-polar (kx, ky).
    var re = 0.0;
    var im = 0.0;
    for (var py = y_min; py <= y_max; py = py + stride) {
        let dy = f32(py) - params.roi_center_y;
        for (var px = x_min; px <= x_max; px = px + stride) {
            let dx = f32(px) - params.roi_center_x;
            let dist = sqrt(dx * dx + dy * dy);
            if (dist <= r_roi) {
                let hann = 0.5 * (1.0 + cos(PI * dist / r_roi));
                let s = cell_signal(py * params.width + px);
                let centered = (s.x - mean_v) * hann * s.y;
                let phase = kx * dx + ky * dy;
                re = re + centered * cos(phase);
                im = im - centered * sin(phase);
            }
        }
    }

    let norm = max(sum_w, 1.0);
    let power = (re * re + im * im) / (norm * norm);
    let out_idx = theta_idx * params.num_rho + rho_idx;
    log_polar_spectrum[out_idx] = vec4<f32>(power, re / norm, im / norm, radial_freq);
}

var<workgroup> wg_best_score: array<f32, 64>;
var<workgroup> wg_best_theta: array<u32, 64>;
var<workgroup> wg_best_fwarp: array<f32, 64>;
var<workgroup> wg_best_fweft: array<f32, 64>;
var<workgroup> wg_energy_sum: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn cs_estimate_lattice_stretch(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    if (wid.x > 0u || wid.y > 0u || wid.z > 0u) {
        return;
    }

    let lane = lid.x;
    let n_theta = max(params.num_theta, 2u);
    let n_rho = max(params.num_rho, 1u);
    let half_theta = max(n_theta / 2u, 1u);

    var lane_score = -1.0;
    var lane_theta = 0u;
    var lane_fwarp = params.ref_lattice_freq;
    var lane_fweft = params.ref_lattice_freq;
    var lane_energy = 0.0;

    for (var t = lane; t < half_theta; t = t + 64u) {
        let t_ortho = (t + half_theta) % n_theta;
        var warp_peak = -1.0;
        var warp_freq = params.ref_lattice_freq;
        var weft_peak = -1.0;
        var weft_freq = params.ref_lattice_freq;

        for (var r = 0u; r < n_rho; r = r + 1u) {
            let sw = log_polar_spectrum[t * n_rho + r];
            let so = log_polar_spectrum[t_ortho * n_rho + r];
            lane_energy = lane_energy + sw.x + so.x;

            let take_w = sw.x > warp_peak;
            warp_peak = select(warp_peak, sw.x, take_w);
            warp_freq = select(warp_freq, max(sw.w, 1.0e-4), take_w);

            let take_o = so.x > weft_peak;
            weft_peak = select(weft_peak, so.x, take_o);
            weft_freq = select(weft_freq, max(so.w, 1.0e-4), take_o);
        }

        let pair_score = sqrt(max(warp_peak, 0.0) * max(weft_peak, 0.0));
        let better = pair_score > lane_score;
        lane_score = select(lane_score, pair_score, better);
        lane_theta = select(lane_theta, t, better);
        lane_fwarp = select(lane_fwarp, warp_freq, better);
        lane_fweft = select(lane_fweft, weft_freq, better);
    }

    wg_best_score[lane] = lane_score;
    wg_best_theta[lane] = lane_theta;
    wg_best_fwarp[lane] = lane_fwarp;
    wg_best_fweft[lane] = lane_fweft;
    wg_energy_sum[lane] = lane_energy;
    workgroupBarrier();

    if (lane == 0u) {
        var best_score = -1.0;
        var best_theta_idx = 0u;
        var best_f_warp = params.ref_lattice_freq;
        var best_f_weft = params.ref_lattice_freq;
        var total_energy = 0.0;

        for (var k = 0u; k < 64u; k = k + 1u) {
            total_energy += wg_energy_sum[k];
            let sc = wg_best_score[k];
            let th = wg_best_theta[k];
            let better = (sc > best_score) || (sc == best_score && th < best_theta_idx);
            best_score = select(best_score, sc, better);
            best_theta_idx = select(best_theta_idx, th, better);
            best_f_warp = select(best_f_warp, wg_best_fwarp[k], better);
            best_f_weft = select(best_f_weft, wg_best_fweft[k], better);
        }

        let ref_f = max(params.ref_lattice_freq, 1.0e-4);
        let scale_warp = ref_f / max(best_f_warp, 1.0e-4);
        let scale_weft = ref_f / max(best_f_weft, 1.0e-4);
        let mean_scale = sqrt(scale_warp * scale_weft);
        let anisotropy_ratio = scale_warp / max(scale_weft, 1.0e-5);
        let rotation_rad = (f32(best_theta_idx) / f32(n_theta)) * PI;
        let avg_energy = total_energy / f32(max(n_theta * n_rho, 1u));
        let confidence = clamp(best_score / (avg_energy + 1.0e-6), 0.0, 100.0);

        lattice_estimate_out[0] = vec4<f32>(scale_warp, scale_weft, rotation_rad, anisotropy_ratio);
        lattice_estimate_out[1] = vec4<f32>(mean_scale, best_score, confidence, log(max(mean_scale, 1.0e-5)));
    }
}
