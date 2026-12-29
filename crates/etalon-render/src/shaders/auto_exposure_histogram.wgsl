// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//
// WP-SOTA-16: 256-Bin Compute Auto-Exposure Log2-Luminance Histogram & EMA Reduction.
// Pass 1 (`cs_build_histogram`, 16x16x1): workgroup-local 256-bin atomic accumulation -> global histogram.
// Pass 2 (`cs_reduce_exposure`, 256x1x1): [5%, 95%] trimmed mean + asymmetric EMA adaptation
// writing 16-byte `AutoExposureSummaryGpu` compatible with `ReadbackStagingPool`.

const NUM_BINS: u32 = 256u;

struct AutoExposureUniform {
    log2_range_and_trim: vec4<f32>, // x: min_log2_luma, y: max_log2_luma, z: low_pct (0.05), w: high_pct (0.95)
    adapt_and_clamp: vec4<f32>,     // x: dt_s, y: adapt_speed_up, z: adapt_speed_down, w: target_key_luma
    exposure_bounds: vec4<f32>,     // x: min_exposure, y: max_exposure, z: prev_exposure, w: min_luma_eps
};

struct AutoExposureSummaryGpu {
    log2_luma_sum: f32,
    weight_sum: f32,
    exposure_scale: f32,
    sample_count: u32,
};

@group(0) @binding(0) var<uniform> ae: AutoExposureUniform;
@group(0) @binding(1) var hdr_scene: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> histogram: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> summary: AutoExposureSummaryGpu;

var<workgroup> local_hist: array<atomic<u32>, 256>;
var<workgroup> shared_counts: array<u32, 256>;

fn luma_to_bin(luma: f32) -> u32 {
    let eps_raw = ae.exposure_bounds.w;
    let eps = max(select(1.0e-6, eps_raw, eps_raw == eps_raw), 1.0e-6);
    if (!(luma > eps)) {
        return 0u;
    }
    let min_l2_raw = ae.log2_range_and_trim.x;
    let max_l2_raw = ae.log2_range_and_trim.y;
    let min_l2 = select(-10.0, min_l2_raw, min_l2_raw == min_l2_raw);
    let max_l2 = select(min_l2 + 1.0e-3, max_l2_raw, max_l2_raw == max_l2_raw);
    let span = max(max_l2 - min_l2, 1.0e-3);
    let t = clamp((log2(luma) - min_l2) / span, 0.0, 1.0);
    return clamp(1u + u32(floor(t * 254.0 + 0.5)), 1u, 255u);
}

fn bin_center_log2(bin: u32) -> f32 {
    let min_l2_raw = ae.log2_range_and_trim.x;
    let max_l2_raw = ae.log2_range_and_trim.y;
    let min_l2 = select(-10.0, min_l2_raw, min_l2_raw == min_l2_raw);
    let max_l2 = max(select(min_l2 + 1.0e-3, max_l2_raw, max_l2_raw == max_l2_raw), min_l2 + 1.0e-3);
    if (bin == 0u) {
        return min_l2;
    }
    let t = (f32(bin) - 1.0) / 254.0;
    return mix(min_l2, max_l2, clamp(t, 0.0, 1.0));
}

@compute @workgroup_size(16, 16, 1)
fn cs_build_histogram(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    // Unconditional init + barrier preserves uniform control flow.
    atomicStore(&local_hist[lid], 0u);
    workgroupBarrier();

    let dims = textureDimensions(hdr_scene, 0);
    if (gid.x < dims.x && gid.y < dims.y) {
        let rgb = max(textureLoad(hdr_scene, vec2<i32>(i32(gid.x), i32(gid.y)), 0).rgb, vec3<f32>(0.0));
        let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let bin = luma_to_bin(luma);
        atomicAdd(&local_hist[bin], 1u);
    }

    workgroupBarrier();

    let hist_len = arrayLength(&histogram);
    let count = atomicLoad(&local_hist[lid]);
    if (count > 0u && lid < hist_len) {
        atomicAdd(&histogram[lid], count);
    }
}

@compute @workgroup_size(256, 1, 1)
fn cs_reduce_exposure(@builtin(local_invocation_index) lid: u32) {
    let hist_len = arrayLength(&histogram);
    var bin_count = 0u;
    if (lid < hist_len) {
        bin_count = atomicLoad(&histogram[lid]);
        atomicStore(&histogram[lid], 0u);
    }
    shared_counts[lid] = bin_count;
    workgroupBarrier();

    if (lid != 0u) {
        return;
    }

    var total_nonzero: u32 = 0u;
    for (var b: u32 = 1u; b < NUM_BINS; b = b + 1u) {
        total_nonzero += shared_counts[b];
    }
    let total_all = total_nonzero + shared_counts[0u];
    let min_exp_raw = ae.exposure_bounds.x;
    let max_exp_raw = ae.exposure_bounds.y;
    let prev_exp_raw = ae.exposure_bounds.z;
    let min_exp = max(select(1.0e-4, min_exp_raw, min_exp_raw == min_exp_raw), 1.0e-4);
    let max_exp = max(select(min_exp, max_exp_raw, max_exp_raw == max_exp_raw), min_exp);
    let prev_exp = clamp(select(1.0, prev_exp_raw, prev_exp_raw == prev_exp_raw), min_exp, max_exp);

    if (total_nonzero == 0u) {
        summary.log2_luma_sum = 0.0;
        summary.weight_sum = 0.0;
        summary.exposure_scale = prev_exp;
        summary.sample_count = total_all;
        return;
    }

    let low_raw = ae.log2_range_and_trim.z;
    let high_raw = ae.log2_range_and_trim.w;
    let low_pct = clamp(select(0.05, low_raw, low_raw == low_raw), 0.0, 0.49);
    // Always trim at least the top 2% (enforces 2-5% outlier clamp even if caller passes 1.0).
    let high_pct = clamp(select(0.95, high_raw, high_raw == high_raw), low_pct + 0.01, 0.98);

    // Guard dark frames where fewer than 1% of pixels are lit (likely sparse glare spikes).
    if (total_all >= 100u && total_nonzero < max(16u, total_all / 100u)) {
        summary.log2_luma_sum = 0.0;
        summary.weight_sum = 0.0;
        summary.exposure_scale = prev_exp;
        summary.sample_count = total_all;
        return;
    }

    let total_f = f32(total_nonzero);
    let lo_rank = total_f * low_pct;
    let hi_rank = total_f * high_pct;

    var cum: f32 = 0.0;
    var w_sum: f32 = 0.0;
    var log2_sum: f32 = 0.0;
    var peak_bin: u32 = 0u;
    var peak_count: u32 = 0u;
    for (var b: u32 = 1u; b < NUM_BINS; b = b + 1u) {
        let count_u = shared_counts[b];
        if (count_u > 0u && count_u >= peak_count) {
            peak_count = count_u;
            peak_bin = b;
        }
        let c = f32(count_u);
        if (c > 0.0) {
            let next_cum = cum + c;
            let take = max(min(next_cum, hi_rank) - max(cum, lo_rank), 0.0);
            if (take > 0.0) {
                log2_sum += take * bin_center_log2(b);
                w_sum += take;
            }
            cum = next_cum;
        }
    }

    if (w_sum <= 0.0) {
        summary.log2_luma_sum = 0.0;
        summary.weight_sum = 0.0;
        summary.exposure_scale = prev_exp;
        summary.sample_count = total_all;
        return;
    }

    let avg_log2 = log2_sum / w_sum;
    let avg_luma = exp2(clamp(avg_log2, -16.0, 16.0));
    let target_key_raw = ae.adapt_and_clamp.w;
    let target_key = max(select(0.18, target_key_raw, target_key_raw == target_key_raw), 1.0e-3);
    var target_exp = clamp(target_key / max(avg_luma, 1.0e-4), min_exp, max_exp);

    if (peak_bin >= 245u && peak_count >= max(2u, total_nonzero / 50u) && total_nonzero < total_all / 20u) {
        target_exp = max(target_exp, prev_exp * 0.5);
    }

    let dt_raw = ae.adapt_and_clamp.x;
    let speed_up_raw = ae.adapt_and_clamp.y;
    let speed_down_raw = ae.adapt_and_clamp.z;
    let dt_s = clamp(select(0.0, dt_raw, dt_raw == dt_raw), 0.0, 10.0);
    let speed_up = clamp(select(0.0, speed_up_raw, speed_up_raw == speed_up_raw), 0.0, 100.0);
    let speed_down = clamp(select(0.0, speed_down_raw, speed_down_raw == speed_down_raw), 0.0, 100.0);
    let speed = select(speed_down, speed_up, target_exp > prev_exp);
    let alpha = clamp(1.0 - exp(-dt_s * speed), 0.0, 1.0);
    let adapted_exp = clamp(mix(prev_exp, target_exp, alpha), min_exp, max_exp);

    summary.log2_luma_sum = log2_sum;
    summary.weight_sum = w_sum;
    summary.exposure_scale = adapted_exp;
    summary.sample_count = total_all;
}
