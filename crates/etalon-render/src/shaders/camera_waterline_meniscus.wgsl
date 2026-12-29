// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//
// Split Wet/Dry Waterline Camera Meniscus and Draining Lens Droplets Post-Pass.
// Evaluates dynamic wave plane signed distance across screen UV to render:
// - Thick dark/refractive curved meniscus ribbon at the air/water interface
// - Underwater Beer-Lambert tint with Snell's window and TIR boundary
// - Integer-PCG32 seeded draining lens droplets sliding with gravity and trail thinning

const MENISCUS_PI: f32 = 3.14159265359;
const MENISCUS_POW_EPS: f32 = 1.0e-6;
const MENISCUS_DIV_EPS: f32 = 1.0e-6;
const MENISCUS_WATER_IOR: f32 = 1.333;
// cos(asin(1 / 1.333)) for water-to-air Snell's window critical cone.
const MENISCUS_SNELL_COS_CRIT: f32 = 0.66122511;

const FLAG_MENISCUS_ENABLED: u32 = 1u << 0u;
const FLAG_SNELL_WINDOW: u32 = 1u << 1u;
const FLAG_LENS_DROPLETS: u32 = 1u << 2u;

// Matches qualia_core_db::render::gpu::hydrology_expansion::WaterlineMeniscusUniformGpu (96 B).
struct WaterlineMeniscusUniform {
    wave_plane: vec4<f32>,         // x: height_ndc, y: roll_slope, z: wave_amp, w: wave_freq_x
    wave_dynamics: vec4<f32>,      // x: time_s, y: wave_speed, z: meniscus_half_width, w: aspect_ratio
    underwater_optics: vec4<f32>,  // xyz: extinction_rgb (m^-1), w: cam_submersion_depth_m
    water_scatter_tint: vec4<f32>, // xyz: inscatter_rgb, w: refract_strength
    droplets: vec4<f32>,           // x: exit_wetness, y: exit_elapsed_s, z: density, w: gravity_scale
    control: vec4<u32>,            // x: seed, y: flags, z: reserved0, w: reserved1
};

@group(0) @binding(0) var<uniform> params: WaterlineMeniscusUniform;
@group(0) @binding(1) var scene_color: texture_2d<f32>;
@group(0) @binding(2) var scene_depth: texture_2d<f32>;
@group(0) @binding(3) var linear_sampler: sampler;

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vertex_main(@builtin(vertex_index) vid: u32) -> VertexOutput {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VertexOutput;
    out.clip_pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

// Integer PCG32 hash (zero sin/fract hashing).
fn meniscus_pcg32(state_in: u32) -> u32 {
    let state = state_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn meniscus_u32_to_unit(v: u32) -> f32 {
    return f32(v >> 8u) * (1.0 / 16777216.0);
}

fn meniscus_safe_pow(base: f32, exponent: f32) -> f32 {
    return pow(max(base, MENISCUS_POW_EPS), exponent);
}

// Evaluates dynamic wave waterline height in centered vertical UV coords (0.5 = mid-screen).
fn meniscus_wave_y(u_coord: f32) -> f32 {
    let cx = u_coord - 0.5;
    let h0 = 0.5 - params.wave_plane.x;
    let roll = params.wave_plane.y * cx;
    let amp = params.wave_plane.z;
    let freq = max(params.wave_plane.w, 0.1);
    let phase = cx * freq * 2.0 * MENISCUS_PI - params.wave_dynamics.x * params.wave_dynamics.y;
    let primary = sin(phase);
    let ripple = 0.28 * sin(phase * 2.31 + 1.45) + 0.11 * cos(phase * 4.17 - 0.8);
    // In UV space y=0 is top (air), y=1 is bottom (water); invert sign for wave crest upward.
    return h0 - roll - amp * (primary + ripple);
}

// Signed distance to dynamic wave plane: positive above water (air), negative underwater.
fn meniscus_signed_distance(uv: vec2<f32>) -> f32 {
    return meniscus_wave_y(uv.x) - uv.y;
}

fn meniscus_wave_slope(u_coord: f32) -> f32 {
    let eps = 0.0025;
    let y0 = meniscus_wave_y(u_coord - eps);
    let y1 = meniscus_wave_y(u_coord + eps);
    return (y1 - y0) / (2.0 * eps);
}

fn sample_clamped_scene(uv: vec2<f32>) -> vec3<f32> {
    let c = clamp(uv, vec2<f32>(0.0005), vec2<f32>(0.9995));
    return textureSampleLevel(scene_color, linear_sampler, c, 0.0).rgb;
}

fn load_raw_depth(uv: vec2<f32>) -> f32 {
    let dims = textureDimensions(scene_depth, 0);
    let max_i = max(vec2<i32>(dims) - vec2<i32>(1), vec2<i32>(0));
    let px = clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), max_i);
    return textureLoad(scene_depth, px, 0).r;
}

struct DropletSample {
    offset_uv: vec2<f32>,
    mask: f32,
    trail_mask: f32,
    fresnel: f32,
};

// Integer-seeded draining droplet tracks sliding downward under gravity with trail thinning.
fn eval_draining_droplets(uv: vec2<f32>) -> DropletSample {
    var out: DropletSample;
    out.offset_uv = vec2<f32>(0.0);
    out.mask = 0.0;
    out.trail_mask = 0.0;
    out.fresnel = 0.0;

    let wetness = clamp(params.droplets.x, 0.0, 1.0);
    if ((params.control.y & FLAG_LENS_DROPLETS) == 0u || wetness <= 1.0e-4) {
        return out;
    }

    let t_exit = max(params.droplets.y, 0.0);
    let aspect = max(params.wave_dynamics.w, 0.25);
    let density = clamp(params.droplets.z, 0.25, 3.0);
    let g_scale = max(params.droplets.w, 0.1);
    let cols = max(u32(round(14.0 * density)), 4u);
    let col_f = f32(cols);

    let cell_x = clamp(i32(floor(uv.x * col_f)), 0, i32(cols) - 1);
    let base_seed = params.control.x ^ 0xD0091E75u;

    for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
        let cx = cell_x + dx;
        if (cx < 0 || cx >= i32(cols)) {
            continue;
        }
        let cseed = meniscus_pcg32(base_seed ^ (u32(cx) * 2654435761u));
        for (var j: u32 = 0u; j < 2u; j = j + 1u) {
            let s0 = meniscus_pcg32(cseed ^ (j * 2246822519u + 17u));
            let s1 = meniscus_pcg32(s0);
            let s2 = meniscus_pcg32(s1);
            let s3 = meniscus_pcg32(s2);
            let s4 = meniscus_pcg32(s3);

            let r0 = meniscus_u32_to_unit(s0);
            let r1 = meniscus_u32_to_unit(s1);
            let r2 = meniscus_u32_to_unit(s2);
            let r3 = meniscus_u32_to_unit(s3);
            let r4 = meniscus_u32_to_unit(s4);

            // Staggered release time and starting position near upper/mid lens.
            let delay = r0 * 1.1;
            let t_local = max(t_exit - delay, 0.0);
            let y0 = 0.03 + r1 * 0.42;
            let v0 = 0.02 + r2 * 0.06;
            let accel = (0.14 + 0.18 * r3) * g_scale;
            let head_y = y0 + v0 * t_local + 0.5 * accel * t_local * t_local;

            if (head_y > 1.18) {
                continue;
            }

            // Deterministic integer-seeded lateral capillary meander along path.
            let step_idx = u32(max(floor(head_y * 12.0), 0.0));
            let w0 = meniscus_u32_to_unit(meniscus_pcg32(s4 ^ (step_idx * 374761393u))) - 0.5;
            let w1 = meniscus_u32_to_unit(meniscus_pcg32(s4 ^ ((step_idx + 1u) * 374761393u))) - 0.5;
            let wobble_t = head_y * 12.0 - floor(head_y * 12.0);
            let wobble_s = wobble_t * wobble_t * (3.0 - 2.0 * wobble_t);
            let wobble_x = mix(w0, w1, wobble_s) * (0.18 / col_f);

            let center_x = (f32(cx) + 0.22 + 0.56 * r4) / col_f + wobble_x;
            let rad_y = (0.016 + 0.016 * r2) * mix(0.65, 1.0, wetness);
            let rad_x = rad_y / aspect;

            let d_uv = vec2<f32>((uv.x - center_x) / max(rad_x, MENISCUS_DIV_EPS), (uv.y - head_y) / max(rad_y, MENISCUS_DIV_EPS));
            // Slightly elongated teardrop profile under gravity.
            let d_drop = vec2<f32>(d_uv.x, d_uv.y * select(1.0, 0.72, d_uv.y < 0.0));
            let dist2 = dot(d_drop, d_drop);
            if (dist2 < 1.0) {
                let nz = sqrt(max(1.0 - dist2, 0.0));
                let m = (1.0 - smoothstep(0.72, 1.0, dist2)) * wetness;
                if (m > out.mask) {
                    out.mask = m;
                    out.offset_uv = vec2<f32>(-d_drop.x / aspect, -d_drop.y) * (0.032 * m * nz);
                    out.fresnel = meniscus_safe_pow(clamp(1.0 - nz, 0.0, 1.0), 3.0) * m;
                }
            }

            // Thinning drainage trail extending upward from droplet head to origin.
            if (uv.y < head_y && uv.y >= y0 - 0.02) {
                let trail_len = max(head_y - y0, 0.001);
                let behind = clamp((head_y - uv.y) / trail_len, 0.0, 1.0);
                let evap = exp(-t_local * 0.45 * (0.6 + 0.8 * behind));
                let trail_half_w = rad_x * mix(0.55, 0.14, behind) * max(evap, 0.05);
                let tx = abs(uv.x - center_x) / max(trail_half_w, MENISCUS_DIV_EPS);
                let tm = (1.0 - smoothstep(0.15, 1.0, tx)) * (1.0 - behind * 0.7) * evap * wetness;
                if (tm > out.trail_mask) {
                    out.trail_mask = tm;
                    let t_sign = select(-1.0, 1.0, uv.x >= center_x);
                    out.offset_uv = out.offset_uv + vec2<f32>(t_sign * 0.003 * tm, -0.0015 * tm);
                }
            }
        }
    }
    return out;
}

@fragment
fn fragment_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let base_rgb = sample_clamped_scene(uv);

    if ((params.control.y & FLAG_MENISCUS_ENABLED) == 0u) {
        return vec4<f32>(base_rgb, 1.0);
    }

    let sd = meniscus_signed_distance(uv);
    let slope = meniscus_wave_slope(uv.x);
    let half_w = max(params.wave_dynamics.z, 0.004);
    let refract_str = max(params.water_scatter_tint.w, 0.0);
    let ext = max(params.underwater_optics.xyz, vec3<f32>(0.0));
    let tint = max(params.water_scatter_tint.xyz, vec3<f32>(0.0));

    let air_mask = smoothstep(-half_w * 0.45, half_w * 0.45, sd);
    let meniscus_band = 1.0 - smoothstep(0.0, half_w, abs(sd));

    // Above-water view with draining lens droplets.
    let drop = eval_draining_droplets(uv);
    let air_uv = uv + drop.offset_uv;
    var air_rgb = sample_clamped_scene(air_uv);
    // Subtle dark lens-bead edge and bright specular rim on droplets.
    air_rgb = mix(air_rgb, air_rgb * 0.88 + tint * 0.08, drop.trail_mask * 0.55);
    air_rgb = air_rgb * (1.0 - 0.16 * drop.fresnel) + vec3<f32>(0.95, 0.98, 1.0) * (drop.fresnel * 0.65);

    // Underwater view with Beer-Lambert absorption and Snell's window + TIR.
    let raw_depth = load_raw_depth(uv);
    let depth_est_m = max(params.underwater_optics.w, 0.25) + clamp(1.0 - raw_depth, 0.0, 1.0) * 6.0;
    let trans_rgb = exp(-ext * depth_est_m);
    let refract_uv = uv + vec2<f32>(slope * 0.012, -abs(sd) * 0.018) * refract_str * 12.0;
    let uw_r = sample_clamped_scene(refract_uv + vec2<f32>(0.0022, 0.0) * refract_str).r;
    let uw_g = sample_clamped_scene(refract_uv).g;
    let uw_b = sample_clamped_scene(refract_uv - vec2<f32>(0.0022, 0.0) * refract_str).b;
    let uw_scene = vec3<f32>(uw_r, uw_g, uw_b);
    var uw_rgb = uw_scene * trans_rgb + tint * (vec3<f32>(1.0) - trans_rgb);

    if ((params.control.y & FLAG_SNELL_WINDOW) != 0u) {
        // Approximate upward look cosine relative to wave-perturbed surface normal.
        let look_up = clamp((0.5 - uv.y) * 1.35 + 0.52, -1.0, 1.0);
        let perturb = slope * 0.14;
        let cos_inc = clamp(look_up + perturb, 0.0, 1.0);
        let in_window = smoothstep(MENISCUS_SNELL_COS_CRIT - 0.06, MENISCUS_SNELL_COS_CRIT + 0.06, cos_inc);
        let tir_zone = smoothstep(0.32, 0.62, max(0.5 - uv.y, 0.0)) * (1.0 - in_window);
        let tir_color = tint * 0.62 + vec3<f32>(0.02, 0.08, 0.10);
        let snell_glow = vec3<f32>(0.72, 0.90, 0.98) * (in_window * 0.18 * smoothstep(0.0, 0.25, cos_inc - MENISCUS_SNELL_COS_CRIT + 0.08));
        uw_rgb = mix(uw_rgb, tir_color, tir_zone * 0.58) + snell_glow;
    }

    var final_rgb = mix(uw_rgb, air_rgb, air_mask);

    // Curved meniscus ribbon: thick dark internal-reflection edge + refracted sky/water curl + rim.
    if (meniscus_band > 1.0e-4) {
        let m_norm = clamp(sd / max(half_w, MENISCUS_DIV_EPS), -1.0, 1.0);
        let m_curve = sqrt(max(1.0 - m_norm * m_norm, 0.0));
        let curl_uv = uv + vec2<f32>(slope * 0.015 * m_curve, m_norm * refract_str * 1.8);
        let m_sample = sample_clamped_scene(curl_uv);
        let dark_path = exp(-ext * (0.9 + 1.8 * m_curve));
        let meniscus_dark = m_sample * dark_path * 0.34 + tint * 0.10;
        let rim = meniscus_safe_pow(abs(m_norm), 6.0) * meniscus_band;
        final_rgb = mix(final_rgb, meniscus_dark, meniscus_band * 0.86);
        final_rgb = final_rgb + vec3<f32>(0.82, 0.92, 0.98) * (rim * 0.42);
    }

    return vec4<f32>(final_rgb, 1.0);
}
