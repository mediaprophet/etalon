// HMC multi-regime aqua surface shader: creeks, rivers, running water, rushing water,
// rapids, waves, ocean water, surf, and underwater (Snell's window + TIR).
// Consumes the shared scene depth contract without writing depth.

struct Camera {
    view_projection: mat4x4<f32>,
    yaw: f32,
    pitch: f32,
    zoom: f32,
    tensor_mode: u32,
    _padding0: vec4<f32>,
    _padding1: vec4<f32>,
    _padding2: vec4<f32>,
};
@group(0) @binding(0) var<uniform> camera: Camera;
@group(1) @binding(0) var<uniform> model: mat4x4<f32>;

struct WaterUniform {
    colour_alpha: vec4<f32>,
    wave: vec4<f32>,     // time, amplitude, frequency, shore-width or (10.0 + flow_angle_rad)
    quality: vec4<f32>,  // (tier + 4.0 * regime_id), reflection, foam, shore response
    viewport: vec4<f32>, // width, height, depth epsilon, max_shore_distance
};
@group(2) @binding(0) var<uniform> water: WaterUniform;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) stable_normal: vec3<f32>,
    @location(2) world_position: vec3<f32>,
    @location(3) shore_distance: f32,
    @location(4) shore_scale: f32,
    @location(5) jacobian: f32,
};

struct AquaProfile {
    flow_speed: f32,
    anisotropy: f32,
    steepness: f32,
    turbulence: f32,
    aeration: f32,
    caustic_clarity: f32,
    pelagic_mix: f32,
    shoaling: f32,
};

const WATER_GRAVITY: f32 = 9.80665;
const WATER_IOR_RGB: vec3<f32> = vec3<f32>(1.331, 1.334, 1.338);

fn decode_regime_id(raw_quality_x: f32) -> u32 {
    let q = max(raw_quality_x, 0.0);
    return min(u32(floor(q * 0.25 + 0.001)), 9u);
}

fn decode_quality_tier(raw_quality_x: f32, regime_id: u32) -> f32 {
    let q = max(raw_quality_x, 0.0);
    return clamp(q - f32(regime_id) * 4.0, 0.0, 2.0);
}

fn decode_flow_dir(wave_w: f32) -> vec2<f32> {
    if (wave_w >= 10.0) {
        let angle = wave_w - 10.0;
        return vec2<f32>(cos(angle), sin(angle));
    }
    return vec2<f32>(0.80, 0.60);
}

fn aqua_regime_profile(regime_id: u32) -> AquaProfile {
    // 0=Auto, 1=Creek, 2=River, 3=RunningWater, 4=RushingWater,
    // 5=Rapids, 6=Waves, 7=Ocean, 8=Surf, 9=Underwater
    if (regime_id == 1u) {
        return AquaProfile(0.85, 1.45, 0.14, 0.18, 0.06, 0.95, 0.05, 0.00);
    }
    if (regime_id == 2u) {
        return AquaProfile(1.30, 1.75, 0.22, 0.34, 0.10, 0.50, 0.10, 0.00);
    }
    if (regime_id == 3u) {
        return AquaProfile(2.15, 2.35, 0.26, 0.52, 0.26, 0.72, 0.12, 0.00);
    }
    if (regime_id == 4u) {
        return AquaProfile(3.40, 3.25, 0.34, 0.86, 0.58, 0.30, 0.15, 0.00);
    }
    if (regime_id == 5u) {
        return AquaProfile(4.15, 1.70, 0.44, 1.28, 0.90, 0.12, 0.18, 0.00);
    }
    if (regime_id == 6u) {
        return AquaProfile(0.18, 1.05, 0.46, 0.30, 0.16, 0.68, 0.65, 0.22);
    }
    if (regime_id == 7u) {
        return AquaProfile(0.12, 1.00, 0.58, 0.38, 0.24, 0.45, 1.00, 0.30);
    }
    if (regime_id == 8u) {
        return AquaProfile(-1.25, 1.35, 0.68, 0.76, 0.72, 0.60, 0.92, 1.00);
    }
    if (regime_id == 9u) {
        return AquaProfile(0.10, 1.00, 0.48, 0.32, 0.18, 0.90, 1.00, 0.20);
    }
    return AquaProfile(0.65, 1.30, 0.30, 0.32, 0.14, 0.62, 0.35, 0.15);
}

fn water_hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(123.34, 456.21));
    let d = dot(q, q + vec2<f32>(45.32, 45.32));
    return fract((q.x + q.y) * d);
}

fn water_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec2<f32>(3.0, 3.0) - 2.0 * f);
    let a = water_hash21(i);
    let b = water_hash21(i + vec2<f32>(1.0, 0.0));
    let c = water_hash21(i + vec2<f32>(0.0, 1.0));
    let d = water_hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn water_fbm(p: vec2<f32>) -> f32 {
    var value = 0.0;
    var amp = 0.5;
    var pos = p;
    let rot = mat2x2<f32>(0.80, -0.60, 0.60, 0.80);
    for (var i = 0u; i < 3u; i = i + 1u) {
        value = value + amp * water_noise(pos);
        pos = rot * pos * 2.07 + vec2<f32>(11.3, 7.9);
        amp = amp * 0.5;
    }
    return value;
}

fn water_caustics(uv: vec2<f32>, time: f32) -> f32 {
    let rot = mat2x2<f32>(0.78, -0.62, 0.62, 0.78);
    let p1 = uv * 3.1 + vec2<f32>(time * 0.38, -time * 0.29);
    let p2 = (rot * uv) * 4.3 - vec2<f32>(time * 0.31, time * 0.42);
    let n1 = abs(water_noise(p1) * 2.0 - 1.0);
    let n2 = abs(water_noise(p2) * 2.0 - 1.0);
    let ridge1 = 1.0 - smoothstep(0.0, 0.38, n1);
    let ridge2 = 1.0 - smoothstep(0.0, 0.42, n2);
    return clamp(ridge1 * ridge2 * 1.65 + (ridge1 + ridge2) * 0.18, 0.0, 1.0);
}

fn spectral_schlick_fresnel_rgb(cos_theta: f32, ior: vec3<f32>) -> vec3<f32> {
    let num = ior - vec3<f32>(1.0);
    let den = ior + vec3<f32>(1.0);
    let f0 = (num / den) * (num / den);
    let omc = clamp(1.0 - cos_theta, 0.0, 1.0);
    let omc2 = omc * omc;
    let omc5 = omc2 * omc2 * omc;
    return f0 + (vec3<f32>(1.0) - f0) * omc5;
}

fn henyey_greenstein_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.001);
    return (1.0 - g2) / (12.5663706 * denom * sqrt(denom));
}

@vertex
fn vertex_main(
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) shore: vec2<f32>,
) -> VertexOutput {
    var output: VertexOutput;
    let regime_id = decode_regime_id(water.quality.x);
    let profile = aqua_regime_profile(regime_id);
    let flow_dir = decode_flow_dir(water.wave.w);
    let cross_dir = vec2<f32>(-flow_dir.y, flow_dir.x);

    let has_shore = shore.y > 0.000001;
    let shore_ratio = select(
        0.65,
        clamp(max(shore.x, 0.0) / max(shore.y, 0.0001), 0.0, 1.0),
        has_shore,
    );
    let shore_fade = select(1.0, smoothstep(0.0, 0.18, shore_ratio), has_shore);
    let pinch_fade = select(1.0, smoothstep(0.0, 0.26, shore_ratio), has_shore);

    // Nearshore Green's-law wave shoaling amplification for surf and coastal waves.
    let shoal_zone = smoothstep(0.72, 0.16, shore_ratio) * smoothstep(0.0, 0.06, shore_ratio);
    let shoal_amp = 1.0 + profile.shoaling * shoal_zone * 0.85;

    let base_k = max(water.wave.z, 0.05);
    let time = water.wave.x;
    let amp = water.wave.y * shore_fade * shoal_amp;

    let d1 = flow_dir;
    let d2 = normalize(flow_dir * 0.84 + cross_dir * 0.54);
    let d3 = normalize(flow_dir * 0.68 - cross_dir * 0.73);

    let k1 = base_k;
    let k2 = base_k * 1.63;
    let k3 = base_k * 2.71;

    let w1 = sqrt(WATER_GRAVITY * k1) * 0.45 + abs(profile.flow_speed) * k1 * 0.35;
    let w2 = sqrt(WATER_GRAVITY * k2) * 0.45 + abs(profile.flow_speed) * k2 * 0.30;
    let w3 = sqrt(WATER_GRAVITY * k3) * 0.45 + abs(profile.flow_speed) * k3 * 0.25;

    let flow_sign = select(1.0, -1.0, profile.flow_speed < 0.0);
    let shoal_skew = profile.shoaling * shoal_zone * 0.55;

    let ph1 = dot(position.xz, d1) * k1 - flow_sign * time * w1 + shoal_skew;
    let ph2 = dot(position.xz, d2) * k2 - flow_sign * time * w2 + 1.15;
    let ph3 = dot(position.xz, d3) * k3 - flow_sign * time * w3 + 2.35;

    let a1 = amp * 0.56;
    let a2 = amp * 0.29;
    let a3 = amp * 0.15;

    let q1 = clamp(profile.steepness / max(k1 * max(a1, 0.0001) * 3.0, 1.0), 0.0, 0.68);
    let q2 = clamp(profile.steepness * 0.8 / max(k2 * max(a2, 0.0001) * 3.0, 1.0), 0.0, 0.55);
    let q3 = clamp(profile.steepness * 0.6 / max(k3 * max(a3, 0.0001) * 3.0, 1.0), 0.0, 0.42);

    // Standing hydraulic-jump undulation for rushing water and rapids.
    let jump_weight = clamp((profile.turbulence - 0.65) * 0.75, 0.0, 0.45);
    let jump_phase = dot(position.xz, flow_dir) * (base_k * 1.9) - time * 0.65;
    let jump_h = sin(jump_phase) * cos(dot(position.xz, cross_dir) * (base_k * 1.35)) * amp * jump_weight;

    let s1 = sin(ph1);
    let c1 = cos(ph1);
    let s2 = sin(ph2);
    let c2 = cos(ph2);
    let s3 = sin(ph3);
    let c3 = cos(ph3);

    let height = a1 * s1 + a2 * s2 + a3 * s3 + jump_h;
    let horiz = (d1 * (q1 * a1 * c1) + d2 * (q2 * a2 * c2) + d3 * (q3 * a3 * c3)) * pinch_fade;

    let dh_dx = d1.x * (k1 * a1 * c1) + d2.x * (k2 * a2 * c2) + d3.x * (k3 * a3 * c3);
    let dh_dz = d1.y * (k1 * a1 * c1) + d2.y * (k2 * a2 * c2) + d3.y * (k3 * a3 * c3);
    let jac = 1.0 - (q1 * k1 * a1 * s1 + q2 * k2 * a2 * s2 + q3 * k3 * a3 * s3) * pinch_fade;

    let local = vec3<f32>(position.x + horiz.x, position.y + height, position.z + horiz.y);
    let world = model * vec4<f32>(local, 1.0);
    output.clip_position = camera.view_projection * world;
    output.world_position = world.xyz;
    output.shore_distance = shore.x;
    output.shore_scale = shore.y;
    output.uv = uv;
    output.jacobian = clamp(jac, 0.12, 1.85);
    let ny = max(jac, 0.18);
    output.stable_normal = normalize((model * vec4<f32>(-dh_dx, ny, -dh_dz, 0.0)).xyz);
    return output;
}

@fragment
fn fragment_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let water_depth = input.clip_position.z;
    if (water_depth > 1.0 + water.viewport.z || water_depth < 0.0) {
        discard;
    }

    let regime_id = decode_regime_id(water.quality.x);
    let tier = decode_quality_tier(water.quality.x, regime_id);
    let profile = aqua_regime_profile(regime_id);
    let flow_dir = decode_flow_dir(water.wave.w);
    let cross_dir = vec2<f32>(-flow_dir.y, flow_dir.x);

    let p = input.world_position.xz;
    let time = water.wave.x;
    let detail_freq = max(water.wave.z, 0.02);

    let has_shore = input.shore_scale > 0.000001;
    let shore_ratio = select(
        0.65,
        clamp(max(input.shore_distance, 0.0) / max(input.shore_scale, 0.0001), 0.0, 1.0),
        has_shore,
    );

    // Parabolic channel bank-friction velocity profile.
    let bank_shear = select(1.0, mix(0.32, 1.0, smoothstep(0.0, 0.28, shore_ratio)), has_shore);
    let advect_vel = flow_dir * (profile.flow_speed * bank_shear);
    let p_along = dot(p, flow_dir);
    let p_cross = dot(p, cross_dir);
    let p_aniso = flow_dir * (p_along / max(profile.anisotropy, 1.0)) + cross_dir * (p_cross * sqrt(profile.anisotropy));

    let eye = camera._padding0.yzw;
    let view_vector = eye - input.world_position;
    let view_dist = max(length(view_vector), 0.00001);
    let view_dir = view_vector / view_dist;

    var sun = vec3<f32>(camera._padding1.w, camera._padding2.x, camera._padding2.y);
    if (dot(sun, sun) < 0.01) {
        sun = vec3<f32>(0.45, 0.80, 0.55);
    }
    let sun_dir = normalize(sun);

    // Distance-filtered capillary detail prevents distant wave aliasing.
    let dist_atten = 1.0 / (1.0 + view_dist * detail_freq * 0.016);

    let eddy_uv = p_aniso * (detail_freq * 0.45) - advect_vel * (time * 0.48);
    let eddy = (water_fbm(eddy_uv) - 0.5) * (1.15 + profile.turbulence * 0.95);

    let d0 = normalize(flow_dir * 0.92 + cross_dir * 0.39);
    let d1 = normalize(flow_dir * 0.48 - cross_dir * 0.88);
    let d2 = normalize(-flow_dir * 0.35 + cross_dir * 0.94);
    let d3 = normalize(flow_dir * 0.81 + cross_dir * 0.59);

    let adv_phase = profile.flow_speed * bank_shear;
    let ph0 = dot(p_aniso, d0) * (detail_freq * 1.35) - time * (1.55 + abs(adv_phase) * 0.85) + eddy * 0.60;
    let ph1 = dot(p_aniso, d1) * (detail_freq * 2.27) - time * (2.10 + abs(adv_phase) * 1.05) - eddy * 0.75;
    let ph2 = dot(p_aniso, d2) * (detail_freq * 3.73) - time * (2.85 + abs(adv_phase) * 1.25) + eddy * 0.90;
    let ph3 = dot(p_aniso, d3) * (detail_freq * 6.17) - time * (3.70 + abs(adv_phase) * 1.45) - eddy * 1.05;

    var grad = d0 * (cos(ph0) * 0.40)
        + d1 * (cos(ph1) * 0.28)
        + d2 * (cos(ph2) * 0.19)
        + d3 * (cos(ph3) * 0.13);

    // Extra micro-capillary octave on Cinematic tier.
    if (tier >= 1.5) {
        let ph4 = dot(p, cross_dir * 0.77 + flow_dir * 0.64) * (detail_freq * 10.3) - time * 4.9 + eddy * 1.2;
        grad = grad + (cross_dir * 0.77 + flow_dir * 0.64) * (cos(ph4) * 0.085);
    }

    let ripple_energy = clamp(
        0.5 + 0.5 * (sin(ph0) * 0.40 + sin(ph1) * 0.28 + sin(ph2) * 0.19 + sin(ph3) * 0.13),
        0.0,
        1.0,
    );

    let tier_normal_base = select(0.065, select(0.115, 0.145, tier >= 1.5), tier >= 0.5);
    let normal_strength = tier_normal_base * (0.82 + profile.turbulence * 0.36) * dist_atten;
    let fine = vec3<f32>(-grad.x * normal_strength, 0.0, -grad.y * normal_strength);
    let normal = normalize(input.stable_normal + fine);

    let authored_alpha = clamp(water.colour_alpha.a, 0.0, 1.0);
    let alpha_gate = select(0.0, 1.0, authored_alpha > 0.01);

    // Underwater optical path: automatic when camera is submerged below surface or explicit regime 9.
    let geom_facing = dot(input.stable_normal, view_dir);
    let is_underwater = (regime_id == 9u) || (geom_facing < -0.02);
    if (is_underwater) {
        let uw_normal = select(normal, -normal, dot(normal, view_dir) < 0.0);
        let cos_i = clamp(dot(uw_normal, view_dir), 0.0, 1.0);
        // Water-to-air relative IOR (1.334 / 1.000): Snell's Window critical angle ~48.6 deg.
        let n_wa = 1.334;
        let sin2_t = (n_wa * n_wa) * max(1.0 - cos_i * cos_i, 0.0);
        let snell_open = 1.0 - smoothstep(0.94, 1.02, sin2_t);

        let cos_t = sqrt(max(1.0 - min(sin2_t, 1.0), 0.0));
        let rs_num = n_wa * cos_i - cos_t;
        let rs_den = max(n_wa * cos_i + cos_t, 0.0001);
        let rp_num = cos_i - n_wa * cos_t;
        let rp_den = max(cos_i + n_wa * cos_t, 0.0001);
        let r_fresnel = clamp(0.5 * ((rs_num / rs_den) * (rs_num / rs_den) + (rp_num / rp_den) * (rp_num / rp_den)), 0.0, 1.0);
        let tir_reflect = mix(1.0, r_fresnel, snell_open);

        let refract_ray = normalize(vec3<f32>(-view_dir.x * n_wa + uw_normal.x * 0.35, max(cos_t, 0.05), -view_dir.z * n_wa + uw_normal.z * 0.35));
        let sky_up = clamp(refract_ray.y, 0.0, 1.0);
        let above_sky = mix(vec3<f32>(0.78, 0.88, 0.94), vec3<f32>(0.16, 0.46, 0.84), pow(max(sky_up, 0.0), 0.65));
        let sun_cone = pow(max(dot(refract_ray, sun_dir), 0.0), 64.0) * 1.45;
        let window_radiance = above_sky + vec3<f32>(1.0, 0.96, 0.84) * sun_cone;

        // Cauchy chromatic dispersion halo along Snell's critical rim.
        let rim_band = smoothstep(0.70, 0.96, sin2_t) * (1.0 - smoothstep(0.96, 1.05, sin2_t));
        let rim_dispersion = vec3<f32>(0.32, 0.68, 1.0) * (rim_band * 0.42);

        let uw_base = mix(vec3<f32>(0.02, 0.20, 0.36), water.colour_alpha.rgb, 0.42);
        let abyss_col = uw_base * vec3<f32>(0.24, 0.58, 0.82) * (0.65 + ripple_energy * 0.35);

        let caustic_uv = p * (detail_freq * 0.55) - uw_normal.xz * 0.45;
        let godray_caustic = water_caustics(caustic_uv, time);
        let hg_downwell = henyey_greenstein_phase(clamp(dot(-view_dir, sun_dir), -1.0, 1.0), 0.86);
        let godrays = vec3<f32>(0.18, 0.62, 0.78) * (godray_caustic * (0.22 + hg_downwell * 0.45));

        let surface_col = mix(window_radiance, abyss_col, tir_reflect) + rim_dispersion + godrays;
        let col_ext = exp(-vec3<f32>(0.22, 0.065, 0.032) * min(view_dist * 0.35, 14.0));
        let veil_col = mix(vec3<f32>(0.015, 0.16, 0.30), uw_base, 0.35);
        let uw_final = mix(veil_col, surface_col, col_ext);
        let uw_alpha = clamp(mix(0.68, 0.90, tir_reflect) * mix(authored_alpha, 1.0, 0.60), 0.0, 0.92) * alpha_gate;
        return vec4<f32>(uw_final, uw_alpha);
    }

    // Above-water spectral Cauchy Schlick Fresnel with distance-filtered grazing cap.
    let n_dot_v = clamp(abs(dot(normal, view_dir)), 0.0, 1.0);
    let fresnel_rgb = spectral_schlick_fresnel_rgb(n_dot_v, WATER_IOR_RGB);
    let grazing_cap = mix(0.62, 0.95, dist_atten);
    let refl_strength = max(water.quality.y, select(0.24, 0.38, tier >= 0.5));
    let reflection_rgb = clamp(fresnel_rgb * refl_strength, vec3<f32>(0.0), vec3<f32>(grazing_cap));
    let reflection_scalar = (reflection_rgb.x + reflection_rgb.y + reflection_rgb.z) * 0.3333333;

    // Slant-path Beer-Lambert spectral absorption across inland CASE-2 and pelagic waters.
    let slant = 1.0 / max(n_dot_v, 0.26);
    let optical_depth = shore_ratio * slant;
    let depth_factor = clamp(1.0 - exp(-shore_ratio * 2.5), 0.0, 1.0);

    let sigma_inland = vec3<f32>(0.78, 1.12, 2.25);
    let sigma_pelagic = vec3<f32>(1.95, 0.52, 0.24);
    let sigma = mix(sigma_inland, sigma_pelagic, profile.pelagic_mix);
    let transmittance = exp(-sigma * (optical_depth * 1.65));

    let authored_rgb = max(water.colour_alpha.rgb, vec3<f32>(0.01));
    let shallow_inland = mix(vec3<f32>(0.32, 0.31, 0.19), authored_rgb * vec3<f32>(1.08, 1.04, 0.84), 0.58);
    let shallow_pelagic = mix(vec3<f32>(0.09, 0.46, 0.52), authored_rgb * vec3<f32>(0.95, 1.15, 1.12), 0.62);
    let shallow_col = mix(shallow_inland, shallow_pelagic, profile.pelagic_mix);

    let deep_inland = mix(vec3<f32>(0.055, 0.095, 0.072), authored_rgb * vec3<f32>(0.36, 0.44, 0.38), 0.52);
    let deep_pelagic = mix(vec3<f32>(0.014, 0.075, 0.195), authored_rgb * vec3<f32>(0.24, 0.42, 0.62), 0.55);
    let deep_col = mix(deep_inland, deep_pelagic, profile.pelagic_mix);

    let trans_luma = clamp(dot(transmittance, vec3<f32>(0.26, 0.52, 0.22)), 0.0, 1.0);
    var water_body = mix(deep_col, shallow_col, trans_luma);

    // Aerated micro-bubble Mie backscatter veil in rushing water, rapids, and surf.
    let bubble_veil = vec3<f32>(0.42, 0.58, 0.58) * (profile.aeration * 0.26 * (0.55 + ripple_energy * 0.45));
    water_body = mix(water_body, water_body + bubble_veil, clamp(profile.aeration, 0.0, 0.85));

    // Anisotropic Henyey-Greenstein wave-crest subsurface translucency when sun-backlit.
    let crest_thinness = clamp((1.05 - input.jacobian) * 1.4 + ripple_energy * 0.35, 0.0, 1.0);
    let hg_forward = clamp(henyey_greenstein_phase(clamp(dot(-view_dir, sun_dir), -1.0, 1.0), 0.82), 0.0, 2.2);
    let sss_tint = mix(vec3<f32>(0.16, 0.42, 0.28), vec3<f32>(0.06, 0.56, 0.54), profile.pelagic_mix);
    let subsurface = sss_tint * (crest_thinness * hg_forward * 0.22 * max(sun_dir.y, 0.15));

    // Refracted shallow-water dual-layer solar caustics.
    let refract_offset = normal.xz * (0.18 * (1.0 - depth_factor * 0.65));
    let caustic_val = water_caustics(p * (detail_freq * 0.62) - advect_vel * (time * 0.18) - refract_offset, time);
    let caustic_mask = trans_luma * (1.0 - depth_factor * 0.82) * profile.caustic_clarity * clamp(sun_dir.y * 1.4, 0.15, 1.0);
    let caustics = vec3<f32>(0.95, 0.92, 0.74) * (caustic_val * caustic_mask * 0.30);

    let base_tint = water_body * (0.93 + ripple_energy * 0.14) + subsurface + caustics;

    // Polarized horizon-to-zenith sky reflection with solar azimuth horizon glow.
    let reflected_ray = reflect(-view_dir, normal);
    let sky_elev = clamp(reflected_ray.y, 0.0, 1.0);
    let sun_azim = pow(max(dot(normalize(vec3<f32>(reflected_ray.x, max(reflected_ray.y, 0.02), reflected_ray.z)), sun_dir), 0.0), 6.0);
    let horizon_sky = mix(vec3<f32>(0.74, 0.80, 0.80), vec3<f32>(0.92, 0.86, 0.74), sun_azim * 0.45);
    let zenith_sky = mix(vec3<f32>(0.18, 0.42, 0.72), vec3<f32>(0.12, 0.36, 0.68), profile.pelagic_mix);
    let reflected_tint = mix(horizon_sky, zenith_sky, pow(max(sky_elev, 0.0), 0.65));
    let tier_refl_scale = select(0.88, 1.0, tier >= 0.5);
    let tint = mix(base_tint, reflected_tint, reflection_rgb * tier_refl_scale);

    // Multi-mechanism physical foam: shoreline swash, lotic streaks, rapids boil, Jacobian whitecaps, surf bores.
    let shore_band = clamp(0.18 + profile.shoaling * 0.22 + profile.aeration * 0.08, 0.14, 0.45);
    let shore_prox = select(0.0, 1.0 - smoothstep(0.0, shore_band, shore_ratio), has_shore);

    let foam_uv = p_aniso * (detail_freq * 2.35) - advect_vel * (time * 0.88);
    let foam_fbm = water_fbm(foam_uv);
    let bubble_uv = p * (detail_freq * 6.6) - advect_vel * (time * 1.28) + vec2<f32>(foam_fbm * 1.35, -foam_fbm * 1.10);
    let bubbles = water_noise(bubble_uv);
    let foam_field = foam_fbm * 0.62 + bubbles * 0.38;

    let swash_wave = 0.5 + 0.5 * sin(shore_ratio * 26.0 - time * (2.1 + profile.shoaling * 1.4) + foam_fbm * 2.2);
    let shore_foam = smoothstep(0.44 - shore_prox * 0.26, 0.76 - shore_prox * 0.14, foam_field * (0.78 + swash_wave * 0.32)) * shore_prox;
    let edge_froth = smoothstep(0.70, 0.98, shore_prox) * smoothstep(0.26, 0.64, bubbles) * 0.52;

    // Jacobian trochoidal crest whitecaps (waves, ocean, surf).
    let jac_compress = clamp((0.88 - input.jacobian) * 2.4, 0.0, 1.0);
    let whitecaps = smoothstep(0.32, 0.78, jac_compress * 0.70 + foam_field * 0.48) * jac_compress * 0.85;

    // Lotic advected ribbons and hydraulic-jump whitewater boil (running, rushing, rapids).
    let streak_noise = water_fbm(vec2<f32>(p_along * detail_freq * 0.65 - time * abs(profile.flow_speed) * 1.15, p_cross * detail_freq * 3.4));
    let flow_streaks = smoothstep(0.58 - profile.aeration * 0.22, 0.86 - profile.aeration * 0.16, streak_noise * 0.68 + bubbles * 0.32)
        * clamp((abs(profile.flow_speed) - 1.4) * 0.32, 0.0, 0.72);
    let rapids_boil = smoothstep(0.46, 0.80, foam_field * 0.65 + ripple_energy * 0.45)
        * clamp((profile.turbulence - 0.75) * 0.95, 0.0, 0.78);

    // Surf-zone shoaling breaker roller & dissipative beach lace.
    let breaker_zone = smoothstep(0.52, 0.20, shore_ratio) * smoothstep(0.02, 0.12, shore_ratio);
    let surf_bore = profile.shoaling * breaker_zone * smoothstep(0.36, 0.74, foam_field * 0.60 + ripple_energy * 0.55) * 0.92;

    let foam_ctrl = water.quality.z * max(water.quality.w, 0.45);
    let raw_foam = shore_foam + edge_froth + whitecaps + flow_streaks + rapids_boil + surf_bore + smoothstep(0.80, 0.97, ripple_energy * 0.65 + foam_fbm * 0.45) * 0.12;
    let foam = clamp(raw_foam * foam_ctrl, 0.0, 0.92);
    let foam_tint = mix(vec3<f32>(0.91, 0.93, 0.89), vec3<f32>(0.95, 0.97, 0.98), profile.pelagic_mix);

    // Dual-lobe solar glint with distance roughness broadening.
    let half_vector = normalize(sun_dir + view_dir + vec3<f32>(0.0, 0.00001, 0.0));
    let n_dot_h = clamp(dot(normal, half_vector), 0.0, 1.0);
    let glint_ctrl = max(water.quality.y, 0.22);
    let sharp_exp = mix(72.0, 196.0, dist_atten);
    let spec_sharp = pow(max(n_dot_h, 0.0), sharp_exp) * glint_ctrl * (1.20 * (1.0 - foam * 0.65));
    let spec_broad = pow(max(n_dot_h, 0.0), 26.0) * glint_ctrl * (0.20 * (1.0 - foam * 0.45));
    let glint_color = vec3<f32>(1.0, 0.95, 0.82) * spec_sharp + vec3<f32>(0.96, 0.89, 0.74) * spec_broad;

    let final_tint = mix(tint, foam_tint, foam) + glint_color;

    // Smooth bank meniscus contact feather + depth/Fresnel/foam/glint opacity composition.
    let meniscus_feather = select(
        1.0,
        mix(0.42, 1.0, smoothstep(0.0, 0.09, shore_ratio)),
        has_shore,
    );
    let alpha_scale = mix(authored_alpha, 1.0, 0.52) * alpha_gate;
    let base_opacity = mix(0.24, 0.78, clamp(depth_factor + profile.aeration * 0.35 + profile.pelagic_mix * 0.12, 0.0, 1.0)) * meniscus_feather;
    let glint_alpha = clamp(spec_sharp * 0.20, 0.0, 0.14);
    let final_alpha = clamp(
        (base_opacity + reflection_scalar * 0.24 + foam * 0.28 + glint_alpha) * alpha_scale,
        0.0,
        0.90,
    );
    return vec4<f32>(final_tint, final_alpha);
}
