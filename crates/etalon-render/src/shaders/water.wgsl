// HMC multi-regime hydro-optical & EMF water surface shader:
// - 10 hydrological regimes: Auto, Creek, River, RunningWater, RushingWater, Rapids,
//   Waves, Ocean, Surf, and Underwater (Snell's window + Total Internal Reflection).
// - Obstacle hydrodynamics: rocks, submerged boulders (pillow dome + pour-over boil),
//   pointed cutwater bridge piers, Venturi constriction, bow waves, Kelvin/Froude V-wakes,
//   and alternating von Karman vortex streets (analytic primitives + dpdx/dpdy boundary solver).
// - Cascades & waterfalls from mesh slope, dynamic entity wakes & radial splash rings,
//   raindrop capillary impacts, travelling wind-gust catspaws, and frazil border ice.
// - True scene-depth bathymetry & screen-space refracted bed caustics via dynamic_ao_surface.
// - EMF 4-lane hero-wavelength transport: Quan & Fry (1995) dispersive IOR n(lambda, T, S),
//   Fresnel-Fizeau moving-fluid phase/spectrum drag, exact Maxwell TE/TM Fresnel-Stokes
//   polarization & Brewster window, Airy thin-film interference, CASE-2 Bio-Geo-Optics
//   (CDOM tannins, tripton clay, chlorophyll, bioluminescence), Wyman CIE 1931 XYZ
//   integration, and multi-band EMF observer lenses (Photopic, RF/Microwave, Thermal IR, UV).

override u_encode_srgb: u32 = 0u;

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

struct ObserverStandpoint {
    standpoint_hash: vec2<u32>,
    session_nonce: vec2<u32>,
    epistemic_q: f32,
    t_slice: f32,
    t_window: f32,
    deontic_lane: u32,
    standpoint_class: u32,
    fabric_gate: u32,
    _padding0: vec2<f32>,
    _padding1: vec4<f32>,
    _padding2: vec4<f32>,
    _padding3: vec4<f32>,
    _padding4: vec4<f32>,
    _padding5: vec4<f32>,
};

struct AoUniform {
    viewport: vec4<f32>,
    eye: vec4<f32>,
    camera_forward: vec4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    params: vec4<f32>,
    depth: vec4<f32>,
};

struct AtmosphereUniform {
    fog_color_density: vec4<f32>,
    height: vec4<f32>,
    wind_origin_temp: vec4<f32>,
    wind_dims_rh: vec4<f32>,
    wind_vel_gust: vec4<f32>,
    wind_time_press: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<uniform> observer: ObserverStandpoint;
@group(0) @binding(6) var dynamic_ao_map: texture_2d<f32>;
@group(0) @binding(7) var dynamic_ao_surface: texture_2d<f32>;
@group(0) @binding(8) var<uniform> dynamic_ao: AoUniform;
@group(0) @binding(9) var<uniform> atmosphere: AtmosphereUniform;
@group(0) @binding(11) var ibl_specular_cube: texture_cube<f32>;
@group(0) @binding(13) var ibl_sampler: sampler;

@group(1) @binding(0) var<uniform> model: mat4x4<f32>;

struct WaterUniform {
    colour_alpha: vec4<f32>,
    wave: vec4<f32>,
    quality: vec4<f32>,
    viewport: vec4<f32>,
};

struct AquaEnvironmentUniform {
    constituents: vec4<f32>,
    thermo_env: vec4<f32>,
    emf_control: vec4<f32>,
    surface_films: vec4<f32>,
    weather: vec4<f32>,
    hydraulics: vec4<f32>,
    hero_wavelengths_nm: vec4<f32>,
    confluence: vec4<f32>,
    reserved: array<vec4<f32>, 8>,
};

struct AquaObstaclePod {
    pos_crown_width: vec4<f32>,
    length_axis_kind: vec4<f32>,
};

struct AquaWakePod {
    origin_time_radius: vec4<f32>,
    velocity_amp_kind: vec4<f32>,
};

struct AquaDynamicsUniform {
    counts_and_gains: vec4<f32>,
    channel_params: vec4<f32>,
    obstacles: array<AquaObstaclePod, 8>,
    wakes: array<AquaWakePod, 7>,
};

@group(2) @binding(0) var<uniform> water: WaterUniform;
@group(2) @binding(1) var<uniform> aqua_env: AquaEnvironmentUniform;
@group(2) @binding(2) var<uniform> aqua_dyn: AquaDynamicsUniform;
@group(2) @binding(3) var water_opaque_copy: texture_2d<f32>;
@group(2) @binding(4) var water_scene_depth: texture_2d<f32>;
@group(2) @binding(5) var water_refract_sampler: sampler;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) stable_normal: vec3<f32>,
    @location(2) world_position: vec3<f32>,
    @location(3) shore_distance: f32,
    @location(4) shore_scale: f32,
    @location(5) jacobian: f32,
    @location(6) vertex_flow_hint: vec3<f32>,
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

struct ObstacleFieldResult {
    vel_xz: vec2<f32>,
    dh: f32,
    normal_tilt_xz: vec2<f32>,
    foam: f32,
    upwelling_cool: f32,
};

struct WakeFieldResult {
    dh: f32,
    grad_xz: vec2<f32>,
    foam: f32,
};

const WATER_GRAVITY: f32 = 9.80665;
const WATER_PI: f32 = 3.14159265;
const WATER_TAU: f32 = 6.28318530;
const WATER_C_LIGHT: f32 = 299792458.0;
const AODEPTH_LOG1P_BA16: f32 = 1.0;

fn safe_norm2(v: vec2<f32>, fallback: vec2<f32>) -> vec2<f32> {
    let l2 = dot(v, v);
    if (l2 > 1.0e-10) {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

fn safe_norm3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 > 1.0e-10) {
        return v * inverseSqrt(l2);
    }
    return fallback;
}

fn decode_regime_id(raw_quality_x: f32) -> u32 {
    let q = max(raw_quality_x, 0.0);
    return min(u32(floor(q * 0.25 + 0.001)), 9u);
}

fn decode_quality_tier(raw_quality_x: f32, regime_id: u32) -> f32 {
    let q = max(raw_quality_x, 0.0);
    return clamp(q - f32(regime_id) * 4.0, 0.0, 2.0);
}

fn decode_flow_dir(wave_w: f32) -> vec2<f32> {
    if (wave_w >= 30.0) {
        let angle = wave_w - 30.0;
        return vec2<f32>(cos(angle), sin(angle));
    }
    if (wave_w >= 10.0) {
        let angle = wave_w - 10.0;
        return vec2<f32>(cos(angle), sin(angle));
    }
    return vec2<f32>(0.80, 0.60);
}

fn decode_vertex_flow_hint(uv: vec2<f32>, shore: vec2<f32>) -> vec3<f32> {
    if (uv.x >= 10.0) {
        let angle = uv.x - 10.0;
        return vec3<f32>(cos(angle), sin(angle), 1.0);
    }
    if (shore.y <= -10.0) {
        let angle = (-shore.y) - 10.0;
        return vec3<f32>(cos(angle), sin(angle), 1.0);
    }
    return vec3<f32>(0.0, 0.0, 0.0);
}

fn nearest_obstacle_sdf(p_xz: vec2<f32>, fallback_axis: vec2<f32>) -> f32 {
    let obs_count = min(u32(max(aqua_dyn.counts_and_gains.x, 0.0)), 8u);
    var best_sdf = 1.0e6;
    for (var i = 0u; i < 8u; i = i + 1u) {
        if (i >= obs_count) {
            break;
        }
        let obs = aqua_dyn.obstacles[i];
        let rx = max(obs.pos_crown_width.w, 0.05);
        let rz = max(obs.length_axis_kind.x, 0.05);
        let ax = safe_norm2(obs.length_axis_kind.yz, fallback_axis);
        let perp = vec2<f32>(-ax.y, ax.x);
        let rel = p_xz - obs.pos_crown_width.xz;
        let local_l = dot(rel, ax);
        let local_w = dot(rel, perp);
        let kind = u32(round(max(obs.length_axis_kind.w, 0.0)));
        var sdf = 0.0;
        if (kind == 1u) {
            let u = local_l / rz;
            let taper = max(1.0 - min(abs(u) * 0.75, 0.95), 0.05);
            let wn = local_w / (rx * taper);
            sdf = (max(sqrt(u * u + wn * wn), 0.0001) - 1.0) * sqrt(rx * rz);
        } else if (kind == 2u) {
            let dl = local_l - clamp(local_l, -rz, rz);
            sdf = max(sqrt(dl * dl + local_w * local_w), 0.0001) - rx;
        } else {
            let u = local_l / rz;
            let v = local_w / rx;
            sdf = (max(sqrt(u * u + v * v), 0.0001) - 1.0) * 0.5 * (rx + rz);
        }
        best_sdf = min(best_sdf, sdf);
    }
    return best_sdf;
}

fn aqua_regime_profile(regime_id: u32) -> AquaProfile {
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

fn water_pcg2d(p_in: vec2<f32>) -> vec2<u32> {
    let u = bitcast<vec2<u32>>(vec2<i32>(floor(p_in)));
    var v = vec3<u32>(u.x, u.y, u.x ^ (u.y * 0x9E3779B9u)) * 1664525u + vec3<u32>(1013904223u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    return v.xy;
}

fn water_hash21(p: vec2<f32>) -> f32 {
    let h = water_pcg2d(p);
    return f32(h.x & 0x00FFFFFFu) * (1.0 / 16777215.0);
}

fn water_hash22(p: vec2<f32>) -> vec2<f32> {
    let h = water_pcg2d(p);
    return vec2<f32>(
        f32(h.x & 0x00FFFFFFu) * (1.0 / 16777215.0),
        f32(h.y & 0x00FFFFFFu) * (1.0 / 16777215.0),
    );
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

fn henyey_greenstein_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.001);
    return (1.0 - g2) / (12.5663706 * denom * sqrt(denom));
}

// Wyman et al. (2013) CIE 1931 2-degree Color Matching Functions -> linear sRGB.
fn wyman_cie1931_xyz(lambda_nm: f32) -> vec3<f32> {
    let t1 = (lambda_nm - 442.0) * select(0.0624, 0.0374, lambda_nm < 442.0);
    let t2 = (lambda_nm - 599.8) * select(0.0264, 0.0323, lambda_nm < 599.8);
    let t3 = (lambda_nm - 501.1) * select(0.0490, 0.0382, lambda_nm < 501.1);
    let x = 0.362 * exp(-0.5 * t1 * t1) + 1.056 * exp(-0.5 * t2 * t2) - 0.065 * exp(-0.5 * t3 * t3);

    let y1 = (lambda_nm - 568.8) * select(0.0213, 0.0247, lambda_nm < 568.8);
    let y2 = (lambda_nm - 530.9) * select(0.0613, 0.0322, lambda_nm < 530.9);
    let y = 0.821 * exp(-0.5 * y1 * y1) + 0.286 * exp(-0.5 * y2 * y2);

    let z1 = (lambda_nm - 437.0) * select(0.0845, 0.0278, lambda_nm < 437.0);
    let z2 = (lambda_nm - 459.0) * select(0.0385, 0.0725, lambda_nm < 459.0);
    let z = 1.217 * exp(-0.5 * z1 * z1) + 0.681 * exp(-0.5 * z2 * z2);
    return max(vec3<f32>(x, y, z), vec3<f32>(0.0));
}

fn cie_xyz_to_linear_srgb(xyz: vec3<f32>) -> vec3<f32> {
    let r = 3.2404542 * xyz.x - 1.5371385 * xyz.y - 0.4985314 * xyz.z;
    let g = -0.9692660 * xyz.x + 1.8760108 * xyz.y + 0.0415560 * xyz.z;
    let b = 0.0556434 * xyz.x - 0.2040259 * xyz.y + 1.0572252 * xyz.z;
    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

// Integrate 4 hero-wavelength spectral weights through Wyman CIE 1931 CMFs, energy-normalized to D65 white.
fn integrate_hero4_to_linear_srgb(lambdas_nm: vec4<f32>, spectrum: vec4<f32>) -> vec3<f32> {
    let c0 = wyman_cie1931_xyz(lambdas_nm.x);
    let c1 = wyman_cie1931_xyz(lambdas_nm.y);
    let c2 = wyman_cie1931_xyz(lambdas_nm.z);
    let c3 = wyman_cie1931_xyz(lambdas_nm.w);
    let white_xyz = max(c0 + c1 + c2 + c3, vec3<f32>(0.001));
    let d65_xyz = vec3<f32>(0.95047, 1.00000, 1.08883);
    let weighted_xyz = (c0 * spectrum.x + c1 * spectrum.y + c2 * spectrum.z + c3 * spectrum.w) * (d65_xyz / white_xyz);
    return cie_xyz_to_linear_srgb(weighted_xyz);
}

// Quan & Fry (1995) dispersive refractive index of water n_w(lambda, T, S) across 4 hero wavelengths.
// Evaluated in micrometers (l_um = l_nm * 1e-3) so all intermediates remain < 16.0 on mobile WebGL2 GPUs.
fn quan_fry_ior4(lambdas_nm: vec4<f32>, temp_c: f32, salinity_psu: f32) -> vec4<f32> {
    let l_um = clamp(lambdas_nm * 1.0e-3, vec4<f32>(0.35), vec4<f32>(0.80));
    let t = clamp(temp_c, -2.0, 40.0);
    let s = clamp(salinity_psu, 0.0, 45.0);
    let t2 = t * t;
    let inv_lu = vec4<f32>(1.0) / l_um;
    let inv_lu2 = inv_lu * inv_lu;
    let inv_lu3 = inv_lu2 * inv_lu;
    let base = 1.31405 + (0.0001779 - 0.00000105 * t + 0.000000016 * t2) * s - 0.00000202 * t2;
    let c1_um = 0.015868 + 0.00001155 * s - 0.00000423 * t;
    return vec4<f32>(base) + inv_lu * c1_um - inv_lu2 * 0.004382 + inv_lu3 * 0.0011455;
}

// Fresnel-Fizeau moving-fluid wavelength shift across 4 hero wavelengths (micrometer-scaled).
fn fizeau_shift_lambdas4(
    lambdas_nm: vec4<f32>,
    ior4: vec4<f32>,
    temp_c: f32,
    salinity_psu: f32,
    flow_dot_ray: f32,
    drag_gain: f32,
) -> vec4<f32> {
    let l_um = clamp(lambdas_nm * 1.0e-3, vec4<f32>(0.38), vec4<f32>(0.75));
    let inv_lu2 = vec4<f32>(1.0) / (l_um * l_um);
    let inv_lu3 = inv_lu2 / l_um;
    let inv_lu4 = inv_lu2 * inv_lu2;
    let c1_um = 0.015868 + 0.00001155 * clamp(salinity_psu, 0.0, 45.0) - 0.00000423 * clamp(temp_c, -2.0, 40.0);
    let l_dn_dl = l_um * (-inv_lu2 * c1_um + inv_lu3 * 0.008764 - inv_lu4 * 0.0034365);
    let alpha_f = vec4<f32>(1.0) - vec4<f32>(1.0) / (ior4 * ior4) - l_dn_dl / ior4;
    // Scale drag_gain by 1e-6 against c_Mm_per_s = 299.792458 to keep intermediates < 1000.0
    let v_eff_mm = vec4<f32>(299.792458) / ior4;
    let shift = clamp(-(alpha_f * (flow_dot_ray * (drag_gain * 1.0e-6))) / v_eff_mm, vec4<f32>(-0.14), vec4<f32>(0.14));
    return clamp(lambdas_nm * (vec4<f32>(1.0) + shift), vec4<f32>(380.0), vec4<f32>(750.0));
}

// Exact Maxwell s/p Fresnel reflectance with Stokes polarization analyzer across 4 hero wavelengths.
fn maxwell_fresnel_stokes4(
    cos_i: f32,
    n_env: f32,
    n_water4: vec4<f32>,
    polarizer_gain: f32,
    analyzer_angle: f32,
) -> vec4<f32> {
    let ci = clamp(cos_i, 0.0, 1.0);
    let sin2_i = max(1.0 - ci * ci, 0.0);
    let n1 = vec4<f32>(max(n_env, 0.001));
    let ratio = n1 / max(n_water4, vec4<f32>(1.001));
    let sin2_t = ratio * ratio * sin2_i;
    let ct = sqrt(max(vec4<f32>(1.0) - min(sin2_t, vec4<f32>(1.0)), vec4<f32>(0.0)));

    let rs_num = n1 * ci - n_water4 * ct;
    let rs_den = max(n1 * ci + n_water4 * ct, vec4<f32>(0.0001));
    let rp_num = n_water4 * ci - n1 * ct;
    let rp_den = max(n_water4 * ci + n1 * ct, vec4<f32>(0.0001));

    let r_s = clamp((rs_num / rs_den) * (rs_num / rs_den), vec4<f32>(0.0), vec4<f32>(1.0));
    let r_p = clamp((rp_num / rp_den) * (rp_num / rp_den), vec4<f32>(0.0), vec4<f32>(1.0));

    let stokes_i = 0.5 * (r_s + r_p);
    let stokes_q = 0.5 * (r_s - r_p);
    let pol_filtered = clamp(stokes_i + stokes_q * cos(2.0 * analyzer_angle), vec4<f32>(0.0), vec4<f32>(1.0));
    let blended = mix(stokes_i, pol_filtered, clamp(polarizer_gain, 0.0, 1.0));
    return select(blended, vec4<f32>(1.0), sin2_t >= vec4<f32>(1.0));
}

// Airy Fabry-Perot thin-film wave interference across 4 hero wavelengths.
fn thin_film_airy4(d_nm: f32, n_film: f32, cos_i: f32, lambdas_nm: vec4<f32>) -> vec4<f32> {
    if (d_nm <= 1.0) {
        return vec4<f32>(0.0);
    }
    let nf = max(n_film, 1.05);
    let sin2_i = max(1.0 - cos_i * cos_i, 0.0);
    let cos_t = sqrt(max(1.0 - sin2_i / (nf * nf), 0.0));
    let delta = (4.0 * WATER_PI * d_nm * nf * cos_t) / max(lambdas_nm, vec4<f32>(350.0));
    let r01 = (cos_i - nf * cos_t) / max(cos_i + nf * cos_t, 0.0001);
    let r01_sq = r01 * r01;
    let c_delta = vec4<f32>(cos(delta.x), cos(delta.y), cos(delta.z), cos(delta.w));
    let num = vec4<f32>(2.0 * r01_sq) * (vec4<f32>(1.0) - c_delta);
    let den = max(vec4<f32>(1.0 + r01_sq * r01_sq) - vec4<f32>(2.0 * r01_sq) * c_delta, vec4<f32>(0.0001));
    return clamp(num / den, vec4<f32>(0.0), vec4<f32>(1.0));
}

// Synthesize spectral absorption a(lambda) and scattering b(lambda) across 4 hero wavelengths from CASE-2 constituents.
fn case2_attenuation4(
    lambdas_nm: vec4<f32>,
    cdom: f32,
    tripton: f32,
    chlorophyll: f32,
) -> mat2x4<f32> {
    // Pure H2O baseline absorption (Smith & Baker 1981 smooth fit across 380..750 nm)
    let red_rise = exp((lambdas_nm - vec4<f32>(600.0)) * 0.024) * 0.24;
    let blue_min = exp((vec4<f32>(420.0) - lambdas_nm) * 0.018) * 0.012;
    let a_h2o = clamp(red_rise + blue_min + vec4<f32>(0.008), vec4<f32>(0.004), vec4<f32>(2.8));

    // CDOM / Eucalyptus tannin exponential blue absorption: a_440 * exp(-0.015 * (lambda - 440))
    let a_cdom = exp((vec4<f32>(440.0) - lambdas_nm) * 0.015) * (max(cdom, 0.0) * 0.18);

    // Chlorophyll-a dual absorption peaks near 440 nm and 675 nm
    let d440 = (lambdas_nm - vec4<f32>(440.0)) * 0.032;
    let d675 = (lambdas_nm - vec4<f32>(675.0)) * 0.045;
    let a_chl = (exp(-d440 * d440) * 0.038 + exp(-d675 * d675) * 0.026) * max(chlorophyll, 0.0);

    // Rayleigh molecular scattering (~ lambda^-4) + mineral tripton/clay Mie scattering (~ lambda^-0.8)
    let ratio_550 = vec4<f32>(550.0) / max(lambdas_nm, vec4<f32>(350.0));
    let r2 = ratio_550 * ratio_550;
    let b_rayleigh = r2 * r2 * 0.0022;
    let b_tripton = pow(max(ratio_550, vec4<f32>(0.1)), vec4<f32>(0.8)) * (max(tripton, 0.0) * 0.42);

    return mat2x4<f32>(a_h2o + a_cdom + a_chl, b_rayleigh + b_tripton);
}

// Analytic obstacle hydrodynamics: rocks, submerged boulders, pointed bridge piers, weirs, and pilings.
fn evaluate_obstacles(
    p_xz: vec2<f32>,
    water_y: f32,
    ambient_vel: vec2<f32>,
    time: f32,
) -> ObstacleFieldResult {
    let obs_count = min(u32(max(aqua_dyn.counts_and_gains.x, 0.0)), 8u);
    let gain = max(aqua_dyn.counts_and_gains.z, 0.0);
    let venturi_gain = max(aqua_dyn.channel_params.x, 0.0);
    let speed = length(ambient_vel);
    if (obs_count == 0u || speed <= 0.001 || gain <= 0.001) {
        return ObstacleFieldResult(ambient_vel, 0.0, vec2<f32>(0.0), 0.0, 0.0);
    }

    let flow_dir = ambient_vel / speed;
    let cross_dir = vec2<f32>(-flow_dir.y, flow_dir.x);
    let dyn_head = (speed * speed) / (2.0 * WATER_GRAVITY);

    var vel = ambient_vel;
    var dh = 0.0;
    var tilt = vec2<f32>(0.0);
    var foam = 0.0;
    var cool = 0.0;

    for (var i = 0u; i < 8u; i = i + 1u) {
        if (i >= obs_count) {
            break;
        }
        let obs = aqua_dyn.obstacles[i];
        let rx = max(obs.pos_crown_width.w, 0.05);
        let rz = max(obs.length_axis_kind.x, 0.05);
        let ax = safe_norm2(obs.length_axis_kind.yz, flow_dir);
        let perp = vec2<f32>(-ax.y, ax.x);
        let kind = u32(round(max(obs.length_axis_kind.w, 0.0)));

        let rel = p_xz - obs.pos_crown_width.xz;
        let local_l = dot(rel, ax);
        let local_w = dot(rel, perp);

        var sdf = 0.0;
        var gl = 0.0;
        var gw = 0.0;
        if (kind == 1u) {
            // Pointed / lenticular bridge pier cutwater
            let u = local_l / rz;
            let taper = max(1.0 - min(abs(u) * 0.75, 0.95), 0.05);
            let wn = local_w / (rx * taper);
            let r_ell = max(sqrt(u * u + wn * wn), 0.0001);
            sdf = (r_ell - 1.0) * sqrt(rx * rz);
            gl = u / r_ell;
            gw = wn / r_ell;
        } else if (kind == 2u) {
            // Transverse log / low-head weir capsule
            let cl = clamp(local_l, -rz, rz);
            let dl = local_l - cl;
            let dist = max(sqrt(dl * dl + local_w * local_w), 0.0001);
            sdf = dist - rx;
            gl = dl / dist;
            gw = local_w / dist;
        } else {
            let u = local_l / rz;
            let v = local_w / rx;
            let r_ell = max(sqrt(u * u + v * v), 0.0001);
            sdf = (r_ell - 1.0) * 0.5 * (rx + rz);
            gl = u / r_ell;
            gw = v / r_ell;
        }

        let n_obs = safe_norm2(ax * gl + perp * gw, flow_dir);
        let overtop = water_y - obs.pos_crown_width.y;
        let is_submerged = overtop > 0.02;
        let blockage = select(1.0, clamp(exp(-overtop / max(rx * 1.4, 0.1)), 0.12, 0.92), is_submerged);

        let eff_r = 0.5 * (rx + rz);
        let d_pos = max(sdf, 0.0);
        let r_norm = d_pos / eff_r + 1.0;
        let r2_inv = 1.0 / (r_norm * r_norm);
        let mu = dot(flow_dir, n_obs);

        // Potential-flow dipole deflection & Venturi shoulder acceleration
        let u_dot_n = dot(vel, n_obs);
        let tang = vel - n_obs * u_dot_n;
        let no_pen = select(
            clamp(d_pos / (eff_r * 0.85), 0.0, 1.0),
            1.0 - 0.55 * blockage * exp(-d_pos / eff_r),
            is_submerged,
        );
        let shoulder_boost = 1.0 + venturi_gain * blockage * (1.0 - mu * mu) * r2_inv;
        vel = n_obs * (u_dot_n * no_pen) + tang * shoulder_boost;

        // Upstream Bernoulli stagnation bow-wave rise & normal tilt
        let upstream = max(-mu, 0.0);
        let bow_decay = exp(-d_pos / (eff_r * 1.15));
        let bow_h = gain * blockage * min(dyn_head, eff_r * 0.45) * upstream * upstream * bow_decay;
        dh = dh + bow_h;
        tilt = tilt + n_obs * (bow_h / max(eff_r * 0.8, 0.08));

        // Submerged boulder smooth water-pillow dome + downstream pour-over hydraulic jump
        if (is_submerged && sdf < eff_r * 0.85) {
            let rc_l = local_l / rz;
            let rc_w = local_w / rx;
            let r2_center = rc_l * rc_l + rc_w * rc_w;
            let dome = exp(-r2_center * 1.25);
            let dome_h = gain * blockage * min(speed * 0.055, 0.24) * dome;
            dh = dh + dome_h;
            tilt = tilt + n_obs * (dome_h * 1.15 * sqrt(r2_center) / max(eff_r, 0.1));
        }

        // Downstream Froude/Kelvin V-wake arms & alternating von Karman vortex street
        let s_down = dot(rel, flow_dir);
        let s_lat = dot(rel, cross_dir);
        if (s_down > 0.0) {
            let wake_len = max(eff_r * (3.5 + speed * 1.4), 0.5);
            let wake_decay = exp(-s_down / wake_len);
            let wake_hw = eff_r * (0.85 + 0.34 * (s_down / eff_r));
            let lat_norm = s_lat / max(wake_hw, 0.05);
            let center_env = exp(-lat_norm * lat_norm);

            // Kelvin / Froude V-wake wave arms along |s_lat| ~ tan(19.47 deg) * s_down + eff_r
            let arm_target = eff_r * 0.75 + s_down * 0.354;
            let arm_dist = (abs(s_lat) - arm_target) / max(eff_r * 0.45, 0.06);
            let v_arm = exp(-arm_dist * arm_dist) * cos(arm_dist * 3.6 - time * speed * 1.8) * wake_decay;

            let strouhal_w = 0.21 * speed * WATER_TAU / max(2.0 * rx, 0.15);
            let karman_phase = s_down / max(rx * 1.8, 0.12) - strouhal_w * time;
            let karman = sin(karman_phase) * clamp(lat_norm, -1.0, 1.0);

            let wake_h = gain * blockage * (-0.32 * min(dyn_head, 0.18) * center_env + 0.038 * min(speed, 3.2) * (karman * center_env + v_arm * 0.65)) * wake_decay;
            dh = dh + wake_h;
            tilt = tilt + cross_dir * (wake_h * (-lat_norm) / max(wake_hw, 0.1));
            let jump_boil = select(1.0, 1.45, is_submerged && s_down < eff_r * 2.2);
            foam = foam + gain * blockage * jump_boil * (0.64 * center_env + max(v_arm, 0.0) * 0.35) * wake_decay * clamp(speed * 0.35, 0.15, 1.0);
            cool = cool + blockage * center_env * wake_decay;
        }

        // Upstream horseshoe collar foam
        foam = foam + gain * blockage * upstream * bow_decay * clamp(speed * 0.30, 0.0, 0.88);
    }

    return ObstacleFieldResult(vel, dh, tilt, clamp(foam, 0.0, 1.0), clamp(cool, 0.0, 1.0));
}

// Dynamic kinematic entity wakes: radial dispersive splash rings & 19.47-deg Kelvin V-wakes.
fn evaluate_dynamic_wakes(p_xz: vec2<f32>, time: f32) -> WakeFieldResult {
    let wake_count = min(u32(max(aqua_dyn.counts_and_gains.y, 0.0)), 7u);
    if (wake_count == 0u) {
        return WakeFieldResult(0.0, vec2<f32>(0.0), 0.0);
    }
    var dh = 0.0;
    var grad = vec2<f32>(0.0);
    var foam = 0.0;

    for (var i = 0u; i < 7u; i = i + 1u) {
        if (i >= wake_count) {
            break;
        }
        let wk = aqua_dyn.wakes[i];
        let origin = wk.origin_time_radius.xy;
        let t0 = wk.origin_time_radius.z;
        let rad = max(wk.origin_time_radius.w, 0.08);
        let vel = wk.velocity_amp_kind.xy;
        let amp = max(wk.velocity_amp_kind.z, 0.0);
        let kind = u32(round(max(wk.velocity_amp_kind.w, 0.0)));
        if (amp <= 0.0001) {
            continue;
        }

        let rel = p_xz - origin;
        if (kind == 0u) {
            // Dispersive radial splash ring packet
            let age = max(time - t0, 0.0);
            if (age < 12.0) {
                let dist = length(rel);
                let dir = safe_norm2(rel, vec2<f32>(1.0, 0.0));
                let front_r = rad * 0.4 + age * sqrt(WATER_GRAVITY * rad) * 0.85;
                let packet_w = max(rad * 1.4 + age * 0.35, 0.15);
                let env = exp(-((dist - front_r) * (dist - front_r)) / (packet_w * packet_w)) * exp(-age * 0.42);
                let k_ring = WATER_TAU / max(rad * 0.85, 0.12);
                let phase = (dist - front_r) * k_ring - age * 4.5;
                dh = dh + amp * sin(phase) * env;
                grad = grad + dir * (amp * k_ring * cos(phase) * env);
                foam = foam + clamp(amp * 6.0, 0.0, 0.65) * env * smoothstep(0.6, 0.0, age);
            }
        } else {
            // Moving swimmer / vessel 19.47-degree Kelvin V-wake
            let v_speed = length(vel);
            if (v_speed > 0.05) {
                let heading = vel / v_speed;
                let side = vec2<f32>(-heading.y, heading.x);
                let trail = -dot(rel, heading);
                let lat = dot(rel, side);
                if (trail > -rad * 0.8) {
                    let s = max(trail, 0.0);
                    let kelvin_half_w = rad * 0.65 + s * 0.35355; // tan(19.47 deg) ~ 1/(2*sqrt(2))
                    let inside = 1.0 - smoothstep(kelvin_half_w * 0.88, kelvin_half_w * 1.18, abs(lat));
                    let decay = exp(-s / max(rad * (5.0 + v_speed * 2.2), 0.6));
                    let cusp_edge = exp(-((abs(lat) - kelvin_half_w * 0.92) * (abs(lat) - kelvin_half_w * 0.92)) / max(rad * rad * 0.5, 0.02));
                    let k_wake = WATER_GRAVITY / max(v_speed * v_speed, 0.35);
                    let trans_wave = cos(s * k_wake - t0 * 2.0);
                    let div_wave = cos((s * 0.58 - abs(lat) * 1.45) * k_wake * 1.35 - time * v_speed * 1.8);
                    let w_h = amp * inside * decay * (trans_wave * 0.45 + div_wave * cusp_edge * 0.85);
                    dh = dh + w_h;
                    grad = grad + side * (w_h * (-sign(lat)) / max(rad, 0.1)) + heading * (amp * k_wake * sin(s * k_wake) * inside * decay * 0.35);
                    let center_trail = exp(-(lat * lat) / max(rad * rad * 0.65, 0.02));
                    foam = foam + clamp(v_speed * 0.28, 0.1, 0.9) * decay * (center_trail * 0.72 + cusp_edge * 0.48);
                }
            }
        }
    }
    return WakeFieldResult(dh, grad, clamp(foam, 0.0, 1.0));
}

// Raindrop concentric capillary impact rings across tiled space-time cells.
fn evaluate_rain_ripples(p_xz: vec2<f32>, time: f32, rain_intensity: f32) -> vec3<f32> {
    if (rain_intensity <= 0.01) {
        return vec3<f32>(0.0);
    }
    var grad = vec2<f32>(0.0);
    var splash_foam = 0.0;
    let scale = 2.8;
    let uv = p_xz * scale;
    let base_cell = floor(uv);
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let cell = base_cell + vec2<f32>(f32(i), f32(j));
            let rnd = water_hash22(cell);
            if (rnd.x > rain_intensity) {
                continue;
            }
            let period = 1.15;
            let age = fract(time / period + rnd.y) * period;
            let drop_pos = cell + vec2<f32>(0.2 + 0.6 * rnd.y, 0.2 + 0.6 * fract(rnd.x * 13.7));
            let delta = uv - drop_pos;
            let r = length(delta);
            let ring_r = age * 2.1;
            let env = exp(-abs(r - ring_r) * 5.5) * exp(-age * 2.6);
            let phase = (r - ring_r) * 24.0;
            let dir = safe_norm2(delta, vec2<f32>(1.0, 0.0));
            grad = grad + dir * (cos(phase) * env * rain_intensity * 0.42);
            splash_foam = splash_foam + env * smoothstep(0.18, 0.0, age) * rain_intensity * 0.25;
        }
    }
    return vec3<f32>(grad.x, grad.y, clamp(splash_foam, 0.0, 0.45));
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
    let v_flow_hint = decode_vertex_flow_hint(uv, shore);
    let base_flow = decode_flow_dir(water.wave.w);
    let flow_dir = select(base_flow, safe_norm2(v_flow_hint.xy, base_flow), v_flow_hint.z > 0.5);
    let cross_dir = vec2<f32>(-flow_dir.y, flow_dir.x);

    let eff_shore_scale = select(shore.y, 0.0, shore.y <= -10.0);
    let has_shore = eff_shore_scale > 0.000001;
    let shore_ratio = select(
        0.65,
        clamp(max(shore.x, 0.0) / max(eff_shore_scale, 0.0001), 0.0, 1.0),
        has_shore,
    );
    let shore_fade = select(1.0, smoothstep(0.0, 0.18, shore_ratio), has_shore);
    let pinch_fade = select(1.0, smoothstep(0.0, 0.26, shore_ratio), has_shore);

    let shoal_zone = smoothstep(0.72, 0.16, shore_ratio) * smoothstep(0.0, 0.06, shore_ratio);
    let shoal_amp = 1.0 + profile.shoaling * shoal_zone * 0.85;

    let base_k = max(water.wave.z, 0.05);
    let time = water.wave.x;
    let wind_boost = 1.0 + clamp(aqua_env.weather.y * 0.025, 0.0, 0.45);
    let amp = water.wave.y * shore_fade * shoal_amp * wind_boost;

    let d1 = flow_dir;
    let d2 = safe_norm2(flow_dir * 0.84 + cross_dir * 0.54, flow_dir);
    let d3 = safe_norm2(flow_dir * 0.68 - cross_dir * 0.73, cross_dir);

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

    let jump_weight = clamp((profile.turbulence - 0.65) * 0.75, 0.0, 0.45);
    let jump_phase = dot(position.xz, flow_dir) * (base_k * 1.9) - time * 0.65;
    let jump_h = sin(jump_phase) * cos(dot(position.xz, cross_dir) * (base_k * 1.35)) * amp * jump_weight;

    let s1 = sin(ph1);
    let c1 = cos(ph1);
    let s2 = sin(ph2);
    let c2 = cos(ph2);
    let s3 = sin(ph3);
    let c3 = cos(ph3);

    var height = a1 * s1 + a2 * s2 + a3 * s3 + jump_h;
    let horiz = (d1 * (q1 * a1 * c1) + d2 * (q2 * a2 * c2) + d3 * (q3 * a3 * c3)) * pinch_fade;
    var dh_dx = d1.x * (k1 * a1 * c1) + d2.x * (k2 * a2 * c2) + d3.x * (k3 * a3 * c3);
    var dh_dz = d1.y * (k1 * a1 * c1) + d2.y * (k2 * a2 * c2) + d3.y * (k3 * a3 * c3);
    let jac = 1.0 - (q1 * k1 * a1 * s1 + q2 * k2 * a2 * s2 + q3 * k3 * a3 * s3) * pinch_fade;

    let world_probe = (model * vec4<f32>(position, 1.0)).xyz;
    let obs_res = evaluate_obstacles(world_probe.xz, world_probe.y, flow_dir * profile.flow_speed, time);
    let wake_res = evaluate_dynamic_wakes(world_probe.xz, time);
    height = height + obs_res.dh + wake_res.dh;
    dh_dx = dh_dx - obs_res.normal_tilt_xz.x + wake_res.grad_xz.x;
    dh_dz = dh_dz - obs_res.normal_tilt_xz.y + wake_res.grad_xz.y;

    let local = vec3<f32>(position.x + horiz.x, position.y + height, position.z + horiz.y);
    let world = model * vec4<f32>(local, 1.0);
    output.clip_position = camera.view_projection * world;
    output.world_position = world.xyz;
    output.shore_distance = shore.x;
    output.shore_scale = eff_shore_scale;
    output.uv = select(uv, vec2<f32>(fract(uv.x), uv.y), uv.x >= 10.0);
    output.jacobian = clamp(jac, 0.12, 1.85);
    let ny = max(jac, 0.18);
    output.stable_normal = safe_norm3((model * vec4<f32>(-dh_dx, ny, -dh_dz, 0.0)).xyz, vec3<f32>(0.0, 1.0, 0.0));
    output.vertex_flow_hint = v_flow_hint;
    return output;
}

@fragment
fn fragment_main(input: VertexOutput) -> @location(0) vec4<f32> {
    // Evaluate all screen-space derivatives in uniform control flow prior to depth discard.
    let dp_dx3 = dpdx(input.world_position);
    let dp_dy3 = dpdy(input.world_position);
    let dd_dx = dpdx(input.shore_distance);
    let dd_dy = dpdy(input.shore_distance);
    let duv_dx = dpdx(input.uv);
    let duv_dy = dpdy(input.uv);

    let water_depth = input.clip_position.z;
    if (water_depth > 1.0 + water.viewport.z || water_depth < 0.0) {
        discard;
    }

    let regime_id = decode_regime_id(water.quality.x);
    let tier = decode_quality_tier(water.quality.x, regime_id);
    let profile = aqua_regime_profile(regime_id);
    let base_flow_dir = decode_flow_dir(water.wave.w);
    let meander_mode = (water.wave.w >= 30.0) || (regime_id >= 1u && regime_id <= 5u);

    let p = input.world_position.xz;
    let time = water.wave.x;
    let detail_freq = max(water.wave.z, 0.02);

    let has_shore = input.shore_scale > 0.000001;
    let shore_ratio = select(
        0.65,
        clamp(max(input.shore_distance, 0.0) / max(input.shore_scale, 0.0001), 0.0, 1.0),
        has_shore,
    );

    // Reconstruct geometric face slope for cascades, spillways, hydraulic grade, and waterfalls.
    let raw_geom_n = safe_norm3(cross(dp_dx3, dp_dy3), vec3<f32>(0.0, 1.0, 0.0));
    let geom_up_n = select(-raw_geom_n, raw_geom_n, raw_geom_n.y >= 0.0);
    let mesh_slope = clamp(1.0 - abs(raw_geom_n.y), 0.0, 1.0);
    let cascade_factor = clamp(mesh_slope * max(aqua_env.hydraulics.x, 0.0) * 1.85, 0.0, 1.0);
    let slope_horiz = vec2<f32>(geom_up_n.x, geom_up_n.z);
    let horiz_grade = length(slope_horiz);
    let downhill_xz = safe_norm2(slope_horiz, base_flow_dir);

    var prior_flow = base_flow_dir;
    if (input.vertex_flow_hint.z > 0.01) {
        let hinted = safe_norm2(input.vertex_flow_hint.xy, prior_flow);
        prior_flow = safe_norm2(mix(prior_flow, hinted, clamp(input.vertex_flow_hint.z, 0.0, 1.0)), prior_flow);
    }

    // Reconstruct world-space shoreline/cutout outward normal & spline-ribbon longitudinal UV tangent via 2x2 Jacobian inversion.
    let jac_det = dp_dx3.x * dp_dy3.z - dp_dx3.z * dp_dy3.x;
    var bound_grad = vec2<f32>(0.0);
    var has_bound_grad = false;
    if (abs(jac_det) > 1.0e-9) {
        let inv_det = 1.0 / jac_det;
        if (has_shore) {
            bound_grad = vec2<f32>(
                (dp_dy3.z * dd_dx - dp_dx3.z * dd_dy) * inv_det,
                (-dp_dy3.x * dd_dx + dp_dx3.x * dd_dy) * inv_det,
            );
            has_bound_grad = dot(bound_grad, bound_grad) > 0.02;
        }
        if (input.uv.y > 1.05) {
            let grad_v = vec2<f32>(
                (dp_dy3.z * duv_dx.y - dp_dx3.z * duv_dy.y) * inv_det,
                (-dp_dy3.x * duv_dx.y + dp_dx3.x * duv_dy.y) * inv_det,
            );
            if (dot(grad_v, grad_v) > 1.0e-5) {
                let raw_rib_tan = safe_norm2(grad_v, prior_flow);
                let rib_tan = select(-raw_rib_tan, raw_rib_tan, dot(raw_rib_tan, prior_flow) >= -0.25);
                prior_flow = safe_norm2(mix(prior_flow, rib_tan, 0.92), prior_flow);
            }
        }
    }

    let grade_blend = select(
        smoothstep(0.06, 0.35, cascade_factor),
        max(smoothstep(0.06, 0.35, cascade_factor), smoothstep(0.00035, 0.0035, horiz_grade) * 0.85),
        meander_mode,
    );
    prior_flow = safe_norm2(mix(prior_flow, downhill_xz, grade_blend), prior_flow);

    let prior_cross = vec2<f32>(-prior_flow.y, prior_flow.x);
    let bound_n = safe_norm2(bound_grad, prior_cross);
    let raw_bank_tan = vec2<f32>(-bound_n.y, bound_n.x);
    let bank_tan = select(-raw_bank_tan, raw_bank_tan, dot(raw_bank_tan, prior_flow) >= 0.0);
    let bank_continuity = smoothstep(0.18, 0.55, abs(dot(raw_bank_tan, prior_flow)));
    let bank_steer = select(
        0.0,
        bank_continuity * (1.0 - 0.30 * shore_ratio),
        has_bound_grad && meander_mode,
    );
    let flow_dir = safe_norm2(mix(prior_flow, bank_tan, bank_steer), prior_flow);
    let cross_dir = vec2<f32>(-flow_dir.y, flow_dir.x);
    let bound_mu = select(0.0, dot(flow_dir, bound_n), has_bound_grad);

    // Parabolic channel bank-friction + gravitational cascade free-fall acceleration.
    let bank_shear = select(1.0, mix(0.32, 1.0, smoothstep(0.0, 0.28, shore_ratio)), has_shore);
    let cascade_speed = cascade_factor * sqrt(2.0 * WATER_GRAVITY * max(mesh_slope, 0.0)) * 1.45;
    let base_speed = profile.flow_speed * bank_shear + cascade_speed;
    var local_vel = flow_dir * base_speed;

    // Boundary cutout obstacle physics: restrict bow-wave foam to true in-stream obstacles or small interior island cutouts (RIV-03).
    var cutout_bow_tilt = vec2<f32>(0.0);
    var cutout_foam = 0.0;
    var cutout_cool = 0.0;
    if (has_bound_grad && abs(base_speed) > 0.15) {
        let prox = 1.0 - smoothstep(0.0, 0.42, shore_ratio);
        let u_n = dot(local_vel, bound_n);
        let u_t = local_vel - bound_n * u_n;
        let obs_transverse = abs(bound_mu);
        let obs_count = min(u32(max(aqua_dyn.counts_and_gains.x, 0.0)), 8u);
        let min_obs_sdf = nearest_obstacle_sdf(p, flow_dir);
        let cutout_obs_gate = select(
            1.0,
            select(
                smoothstep(1.35, 0.75, input.shore_scale),
                1.0 - smoothstep(0.35, 1.10, min_obs_sdf),
                obs_count > 0u,
            ),
            meander_mode,
        );
        let flank_venturi = 1.0 + (1.0 - bound_mu * bound_mu) * prox * clamp(abs(base_speed) * 0.18, 0.0, 0.65) * cutout_obs_gate;
        local_vel = bound_n * (u_n * smoothstep(0.0, 0.28, shore_ratio)) + u_t * flank_venturi;

        let upstream_hit = max(-bound_mu, 0.0) * prox * cutout_obs_gate;
        let lee_wake = max(bound_mu, 0.0) * (1.0 - smoothstep(0.0, 0.62, shore_ratio)) * cutout_obs_gate;
        cutout_bow_tilt = bound_n * (upstream_hit * upstream_hit * min(abs(base_speed) * 0.14, 0.42));
        let lee_karman = 0.5 + 0.5 * sin(dot(p, flow_dir) * detail_freq * 2.8 - time * abs(base_speed) * 2.4);
        cutout_foam = (upstream_hit * 0.72 + lee_wake * (0.45 + 0.40 * lee_karman)) * clamp(abs(base_speed) * 0.30, 0.0, 0.95) * smoothstep(0.08, 0.45, obs_transverse);
        cutout_cool = lee_wake * obs_transverse;
    }

    // Analytic placed/submerged obstacles (rocks, submerged boulders, pointed bridge piers, weirs) & dynamic wakes.
    let obs_res = evaluate_obstacles(p, input.world_position.y, local_vel, time);
    local_vel = obs_res.vel_xz;
    let local_speed = length(local_vel);
    let local_flow_dir = safe_norm2(local_vel, flow_dir);
    let local_cross_dir = vec2<f32>(-local_flow_dir.y, local_flow_dir.x);

    let wake_res = evaluate_dynamic_wakes(p, time);
    let rain_res = evaluate_rain_ripples(p, time, clamp(aqua_env.weather.x, 0.0, 1.0));

    // Plunge-pool radial boil at waterfall base.
    var plunge_foam = 0.0;
    var plunge_turb = 0.0;
    let plunge_r = aqua_env.hydraulics.z;
    if (plunge_r > 0.05) {
        let dy_plunge = abs(input.world_position.y - aqua_env.hydraulics.y);
        let vert_match = 1.0 - smoothstep(0.0, max(plunge_r * 0.65, 0.35), dy_plunge);
        let boil_noise = water_fbm(p * (2.4 / max(plunge_r, 0.25)) - local_flow_dir * (time * 1.9));
        plunge_turb = vert_match * (0.65 + 0.55 * boil_noise);
        plunge_foam = vert_match * smoothstep(0.28, 0.72, boil_noise) * 0.88;
    }

    // Travelling wind-gust catspaws & lee calm slicks.
    let wind_speed = max(aqua_env.weather.y, 0.0);
    let wind_gust = clamp(aqua_env.weather.z, 0.0, 1.0);
    let wind_dir = vec2<f32>(cos(aqua_env.weather.w), sin(aqua_env.weather.w));
    let gust_field = water_fbm(p * 0.14 - wind_dir * (time * max(wind_speed * 0.18, 0.35)));
    let catspaw = mix(1.0, smoothstep(0.28, 0.74, gust_field) * 1.45 + 0.32, wind_gust);

    let eye = camera._padding0.yzw;
    let view_vector = eye - input.world_position;
    let view_dist = max(length(view_vector), 0.00001);
    let view_dir = view_vector / view_dist;

    var sun = vec3<f32>(camera._padding1.w, camera._padding2.x, camera._padding2.y);
    if (dot(sun, sun) < 0.01) {
        sun = vec3<f32>(0.45, 0.80, 0.55);
    }
    let sun_dir = safe_norm3(sun, vec3<f32>(0.0, 1.0, 0.0));

    let dist_atten = 1.0 / (1.0 + view_dist * detail_freq * 0.016);
    let eff_aniso = max(profile.anisotropy + cascade_factor * 2.6 + clamp(local_speed - abs(base_speed), 0.0, 2.5) * 0.45, 1.0);
    let p_along = dot(p, local_flow_dir);
    let p_cross = dot(p, local_cross_dir);
    let p_aniso = local_flow_dir * (p_along / eff_aniso) + local_cross_dir * (p_cross * sqrt(eff_aniso));

    let eff_turb = profile.turbulence + cascade_factor * 1.15 + plunge_turb + obs_res.foam * 0.55;
    let eddy_uv = p_aniso * (detail_freq * 0.45) - local_vel * (time * 0.48);
    let eddy = (water_fbm(eddy_uv) - 0.5) * (1.15 + eff_turb * 0.90);

    let d0 = safe_norm2(local_flow_dir * 0.92 + local_cross_dir * 0.39, local_flow_dir);
    let d1 = safe_norm2(local_flow_dir * 0.48 - local_cross_dir * 0.88, local_cross_dir);
    let d2 = safe_norm2(-local_flow_dir * 0.35 + local_cross_dir * 0.94, local_cross_dir);
    let d3 = safe_norm2(local_flow_dir * 0.81 + local_cross_dir * 0.59, local_flow_dir);

    let ph0 = dot(p_aniso, d0) * (detail_freq * 1.35) - time * (1.55 + local_speed * 0.85) + eddy * 0.60;
    let ph1 = dot(p_aniso, d1) * (detail_freq * 2.27) - time * (2.10 + local_speed * 1.05) - eddy * 0.75;
    let ph2 = dot(p_aniso, d2) * (detail_freq * 3.73) - time * (2.85 + local_speed * 1.25) + eddy * 0.90;
    let ph3 = dot(p_aniso, d3) * (detail_freq * 6.17) - time * (3.70 + local_speed * 1.45) - eddy * 1.05;

    var grad = (d0 * (cos(ph0) * 0.40)
        + d1 * (cos(ph1) * 0.28)
        + d2 * (cos(ph2) * 0.19)
        + d3 * (cos(ph3) * 0.13)) * catspaw;

    if (tier >= 1.5) {
        let mc_dir = safe_norm2(local_cross_dir * 0.77 + local_flow_dir * 0.64, local_cross_dir);
        let ph4 = dot(p, mc_dir) * (detail_freq * 10.3) - time * 4.9 + eddy * 1.2;
        grad = grad + mc_dir * (cos(ph4) * 0.085 * catspaw);
    }

    let ripple_energy = clamp(
        0.5 + 0.5 * (sin(ph0) * 0.40 + sin(ph1) * 0.28 + sin(ph2) * 0.19 + sin(ph3) * 0.13),
        0.0,
        1.0,
    );

    let tier_normal_base = select(0.065, select(0.115, 0.145, tier >= 1.5), tier >= 0.5);
    let normal_strength = tier_normal_base * (0.82 + eff_turb * 0.32) * dist_atten;
    let total_grad_xz = grad * normal_strength + rain_res.xy * dist_atten + wake_res.grad_xz * 0.65 - cutout_bow_tilt - obs_res.normal_tilt_xz;
    let base_n = mix(input.stable_normal, geom_up_n, cascade_factor * 0.65);
    let normal = safe_norm3(base_n + vec3<f32>(-total_grad_xz.x, 0.0, -total_grad_xz.y), vec3<f32>(0.0, 1.0, 0.0));

    // Decode true per-pixel scene bathymetry & screen-space refracted bed normal from dynamic_ao_surface.
    var has_bed_depth = false;
    var vertical_depth_m = shore_ratio * max(aqua_env.hydraulics.w, 0.25) * 1.85;
    var optical_slant_m = vertical_depth_m / max(abs(dot(normal, view_dir)), 0.26);
    var bed_normal = vec3<f32>(0.0, 1.0, 0.0);
    var bed_ao = 1.0;

    if (dynamic_ao.camera_forward.w == AODEPTH_LOG1P_BA16 && dynamic_ao.viewport.x >= 1.0 && dynamic_ao.viewport.y >= 1.0) {
        let ao_dims = vec2<i32>(dynamic_ao.viewport.xy);
        let water_view_z = max(dot(input.world_position - dynamic_ao.eye.xyz, dynamic_ao.camera_forward.xyz), 0.0);
        let base_coord = clamp(vec2<i32>(floor(input.clip_position.xy * 0.5)), vec2<i32>(0), ao_dims - vec2<i32>(1));
        let surf0 = textureLoad(dynamic_ao_surface, base_coord, 0);
        let code0 = (u32(round(surf0.b * 255.0)) << 8u) | u32(round(surf0.a * 255.0));
        if (code0 > 0u) {
            let bed_view_z0 = exp2(f32(code0 - 1u) * dynamic_ao.depth.y) - 1.0;
            if (bed_view_z0 > water_view_z - 0.02) {
                has_bed_depth = true;
                let refract_gain = max(aqua_dyn.counts_and_gains.w, 0.0);
                let refract_px = vec2<i32>(round(-normal.xz * (refract_gain * clamp((bed_view_z0 - water_view_z) * 6.0, 0.0, 10.0))));
                let ref_coord = clamp(base_coord + refract_px, vec2<i32>(0), ao_dims - vec2<i32>(1));
                let surf_r = textureLoad(dynamic_ao_surface, ref_coord, 0);
                let code_r = (u32(round(surf_r.b * 255.0)) << 8u) | u32(round(surf_r.a * 255.0));
                let bed_view_zr = select(0.0, exp2(f32(max(code_r, 1u) - 1u) * dynamic_ao.depth.y) - 1.0, code_r > 0u);
                let use_refracted = (code_r > 0u) && (bed_view_zr >= water_view_z - 0.01);
                let chosen_surf = select(surf0, surf_r, use_refracted);
                let chosen_coord = select(base_coord, ref_coord, use_refracted);
                let chosen_z = select(bed_view_z0, bed_view_zr, use_refracted);

                let uv_ao = (vec2<f32>(chosen_coord) + vec2<f32>(0.5)) * dynamic_ao.viewport.zw;
                let ndc_ao = vec2<f32>(uv_ao.x * 2.0 - 1.0, 1.0 - uv_ao.y * 2.0);
                let bed_world = dynamic_ao.eye.xyz
                    + dynamic_ao.camera_forward.xyz * chosen_z
                    + dynamic_ao.camera_right.xyz * (ndc_ao.x * dynamic_ao.depth.w * dynamic_ao.depth.z * chosen_z)
                    + dynamic_ao.camera_up.xyz * (ndc_ao.y * dynamic_ao.depth.z * chosen_z);

                let enc_n = chosen_surf.rg * 2.0 - vec2<f32>(1.0);
                var dec_n = vec3<f32>(enc_n, 1.0 - abs(enc_n.x) - abs(enc_n.y));
                let fold = clamp(-dec_n.z, 0.0, 1.0);
                dec_n.x = dec_n.x + select(-fold, fold, dec_n.x >= 0.0);
                dec_n.y = dec_n.y + select(-fold, fold, dec_n.y >= 0.0);
                bed_normal = safe_norm3(dec_n, vec3<f32>(0.0, 1.0, 0.0));
                if (dynamic_ao.params.w >= 0.5) {
                    bed_ao = clamp(textureLoad(dynamic_ao_map, chosen_coord, 0).r, 0.15, 1.0);
                }

                let depth_scale = max(aqua_env.hydraulics.w, 0.1);
                vertical_depth_m = max(input.world_position.y - bed_world.y, 0.0) * depth_scale;
                optical_slant_m = max(chosen_z - water_view_z, 0.0) * depth_scale;
            }
        }
    }

    // EMF Hero-Wavelength Dispersive & Fizeau Environment Setup
    let temp_c = aqua_env.thermo_env.x;
    let salinity_psu = mix(aqua_env.thermo_env.y, 35.0, profile.pelagic_mix * select(1.0, 0.0, aqua_env.thermo_env.y > 0.1));
    let n_env = max(aqua_env.thermo_env.z, 1.0) + clamp(atmosphere.fog_color_density.w * 0.002, 0.0, 0.005);

    var base_lambdas = aqua_env.hero_wavelengths_nm;
    if (base_lambdas.x < 380.0) {
        base_lambdas = vec4<f32>(650.0, 555.0, 485.0, 425.0);
    }
    let ior4_base = quan_fry_ior4(base_lambdas, temp_c, salinity_psu);
    let flow_3d = vec3<f32>(local_vel.x, -cascade_speed * 0.75, local_vel.y);
    let flow_dot_ray = dot(flow_3d, -view_dir);
    let fizeau_gain = max(aqua_env.emf_control.w, 0.0) * 1.2e6;
    let shifted_lambdas = fizeau_shift_lambdas4(base_lambdas, ior4_base, temp_c, salinity_psu, flow_dot_ray, fizeau_gain);
    let ior4 = quan_fry_ior4(shifted_lambdas, temp_c, salinity_psu);

    // Tributary confluence spatial mixing of CASE-2 CDOM tannins & mineral tripton clay
    var cdom_conc = max(aqua_env.constituents.x, 0.05);
    var tripton_conc = max(aqua_env.constituents.y, 0.02);
    let chl_conc = max(aqua_env.constituents.z, 0.02);
    if (aqua_env.confluence.w > 0.001) {
        let mix_coord = (p_cross - aqua_env.confluence.z) * aqua_env.confluence.w + (eddy * 0.55);
        let trib_w = smoothstep(-1.0, 1.0, mix_coord);
        tripton_conc = mix(tripton_conc, max(aqua_env.confluence.x, 0.0), trib_w);
        cdom_conc = mix(cdom_conc, max(aqua_env.confluence.y, 0.0), trib_w);
    }

    let ab4 = case2_attenuation4(shifted_lambdas, cdom_conc, tripton_conc, chl_conc);
    let absorb4 = ab4[0];
    let scatter4 = ab4[1];
    let ext4 = max(absorb4 + scatter4, vec4<f32>(0.005));

    let authored_alpha = clamp(water.colour_alpha.a, 0.0, 1.0);
    let alpha_gate = select(0.0, 1.0, authored_alpha > 0.01);
    let emf_band = u32(round(max(aqua_env.emf_control.x, 0.0)));
    let pol_gain = clamp(aqua_env.emf_control.y, 0.0, 1.0);
    let pol_angle = aqua_env.emf_control.z;

    // Underwater Snell's Window + Total Internal Reflection + Waterline Meniscus + Depth-Progressive Spectral Loss
    let geom_facing = dot(input.stable_normal, view_dir);
    let is_underwater = (regime_id == 9u) || (geom_facing < -0.02);
    if (is_underwater) {
        let uw_normal = select(normal, -normal, dot(normal, view_dir) < 0.0);
        let cos_i = clamp(dot(uw_normal, view_dir), 0.0, 1.0);
        let n_wa4 = ior4 / vec4<f32>(n_env);
        let sin2_t4 = n_wa4 * n_wa4 * max(1.0 - cos_i * cos_i, 0.0);
        let snell_open4 = vec4<f32>(1.0) - smoothstep(vec4<f32>(0.94), vec4<f32>(1.02), sin2_t4);
        let n_wa_mid = ior4.y / n_env;
        let sin2_t_mid = n_wa_mid * n_wa_mid * max(1.0 - cos_i * cos_i, 0.0);
        let cos_t_mid = sqrt(max(1.0 - min(sin2_t_mid, 1.0), 0.0));

        // Exact water-to-air Maxwell Fresnel + per-wavelength Cauchy critical-angle dispersion
        let fresnel_uw4 = maxwell_fresnel_stokes4(cos_t_mid, n_env, ior4, pol_gain, pol_angle);
        let tir4 = mix(vec4<f32>(1.0), fresnel_uw4, snell_open4);

        let refract_ray = safe_norm3(
            vec3<f32>(-view_dir.x * n_wa_mid + uw_normal.x * 0.35, max(cos_t_mid, 0.04), -view_dir.z * n_wa_mid + uw_normal.z * 0.35),
            vec3<f32>(0.0, 1.0, 0.0),
        );
        let sky_up = clamp(refract_ray.y, 0.0, 1.0);
        let above_sky = mix(vec3<f32>(0.78, 0.88, 0.94), vec3<f32>(0.16, 0.46, 0.84), pow(max(sky_up, 0.0), 0.65));
        let sun_cone = pow(max(dot(refract_ray, sun_dir), 0.0), 64.0) * 1.45;
        let window_rad = above_sky + vec3<f32>(1.0, 0.96, 0.84) * sun_cone;

        // Spectral Cauchy prismatic Snell-rim dispersion integrated through Wyman CIE 1931 CMFs
        let rim4 = smoothstep(vec4<f32>(0.72), vec4<f32>(0.97), sin2_t4) * (vec4<f32>(1.0) - smoothstep(vec4<f32>(0.97), vec4<f32>(1.04), sin2_t4));
        let rim_rgb = integrate_hero4_to_linear_srgb(shifted_lambdas, rim4) * 0.55;

        let submerge_depth = max(-view_vector.y, 0.35);
        let downwell_trans4 = exp(-ext4 * min(submerge_depth * 0.65, 18.0));
        let path_trans4 = exp(-ext4 * min(view_dist * 0.42, 22.0));
        let uw_medium_rgb = integrate_hero4_to_linear_srgb(shifted_lambdas, downwell_trans4 * 0.65);
        let uw_base = mix(uw_medium_rgb, water.colour_alpha.rgb, 0.32);
        let abyss_col = uw_base * (0.55 + ripple_energy * 0.35);

        let caustic_uv = p * (detail_freq * 0.55) - uw_normal.xz * 0.45;
        let godray_c = water_caustics(caustic_uv, time);
        let hg_down = henyey_greenstein_phase(clamp(dot(-view_dir, sun_dir), -1.0, 1.0), 0.86);
        let shaft_rgb = integrate_hero4_to_linear_srgb(shifted_lambdas, downwell_trans4) * (godray_c * (0.20 + hg_down * 0.48));

        let tir_rgb = integrate_hero4_to_linear_srgb(shifted_lambdas, tir4);
        let meniscus_line = smoothstep(0.05, 0.0, abs(geom_facing)) * 0.38;
        let surface_col = mix(window_rad, abyss_col, clamp(tir_rgb, vec3<f32>(0.0), vec3<f32>(1.0))) + rim_rgb + shaft_rgb + vec3<f32>(0.85, 0.94, 1.0) * meniscus_line;
        let path_rgb = clamp(integrate_hero4_to_linear_srgb(shifted_lambdas, path_trans4), vec3<f32>(0.0), vec3<f32>(1.0));
        let veil_col = uw_base * 0.45;
        let uw_final = veil_col * (vec3<f32>(1.0) - path_rgb) + surface_col * path_rgb;
        let tir_avg = (tir4.x + tir4.y + tir4.z + tir4.w) * 0.25;
        let uw_alpha = clamp(mix(0.68, 0.92, tir_avg) * mix(authored_alpha, 1.0, 0.60), 0.0, 0.94) * alpha_gate;
        return vec4<f32>(uw_final, uw_alpha);
    }

    // Above-water exact Maxwell Fresnel-Stokes + Airy thin-film biofilm interference
    let n_dot_v = clamp(abs(dot(normal, view_dir)), 0.0, 1.0);
    let fresnel4 = maxwell_fresnel_stokes4(n_dot_v, n_env, ior4, pol_gain, pol_angle);
    let calm_eddy_mask = clamp(1.0 - local_speed * 0.45, 0.0, 1.0) * (1.0 - cascade_factor);
    let airy4 = thin_film_airy4(aqua_env.surface_films.x * calm_eddy_mask, aqua_env.surface_films.y, n_dot_v, shifted_lambdas);
    let grazing_cap = mix(0.32, 0.52, dist_atten);
    let refl_strength = max(water.quality.y, select(0.18, 0.28, tier >= 0.5));
    let refl_spec4 = clamp((fresnel4 + airy4 * 0.25) * (refl_strength / 0.52), vec4<f32>(0.0), vec4<f32>(grazing_cap));
    let reflection_rgb = clamp(integrate_hero4_to_linear_srgb(shifted_lambdas, refl_spec4), vec3<f32>(0.0), vec3<f32>(grazing_cap));
    let reflection_scalar = clamp(dot(reflection_rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, grazing_cap);

    // Beer-Lambert 4-hero-wavelength volume transmittance & Henyey-Greenstein Mie/Rayleigh backscatter
    let trans4 = exp(-ext4 * max(optical_slant_m * 1.35, 0.0));
    let two_way_trans4 = trans4 * trans4;
    let scatter_albedo4 = scatter4 / ext4;
    let hg_back = henyey_greenstein_phase(clamp(dot(-view_dir, sun_dir), -1.0, 1.0), 0.86);
    let inscatter4 = scatter_albedo4 * (vec4<f32>(1.0) - two_way_trans4) * (0.38 + hg_back * 0.45);

    let trans_rgb = clamp(integrate_hero4_to_linear_srgb(shifted_lambdas, trans4), vec3<f32>(0.0), vec3<f32>(1.2));
    let inscatter_rgb = integrate_hero4_to_linear_srgb(shifted_lambdas, inscatter4);

    let depth_factor = clamp(1.0 - exp(-max(vertical_depth_m, 0.0) * 1.45), 0.0, 1.0);
    let authored_rgb = max(water.colour_alpha.rgb, vec3<f32>(0.01));
    let shallow_inland = mix(vec3<f32>(0.32, 0.30, 0.19), authored_rgb * vec3<f32>(1.10, 1.06, 0.88), 0.62);
    let shallow_pelagic = mix(vec3<f32>(0.08, 0.45, 0.52), authored_rgb * vec3<f32>(0.96, 1.14, 1.12), 0.65);
    let shallow_col = mix(shallow_inland, shallow_pelagic, profile.pelagic_mix) * bed_ao;

    let deep_inland = mix(vec3<f32>(0.048, 0.088, 0.068), authored_rgb * vec3<f32>(0.36, 0.44, 0.38), 0.55);
    let deep_pelagic = mix(vec3<f32>(0.012, 0.072, 0.190), authored_rgb * vec3<f32>(0.24, 0.42, 0.62), 0.58);
    let deep_col = mix(deep_inland, deep_pelagic, profile.pelagic_mix);

    var water_body = mix(deep_col, shallow_col, clamp(trans_rgb, vec3<f32>(0.0), vec3<f32>(1.0))) + inscatter_rgb * 0.85;

    // Aerated whitewater micro-bubble Mie veil (rushing water, rapids, cascades, waterfalls, surf)
    let eff_aeration = clamp(max(profile.aeration, aqua_env.constituents.w) + cascade_factor * 0.65 + obs_res.foam * 0.35 + plunge_foam * 0.45, 0.0, 0.95);
    let bubble_veil = vec3<f32>(0.44, 0.59, 0.60) * (eff_aeration * 0.28 * (0.55 + ripple_energy * 0.45));
    water_body = water_body + bubble_veil * eff_aeration;

    // Wave-crest Henyey-Greenstein sun-backlit subsurface translucency
    let crest_thin = clamp((1.05 - input.jacobian) * 1.4 + ripple_energy * 0.35, 0.0, 1.0);
    let sss_rgb = integrate_hero4_to_linear_srgb(shifted_lambdas, clamp(trans4 * 1.15, vec4<f32>(0.0), vec4<f32>(1.0)));
    let subsurface = sss_rgb * (crest_thin * clamp(hg_back, 0.0, 2.2) * 0.20 * max(sun_dir.y, 0.12));

    // Refracted shallow riverbed solar caustics oriented to reconstructed 3D bed normal
    let refract_offset = normal.xz * (0.18 * (1.0 - depth_factor * 0.65));
    let caustic_val = water_caustics(p * (detail_freq * 0.62) - local_vel * (time * 0.16) - refract_offset, time);
    let bed_ndl = select(1.0, clamp(dot(bed_normal, sun_dir) * 1.25, 0.20, 1.0), has_bed_depth);
    let trans_luma = clamp(dot(trans_rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
    let veil_clear = 1.0 / (1.0 + tripton_conc * 0.14);
    let caustic_mask = trans_luma * (1.0 - depth_factor * 0.80) * profile.caustic_clarity * veil_clear * bed_ndl * clamp(sun_dir.y * 1.4, 0.12, 1.0);
    let caustics = vec3<f32>(0.96, 0.93, 0.76) * (caustic_val * caustic_mask * 0.32 * bed_ao);

    var base_tint = water_body * (0.93 + ripple_energy * 0.14) + subsurface + caustics;

    // WP-SOTA-16 Underwater Screen-Space Refraction (5/14 WebGL2 TUs; clamped integer depth load).
    // Guard against 1x1 fallback dummy textures even if viewport.w carries shoreline metadata.
    let refract_dims = textureDimensions(water_opaque_copy, 0);
    let depth_dims_check = textureDimensions(water_scene_depth, 0);
    if (water.viewport.w > 0.5 && refract_dims.x > 1u && refract_dims.y > 1u && depth_dims_check.x > 1u && depth_dims_check.y > 1u) {
        let vp_w = max(water.viewport.x, 1.0);
        let vp_h = max(water.viewport.y, 1.0);
        let screen_uv = clamp(input.clip_position.xy / vec2<f32>(vp_w, vp_h), vec2<f32>(0.001), vec2<f32>(0.999));
        let ior_water = 1.333;
        let refract_amp = (1.0 - 1.0 / ior_water) * clamp(0.03 + 0.045 * (1.0 - depth_factor), 0.015, 0.075);
        let refr_uv = clamp(screen_uv + normal.xz * refract_amp, vec2<f32>(0.001), vec2<f32>(0.999));
        let depth_dims = vec2<i32>(depth_dims_check);
        let max_px = max(depth_dims - vec2<i32>(1), vec2<i32>(0));
        let refr_px = clamp(vec2<i32>(refr_uv * vec2<f32>(depth_dims)), vec2<i32>(0), max_px);
        let bg_depth = textureLoad(water_scene_depth, refr_px, 0).r;
        let rev_z_dot = camera.view_projection[0][2] * camera.view_projection[0][3]
            + camera.view_projection[1][2] * camera.view_projection[1][3]
            + camera.view_projection[2][2] * camera.view_projection[2][3];
        let bg_behind_water = select(
            bg_depth >= input.clip_position.z - 1.0e-4,
            bg_depth <= input.clip_position.z + 1.0e-4,
            rev_z_dot <= 0.5,
        );
        let safe_uv = select(screen_uv, refr_uv, bg_behind_water);
        let bed_refracted = max(textureSampleLevel(water_opaque_copy, water_refract_sampler, safe_uv, 0.0).rgb, vec3<f32>(0.0));
        let bed_trans = clamp(trans_rgb, vec3<f32>(0.0), vec3<f32>(1.0));
        base_tint = mix(base_tint, bed_refracted * bed_trans + inscatter_rgb * 0.65 + caustics, clamp(trans_luma * 0.85, 0.0, 0.85));
    }

    // WP-SOTA-16 Coupling 6: Cox-Munk (1954) capillary slope variance from CorrelatedWindField.
    let cm_wind_speed = length(atmosphere.wind_vel_gust.xyz);
    let cm_sigma2_along = 0.00316 * cm_wind_speed;
    let cm_sigma2_cross = 0.003 + 0.00192 * cm_wind_speed;
    let base_water_r = clamp(
        0.025 + ripple_energy * 0.14 + eff_aeration * 0.28 + (1.0 - dist_atten) * 0.10,
        0.02,
        0.75
    );
    let cm_r_iso = sqrt(base_water_r * base_water_r + cm_sigma2_along + cm_sigma2_cross);
    let water_roughness = select(base_water_r, clamp(cm_r_iso, 0.02, 0.85), cm_wind_speed > 1.0e-4);

    // Prefiltered cubemap IBL reflection along R = reflect(-V, N_water) modulated by wave roughness and Fresnel.
    let reflected_ray = reflect(-view_dir, normal);
    let refl_sample_dir = safe_norm3(
        vec3<f32>(reflected_ray.x, max(reflected_ray.y, -0.04), reflected_ray.z),
        vec3<f32>(0.0, 1.0, 0.0)
    );
    let ibl_refl = textureSampleLevel(
        ibl_specular_cube,
        ibl_sampler,
        refl_sample_dir,
        water_roughness * 4.0
    ).rgb;
    let horizon_fog_mix = select(
        0.0,
        (1.0 - smoothstep(0.0, 0.28, max(reflected_ray.y, 0.0))) * 0.25,
        atmosphere.height.w > 0.5
    );
    let reflected_tint = mix(ibl_refl, atmosphere.fog_color_density.rgb, horizon_fog_mix);
    // Cox-Munk wind-coupled capillary GGX sun-glint.
    let glint_h = safe_norm3(sun_dir + view_dir, normal);
    let glint_ndoth = max(dot(normal, glint_h), 0.0);
    let glint_ndotl = max(dot(normal, sun_dir), 0.0);
    let glint_a2 = max(water_roughness * water_roughness, 0.0004);
    let glint_d_den = glint_ndoth * glint_ndoth * (glint_a2 - 1.0) + 1.0;
    let glint_d = glint_a2 / max(3.14159265 * glint_d_den * glint_d_den, 1.0e-5);
    let glint_spec = vec3<f32>(1.0, 0.96, 0.88) * min(glint_d * glint_ndotl * 0.14 * (1.0 + 0.12 * cm_wind_speed), 8.0);
    let tier_refl_scale = select(0.88, 1.0, tier >= 0.5);
    var surface_rgb = mix(base_tint, reflected_tint, reflection_rgb * tier_refl_scale) + glint_spec * reflection_rgb;

    // Comprehensive physical foam: shoreline swash, obstacle bow/wake, dynamic entity wakes, cascades/plunge, lotic streaks, rapids boil, Jacobian whitecaps, surf bores, and eddy accumulation
    let shore_band = clamp(0.18 + profile.shoaling * 0.22 + eff_aeration * 0.08, 0.14, 0.45);
    let depth_shore_prox = select(0.0, 1.0 - smoothstep(0.0, 0.22, vertical_depth_m), has_bed_depth);
    let shore_prox = max(select(0.0, 1.0 - smoothstep(0.0, shore_band, shore_ratio), has_shore), depth_shore_prox * 0.85);

    let foam_uv = p_aniso * (detail_freq * 2.35) - local_vel * (time * 0.88);
    let foam_fbm = water_fbm(foam_uv);
    let bubble_uv = p * (detail_freq * 6.6) - local_vel * (time * 1.28) + vec2<f32>(foam_fbm * 1.35, -foam_fbm * 1.10);
    let bubbles = water_noise(bubble_uv);
    let foam_field = foam_fbm * 0.62 + bubbles * 0.38;

    let swash_wave = 0.5 + 0.5 * sin(shore_ratio * 26.0 - time * (2.1 + profile.shoaling * 1.4) + foam_fbm * 2.2);
    let shore_foam = smoothstep(0.48 - shore_prox * 0.20, 0.80 - shore_prox * 0.12, foam_field * (0.74 + swash_wave * 0.28)) * shore_prox * 0.68;
    let edge_froth = smoothstep(0.74, 0.99, shore_prox) * smoothstep(0.30, 0.68, bubbles) * 0.34;

    let jac_compress = clamp((0.88 - input.jacobian) * 2.4, 0.0, 1.0);
    let whitecaps = smoothstep(0.32, 0.78, jac_compress * 0.70 + foam_field * 0.48) * jac_compress * 0.85;

    let streak_noise = water_fbm(vec2<f32>(p_along * detail_freq * 0.65 - time * local_speed * 1.15, p_cross * detail_freq * 3.4));
    let flow_streaks = smoothstep(0.58 - eff_aeration * 0.22, 0.86 - eff_aeration * 0.16, streak_noise * 0.68 + bubbles * 0.32)
        * clamp((local_speed - 1.35) * 0.32, 0.0, 0.78);
    let rapids_boil = smoothstep(0.46, 0.80, foam_field * 0.65 + ripple_energy * 0.45)
        * clamp((eff_turb - 0.75) * 0.90, 0.0, 0.84);
    let cascade_spray = cascade_factor * smoothstep(0.24, 0.68, streak_noise * 0.65 + bubbles * 0.45) * 0.92;

    let breaker_zone = smoothstep(0.52, 0.20, shore_ratio) * smoothstep(0.02, 0.12, shore_ratio);
    let surf_bore = profile.shoaling * breaker_zone * smoothstep(0.36, 0.74, foam_field * 0.60 + ripple_energy * 0.55) * 0.92;

    let obstacle_foam = (obs_res.foam + cutout_foam) * smoothstep(0.22, 0.68, foam_field * 0.72 + 0.32) * 0.72;
    let entity_wake_foam = wake_res.foam * smoothstep(0.20, 0.64, bubbles * 0.6 + foam_fbm * 0.5);

    let foam_ctrl = water.quality.z * max(water.quality.w, 0.45);
    let raw_foam = shore_foam + edge_froth + whitecaps + flow_streaks + rapids_boil + surf_bore + cascade_spray + plunge_foam + rain_res.z
        + smoothstep(0.80, 0.97, ripple_energy * 0.65 + foam_fbm * 0.45) * 0.12;
    let foam = clamp(raw_foam * foam_ctrl + obstacle_foam + entity_wake_foam, 0.0, 0.78);
    let foam_tint = mix(vec3<f32>(0.80, 0.84, 0.82), vec3<f32>(0.86, 0.89, 0.91), profile.pelagic_mix);

    // Cryospheric shoreline & eddy border ice / frazil slush
    let ice_cover = clamp(aqua_env.surface_films.w, 0.0, 1.0);
    var ice_mask = 0.0;
    if (ice_cover > 0.005) {
        let low_shear = clamp(1.0 - local_speed * 0.38, 0.0, 1.0) * (1.0 - cascade_factor);
        let ice_crystal = water_fbm(p * (detail_freq * 3.8) + vec2<f32>(4.2, -3.1));
        let border_grow = mix(0.25, 1.0, shore_prox) * low_shear;
        ice_mask = smoothstep(1.02 - ice_cover * 0.95, 1.14 - ice_cover * 0.85, border_grow * 0.72 + ice_crystal * 0.45);
    }
    let ice_tint = vec3<f32>(0.80, 0.89, 0.94) * (0.85 + 0.15 * ripple_energy);

    // Night / shear-triggered 475 nm dinoflagellate bioluminescence
    var biolum_rgb = vec3<f32>(0.0);
    if (aqua_env.surface_films.z > 0.005) {
        let night_factor = clamp(1.0 - sun_dir.y * 1.6, 0.18, 1.0);
        let shear_trigger = clamp(foam * 0.85 + obs_res.foam + wake_res.foam + cascade_factor * 0.7, 0.0, 1.2);
        let biolum_wyman = cie_xyz_to_linear_srgb(wyman_cie1931_xyz(475.0));
        biolum_rgb = biolum_wyman * (aqua_env.surface_films.z * night_factor * shear_trigger * 0.65);
    }

    // Dual-lobe solar glint damped over foam and rough border ice
    let half_vector = safe_norm3(sun_dir + view_dir, vec3<f32>(0.0, 1.0, 0.0));
    let n_dot_h = clamp(dot(normal, half_vector), 0.0, 1.0);
    let glint_ctrl = max(water.quality.y, 0.22) * (1.0 - ice_mask * 0.65);
    let sharp_exp = mix(72.0, 196.0, dist_atten);
    let glint_damp = (1.0 - foam * 0.80) * (1.0 - shore_prox * 0.45);
    let spec_sharp = pow(max(n_dot_h, 0.0), sharp_exp) * glint_ctrl * (1.05 * glint_damp);
    let spec_broad = pow(max(n_dot_h, 0.0), 26.0) * glint_ctrl * (0.16 * (1.0 - foam * 0.62) * (1.0 - shore_prox * 0.30));
    let glint_color = vec3<f32>(1.0, 0.95, 0.82) * spec_sharp + vec3<f32>(0.96, 0.89, 0.74) * spec_broad;

    surface_rgb = mix(surface_rgb, foam_tint, foam);
    surface_rgb = mix(surface_rgb, ice_tint, ice_mask) + glint_color + biolum_rgb;

    // Multi-band EMF Observer Standpoint Lenses (0=Photopic, 1=RF/Microwave, 2=Thermal LWIR, 3=UV Fluorescence)
    let epistemic_gain = select(1.0, clamp(observer.epistemic_q, 0.35, 1.0), observer.standpoint_class == 3u);
    if (emf_band == 1u) {
        // Band 1 (RF / Microwave): high seawater permittivity (epsilon_r ~ 80) + Bragg capillary radar backscatter
        let bragg = clamp(length(total_grad_xz) * 6.5 + foam * 0.75, 0.0, 1.0);
        let rf_skin = clamp(0.65 + 0.30 * (1.0 - n_dot_v) + salinity_psu * 0.004, 0.0, 1.0);
        surface_rgb = vec3<f32>(mix(0.28, 1.0, bragg) * rf_skin, mix(0.03, 0.54, bragg * bragg), mix(0.06, 0.12, rf_skin));
    } else if (emf_band == 2u) {
        // Band 2 (Thermal LWIR 8-14 um): water emissivity ~0.96 at nadir, cool upwelling rock/pier wakes vs warm calm eddies
        let ir_emissivity = mix(0.72, 0.985, pow(n_dot_v, 0.45));
        let local_temp = temp_c - (obs_res.upwelling_cool + cutout_cool + cascade_factor * 0.8) * 3.5 - ice_mask * 8.0 + calm_eddy_mask * 1.6;
        let t_norm = clamp((local_temp + 2.0) / 34.0, 0.0, 1.0) * ir_emissivity;
        let ir_r = clamp(t_norm * 1.6, 0.0, 1.0);
        let ir_g = clamp((t_norm - 0.35) * 1.55, 0.0, 1.0);
        let ir_b = clamp(sin(t_norm * WATER_PI) * 0.75 + max(0.0, (t_norm - 0.75) * 4.0), 0.0, 1.0);
        surface_rgb = vec3<f32>(ir_r, ir_g, ir_b);
    } else if (emf_band == 3u) {
        // Band 3 (Ultraviolet / Solar-Excited Fluorescence): CDOM humic 450 nm cyan-blue + Chlorophyll-a 685 nm red emission
        let uv_excite = clamp(sun_dir.y * 1.2 + 0.25, 0.15, 1.0) * (1.0 - reflection_scalar * 0.6);
        let cdom_fluor = cie_xyz_to_linear_srgb(wyman_cie1931_xyz(452.0)) * clamp(cdom_conc * 0.08, 0.0, 1.2) * uv_excite;
        let chl_fluor = cie_xyz_to_linear_srgb(wyman_cie1931_xyz(685.0)) * clamp(chl_conc * 0.35, 0.0, 1.2) * uv_excite;
        surface_rgb = cdom_fluor + chl_fluor + vec3<f32>(0.12, 0.04, 0.28) * reflection_scalar + biolum_rgb;
    }
    surface_rgb = surface_rgb * epistemic_gain;

    // Environmental AtmosphereUniform height & distance extinction fog
    if (atmosphere.height.w > 0.5 && atmosphere.fog_color_density.w > 0.00001) {
        let h_rel = max(input.world_position.y - atmosphere.height.x, 0.0);
        let h_atten = exp(-h_rel * max(atmosphere.height.y, 0.0));
        let fog_amount = clamp((1.0 - exp(-view_dist * atmosphere.fog_color_density.w * h_atten)) * atmosphere.height.z, 0.0, 0.95);
        surface_rgb = mix(surface_rgb, atmosphere.fog_color_density.rgb, fog_amount);
    }

    // Contact meniscus feather (scene-depth sub-cm feather when bed geometry is present, else shore_ratio feather)
    let meniscus_scale = max(aqua_dyn.channel_params.w, 0.15);
    let shore_meniscus = select(1.0, mix(0.38, 1.0, smoothstep(0.0, 0.08 * meniscus_scale, shore_ratio)), has_shore);
    let bed_meniscus = select(1.0, smoothstep(0.0, 0.035 * meniscus_scale, vertical_depth_m + foam * 0.04), has_bed_depth);
    let meniscus_feather = min(shore_meniscus, mix(1.0, bed_meniscus, 0.82));

    let alpha_scale = mix(authored_alpha, 1.0, 0.52) * alpha_gate;
    let turbidity_veil_alpha = clamp(tripton_conc * 0.015, 0.0, 0.38);
    let base_opacity = mix(
        0.24,
        0.84,
        clamp(depth_factor + eff_aeration * 0.35 + turbidity_veil_alpha + profile.pelagic_mix * 0.12 + ice_mask * 0.55, 0.0, 1.0),
    ) * meniscus_feather;
    let glint_alpha = clamp(spec_sharp * 0.20, 0.0, 0.14);
    let final_alpha = clamp(
        (base_opacity + reflection_scalar * 0.24 + foam * 0.30 + ice_mask * 0.35 + glint_alpha) * alpha_scale,
        0.0,
        0.94,
    );
    let water_lin = max(surface_rgb, vec3<f32>(0.0));
    let water_knee = vec3<f32>(0.72);
    let water_headroom = vec3<f32>(0.14);
    let water_excess = max(water_lin - water_knee, vec3<f32>(0.0));
    let water_sdr = min(water_lin, water_knee) + water_headroom * (vec3<f32>(1.0) - water_headroom / (water_excess + water_headroom));
    let water_c = clamp(water_sdr, vec3<f32>(0.0), vec3<f32>(1.0));
    let water_srgb = select(
        fma(pow(water_c, vec3<f32>(1.0 / 2.4)), vec3<f32>(1.055), vec3<f32>(-0.055)),
        water_c * 12.92,
        water_c <= vec3<f32>(0.0031308)
    );
    let out_rgb = select(water_c, water_srgb, u_encode_srgb != 0u);
    return vec4<f32>(out_rgb, final_alpha);
}
