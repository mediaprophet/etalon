// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//
// WP-SOTA-12B Closed-Loop `.emf` <-> `.m64` Radiative-Thermal Energy Conservation Compute Kernel.
// Uses ping-pong `matter_in`/`wave_in` -> `matter_out`/`wave_out` buffers for race-free symmetric
// Fourier conduction, Kirchhoff/Stefan-Boltzmann LWIR radiative exchange, profile-driven Planck
// spectral emission, optical refractive index preservation, and dimensionally consistent Stokes S0.

struct Matter64Record {
    mass_density: f32,
    youngs_modulus: f32,
    shear_modulus: f32,
    poisson_ratio: f32,
    moisture_turgor_ratio: f32,
    thermal_capacity: f32,
    thermal_conductivity: f32,
    yield_strength: f32,
    biochemical_marker_id: u32,
    dielectric_permittivity: f32,
    acoustic_velocity_shear: f32,
    acoustic_velocity_bulk: f32,
    damping_loss_factor: f32,
    porosity: f32,
    temperature_k: f32,
    thermal_emissivity_lwir: f32,
};

struct EmfWaveState {
    spectral_radiance_lo: vec4<f32>,
    spectral_radiance_hi: vec4<f32>,
    polarization_stokes: vec4<f32>,
    phase_coherence: f32,
    scattering_albedo: f32,
    extinction_coeff: f32,
    refractive_index_real: f32,
    absorbed_power_w_m2: f32,
    solar_band_absorptance: f32,
    thermal_lwir_emissivity: f32,
    waveband_profile_id: u32,
};

struct SpectralOpticalBands {
    rho_lo: vec4<f32>,
    rho_hi: vec4<f32>,
    tau_lo: vec4<f32>,
    tau_hi: vec4<f32>,
    alpha_lo: vec4<f32>,
    alpha_hi: vec4<f32>,
};

struct ThermalNodeTopology {
    thickness_m: f32,
    area_m2: f32,
    volume_m3: f32,
    cos_solar_incidence: f32,
    h_conv_w_m2_k: f32,
    h_internal_w_m2_k: f32,
    coupled_node_index: u32,
    flags: u32,
    coupling_area_m2: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

struct ThermalEnvUniform {
    incident_irradiance_lo: vec4<f32>,
    incident_irradiance_hi: vec4<f32>,
    ambient_temp_k: f32,
    sky_temp_k: f32,
    dt_s: f32,
    node_count: u32,
    waveband_profile_id: u32,
    pad0: u32, // bit 0: wind convection h_c(u), bit 1: Magnus/Jarvis latent evap LE
    pad1: u32,
    pad2: u32,
    thermal_band_params: vec4<f32>,
    wind_and_humidity: vec4<f32>, // x: wind_speed_m_s, y: relative_humidity [0,1], z: plume_height_m, w: h_min
    evap_params: vec4<f32>,       // x: r_a0, y: k_u, z: stomatal_r_s, w: moisture_evap_scale
};

@group(0) @binding(0) var<uniform> env: ThermalEnvUniform;
@group(0) @binding(1) var<storage, read> matter_in: array<Matter64Record>;
@group(0) @binding(2) var<storage, read_write> matter_out: array<Matter64Record>;
@group(0) @binding(3) var<storage, read> optical_in: array<SpectralOpticalBands>;
@group(0) @binding(4) var<storage, read> topology_in: array<ThermalNodeTopology>;
@group(0) @binding(5) var<storage, read> wave_in: array<EmfWaveState>;
@group(0) @binding(6) var<storage, read_write> wave_out: array<EmfWaveState>;

const PI: f32 = 3.14159265359;
const STEFAN_BOLTZMANN: f32 = 5.6703744e-8;
const PLANCK_C1: f32 = 1.191043e8;
const PLANCK_C2: f32 = 14387.769;
const FLAG_EXPOSED_SURFACE: u32 = 1u;
const FLAG_COUPLED_NEIGHBOR: u32 = 2u;
const ENV_FLAG_WIND_CONVECTION: u32 = 1u;
const ENV_FLAG_LATENT_EVAP: u32 = 2u;

fn pow4_f32(x: f32) -> f32 {
    let x2 = x * x;
    return x2 * x2;
}

fn magnus_es_pa(temp_k: f32) -> f32 {
    let tc = clamp(temp_k, 150.0, 400.0) - 273.15;
    return 610.78 * exp((17.27 * tc) / max(tc + 237.3, 1.0));
}

fn wind_convective_h(t_s: f32, t_a: f32, wind_speed: f32, h_min: f32) -> f32 {
    let dt_abs = abs(t_s - t_a);
    let h_nat = select(0.0, 1.31 * pow(max(dt_abs, 1.0e-8), 0.33333334), dt_abs > 1.0e-8);
    let h_forced = 5.7 + 3.8 * max(wind_speed, 0.0);
    let h_floor = clamp(h_min, 0.0, 250.0);
    return clamp(max(h_floor, sqrt(h_nat * h_nat + h_forced * h_forced)), 0.0, 250.0);
}

fn planck_band_radiance(wavelength_um: f32, temp_k: f32) -> f32 {
    let lam = max(wavelength_um, 0.05);
    let t = max(temp_k, 1.0);
    let exponent = min(PLANCK_C2 / (lam * t), 80.0);
    let denom = exp(exponent) - 1.0;
    if (denom <= 1.0e-12) {
        return 0.0;
    }
    let lam2 = lam * lam;
    let lam5 = lam2 * lam2 * lam;
    return PLANCK_C1 / (lam5 * denom);
}

@compute @workgroup_size(64, 1, 1)
fn cs_thermal_emf_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= env.node_count) {
        return;
    }

    let m = matter_in[idx];
    let opt = optical_in[idx];
    let topo = topology_in[idx];
    let w_prev = wave_in[idx];
    let exposed = (topo.flags & FLAG_EXPOSED_SURFACE) != 0u;
    let coupled = (topo.flags & FLAG_COUPLED_NEIGHBOR) != 0u && topo.coupled_node_index < env.node_count;

    let cos_t = select(0.0, clamp(topo.cos_solar_incidence, 0.0, 1.0), exposed);
    let inc_lo = max(env.incident_irradiance_lo, vec4<f32>(0.0));
    let inc_hi = max(env.incident_irradiance_hi, vec4<f32>(0.0));
    let inc_lo_cos = inc_lo * cos_t;
    let inc_hi_cos = inc_hi * cos_t;

    // 8-band conservation partition: reflected + transmitted + absorbed = total incident flux.
    let refl_lo = opt.rho_lo * inc_lo_cos;
    let refl_hi = opt.rho_hi * inc_hi_cos;
    let p_refl_total = dot(refl_lo, vec4<f32>(1.0)) + dot(refl_hi, vec4<f32>(1.0));
    let p_trans_total = dot(opt.tau_lo, inc_lo_cos) + dot(opt.tau_hi, inc_hi_cos);
    let p_abs = dot(opt.alpha_lo, inc_lo_cos) + dot(opt.alpha_hi, inc_hi_cos);
    let _conserved_sum = p_refl_total + p_trans_total + p_abs;

    let inc_solar_hi = inc_hi.xy;
    let e_solar_sum = dot(inc_lo, vec4<f32>(1.0)) + inc_solar_hi.x + inc_solar_hi.y;
    let alpha_solar = select(
        0.0,
        (dot(opt.alpha_lo, inc_lo) + dot(opt.alpha_hi.xy, inc_solar_hi)) / e_solar_sum,
        e_solar_sum > 1.0e-6
    );
    let rho_solar = select(
        0.0,
        (dot(opt.rho_lo, inc_lo) + dot(opt.rho_hi.xy, inc_solar_hi)) / e_solar_sum,
        e_solar_sum > 1.0e-6
    );

    let t_s = m.temperature_k;
    let eps_lwir = opt.alpha_hi.w;
    let t_sky4 = pow4_f32(max(env.sky_temp_k, 1.0));
    let t_s4 = pow4_f32(max(t_s, 1.0));

    let q_rad_net = select(
        0.0,
        p_abs + eps_lwir * STEFAN_BOLTZMANN * (t_sky4 - t_s4),
        exposed
    );
    let use_wind_h = (env.pad0 & ENV_FLAG_WIND_CONVECTION) != 0u;
    let h_eff = select(
        max(topo.h_conv_w_m2_k, 0.0),
        wind_convective_h(t_s, env.ambient_temp_k, env.wind_and_humidity.x, env.wind_and_humidity.w),
        use_wind_h
    );
    let q_conv = select(
        0.0,
        -h_eff * (t_s - env.ambient_temp_k),
        exposed
    );
    var q_latent = 0.0;
    if (exposed && (env.pad0 & ENV_FLAG_LATENT_EVAP) != 0u && m.moisture_turgor_ratio > 1.0e-4) {
        let rh = clamp(env.wind_and_humidity.y, 0.0, 1.0);
        let vpd = max(magnus_es_pa(t_s) - rh * magnus_es_pa(env.ambient_temp_k), 0.0);
        let r_a = max(env.evap_params.x, 1.0e-4) / (1.0 + max(env.evap_params.y, 0.0) * max(env.wind_and_humidity.x, 0.0));
        let denom = max(r_a + max(env.evap_params.z, 0.0), 1.0e-4);
        let le_raw = ((1.225 * 1005.0 / 66.5) * vpd / denom) * clamp(m.moisture_turgor_ratio, 0.0, 1.0) * max(env.evap_params.w, 0.0);
        q_latent = -max(le_raw, 0.0);
    }
    var q_total_w = (q_rad_net + q_conv + q_latent) * max(topo.area_m2, 0.0);

    // Symmetric Fourier conduction between coupled node pair (reads previous-step matter_in).
    if (coupled) {
        let j = topo.coupled_node_index;
        let mj = matter_in[j];
        let tj = topology_in[j];
        let r_i = max(topo.thickness_m, 1.0e-6) / (2.0 * max(m.thermal_conductivity, 1.0e-5));
        let r_j = max(tj.thickness_m, 1.0e-6) / (2.0 * max(mj.thermal_conductivity, 1.0e-5));
        let h_int = max(topo.h_internal_w_m2_k, 1.0e-4);
        let u_eff = 1.0 / (r_i + r_j + 1.0 / h_int);
        let a_int = max(topo.coupling_area_m2, 0.0);
        q_total_w += u_eff * a_int * (mj.temperature_k - t_s);
    }

    let thermal_mass_j_k = max(
        max(m.mass_density, 1.0e-4) * max(topo.volume_m3, 1.0e-9) * max(m.thermal_capacity, 1.0),
        1.0e-6
    );
    let t_next = clamp(t_s + (q_total_w * env.dt_s) / thermal_mass_j_k, 50.0, 6000.0);

    var m_out = m;
    m_out.temperature_k = t_next;
    matter_out[idx] = m_out;

    // Kirchhoff-weighted Planck emission at active WavebandProfile center wavelengths [6, 7].
    let lam6 = env.thermal_band_params.x;
    let dlam6 = env.thermal_band_params.y;
    let lam7 = env.thermal_band_params.z;
    let dlam7 = env.thermal_band_params.w;
    let mwir_rad = planck_band_radiance(lam6, t_next) * opt.alpha_hi.z;
    let lwir_rad = planck_band_radiance(lam7, t_next) * eps_lwir;
    let spec_hi = vec4<f32>(refl_hi.x, refl_hi.y, mwir_rad, lwir_rad);

    // Dimensionally consistent Stokes S0 [W/m^2]: total reflected flux + hemispherical thermal exitance.
    let thermal_exitance_w_m2 = PI * (dlam6 * mwir_rad + dlam7 * lwir_rad);
    let s0_w_m2 = p_refl_total + thermal_exitance_w_m2;

    var w_out: EmfWaveState;
    w_out.spectral_radiance_lo = refl_lo;
    w_out.spectral_radiance_hi = spec_hi;
    w_out.polarization_stokes = vec4<f32>(s0_w_m2, 0.0, 0.0, 0.0);
    w_out.phase_coherence = w_prev.phase_coherence;
    w_out.scattering_albedo = rho_solar;
    w_out.extinction_coeff = w_prev.extinction_coeff;
    w_out.refractive_index_real = w_prev.refractive_index_real;
    w_out.absorbed_power_w_m2 = p_abs;
    w_out.solar_band_absorptance = alpha_solar;
    w_out.thermal_lwir_emissivity = eps_lwir;
    w_out.waveband_profile_id = env.waveband_profile_id;
    wave_out[idx] = w_out;
}
