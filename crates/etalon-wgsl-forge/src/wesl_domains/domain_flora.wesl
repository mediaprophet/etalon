import etalon::std::containers::{EmfEcologicalFlux16};
import etalon::std::math::{ETALON_TAU};

const VOGEL_GOLDEN_ANGLE_RAD: f32 = 2.39996323;

// FLO-01..04: 4-Order Hierarchical Vogel Phyllotaxis & Anelastic Wind Sway Displacement
fn flo02_hierarchical_wind_sway(
    pos_local_m: vec3<f32>,
    branch_order: u32,
    phyllotaxis_idx: u32,
    wind_vel_ms: vec2<f32>,
    time_s: f32,
    stiffness_young_gpa: f32
) -> vec3<f32> {
    let speed = length(wind_vel_ms);
    let dir = wind_vel_ms / max(speed, 1.0e-4);
    let phase_seed = f32(phyllotaxis_idx) * VOGEL_GOLDEN_ANGLE_RAD;
    let h = max(pos_local_m.y, 0.0);
    let flex = 1.0 / max(stiffness_young_gpa, 0.5);
    let trunk_bend = 0.012 * flex * speed * speed * h * h * (0.85 + 0.15 * sin(time_s * 1.4 + phase_seed * 0.1));
    let b1_osc = select(0.0, 0.025 * flex * speed * sin(time_s * 3.8 + phase_seed), branch_order >= 1u);
    let leaf_flutter = select(0.0, 0.008 * speed * sin(ETALON_TAU * 2.6 * time_s + phase_seed * 3.0), branch_order >= 3u);
    let horiz = dir * (trunk_bend + b1_osc) + vec2<f32>(-dir.y, dir.x) * leaf_flutter;
    return pos_local_m + vec3<f32>(horiz.x, -0.22 * abs(trunk_bend) * clamp(h, 0.0, 1.0), horiz.y);
}

// FLO-05: Sink 1 Coupled Farquhar-von Caemmerer-Berry (FvCB) C3 Foliar Net Assimilation Rate (umol CO2 / m^2 / s)
fn flo05_farquhar_photosynthesis_rate(
    sink1_flux: EmfEcologicalFlux16,
    leaf_temp_k: f32,
    ci_pa: f32,
    vcmax25: f32,
    jmax25: f32
) -> vec2<f32> {
    let ppfd = max(sink1_flux.uv_par_nir_lwir_wm2.y, 0.0) * 4.57;
    let dt_c = clamp(leaf_temp_k - 298.15, -25.0, 25.0);
    let temp_gain = exp(0.062 * dt_c) / (1.0 + exp(0.22 * (dt_c - 13.0)));
    let vcmax = max(vcmax25, 5.0) * temp_gain;
    let jmax = max(jmax25, 10.0) * temp_gain;
    let gamma_star_pa = 4.275 * exp(0.045 * dt_c);
    let km_pa = 40.49 * exp(0.058 * dt_c);
    let ci_eff = max(ci_pa, gamma_star_pa);
    let a_c = vcmax * (ci_eff - gamma_star_pa) / max(ci_eff + km_pa, 1.0);
    let j_e = (0.38 * ppfd * jmax) / sqrt(max(0.1444 * ppfd * ppfd + jmax * jmax, 1.0));
    let a_j = (j_e * 0.25) * (ci_eff - gamma_star_pa) / max(ci_eff + 2.0 * gamma_star_pa, 1.0);
    let r_dark = 0.015 * vcmax;
    let a_net = min(a_c, a_j) - r_dark;
    let g_stomata = max(0.01 + 9.0 * max(a_net, 0.0) / 380.0, 0.01);
    return vec2<f32>(a_net, g_stomata);
}

// FLO-08: Sink 1 Coupled Clumped Canopy Radiative Transfer (Nilson-Ross Beer-Lambert sub-canopy flux attenuation)
fn flo08_canopy_sublayer_flux(
    top_of_canopy_flux: EmfEcologicalFlux16,
    cumulative_lai: f32,
    clumping_omega: f32,
    cos_solar_zenith: f32
) -> EmfEcologicalFlux16 {
    let path_lai = max(cumulative_lai, 0.0) * clamp(clumping_omega, 0.3, 1.0) / max(cos_solar_zenith, 0.08);
    let k_ext = vec4<f32>(0.92, 0.72, 0.18, 0.55);
    var sub: EmfEcologicalFlux16;
    sub.uv_par_nir_lwir_wm2 = max(top_of_canopy_flux.uv_par_nir_lwir_wm2, vec4<f32>(0.0)) * exp(-k_ext * path_lai);
    return sub;
}

// FLO-20..22: PROSPECT-D Biophysical Foliar 4-Lane .emf Reflectance & Transmittance (R + T <= 1)
fn flo20_prospect_leaf_refl_trans4(
    lambdas_nm: vec4<f32>,
    chl_ug_cm2: f32,
    ewt_cm: f32,
    lma_g_cm2: f32,
    mesophyll_n: f32
) -> array<vec4<f32>, 2> {
    let chl_blue = exp(-0.5 * pow((lambdas_nm - vec4<f32>(445.0)) * 0.028, vec4<f32>(2.0)));
    let chl_red = exp(-0.5 * pow((lambdas_nm - vec4<f32>(672.0)) * 0.042, vec4<f32>(2.0)));
    let swir_h2o = exp(-0.5 * pow((lambdas_nm - vec4<f32>(1450.0)) * 0.006, vec4<f32>(2.0))) +
                   exp(-0.5 * pow((lambdas_nm - vec4<f32>(1610.0)) * 0.005, vec4<f32>(2.0))) * 0.65;
    let k_abs = max(chl_ug_cm2, 0.0) * 0.022 * (chl_blue + chl_red)
              + max(ewt_cm, 0.0) * 28.0 * swir_h2o
              + max(lma_g_cm2, 0.0) * 6.5;
    let n_layers = clamp(mesophyll_n, 1.0, 3.0);
    let tau_layer = exp(-clamp(k_abs / n_layers, vec4<f32>(0.002), vec4<f32>(12.0)));
    let r_int = 0.085 * n_layers / (1.0 + 0.085 * (n_layers - 1.0));
    let refl = clamp(vec4<f32>(r_int) * (vec4<f32>(1.0) + tau_layer * tau_layer * 0.82), vec4<f32>(0.01), vec4<f32>(0.52));
    let trans = clamp((vec4<f32>(1.0) - refl) * tau_layer * 0.96, vec4<f32>(0.0), vec4<f32>(0.98) - refl);
    return array<vec4<f32>, 2>(refl, trans);
}

// FLO-25: Seamless CDAG Meshlet -> SURF Gaussian Surfel -> IMPO v2 Octahedral Impostor Cross-Fade Weights
fn flo25_canopy_lod_crossfade_weights(screen_px: f32) -> vec3<f32> {
    let w_cdag = smoothstep(72.0, 108.0, screen_px);
    let w_impo = 1.0 - smoothstep(18.0, 36.0, screen_px);
    let w_surf = max(1.0 - w_cdag - w_impo, 0.0);
    return vec3<f32>(w_cdag, w_surf, w_impo);
}
