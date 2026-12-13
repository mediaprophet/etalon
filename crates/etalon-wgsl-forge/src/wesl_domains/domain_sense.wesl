import etalon::anvil::overrides::{EMF_OUTPUT_SINK_MODE, SANCTUARY_VIS_ONLY_GATE};
import etalon::std::math::{ETALON_PI, ETALON_TAU};
import etalon::std::color::{oklab_mix_linear};

// SEN-01..03: Dual-Band Topo-Bathymetric LiDAR (905 nm NIR + 532 nm Green) Full-Waveform Return
fn sen01_dual_band_lidar_return(
    range_m: f32,
    water_depth_m: f32,
    turbidity_kd: f32,
    bed_reflectance_532: f32
) -> vec2<f32> {
    let r2 = max(range_m * range_m, 1.0);
    let nir_surface_echo = 0.045 / r2;
    let two_way_atten = exp(-2.0 * max(turbidity_kd, 0.02) * max(water_depth_m, 0.0));
    let green_bathy_echo = (clamp(bed_reflectance_532, 0.01, 0.95) * two_way_atten) / max((range_m + 1.333 * water_depth_m) * (range_m + 1.333 * water_depth_m), 1.0);
    return vec2<f32>(nir_surface_echo, green_bathy_echo);
}

// SEN-02: Synthetic Aperture Radar (SAR / InSAR) Interferometric Deformation Fringe Phase [-PI, PI]
fn sen02_insar_deformation_phase(los_displacement_mm: f32, radar_wavelength_mm: f32) -> f32 {
    let cycles = (2.0 * los_displacement_mm) / max(radar_wavelength_mm, 1.0);
    return (fract(cycles + 0.5) - 0.5) * ETALON_TAU;
}

// SEN-04: Sink 2 Gated Hyperspectral Linear Endmember Unmixing (EnMAP / AVIRIS 4-band projection)
// Zeroed automatically unless Sink 2 (EMF_OUTPUT_SINK_MODE == 2u) offline scientific export is explicitly authorized.
fn sen04_sink2_hyperspectral_unmix4(
    measured_refl4: vec4<f32>,
    endmember_veg4: vec4<f32>,
    endmember_soil4: vec4<f32>,
    endmember_water4: vec4<f32>
) -> vec4<f32> {
    let s_veg = max(dot(measured_refl4, endmember_veg4) / max(dot(endmember_veg4, endmember_veg4), 1.0e-4), 0.0);
    let s_soil = max(dot(measured_refl4, endmember_soil4) / max(dot(endmember_soil4, endmember_soil4), 1.0e-4), 0.0);
    let s_wat = max(dot(measured_refl4, endmember_water4) / max(dot(endmember_water4, endmember_water4), 1.0e-4), 0.0);
    let sum_abc = max(s_veg + s_soil + s_wat, 1.0e-5);
    let abundances = vec3<f32>(s_veg, s_soil, s_wat) / sum_abc;
    let recon = endmember_veg4 * abundances.x + endmember_soil4 * abundances.y + endmember_water4 * abundances.z;
    let rmse = sqrt(dot(measured_refl4 - recon, measured_refl4 - recon) * 0.25);
    let authorized = EMF_OUTPUT_SINK_MODE == 2u;
    return select(vec4<f32>(0.0), vec4<f32>(abundances, rmse), authorized);
}

// SEN-05: Event-Based Neuromorphic Dynamic Vision Sensor (DVS) Log-Luminance Polarity Event (-1, 0, +1)
fn sen05_dvs_log_luminance_event(curr_luma: f32, ref_luma: f32, contrast_thresh_c: f32) -> f32 {
    let dl = log(max(curr_luma, 1.0e-4)) - log(max(ref_luma, 1.0e-4));
    let c = max(contrast_thresh_c, 0.05);
    let pos_ev = step(c, dl);
    let neg_ev = step(c, -dl);
    return pos_ev - neg_ev;
}

// SEN-11: 40 kHz Ultrasonic Phased-Array Mid-Air Haptics Gor'kov Acoustic Radiation Potential (uJ)
fn sen11_gorkov_ultrasonic_potential(pressure_rms_pa: f32, velocity_rms_ms: f32, bead_radius_mm: f32) -> f32 {
    let r_m = max(bead_radius_mm, 0.1) * 0.001;
    let vol = (4.0 / 3.0) * ETALON_PI * r_m * r_m * r_m;
    let rho0 = 1.225;
    let c0 = 343.0;
    let term_p = (pressure_rms_pa * pressure_rms_pa) / (3.0 * rho0 * c0 * c0);
    let term_v = 0.5 * rho0 * (velocity_rms_ms * velocity_rms_ms);
    return 2.0 * ETALON_PI * r_m * r_m * r_m * (term_p - term_v) * 1.0e6 + vol * 0.0;
}

// SEN-12: Sphere::Selfhood Sanctuary Early-Z Spatial Veil (redacts restricted private or sacred cultural bounds)
fn sen12_sanctuary_spatial_veil(
    scene_linear_rgb: vec3<f32>,
    inside_restricted_volume: bool,
    has_local_custodian_grant: bool,
    screen_xy: vec2<f32>
) -> vec4<f32> {
    let must_veil = inside_restricted_volume && (SANCTUARY_VIS_ONLY_GATE || (!has_local_custodian_grant));
    let lattice = 0.5 + 0.5 * sin((screen_xy.x + screen_xy.y) * 0.35);
    let veil_rgb = mix(vec3<f32>(0.03, 0.05, 0.08), vec3<f32>(0.08, 0.16, 0.22), lattice * 0.4);
    let out_rgb = select(scene_linear_rgb, veil_rgb, must_veil);
    let veil_alpha = select(0.0, 1.0, must_veil);
    return vec4<f32>(out_rgb, veil_alpha);
}

// SEN-13: Epistemic Honesty Josang Subjective Logic (belief, disbelief, uncertainty; b + d + u == 1) & GUM Lens
fn sen13_epistemic_josang_gum_lens(
    base_linear_rgb: vec3<f32>,
    bdu: vec3<f32>,
    gum_sigma_norm: f32,
    screen_xy: vec2<f32>
) -> vec3<f32> {
    let sum_bdu = max(bdu.x + bdu.y + bdu.z, 1.0e-5);
    let norm_bdu = max(bdu, vec3<f32>(0.0)) / sum_bdu;
    let uncertainty = clamp(max(norm_bdu.z, gum_sigma_norm), 0.0, 1.0);
    let hatch = step(0.5, fract((screen_xy.x - screen_xy.y) * 0.0625));
    let epistemic_tint = oklab_mix_linear(vec3<f32>(0.08, 0.72, 0.52), vec3<f32>(0.86, 0.44, 0.10), uncertainty);
    return mix(base_linear_rgb, epistemic_tint * (0.55 + 0.45 * hatch), uncertainty * 0.65);
}

// SEN-14: Cross-Vendor Deterministic 64-Bit Fixed-Point Kulisch-Style Superaccumulator (Q32.32 signed two-word exact sum)
// Guarantees identical bit-exact results regardless of summation permutation order across Vulkan, Metal, DX12, and WebGL2.
fn sen14_kulisch_q32_32_add(acc_hi_lo: vec2<u32>, sample_q16_16_scaled: i32) -> vec2<u32> {
    let sign_ext = select(0u, 0xFFFFFFFFu, sample_q16_16_scaled < 0);
    let add_lo = u32(sample_q16_16_scaled);
    let new_lo = acc_hi_lo.y + add_lo;
    let carry = select(0u, 1u, new_lo < acc_hi_lo.y);
    let new_hi = acc_hi_lo.x + sign_ext + carry;
    return vec2<u32>(new_hi, new_lo);
}
