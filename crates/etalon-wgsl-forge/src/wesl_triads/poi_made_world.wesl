// Etalon WESL SOTA Three-Stage GPU Kernel Triad (`etalon::triads::poi_made_world`)
// WP-R6-01: 100% of POI-01..22 (Poiesis Made-World Engineering & Craft Materials:
// Anisotropic Machined Metals & Clearcoat Flake, Dispersive Borosilicate Glass,
// Jacquard Textiles & XPBD Seam Drape, Ceramic/Polymer Subsurface Composites,
// Concrete/Masonry/Timber Joinery, Retroreflective Signage, PCB/SiO2/OLED/E-Ink & UV Weathering,
// CAD SDFB Bijective Cutaway / Blueprint HLR / Exploded BOM, FEA Von Mises Stress,
// CFD Thermal Nusselt Flux, Architectural Daylight, Microgrid MPPT & Room Acoustics,
// Optical Anchor Opponent/Sauvola/TPS/PAD & Kirchhoff LWIR / TSDF Reconstruction)
// across Compute (@workgroup_size(64, 1, 1)), Fullscreen Triangle Vertex,
// and Unconditional fwidth Analytical AA + Oklab + AgX/ACES/PBR-Neutral + IGN Fragment.
//
// Standard: STD-ETALON-WESL-SOTA-2026-12-12
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

import etalon::anvil::overrides;
import etalon::std::containers::{
    M64ConstitutiveAtom,
    Emf64WaveAtom,
    Qac64AcousticAtom,
    EmfEcologicalFlux16
};
import etalon::std::{
    math,
    color,
    noise,
    pbr,
    sdf_aa,
    emf_core,
    emf_optics,
    emf_shifts,
    emf_observer
};
import etalon::domain::poiesis;

// 160-byte (10 x vec4) 16-byte-aligned uniform block (zero unpadded vec3 traps).
struct PoiMadeWorldTriadUniforms {
    // [viewport_width_px, viewport_height_px, frame_index, dither_gain]
    resolution_frame_dither: vec4<f32>,
    // [time_s, exposure_ev, oklab_contrast, oklab_chroma]
    time_exposure_grade: vec4<f32>,
    // [sun_dir_x, sun_dir_y, sun_dir_z, solar_irradiance_scale]
    light_dir_irradiance: vec4<f32>,
    // [cam_pos_x, cam_pos_y, cam_pos_z, fov_scale]
    cam_pos_fov: vec4<f32>,
    // [aniso_rough_t, aniso_rough_b, clearcoat_ior, glass_thickness_m]
    metal_coat_glass_params: vec4<f32>,
    // [sheen_roughness, ceramic_sss_amount, concrete_porosity, moisture01]
    textile_ceramic_timber_params: vec4<f32>,
    // [sio2_film_nm, oled_eink_drive01, uv_quantum_yield_k, weathering_dt_hours]
    pcb_display_weather_params: vec4<f32>,
    // [explode_t01, hatch_pitch_m, fea_stress_mpa, cfd_reynolds_re]
    cad_fea_cfd_params: vec4<f32>,
    // [pv_irradiance_wm2, room_rt60_sabine_alpha, acoustic_freq_hz, tsdf_trunc_m]
    microgrid_acoustic_tsdf_params: vec4<f32>,
    // [archetype_selector_0_22, lens_mode_0_7, tonemap_epistemic_mask, sanctuary_and_mode_flags]
    dispatch_flags: vec4<u32>,
};

struct PoiMadeWorldVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

// Pure vec4/scalar evaluation payload (zero vec3 alignment traps).
struct PoiMadeWorldEval {
    rad4: vec4<f32>,
    stokes_quv_dolp: vec4<f32>,
    cad_fea_cfd_wear4: vec4<f32>,     // [cad_sdf_cut, fea_von_mises_mpa, cfd_nusselt_flux, cavity_wear_mask]
    pcb_display_weather4: vec4<f32>,  // [sio2_irid_mean, oled_eink_luma, uv_damage_next, microgrid_soc_next]
    anchor_pad_tsdf4: vec4<f32>,      // [sauvola_bin, tps_rbf, pad_score, tsdf_fused]
    xpbd_bom_disp4: vec4<f32>,        // [xpbd_delta_x, xpbd_delta_y, xpbd_delta_z, bom_explode_offset_mag]
    acoustic_bands_pa: vec4<f32>,
    acoustic_vel_imp: vec4<f32>,
    acoustic_sh_foa: vec4<f32>,
    acoustic_doppler_haptic: vec4<f32>,
    eco_flux_wm2: vec4<f32>,
    sanctuary_redacted: u32,
};

@group(0) @binding(0) var<uniform> poi_u: PoiMadeWorldTriadUniforms;
@group(0) @binding(1) var<storage, read> poi_m64_atoms: array<M64ConstitutiveAtom>;
@group(0) @binding(2) var<storage, read> poi_incident_emf: array<Emf64WaveAtom>;
@group(0) @binding(3) var<storage, read_write> poi_out_emf: array<Emf64WaveAtom>;
@group(0) @binding(4) var<storage, read_write> poi_out_qac: array<Qac64AcousticAtom>;

// +1-padded 64-lane workgroup shared-memory tiles (64 + 1 = 65) eliminating shared bank conflicts.
// Strictly accessed ONLY inside @compute fn cs_poi_made_world_dispatch.
var<workgroup> wg_poi_rad4: array<vec4<f32>, 65>;
var<workgroup> wg_poi_quv_tsdf: array<vec4<f32>, 65>;
var<workgroup> wg_poi_xpbd_pos: array<vec4<f32>, 65>;
var<workgroup> wg_poi_qac_bands: array<vec4<f32>, 65>;
var<workgroup> wg_poi_qac_prev: array<f32, 65>;
var<workgroup> wg_poi_tag: array<u32, 65>;

// ============================================================================
// ANVIL_HW_PROFILE (H5..H0) Explicit Hardware-Tier Scaling
// ============================================================================

fn poi_mw_glass_daylight_steps() -> u32 {
    var steps: u32 = 2u;
    if (ANVIL_HW_PROFILE >= 5u) {
        steps = 24u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        steps = 18u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        steps = 12u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        steps = 8u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        steps = 4u;
    }
    let fidelity_scaled = select(steps, max(steps >> 1u, 1u), FIDELITY_TIER <= 1u);
    return clamp(min(fidelity_scaled, max(MAX_VOLUMETRIC_STEPS, 1u)), 1u, 32u);
}

fn poi_mw_xpbd_fdtd_sweeps() -> u32 {
    var sweeps: u32 = 1u;
    if (ANVIL_HW_PROFILE >= 5u) {
        sweeps = 8u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        sweeps = 6u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        sweeps = 4u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        sweeps = 2u;
    }
    return select(sweeps, max(sweeps >> 1u, 1u), FIDELITY_TIER == 0u);
}

fn poi_mw_noise_octaves() -> u32 {
    if (ANVIL_HW_PROFILE >= 5u) {
        return 5u;
    }
    if (ANVIL_HW_PROFILE == 4u) {
        return 4u;
    }
    if (ANVIL_HW_PROFILE >= 3u) {
        return 3u;
    }
    return 2u;
}

fn poi_mw_acoustic_partials() -> u32 {
    if (ANVIL_HW_PROFILE >= 4u) {
        return 6u;
    }
    if (ANVIL_HW_PROFILE >= 3u) {
        return 4u;
    }
    if (ANVIL_HW_PROFILE >= 1u) {
        return 2u;
    }
    return 1u;
}

// ============================================================================
// Pure Utility, Sanctuary Gate & Display Mastering Helpers
// ============================================================================

fn poi_mw_safe_atan2(y_val: f32, x_val: f32) -> f32 {
    let tiny_x = select(-1.0e-6, 1.0e-6, x_val >= 0.0);
    let safe_x = select(x_val, tiny_x, abs(x_val) < 1.0e-6);
    return atan2(y_val, safe_x);
}

// Zero-mean triangular-PDF Interleaved Gradient Noise (IGN) sample in [-1.0, 1.0].
fn poi_mw_ign_dither_triangle(pixel_xy: vec2<f32>, frame_idx: u32) -> f32 {
    let phase0 = f32(frame_idx & 63u);
    let phase1 = f32((frame_idx + 17u) & 63u);
    let n0 = ign_noise(pixel_xy, phase0);
    let n1 = ign_noise(pixel_xy + vec2<f32>(17.0, 31.0), phase1);
    return n0 + n1 - 1.0;
}

// Fail-closed Natural-Person Sanctuary predicate combining atom provenance and dispatch flags.
fn poi_mw_is_sanctuary_redacted(atom_epistemic_flags: u32) -> bool {
    let natural_person = ((atom_epistemic_flags & 3u) != 0u) || ((poi_u.dispatch_flags.w & 2u) != 0u);
    let local_grant = (poi_u.dispatch_flags.w & 4u) != 0u;
    return natural_person && (SANCTUARY_VIS_ONLY_GATE || (!local_grant));
}

// Branchless artistic display transform selector (0=AgX, 1=ACES Filmic, 2=PBR Neutral).
fn poi_mw_tonemap_curve(linear_rgb: vec3<f32>, curve_id: u32, exposure_ev: f32) -> vec3<f32> {
    let exposed = max(linear_rgb, vec3<f32>(0.0)) * exp2(clamp(exposure_ev, -10.0, 10.0));
    let agx = tonemap_agx_punchy(exposed);
    let aces = tonemap_aces_filmic_hill(exposed);
    let pbr_n = tonemap_pbr_neutral_branchless(exposed);
    let c01 = select(agx, aces, curve_id == 1u);
    return select(c01, pbr_n, curve_id == 2u);
}

// Analytical wood/joinery procedural spectral reflectance (ring grain + medullary rays + varnish).
fn poi_mw_timber_joinery_refl4(
    surf_pos: vec3<f32>,
    fiber_dir: vec3<f32>,
    moisture01: f32,
    lambdas_nm: vec4<f32>,
    octaves: u32
) -> vec4<f32> {
    let axial = dot(surf_pos, fiber_dir);
    let radial = length(surf_pos - fiber_dir * axial);
    let grain_warp = fbm2d(vec2<f32>(axial * 6.5, radial * 14.0), octaves);
    let ring_phase = fract((radial * 18.0 + grain_warp * 1.45));
    let early_late = smoothstep(0.18, 0.72, ring_phase);
    let heart_rgb = mix(vec3<f32>(0.58, 0.36, 0.18), vec3<f32>(0.24, 0.12, 0.05), early_late);
    let mortise_joint = smoothstep(0.012, 0.036, abs(fract(surf_pos.x * 2.5 + 0.5) - 0.5));
    let wood_rgb = heart_rgb * mix(0.62, 1.0, mortise_joint) * (1.0 - 0.22 * moisture01);
    let wl_u = clamp((lambdas_nm - vec4<f32>(430.0)) / vec4<f32>(250.0), vec4<f32>(0.0), vec4<f32>(1.0));
    let spec_tint = mix(vec4<f32>(wood_rgb.z), vec4<f32>(wood_rgb.x), wl_u);
    return clamp(mix(vec4<f32>(wood_rgb.y), spec_tint, 0.65), vec4<f32>(0.03), vec4<f32>(0.92));
}

// OLED electroluminescent & electrophoretic E-Ink subpixel spectral response.
fn poi_mw_oled_eink_emission4(
    uv_coord: vec2<f32>,
    lambdas_nm: vec4<f32>,
    drive01: f32,
    time_s: f32
) -> vec4<f32> {
    let sub_x = fract(uv_coord.x * 96.0);
    let w_r = smoothstep(0.0, 0.16, sub_x) * (1.0 - smoothstep(0.24, 0.36, sub_x));
    let w_g = smoothstep(0.32, 0.48, sub_x) * (1.0 - smoothstep(0.56, 0.68, sub_x));
    let w_b = smoothstep(0.64, 0.80, sub_x) * (1.0 - smoothstep(0.88, 0.99, sub_x));

    let dl_r = (lambdas_nm - vec4<f32>(622.0)) / vec4<f32>(22.0);
    let dl_g = (lambdas_nm - vec4<f32>(532.0)) / vec4<f32>(24.0);
    let dl_b = (lambdas_nm - vec4<f32>(458.0)) / vec4<f32>(20.0);

    let oled_r = exp(-0.5 * (dl_r * dl_r)) * w_r;
    let oled_g = exp(-0.5 * (dl_g * dl_g)) * w_g;
    let oled_b = exp(-0.5 * (dl_b * dl_b)) * w_b;

    let pulse = 0.65 + 0.35 * sin(time_s * 1.4 + uv_coord.y * 8.0);
    let oled4 = (oled_r * 1.35 + oled_g * 1.15 + oled_b * 1.45) * drive01 * pulse;
    // Electrophoretic TiO2 / carbon-black E-Ink bistable contrast contribution
    let eink_cell = step(0.5, fract(uv_coord.x * 24.0 + uv_coord.y * 12.0));
    let eink4 = vec4<f32>(mix(0.06, 0.84, eink_cell)) * (1.0 - 0.55 * drive01);
    return oled4 + eink4 * 0.25;
}

// ============================================================================
// Pure Stage-Agnostic Evaluator Covering ALL 22 Archetypes POI-01..22
// Strictly derivative-free (zero fwidth/dpdx/dpdy) so both @compute and @fragment invoke it.
// ============================================================================

fn poi_mw_evaluate_core(
    surf_pos: vec3<f32>,
    n_world: vec3<f32>,
    tangent_world: vec3<f32>,
    v_world: vec3<f32>,
    l_world: vec3<f32>,
    uv_coord: vec2<f32>,
    lambdas_nm: vec4<f32>,
    atom: M64ConstitutiveAtom,
    inc_wave: Emf64WaveAtom,
    has_atom: bool,
    has_wave: bool,
    archetype_sel: u32,
    flake_cell: vec2<f32>
) -> PoiMadeWorldEval {
    let n = safe_normalize3(n_world, vec3<f32>(0.0, 0.0, 1.0));
    let t_raw = safe_normalize3(tangent_world - n * dot(tangent_world, n), vec3<f32>(1.0, 0.0, 0.0));
    let b_raw = safe_normalize3(cross(n, t_raw), vec3<f32>(0.0, 1.0, 0.0));
    let v = safe_normalize3(v_world, vec3<f32>(0.0, 0.0, 1.0));
    let l = safe_normalize3(l_world, vec3<f32>(0.42, 0.78, 0.45));
    let h = safe_normalize3(v + l, n);

    let time_s = poi_u.time_exposure_grade.x;
    let irr = max(poi_u.light_dir_irradiance.w, 0.0);
    let octaves = poi_mw_noise_octaves();

    // Unpack Matter-64 constitutive fields safely across H5..H0.
    let raw_moist_por = unpack2x16unorm(atom.moisture_porosity_packed);
    let raw_dmg_fat = unpack2x16unorm(atom.damage_fatigue_packed);
    let raw_opt_ior = unpack2x16float(atom.optical_ior_packed);
    let raw_temp_ita = unpack2x16float(atom.temp_kelvin_ita_packed);
    let raw_electro = unpack2x16float(atom.electrochem_packed);
    let raw_fiber = oct_decode_normal(unpack2x16snorm(atom.fiber_axis_oct));

    let moisture01 = clamp(mix(poi_u.textile_ceramic_timber_params.w, raw_moist_por.x, select(0.0, 0.55, has_atom)), 0.01, 0.98);
    let porosity01 = clamp(mix(poi_u.textile_ceramic_timber_params.z, raw_moist_por.y, select(0.0, 0.55, has_atom)), 0.02, 0.96);
    let base_damage01 = select(0.14, clamp(raw_dmg_fat.x, 0.0, 0.95), has_atom);
    let base_temp_k = select(
        296.15,
        clamp(raw_temp_ita.x, 220.0, 1450.0),
        has_atom && (raw_temp_ita.x > 180.0) && (raw_temp_ita.x < 1800.0)
    );
    let dielectric_ior = select(1.52, clamp(raw_opt_ior.x, 1.20, 2.45), has_atom && (raw_opt_ior.x > 1.1));
    let aniso_mix = select(0.5, clamp(atom.anisotropy_ratio * 0.5, 0.0, 1.0), has_atom && (atom.anisotropy_ratio > 0.05));

    let fiber_dir = safe_normalize3(select(t_raw, mix(t_raw, raw_fiber, 0.45), has_atom), t_raw);
    let bitan_dir = safe_normalize3(cross(n, fiber_dir), b_raw);

    let wave_rad4 = select(vec4<f32>(1.10, 1.18, 1.12, 0.96), max(inc_wave.stokes_i, vec4<f32>(0.0)), has_wave) * irr;
    let wave_q = select(0.0, dot(inc_wave.stokes_q, vec4<f32>(0.25)), has_wave);
    let wave_u = select(0.0, dot(inc_wave.stokes_u, vec4<f32>(0.25)), has_wave);
    let wave_v = select(0.0, inc_wave.log_lambda_stokes_v.w, has_wave);

    let cos_v = clamp(dot(n, v), 1.0e-4, 1.0);
    let cos_l = clamp(dot(n, l), 0.0, 1.0);
    let n_dot_h = clamp(dot(n, h), 0.0, 1.0);
    let h_dot_v = clamp(dot(h, v), 1.0e-4, 1.0);
    let t_dot_h = dot(fiber_dir, h);
    let b_dot_h = dot(bitan_dir, h);

    // ------------------------------------------------------------------------
    // POI-01: Anisotropic Machined Metal Complex Conductor BSDF
    // ------------------------------------------------------------------------
    let alpha_t = clamp(poi_u.metal_coat_glass_params.x, 0.04, 0.92);
    let alpha_b = clamp(poi_u.metal_coat_glass_params.y, 0.04, 0.92);
    let lathe_groove = 0.06 * sin(length(surf_pos.xy) * 84.0 + poi_mw_safe_atan2(surf_pos.y, surf_pos.x) * 2.0);
    let cond_eta4 = mix(emf_conductor_titanium_eta4(lambdas_nm), emf_conductor_copper_eta4(lambdas_nm), aniso_mix);
    let cond_kap4 = mix(emf_conductor_titanium_kappa4(lambdas_nm), emf_conductor_copper_kappa4(lambdas_nm), aniso_mix);
    let p01_refl4 = poi01_complex_conductor_reflectance4(h_dot_v, cond_eta4, cond_kap4);
    let cond_stokes = emf_fresnel_conductor_spectral4(h_dot_v, cond_eta4, cond_kap4, poi_mw_safe_atan2(bitan_dir.y, fiber_dir.x));
    let d_aniso = d_ggx_anisotropic(clamp(n_dot_h + lathe_groove * 0.25, 0.0, 1.0), t_dot_h, b_dot_h, alpha_t, alpha_b);
    let v_aniso = v_smith_ggx_correlated(cos_v, max(cos_l, 1.0e-4), 0.5 * (alpha_t + alpha_b));
    let p01_metal_rad4 = p01_refl4 * clamp(d_aniso * v_aniso * 0.22, 0.02, 3.2) * max(cos_l, 0.08);

    // ------------------------------------------------------------------------
    // POI-02: Automotive / Aerospace Clearcoat + Metallic Flake
    // ------------------------------------------------------------------------
    let clearcoat_ior = clamp(poi_u.metal_coat_glass_params.z, 1.15, 2.25);
    let flake_tilt = (flake_cell.x - 0.35) * 0.28;
    let ndoth_flake = clamp(n_dot_h + flake_tilt * t_dot_h, 0.0, 1.0);
    let cos_v_coat = clamp(cos_v, 1.0e-4, 0.9999);
    let p02_coat_flake = poi02_automotive_clearcoat_flake(cos_v_coat, ndoth_flake, clearcoat_ior, clamp(alpha_t * 1.1, 0.05, 0.85));
    let p02_coat4 = vec4<f32>(p02_coat_flake.x) * clamp(d_ggx_isotropic(n_dot_h, 0.06) * 0.14, 0.05, 1.8)
                  + cond_stokes.refl4 * (p02_coat_flake.y * 0.18);

    // ------------------------------------------------------------------------
    // POI-03: Dispersive Borosilicate Thin Glass + Tier-Scaled Daylight Bounce
    // ------------------------------------------------------------------------
    let glass_thick = clamp(poi_u.metal_coat_glass_params.w, 0.002, 0.25);
    let borosilicate_abc = vec3<f32>(1.471, 4150.0, 0.0);
    let glass_sigma4 = vec4<f32>(0.032, 0.014, 0.018, 0.048);
    let p03_glass_rt = poi03_dispersive_glass_transmittance4(-v, n, lambdas_nm, borosilicate_abc, glass_sigma4, glass_thick);
    let daylight_steps = poi_mw_glass_daylight_steps();
    let inv_dl_steps = 1.0 / f32(daylight_steps);
    var p03_daylight_acc4 = vec4<f32>(0.0);
    for (var dl_i: u32 = 0u; dl_i < daylight_steps; dl_i = dl_i + 1u) {
        let bounce_t = (f32(dl_i) + 0.5) * inv_dl_steps;
        let sky_fres = mix(0.28, 1.0, bounce_t);
        let arch_b_rad4 = p03_glass_rt[0] * 0.38 + p03_glass_rt[1] * sky_fres * (0.65 + 0.35 * cos_l);
        p03_daylight_acc4 = p03_daylight_acc4 + arch_b_rad4 * inv_dl_steps;
    }
    let p03_glass4 = p03_daylight_acc4;

    // ------------------------------------------------------------------------
    // POI-04 & POI-09: Jacquard Microfiber Cloth + Woven Warp/Weft + XPBD Seam
    // ------------------------------------------------------------------------
    let sheen_r = clamp(poi_u.textile_ceramic_timber_params.x, 0.06, 0.95);
    let p04_sheen = poi04_jacquard_microfiber_sheen(cos_v_coat, n_dot_h, sheen_r);
    let thread_uv = uv_coord * 48.0 + vec2<f32>(surf_pos.x * 8.0, surf_pos.y * 8.0);
    let p05_weave_hi = poi05_woven_warp_weft_highlight(thread_uv, t_dot_h, b_dot_h, 14.0);
    let cloth_dye4 = mix(vec4<f32>(0.18, 0.34, 0.62, 0.28), vec4<f32>(0.68, 0.24, 0.22, 0.42), 0.5 + 0.5 * sin(uv_coord.x * 18.0));
    let p04_cloth4 = cloth_dye4 * (0.28 + 0.55 * cos_l) + vec4<f32>(p04_sheen * 0.32 + p05_weave_hi * 0.24);

    let seam_partner = surf_pos + fiber_dir * 0.21 + bitan_dir * (0.04 * sin(time_s * 1.8 + surf_pos.x * 4.0));
    let p09_xpbd_delta = poi09_garment_xpbd_seam_delta(surf_pos, seam_partner, 0.19, 0.0025, 0.01667);

    // ------------------------------------------------------------------------
    // POI-05: Polymer / Ceramic Subsurface Composite + Thin-Film Glaze
    // ------------------------------------------------------------------------
    let ceramic_sss_amt = clamp(poi_u.textile_ceramic_timber_params.y, 0.05, 1.0);
    let glaze_film4 = emf_airy_thin_film4(cos_v, 185.0, vec4<f32>(dielectric_ior), lambdas_nm);
    let p05_sss4 = evaluate_emf_sss4(n, v, l, vec4<f32>(0.88, 0.76, 0.62, 0.45), wave_rad4, 0.42, ceramic_sss_amt);
    let p05_ceramic4 = p05_sss4 * 0.68 + glaze_film4 * 0.28 + vec4<f32>(p05_weave_hi * 0.18);

    // ------------------------------------------------------------------------
    // POI-06 & POI-16: Concrete/Masonry/Timber Joinery, Daylight & Cavity Wear
    // ------------------------------------------------------------------------
    let dry_concrete4 = vec4<f32>(0.54, 0.52, 0.49, 0.44);
    let p06_concrete4 = poi06_porous_concrete_wet_darkening(dry_concrete4, porosity01, moisture01);
    let timber4 = poi_mw_timber_joinery_refl4(surf_pos, fiber_dir, moisture01, lambdas_nm, octaves);
    let mortar_mask = smoothstep(0.04, 0.10, abs(fract(uv_coord.x * 6.0) - 0.5)) * smoothstep(0.04, 0.10, abs(fract(uv_coord.y * 8.0) - 0.5));
    let arch_masonry4 = mix(p06_concrete4 * 0.72, mix(p06_concrete4, timber4, 0.46), mortar_mask);

    let ao_est = clamp(0.45 + 0.55 * n.z, 0.15, 1.0);
    let mean_curv = clamp(0.35 + 0.45 * abs(fbm2d(surf_pos.xy * 5.5, 2u)), 0.05, 1.0);
    let p16_wear = poi16_pbr_cavity_edge_wear_mask(ao_est, mean_curv, clamp(0.28 + 0.5 * base_damage01, 0.05, 0.95));
    let p06_arch4 = mix(arch_masonry4, p01_refl4 * 0.85, p16_wear * 0.42);

    // ------------------------------------------------------------------------
    // POI-07: Retroreflective Cube-Corner Safety Signage BSDF
    // ------------------------------------------------------------------------
    let p07_retro = poi07_retroreflective_cube_corner(v, l, 0.16);
    let hi_vis_lime4 = vec4<f32>(0.88, 1.15, 0.42, 0.18);
    let p07_signage4 = hi_vis_lime4 * (0.18 + 2.4 * p07_retro) * max(cos_l, 0.12);

    // ------------------------------------------------------------------------
    // POI-08: PCB Solder / SiO2 Die Iridescence, OLED/E-Ink & UV Photodegradation
    // ------------------------------------------------------------------------
    let sio2_nm = clamp(poi_u.pcb_display_weather_params.x, 40.0, 950.0);
    let p08_irid4 = poi08_silicon_die_oxide_iridescence4(lambdas_nm, cos_v, sio2_nm);
    let oled_drive = clamp(poi_u.pcb_display_weather_params.y, 0.0, 1.0);
    let oled_emit4 = poi_mw_oled_eink_emission4(uv_coord, lambdas_nm, oled_drive, time_s);
    let p08_pcb4 = p08_irid4 * 0.78 + p01_refl4 * 0.25 + oled_emit4 * 0.55;

    var sink1_flux: EmfEcologicalFlux16;
    sink1_flux.uv_par_nir_lwir_wm2 = vec4<f32>(
        max(wave_rad4.w, 0.05) * 42.0,
        max(dot(wave_rad4.xyz, vec3<f32>(0.333333)), 0.05) * 320.0,
        max(wave_rad4.x, 0.05) * 240.0,
        clamp(310.0 + (base_temp_k - 293.15) * 2.4, 240.0, 620.0)
    );
    let p08_uv_damage_next = poi08_uv_photodegradation_weathering_step(
        base_damage01,
        sink1_flux,
        moisture01,
        clamp(poi_u.pcb_display_weather_params.z, 1.0e-6, 0.02),
        clamp(poi_u.pcb_display_weather_params.w, 0.01, 240.0)
    );

    // ------------------------------------------------------------------------
    // POI-10, POI-11 (derivative-free core), POI-12: CAD SDFB, HLR, Exploded BOM
    // ------------------------------------------------------------------------
    let explode_t01 = clamp(poi_u.cad_fea_cfd_params.x, 0.0, 1.0);
    let p12_bom_pos = poi12_exploded_bom_part_offset(surf_pos, vec3<f32>(0.0, 0.0, 0.0), explode_t01, 1.4);
    let bom_delta_mag = length(p12_bom_pos - surf_pos);
    let sdf_outer = min(
        sd_box3(p12_bom_pos, vec3<f32>(0.48, 0.38, 0.28)),
        sd_cylinder_y(p12_bom_pos - vec3<f32>(0.18, 0.0, 0.0), 0.42, 0.20)
    );
    let sdf_lumen = sd_cylinder_y(p12_bom_pos, 0.46, 0.11);
    let cut_plane_d = dot(p12_bom_pos, vec3<f32>(0.57735027, 0.57735027, 0.57735027)) - 0.04;
    let p10_cad = poi10_cad_sdfb_bijective_region(sdf_outer, sdf_lumen, cut_plane_d);
    let hatch_pitch = max(poi_u.cad_fea_cfd_params.y, 1.0e-3);
    let hlr_phase = fract((p12_bom_pos.x + p12_bom_pos.y + p12_bom_pos.z) / hatch_pitch);
    let hlr_iso = 1.0 - smoothstep(0.06, 0.14, abs(hlr_phase - 0.5));
    let p10_cad_col4 = select(
        vec4<f32>(0.24, 0.48, 0.78, 0.35),
        vec4<f32>(0.92, 0.58, 0.18, 0.45) * (0.55 + 0.45 * hlr_iso),
        p10_cad.y > 1.5
    );

    // ------------------------------------------------------------------------
    // POI-13, POI-14, POI-21: FEA Von Mises Stress, CFD Nusselt, Carrier LWIR
    // ------------------------------------------------------------------------
    let stress_base = max(poi_u.cad_fea_cfd_params.z, 12.0);
    let notch_k = 1.0 + 1.8 * exp(-dot(surf_pos.xy, surf_pos.xy) * 9.0);
    let sigma_xyz = vec3<f32>(1.0, 0.42, -0.25) * stress_base * notch_k;
    let tau_xyz = vec3<f32>(0.28, -0.16, 0.22) * stress_base * (0.5 + 0.5 * sin(surf_pos.x * 6.0));
    let p13_vm_stress = poi13_fea_von_mises_stress(sigma_xyz, tau_xyz);

    let cfd_re = max(poi_u.cad_fea_cfd_params.w, 120.0);
    let delta_t_k = clamp(p13_vm_stress * 0.08 + 14.0, 2.0, 120.0);
    let p14_nusselt_flux = poi14_cfd_thermal_nusselt_flux(cfd_re, 0.71, delta_t_k, 0.026, 0.12);

    let lwir_wl4 = vec4<f32>(8600.0, 10000.0, 11400.0, 12800.0);
    let abs_surf4 = clamp(vec4<f32>(0.92, 0.88, 0.94, 0.90) * (1.0 - 0.35 * dot(p01_refl4, vec4<f32>(0.25))), vec4<f32>(0.08), vec4<f32>(0.98));
    let p21_lwir4 = poi21_kirchhoff_lwir_emission4(lwir_wl4, abs_surf4, p13_vm_stress, base_temp_k);

    // ------------------------------------------------------------------------
    // POI-15: Architectural Microgrid PV MPPT & SoC Step
    // ------------------------------------------------------------------------
    let pv_irr = max(poi_u.microgrid_acoustic_tsdf_params.x, 0.0) * (0.65 + 0.35 * cos_l);
    let p15_soc = poi15_microgrid_mppt_soc_step(0.64, pv_irr, 420.0, 2400.0, 3.6, 0.25);

    // ------------------------------------------------------------------------
    // POI-17..20 & POI-22: Optical Anchor Metrology, PAD Loop & TSDF Running Fuse
    // ------------------------------------------------------------------------
    let anchor_rgb = clamp(vec3<f32>(p06_arch4.x, p08_irid4.y, p04_cloth4.z), vec3<f32>(0.02), vec3<f32>(0.98));
    let p17_opp = poi17_anchor_emf_opponent_decode(anchor_rgb);
    let p18_sauvola = poi18_anchor_sauvola_threshold(p17_opp.x, 0.42 + 0.12 * sin(uv_coord.x * 12.0), 0.18, 0.24);
    let p19_tps = poi19_anchor_tps_radial_basis(uv_coord, vec2<f32>(0.5, 0.5));
    let chall_rgb = vec3<f32>(0.4 + 0.4 * cos(time_s * 1.7), 0.5 + 0.4 * sin(time_s * 1.3), 0.65);
    let meas_rgb = mix(chall_rgb, anchor_rgb, 0.18);
    let p20_pad = poi20_live_photon_loop_pad_score(meas_rgb, chall_rgb, 11.0);
    let p22_tsdf = poi22_tsdf_voxel_running_fuse(vec2<f32>(0.12, 4.0), p10_cad.x, max(poi_u.microgrid_acoustic_tsdf_params.w, 0.04), 1.0);

    // ------------------------------------------------------------------------
    // Architectural Room Acoustics & Resonance -> Qac64AcousticAtom
    // ------------------------------------------------------------------------
    let sabine_alpha = clamp(poi_u.microgrid_acoustic_tsdf_params.y * (0.45 + 0.55 * porosity01), 0.05, 0.96);
    let rt60_decay = exp(-sabine_alpha * (0.65 + 0.35 * length(surf_pos.xy)));
    let f_fund_hz = clamp(poi_u.microgrid_acoustic_tsdf_params.z, 55.0, 4800.0);
    let partials = poi_mw_acoustic_partials();
    var modal_p0: f32 = 0.0;
    var modal_hi: f32 = 0.0;
    for (var k_i: u32 = 1u; k_i <= partials; k_i = k_i + 1u) {
        let kf = f32(k_i);
        let modal_w = sin(ETALON_TAU * f_fund_hz * kf * 0.001 * time_s + dot(surf_pos, vec3<f32>(3.1, 4.3, 2.7)) * kf);
        let amp_k = (1.0 / (kf * kf)) * rt60_decay;
        modal_p0 = modal_p0 + modal_w * amp_k;
        modal_hi = modal_hi + abs(modal_w) * amp_k * select(0.25, 0.85, k_i >= 3u);
    }
    let ac_p0 = modal_p0 * 0.72;
    let ac_p1 = modal_p0 * (1.0 - sabine_alpha) * 0.54;
    let ac_p2 = modal_hi * 0.48;
    let ac_p3 = (p13_vm_stress * 1.0e-3) * cos(ETALON_TAU * f_fund_hz * 0.002 * time_s);
    let z0_mat = mix(2800.0, 413.3, porosity01);
    let foa_w = 0.70710678 * ac_p0;

    // ------------------------------------------------------------------------
    // Archetype Radiometric Routing across ALL 22 POI-01..22
    // ------------------------------------------------------------------------
    let dielec_fres = emf_fresnel_dielectric_stokes4(h_dot_v, vec4<f32>(dielectric_ior), poi_mw_safe_atan2(bitan_dir.y, fiber_dir.x));
    let p13_stress_col4 = mix(vec4<f32>(0.12, 0.35, 0.82, 0.30), vec4<f32>(0.96, 0.24, 0.14, 0.45), clamp(p13_vm_stress / 260.0, 0.0, 1.0));
    let p14_cfd_col4 = mix(vec4<f32>(0.08, 0.48, 0.84, 0.32), vec4<f32>(0.98, 0.62, 0.16, 0.45), clamp(p14_nusselt_flux / 420.0, 0.0, 1.0));
    let p15_grid_col4 = mix(vec4<f32>(0.12, 0.22, 0.48, 0.32), vec4<f32>(0.16, 0.86, 0.56, 0.48), p15_soc.x);
    let p17_20_anchor4 = vec4<f32>(clamp(abs(p17_opp.y) + 0.35, 0.05, 0.95), p18_sauvola * 0.78 + 0.12, p20_pad * 0.88, clamp(abs(p19_tps) * 2.0 + 0.25, 0.05, 0.95));
    let p22_tsdf_col4 = vec4<f32>(0.42, 0.64, 0.84, 0.52) * clamp(0.65 - abs(p22_tsdf.x) * 0.45, 0.12, 1.25);

    let composite_rad4 = (
          p01_metal_rad4 * 0.26
        + p02_coat4 * 0.18
        + p03_glass4 * 0.20
        + p04_cloth4 * 0.16
        + p05_ceramic4 * 0.18
        + p06_arch4 * 0.20
        + p08_pcb4 * 0.16
    ) * (1.0 - 0.18 * p08_uv_damage_next);

    var selected_rad4 = composite_rad4;
    selected_rad4 = select(selected_rad4, p01_metal_rad4, archetype_sel == 0u);
    selected_rad4 = select(selected_rad4, p01_metal_rad4 * 0.45 + p02_coat4 * 0.85, archetype_sel == 1u);
    selected_rad4 = select(selected_rad4, p03_glass4 * 1.15, archetype_sel == 2u);
    selected_rad4 = select(selected_rad4, p04_cloth4 * 1.12, archetype_sel == 3u);
    selected_rad4 = select(selected_rad4, p05_ceramic4 * 1.08, archetype_sel == 4u);
    selected_rad4 = select(selected_rad4, p06_arch4 * 1.10, archetype_sel == 5u);
    selected_rad4 = select(selected_rad4, p07_signage4, archetype_sel == 6u);
    selected_rad4 = select(selected_rad4, p08_pcb4 * 1.05, archetype_sel == 7u);
    selected_rad4 = select(selected_rad4, p04_cloth4 * (0.85 + 2.5 * length(p09_xpbd_delta)), archetype_sel == 8u);
    selected_rad4 = select(selected_rad4, p10_cad_col4 * (0.45 + 0.55 * cos_l), archetype_sel == 9u);
    selected_rad4 = select(selected_rad4, p10_cad_col4 * (0.55 + 0.45 * hlr_iso), archetype_sel == 10u);
    selected_rad4 = select(selected_rad4, mix(p01_metal_rad4, p10_cad_col4, 0.5) * (0.8 + 0.6 * bom_delta_mag), archetype_sel == 11u);
    selected_rad4 = select(selected_rad4, p13_stress_col4 * (0.45 + 0.55 * cos_l), archetype_sel == 12u);
    selected_rad4 = select(selected_rad4, p14_cfd_col4 * (0.55 + 0.45 * cos_l), archetype_sel == 13u);
    selected_rad4 = select(selected_rad4, p15_grid_col4 * (0.50 + 0.50 * cos_l), archetype_sel == 14u);
    selected_rad4 = select(selected_rad4, mix(p06_arch4, p01_metal_rad4, p16_wear), archetype_sel == 15u);
    selected_rad4 = select(selected_rad4, vec4<f32>(abs(p17_opp.x), abs(p17_opp.y) + 0.25, abs(p17_opp.z) + 0.25, 0.45), archetype_sel == 16u);
    selected_rad4 = select(selected_rad4, p17_20_anchor4 * (0.45 + 0.55 * p18_sauvola), archetype_sel == 17u);
    selected_rad4 = select(selected_rad4, p17_20_anchor4 * (0.65 + 0.85 * abs(p19_tps)), archetype_sel == 18u);
    selected_rad4 = select(selected_rad4, p17_20_anchor4 * (0.40 + 0.85 * p20_pad), archetype_sel == 19u);
    selected_rad4 = select(selected_rad4, mix(p13_stress_col4, p21_lwir4 * 0.45, 0.55), archetype_sel == 20u);
    selected_rad4 = select(selected_rad4, p22_tsdf_col4 * (0.45 + 0.55 * cos_l), archetype_sel == 21u);

    let rad4_in = max(selected_rad4 * max(wave_rad4, vec4<f32>(0.25)), vec4<f32>(0.0));

    // Polarimetric Stokes Q, U, V with physical passivity I^2 >= Q^2 + U^2 + V^2.
    let total_i = max(dot(rad4_in, vec4<f32>(0.25)), 1.0e-5);
    let biref_v = sin(clamp(p13_vm_stress * 0.025, 0.0, ETALON_TAU)) * 0.32 * total_i;
    let raw_quv = vec3<f32>(
        wave_q * 0.25 + mix(dielec_fres.stokes_qu_ratio.x, cond_stokes.stokes_qu_ratio.x, aniso_mix) * total_i * 0.55,
        wave_u * 0.25 + mix(dielec_fres.stokes_qu_ratio.y, cond_stokes.stokes_qu_ratio.y, aniso_mix) * total_i * 0.55,
        select(0.0, wave_v * 0.22 + biref_v, ENABLE_SPECTRAL_STOKES_EMF || (ANVIL_HW_PROFILE >= 4u))
    );
    let safe_quv = emf_enforce_stokes_passivity(total_i, raw_quv);

    // Fail-closed Natural-Person Sanctuary gate.
    let redacted = poi_mw_is_sanctuary_redacted(atom.epistemic_flags);
    let anon_rad4 = vec4<f32>(0.045, 0.045, 0.045, 0.045);
    let out_quv = select(safe_quv, vec3<f32>(0.0), redacted);
    let dolp_val = select(clamp(length(out_quv.xy) / total_i, 0.0, 1.0), 0.0, redacted);

    var res_eval: PoiMadeWorldEval;
    res_eval.rad4 = select(rad4_in, anon_rad4, redacted);
    res_eval.stokes_quv_dolp = vec4<f32>(out_quv, dolp_val);
    res_eval.cad_fea_cfd_wear4 = select(
        vec4<f32>(p10_cad.x, p13_vm_stress, p14_nusselt_flux, p16_wear),
        vec4<f32>(0.0),
        redacted
    );
    res_eval.pcb_display_weather4 = select(
        vec4<f32>(dot(p08_irid4, vec4<f32>(0.25)), dot(oled_emit4, vec4<f32>(0.25)), p08_uv_damage_next, p15_soc.x),
        vec4<f32>(0.0),
        redacted
    );
    res_eval.anchor_pad_tsdf4 = select(
        vec4<f32>(p18_sauvola, p19_tps, p20_pad, p22_tsdf.x),
        vec4<f32>(0.0),
        redacted
    );
    res_eval.xpbd_bom_disp4 = select(
        vec4<f32>(p09_xpbd_delta, bom_delta_mag),
        vec4<f32>(0.0),
        redacted
    );
    res_eval.acoustic_bands_pa = select(vec4<f32>(ac_p0, ac_p1, ac_p2, ac_p3), vec4<f32>(0.0), redacted);
    res_eval.acoustic_vel_imp = select(
        vec4<f32>(vec3<f32>(ac_p0, ac_p1, ac_p2) / max(z0_mat, 1.0), z0_mat),
        vec4<f32>(0.0, 0.0, 0.0, 413.3),
        redacted
    );
    res_eval.acoustic_sh_foa = select(
        vec4<f32>(foa_w, ac_p0 * n.y, ac_p0 * n.z, ac_p0 * n.x),
        vec4<f32>(0.0),
        redacted
    );
    res_eval.acoustic_doppler_haptic = select(
        vec4<f32>(1.0 + raw_electro.x * 1.0e-3, f_fund_hz, abs(ac_p0) * 0.5, fract(time_s * f_fund_hz * 0.001) * ETALON_TAU),
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        redacted
    );
    res_eval.eco_flux_wm2 = select(sink1_flux.uv_par_nir_lwir_wm2, vec4<f32>(0.0), redacted);
    res_eval.sanctuary_redacted = select(0u, 1u, redacted);
    return res_eval;
}

// Compute-only DP4A electromechanical correlation fingerprint.
fn poi_mw_dp4a_material_corr(atom_electro_packed: u32, ac_bands_pa: vec4<f32>) -> f32 {
    let norm_ac = clamp(ac_bands_pa * 0.5, vec4<f32>(-1.0), vec4<f32>(1.0));
    let ac_packed = pack4x8snorm(norm_ac);
    let a0 = extractBits(bitcast<i32>(atom_electro_packed), 0u, 8u);
    let a1 = extractBits(bitcast<i32>(atom_electro_packed), 8u, 8u);
    let a2 = extractBits(bitcast<i32>(atom_electro_packed), 16u, 8u);
    let a3 = extractBits(bitcast<i32>(atom_electro_packed), 24u, 8u);
    let b0 = extractBits(bitcast<i32>(ac_packed), 0u, 8u);
    let b1 = extractBits(bitcast<i32>(ac_packed), 8u, 8u);
    let b2 = extractBits(bitcast<i32>(ac_packed), 16u, 8u);
    let b3 = extractBits(bitcast<i32>(ac_packed), 24u, 8u);
    let i8_dot = f32(a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3) * (1.0 / 16129.0);
    let snorm_dot = dot(unpack4x8snorm(atom_electro_packed), norm_ac);
    return select(snorm_dot, i8_dot, USE_DP4A);
}

// ============================================================================
// STAGE 1 (@compute @workgroup_size(64, 1, 1)):
// Evaluates all POI-01..22 kernels, performs +1-padded (65-slot) workgroup cooperative
// XPBD cloth seam relaxation + architectural FDTD room acoustics + Kulisch TwoSum
// radiative accumulation, and writes Emf64WaveAtom + Qac64AcousticAtom.
// ============================================================================

@compute @workgroup_size(64, 1, 1)
fn cs_poi_made_world_dispatch(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let out_emf_len = arrayLength(&poi_out_emf);
    let out_qac_len = arrayLength(&poi_out_qac);
    let out_len = max(out_emf_len, out_qac_len);
    if (out_len == 0u) {
        return;
    }

    let is_slot_live = gid.x < out_len;
    let safe_idx = min(gid.x, out_len - 1u);

    let atom_count = arrayLength(&poi_m64_atoms);
    let emf_count = arrayLength(&poi_incident_emf);
    let has_atom = atom_count > 0u;
    let has_wave = emf_count > 0u;

    var atom_rec: M64ConstitutiveAtom;
    if (has_atom) {
        atom_rec = poi_m64_atoms[min(safe_idx, atom_count - 1u)];
    }

    var wave_rec: Emf64WaveAtom;
    if (has_wave) {
        wave_rec = poi_incident_emf[min(safe_idx, emf_count - 1u)];
    } else {
        wave_rec.stokes_i = vec4<f32>(1.10, 1.18, 1.12, 0.96);
    }

    let lane_f = f32(safe_idx);
    let tx = lid.x & 7u;
    let ty = lid.x >> 3u;
    let uv_coord = vec2<f32>((f32(tx) + 0.5) * 0.125, (f32(ty) + 0.5) * 0.125);
    let surf_pos = vec3<f32>((f32(tx) - 3.5) * 0.18, (f32(ty) - 3.5) * 0.18, 0.14 * cos(lane_f * 0.25));
    let n_fiber = oct_decode_normal(unpack2x16snorm(atom_rec.fiber_axis_oct));
    let n_world = safe_normalize3(
        select(vec3<f32>(surf_pos.x * 0.5, surf_pos.y * 0.5, 0.86), mix(vec3<f32>(0.0, 0.18, 0.98), n_fiber, 0.45), has_atom),
        vec3<f32>(0.0, 0.0, 1.0)
    );
    let t_world = branchless_camera_right(n_world);
    let v_world = safe_normalize3(poi_u.cam_pos_fov.xyz - surf_pos, vec3<f32>(0.0, 0.18, 0.98));
    let l_world = safe_normalize3(poi_u.light_dir_irradiance.xyz, vec3<f32>(0.42, 0.78, 0.45));

    let per_atom = (poi_u.dispatch_flags.w & 1u) != 0u;
    let atom_op = ((atom_rec.epistemic_flags >> 16u) & 0xFFu) % 22u;
    let req_arch = poi_u.dispatch_flags.x;
    let arch_default = select(req_arch, safe_idx % 22u, req_arch >= 22u);
    let arch_id = select(arch_default, atom_op, per_atom);

    let standpoint_mask = (poi_u.dispatch_flags.z >> 4u) & 7u;
    let lambdas_nm = emf_stratified_hero_wavelengths4(
        standpoint_mask,
        vec2<f32>(lane_f, f32(lid.x)),
        poi_u.time_exposure_grade.x * 60.0,
        select(0.0, 0.45, ANVIL_HW_PROFILE >= 3u)
    );

    let eval_rec = poi_mw_evaluate_core(
        surf_pos,
        n_world,
        t_world,
        v_world,
        l_world,
        uv_coord,
        lambdas_nm,
        atom_rec,
        wave_rec,
        has_atom,
        has_wave,
        arch_id,
        vec2<f32>(fract(lane_f * 0.6180339), 0.72)
    );

    var prev_qac_p: f32 = eval_rec.acoustic_bands_pa.x * 0.90;
    if (out_qac_len > 0u) {
        let seed_qac = poi_out_qac[min(safe_idx, out_qac_len - 1u)];
        prev_qac_p = clamp(seed_qac.pressure_bands_pa.x, -64.0, 64.0);
    }

    // Populate +1-padded 65-slot workgroup shared-memory tiles (index 64u initialized as halo sentinel).
    let lane_tag = (eval_rec.sanctuary_redacted << 8u) | (arch_id & 31u);
    wg_poi_rad4[lid.x] = eval_rec.rad4;
    wg_poi_quv_tsdf[lid.x] = vec4<f32>(eval_rec.stokes_quv_dolp.xyz, eval_rec.anchor_pad_tsdf4.w);
    wg_poi_xpbd_pos[lid.x] = vec4<f32>(surf_pos + eval_rec.xpbd_bom_disp4.xyz, eval_rec.cad_fea_cfd_wear4.y);
    wg_poi_qac_bands[lid.x] = eval_rec.acoustic_bands_pa;
    wg_poi_qac_prev[lid.x] = prev_qac_p;
    wg_poi_tag[lid.x] = lane_tag;
    if (lid.x == 0u) {
        wg_poi_rad4[64u] = eval_rec.rad4;
        wg_poi_quv_tsdf[64u] = vec4<f32>(eval_rec.stokes_quv_dolp.xyz, eval_rec.anchor_pad_tsdf4.w);
        wg_poi_xpbd_pos[64u] = vec4<f32>(surf_pos + eval_rec.xpbd_bom_disp4.xyz, eval_rec.cad_fea_cfd_wear4.y);
        wg_poi_qac_bands[64u] = eval_rec.acoustic_bands_pa;
        wg_poi_qac_prev[64u] = prev_qac_p;
        wg_poi_tag[64u] = lane_tag;
    }
    workgroupBarrier();

    // Cooperative neighbor indices in +1-padded tile (64 -> 65 halo).
    let prev_i = select(0u, lid.x - 1u, lid.x > 0u);
    let next_i = select(64u, lid.x + 1u, lid.x < 63u);
    let l2d = ty * 8u + select(0u, tx - 1u, tx > 0u);
    let r2d = ty * 8u + min(tx + 1u, 7u);
    let d2d = select(0u, ty - 1u, ty > 0u) * 8u + tx;
    let u2d = min(ty + 1u, 7u) * 8u + tx;

    let sweeps = poi_mw_xpbd_fdtd_sweeps();
    let sabine_damp = clamp(poi_u.microgrid_acoustic_tsdf_params.y * 0.08, 0.005, 0.12);

    var coop_rad4 = eval_rec.rad4;
    var coop_quv = eval_rec.stokes_quv_dolp.xyz;
    var coop_qac4 = eval_rec.acoustic_bands_pa;
    var p_prev = prev_qac_p;
    var coop_xpbd = wg_poi_xpbd_pos[lid.x].xyz;

    for (var s_i: u32 = 0u; s_i < sweeps; s_i = s_i + 1u) {
        let cur_rad = wg_poi_rad4[lid.x];
        let cur_qac = wg_poi_qac_bands[lid.x];
        let cur_pos = wg_poi_xpbd_pos[lid.x].xyz;

        // Cooperative XPBD garment seam correction across horizontal neighbor in 65-slot tile
        let nbr_pos = wg_poi_xpbd_pos[next_i].xyz;
        let seam_corr = poi09_garment_xpbd_seam_delta(cur_pos, nbr_pos, 0.18, 0.003, 0.01667);
        let next_xpbd = cur_pos + seam_corr * select(0.0, 0.35, eval_rec.sanctuary_redacted == 0u);

        // Cooperative 2D/1D acoustic room pressure FDTD step
        let p_hist_avg = 0.5 * (wg_poi_qac_prev[prev_i] + wg_poi_qac_prev[next_i]);
        let p_prev_eff = mix(p_prev, p_hist_avg, 0.08);
        let p_lap = (
              wg_poi_qac_bands[prev_i].x
            + wg_poi_qac_bands[next_i].x
            + wg_poi_qac_bands[l2d].x
            + wg_poi_qac_bands[r2d].x
            + wg_poi_qac_bands[u2d].x
            + wg_poi_qac_bands[d2d].x
            - 6.0 * cur_qac.x
        );
        let p_next = clamp((2.0 - sabine_damp) * cur_qac.x - (1.0 - sabine_damp) * p_prev_eff + 0.18 * p_lap, -64.0, 64.0);

        let prev_ok = (wg_poi_tag[prev_i] >> 8u) == 0u;
        let next_ok = (wg_poi_tag[next_i] >> 8u) == 0u;
        let gate_coop = (ANVIL_HW_PROFILE >= 3u) && (eval_rec.sanctuary_redacted == 0u);
        let w_prev = select(0.0, 0.12, gate_coop && prev_ok);
        let w_next = select(0.0, 0.12, gate_coop && next_ok);
        let w_self = 1.0 - w_prev - w_next;

        var next_rad = cur_rad * w_self + wg_poi_rad4[prev_i] * w_prev + wg_poi_rad4[next_i] * w_next;
        if (ENABLE_KULISCH_DETERMINISM || (ANVIL_HW_PROFILE >= 5u)) {
            let t0 = cur_rad * w_self;
            let a1 = wg_poi_rad4[prev_i] * w_prev;
            let s1 = t0 + a1;
            let c1 = select((a1 - s1) + t0, (t0 - s1) + a1, abs(t0) >= abs(a1));
            let a2 = wg_poi_rad4[next_i] * w_next;
            let s2 = s1 + a2;
            let c2 = select((a2 - s2) + s1, (s1 - s2) + a2, abs(s1) >= abs(a2));
            next_rad = max(s2 + (c1 + c2), vec4<f32>(0.0));
        }

        let coupled_quv = wg_poi_quv_tsdf[lid.x].xyz * w_self
                        + wg_poi_quv_tsdf[prev_i].xyz * w_prev
                        + wg_poi_quv_tsdf[next_i].xyz * w_next;
        let mean_i = max(dot(next_rad, vec4<f32>(0.25)), 1.0e-5);
        let passive_quv = emf_enforce_stokes_passivity(mean_i, coupled_quv);
        let next_qac = vec4<f32>(
            p_next,
            cur_qac.y * w_self + wg_poi_qac_bands[prev_i].y * w_prev + wg_poi_qac_bands[next_i].y * w_next,
            cur_qac.z * w_self + wg_poi_qac_bands[u2d].z * w_prev + wg_poi_qac_bands[d2d].z * w_next,
            cur_qac.w
        );

        workgroupBarrier();
        p_prev = cur_qac.x;
        coop_rad4 = next_rad;
        coop_quv = passive_quv;
        coop_qac4 = next_qac;
        coop_xpbd = next_xpbd;
        wg_poi_rad4[lid.x] = coop_rad4;
        wg_poi_quv_tsdf[lid.x] = vec4<f32>(coop_quv, eval_rec.anchor_pad_tsdf4.w);
        wg_poi_xpbd_pos[lid.x] = vec4<f32>(coop_xpbd, eval_rec.cad_fea_cfd_wear4.y);
        wg_poi_qac_bands[lid.x] = coop_qac4;
        wg_poi_qac_prev[lid.x] = p_prev;
        if (lid.x == 0u) {
            wg_poi_rad4[64u] = coop_rad4;
            wg_poi_quv_tsdf[64u] = vec4<f32>(coop_quv, eval_rec.anchor_pad_tsdf4.w);
            wg_poi_xpbd_pos[64u] = vec4<f32>(coop_xpbd, eval_rec.cad_fea_cfd_wear4.y);
            wg_poi_qac_bands[64u] = coop_qac4;
            wg_poi_qac_prev[64u] = p_prev;
        }
        workgroupBarrier();
    }

    let dp4a_corr = poi_mw_dp4a_material_corr(atom_rec.electrochem_packed, coop_qac4);

    if (is_slot_live && (gid.x < out_emf_len)) {
        let sink_flux = emf_collapse_ecological_band_flux16(coop_rad4, lambdas_nm, 1.0);
        let sink_metric = select(
            eval_rec.pcb_display_weather4.z + length(coop_xpbd - surf_pos) * 0.05,
            dot(sink_flux.uv_par_nir_lwir_wm2, vec4<f32>(0.25)) * 1.0e-3,
            EMF_OUTPUT_SINK_MODE == 1u
        );
        var out_emf_rec: Emf64WaveAtom;
        out_emf_rec.stokes_i = coop_rad4;
        out_emf_rec.stokes_q = vec4<f32>(coop_quv.x);
        out_emf_rec.stokes_u = vec4<f32>(coop_quv.y);
        let is_redacted = eval_rec.sanctuary_redacted != 0u;
        let safe_dp4a = select(dp4a_corr, 0.0, is_redacted);
        out_emf_rec.log_lambda_stokes_v = vec4<f32>(
            log(max(lambdas_nm.x, 1.0)),
            select(eval_rec.cad_fea_cfd_wear4.y, 0.0, is_redacted),
            select(sink_metric + f32(ASSURANCE_CLASS) * 1.0e-4 + safe_dp4a * 1.0e-5, 0.0, is_redacted),
            select(coop_quv.z, 0.0, is_redacted)
        );
        poi_out_emf[gid.x] = out_emf_rec;
    }

    if (is_slot_live && (gid.x < out_qac_len)) {
        let is_redacted = eval_rec.sanctuary_redacted != 0u;
        let safe_qac4 = select(coop_qac4, eval_rec.acoustic_bands_pa, is_redacted);
        let z0_imp = max(eval_rec.acoustic_vel_imp.w, 1.0);
        var out_qac_rec: Qac64AcousticAtom;
        out_qac_rec.pressure_bands_pa = safe_qac4;
        out_qac_rec.particle_vel_imp = vec4<f32>(safe_qac4.xyz / z0_imp, z0_imp);
        out_qac_rec.sh_hoa_order1 = select(
            vec4<f32>(
                0.70710678 * safe_qac4.x,
                safe_qac4.x * n_world.y,
                safe_qac4.x * n_world.z,
                safe_qac4.x * n_world.x
            ),
            eval_rec.acoustic_sh_foa,
            is_redacted
        );
        out_qac_rec.doppler_haptic = select(eval_rec.acoustic_doppler_haptic, vec4<f32>(0.0), is_redacted);
        poi_out_qac[gid.x] = out_qac_rec;
    }
}

// ============================================================================
// STAGE 2 (@vertex): Zero-VBO 3-vertex fullscreen triangle.
// ============================================================================

@vertex
fn vs_poi_made_world_fullscreen(@builtin(vertex_index) vid: u32) -> PoiMadeWorldVsOut {
    var vs_out: PoiMadeWorldVsOut;
    vs_out.pos = vec4<f32>(fullscreen_triangle_ndc(vid), 0.0, 1.0);
    vs_out.uv = fullscreen_triangle_uv(vid);
    return vs_out;
}

// ============================================================================
// STAGE 3 (@fragment): Unconditional fwidth Analytical AA + All 22 POI-01..22
// Material & Engineering Lenses + Oklab + AgX/ACES/PBR-Neutral + IGN Dither.
// Strictly never references var<storage, read_write> or var<workgroup> for H0 WebGL2 parity.
// ============================================================================

@fragment
fn fs_poi_made_world_present(vs_in: PoiMadeWorldVsOut) -> @location(0) vec4<f32> {
    let res = max(poi_u.resolution_frame_dither.xy, vec2<f32>(1.0));
    let aspect = res.x / res.y;
    let p_screen = vec2<f32>((vs_in.uv.x * 2.0 - 1.0) * aspect, 1.0 - vs_in.uv.y * 2.0);
    let time_s = poi_u.time_exposure_grade.x;

    // Unconditional fwidth / dpdx / dpdy analytical AA computed BEFORE any branching!
    let sd_specimen = length(p_screen) - 0.80;
    let specimen_cov = aa_sdf_coverage(sd_specimen);
    let specimen_rim = aa_sdf_stroke(sd_specimen, 0.0036);
    let bg_grid_aa = aa_pristine_grid2d(p_screen * 4.5, vec2<f32>(0.014, 0.014));
    let tile_div_sdf = abs(fract(vs_in.uv.x * 22.0) - 0.5) - 0.482;
    let tile_border_aa = aa_sdf_stroke(tile_div_sdf, 0.012);

    let flake_cells = worley2d_f1f2(p_screen * 22.0, 0.88);
    let flake_dx = dpdx(flake_cells.x);
    let flake_dy = dpdy(flake_cells.x);
    let flake_fw = max(fwidth(flake_cells.x), 1.0e-5);
    let flake_edge_aa = 1.0 - smoothstep(0.06 - flake_fw, 0.06 + flake_fw, flake_cells.y - flake_cells.x);

    let z_sph = sqrt(max(0.64 - dot(p_screen, p_screen), 0.002));
    let surf_pos_base = vec3<f32>(p_screen * 0.65, z_sph * 0.45);
    let sdf_cut_body = sd_box3(surf_pos_base, vec3<f32>(0.48, 0.38, 0.28));
    // POI-11 CAD HLR & section cutaway calls fwidth() inside domain_poiesis -> invoked strictly here in @fragment!
    let p11_section = poi11_engineering_section_cutaway(
        sdf_cut_body,
        surf_pos_base,
        vec4<f32>(0.57735027, 0.57735027, 0.57735027, 0.02),
        max(poi_u.cad_fea_cfd_params.y, 1.0e-3)
    );
    let stress_rings_aa = aa_isoline_rings(length(p_screen) * 7.0 + flake_cells.x * 0.4, 1.0, 1.25);
    let acoustic_rings_aa = aa_isoline_rings(length(p_screen) * 8.5 - time_s * 1.4, 1.0, 1.30);
    let hatch_aa = aa_isoline_rings((vs_in.uv.x + vs_in.uv.y) * 44.0, 1.0, 1.25);

    // Construct physical engineering specimen normal frame with machined / micro-grain perturbation.
    let n_sph = safe_normalize3(vec3<f32>(p_screen.x, p_screen.y, z_sph), vec3<f32>(0.0, 0.0, 1.0));
    let micro_grain = fbm2d(p_screen * 14.0 + vec2<f32>(time_s * 0.02, 0.0), poi_mw_noise_octaves());
    let bump_vec = vec3<f32>(-flake_dx, -flake_dy, 0.0) * 1.15 + vec3<f32>(micro_grain * 0.07, -micro_grain * 0.06, 0.0);
    let n_world = safe_normalize3(n_sph + bump_vec * specimen_cov, n_sph);
    let t_world = safe_normalize3(vec3<f32>(-n_world.y, n_world.x, 0.14 * micro_grain), vec3<f32>(1.0, 0.0, 0.0));

    let cam_pos = select(
        poi_u.cam_pos_fov.xyz,
        vec3<f32>(0.0, 0.15, 2.4),
        dot(poi_u.cam_pos_fov.xyz, poi_u.cam_pos_fov.xyz) < 1.0e-5
    );
    let v_world = safe_normalize3(cam_pos - surf_pos_base, vec3<f32>(0.0, 0.0, 1.0));
    let l_world = safe_normalize3(poi_u.light_dir_irradiance.xyz, vec3<f32>(0.42, 0.78, 0.45));

    // Read-only storage buffer fetches (lowered to RGBA32UI usampler2D on H0 WebGL2).
    let atom_count = arrayLength(&poi_m64_atoms);
    let emf_count = arrayLength(&poi_incident_emf);
    let has_atom = atom_count > 0u;
    let has_wave = emf_count > 0u;
    let tile_sel = u32(clamp(floor(vs_in.uv.x * 22.0), 0.0, 21.0));

    var atom_rec: M64ConstitutiveAtom;
    if (has_atom) {
        atom_rec = poi_m64_atoms[min(tile_sel, max(atom_count, 1u) - 1u)];
    }

    var wave_rec: Emf64WaveAtom;
    if (has_wave) {
        wave_rec = poi_incident_emf[min(tile_sel, max(emf_count, 1u) - 1u)];
    } else {
        wave_rec.stokes_i = vec4<f32>(1.10, 1.18, 1.12, 0.96);
    }

    let req_arch = poi_u.dispatch_flags.x;
    let arch_id = select(req_arch, tile_sel, req_arch >= 22u);
    let lens_mode = select(poi_u.dispatch_flags.y, RENDER_LENS_MODE, RENDER_LENS_MODE != 0u);
    let frame_idx = u32(max(round(poi_u.resolution_frame_dither.z), 0.0));
    let lambdas_nm = emf_stratified_hero_wavelengths4(
        lens_mode,
        vs_in.pos.xy,
        f32(frame_idx & 63u),
        select(0.0, 0.35, ANVIL_HW_PROFILE >= 3u)
    );

    let eval_res = poi_mw_evaluate_core(
        surf_pos_base,
        n_world,
        t_world,
        v_world,
        l_world,
        vs_in.uv,
        lambdas_nm,
        atom_rec,
        wave_rec,
        has_atom,
        has_wave,
        arch_id,
        flake_cells
    );

    var wave_sample: EmfWaveSample;
    wave_sample.radiance4 = eval_res.rad4;
    wave_sample.stokes_quv = eval_res.stokes_quv_dolp.xyz;
    wave_sample.kelvin_hint = 310.0;
    wave_sample.band_mask = EMF_BAND_ALL_BIOPHYSICAL;
    wave_sample.source_class = EMF_SRC_CONSTITUTIVE_BIOPHYSICAL;

    let photopic_rgb = emf_collapse_tristimulus_rgba16f(eval_res.rad4, lambdas_nm, vec4<f32>(1.0)).xyz;
    var specimen_rgb = photopic_rgb;

    if (lens_mode == 1u) {
        // UV Photodegradation & UV-BG Standpoint Lens (POI-08)
        let uv_rgb = emf_project_standpoint_linear_srgb(
            wave_sample,
            lambdas_nm,
            EMF_STANDPOINT_POLLINATOR_UV_BG,
            hatch_aa
        );
        let dmg_tint = oklab_mix_linear(max(uv_rgb, vec3<f32>(1.0e-5)), vec3<f32>(0.94, 0.28, 0.14), clamp(eval_res.pcb_display_weather4.z, 0.0, 1.0));
        specimen_rgb = dmg_tint;
    } else if (lens_mode == 2u) {
        // FEA Von Mises Stress & Kirchhoff Carrier LWIR Thermal Ironbow Lens (POI-13 / POI-21)
        let stress_t = clamp(eval_res.cad_fea_cfd_wear4.y / 260.0 + eval_res.eco_flux_wm2.w * 2.0e-4, 0.0, 1.0);
        specimen_rgb = mix(emf_thermal_ironbow_linear(stress_t), vec3<f32>(0.96, 0.92, 0.72), stress_rings_aa * 0.25);
    } else if (lens_mode == 3u) {
        // CAD SDFB / HLR Engineering Blueprint & Exploded BOM Cutaway Lens (POI-10 / POI-11 / POI-12)
        let is_cut = p11_section.y > 1.5;
        let blueprint_base = select(vec3<f32>(0.06, 0.18, 0.42), vec3<f32>(0.88, 0.56, 0.18), is_cut);
        let bom_glow = clamp(eval_res.xpbd_bom_disp4.w * 1.4, 0.0, 1.0);
        specimen_rgb = mix(blueprint_base, vec3<f32>(0.94, 0.97, 1.00), p11_section.z * 0.85) * (0.65 + 0.35 * bom_glow);
    } else if (lens_mode == 4u) {
        // CFD Nusselt Thermal Streamlines & Microgrid MPPT SoC Lens (POI-14 / POI-15)
        let nusselt_t = clamp(eval_res.cad_fea_cfd_wear4.z / 420.0, 0.0, 1.0);
        let soc_t = clamp(eval_res.pcb_display_weather4.w, 0.0, 1.0);
        let cfd_col = oklab_mix_linear(vec3<f32>(0.06, 0.26, 0.64), vec3<f32>(0.96, 0.48, 0.14), nusselt_t);
        specimen_rgb = mix(cfd_col, vec3<f32>(0.14, 0.92, 0.58), soc_t * 0.35 + stress_rings_aa * 0.20);
    } else if (lens_mode == 5u) {
        // Polarimetric Stokes Conductor / Dielectric Stress-Optic Lens
        specimen_rgb = emf_project_standpoint_linear_srgb(
            wave_sample,
            lambdas_nm,
            EMF_STANDPOINT_STOKES_POLARIMETRIC,
            hatch_aa
        );
    } else if (lens_mode == 6u) {
        // Architectural Room Acoustics (SPL / Sabine Reverberation) & TSDF Lens (POI-06 / POI-22)
        let spl_t = clamp(abs(eval_res.acoustic_bands_pa.x) * 1.4, 0.0, 1.0);
        let ac_col = oklab_mix_linear(vec3<f32>(0.08, 0.32, 0.72), vec3<f32>(0.94, 0.42, 0.18), spl_t);
        specimen_rgb = mix(photopic_rgb * 0.35, ac_col, 0.40 + 0.55 * acoustic_rings_aa);
    } else if (lens_mode >= 7u) {
        // Optical Anchor Sauvola / PAD Authentication & Schema-134 Audit (POI-17..20)
        let audit_rgb = emf_project_standpoint_linear_srgb(
            wave_sample,
            lambdas_nm,
            EMF_STANDPOINT_SCHEMA134_AUDIT,
            hatch_aa
        );
        let pad_col = oklab_mix_linear(vec3<f32>(0.88, 0.14, 0.26), vec3<f32>(0.12, 0.92, 0.56), eval_res.anchor_pad_tsdf4.z);
        specimen_rgb = mix(max(audit_rgb, vec3<f32>(1.0e-5)), pad_col, 0.45 + 0.25 * eval_res.anchor_pad_tsdf4.x);
    }

    let detail_accent = specimen_rgb * (0.90 + 0.20 * flake_edge_aa + 0.12 * p11_section.z);
    let strip_hint = select(0.0, tile_border_aa * 0.09, req_arch >= 22u);
    let safe_specimen = select(detail_accent + vec3<f32>(strip_hint), vec3<f32>(0.045, 0.045, 0.045), eval_res.sanctuary_redacted != 0u);

    let bg_rgb = mix(vec3<f32>(0.010, 0.014, 0.022), vec3<f32>(0.024, 0.036, 0.054), bg_grid_aa * 0.45);
    let composited = mix(bg_rgb, safe_specimen, specimen_cov) + vec3<f32>(0.12, 0.28, 0.42) * specimen_rim * 0.35;

    // Oklab perceptual grading -> AgX / ACES / PBR-Neutral tonemap -> Anvil sRGB encoding -> IGN triangular dithering.
    let graded = grade_oklab_perceptual(
        max(composited, vec3<f32>(1.0e-5)),
        poi_u.time_exposure_grade.y,
        poi_u.time_exposure_grade.z,
        poi_u.time_exposure_grade.w
    );
    let curve_id = poi_u.dispatch_flags.z & 3u;
    let mapped = poi_mw_tonemap_curve(graded, curve_id, 0.0);
    let encode_srgb = (COLOR_OUTPUT_ENCODING == 0u) || (COLOR_OUTPUT_ENCODING == 2u);
    let encoded = select(mapped, linear_to_srgb_exact(mapped), encode_srgb);

    let dither_tri = poi_mw_ign_dither_triangle(vs_in.pos.xy, frame_idx);
    let dither_amp = poi_u.resolution_frame_dither.w / 255.0;
    let dither_rgb = vec3<f32>(dither_tri, -dither_tri * 0.85, dither_tri * 0.92) * dither_amp;
    return vec4<f32>(clamp(encoded + dither_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
