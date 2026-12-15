// Etalon WESL SOTA Three-Stage GPU Kernel Triad (`etalon::triads::flo_radiative`)
// WP-R4-02: 100% of FLO-15..28 (Pyrolysis Bark & Epicormic Resprout, Canopy Cluster-DAG/SURF/IMPOv2 LOD,
// Herbaceous Honami Wind, Sunfleck Spectral Shadow, PROSPECT-D + SGGX + Epicuticular Wax + 685/740nm SIF,
// Anisotropic Bark Rhytidome, Petal Velvet, Poikilohydric Bryophyte & Lichen, Fungal Mycelium & Sporocarp,
// Kelp Buoyancy, Dewdrop Contact-Angle Meniscus, Kino Resin & Pollen/Spore Transport, Stand AGB/Shannon Lens).
//
// Standard: STD-ETALON-WESL-SOTA-2026-12-12
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

import etalon::anvil::overrides::{
    ANVIL_HW_PROFILE,
    FIDELITY_TIER,
    ASSURANCE_CLASS,
    ENABLE_SPECTRAL_STOKES_EMF,
    ENABLE_KULISCH_DETERMINISM,
    SANCTUARY_VIS_ONLY_GATE,
    MAX_VOLUMETRIC_STEPS,
    RENDER_LENS_MODE,
    COLOR_OUTPUT_ENCODING,
    EMF_OUTPUT_SINK_MODE
};
import etalon::std::containers::{
    M64ConstitutiveAtom,
    Emf64WaveAtom,
    EmfEcologicalFlux16
};
import etalon::std::{
    math,
    color,
    noise,
    pbr,
    sdf_aa,
    emf_core,
    emf_observer
};
import etalon::std::emf_optics::{emf_fresnel_dielectric_stokes4};
import etalon::domain::flora;

// 176-byte (11 x vec4) 16-byte-aligned uniform block (zero unpadded vec3 traps).
struct FloRadiativeTriadUniforms {
    // [viewport_width_px, viewport_height_px, frame_index, dither_gain]
    resolution_frame_dither: vec4<f32>,
    // [time_s, exposure_ev, oklab_contrast, oklab_chroma]
    time_exposure_grade: vec4<f32>,
    // [sun_dir_x, sun_dir_y, sun_dir_z, solar_irradiance_scale]
    sun_dir_irradiance: vec4<f32>,
    // [cam_x, cam_y, cam_z, canopy_screen_px]
    cam_pos_lod_px: vec4<f32>,
    // [chl_ug_cm2, car_ug_cm2, ant_ug_cm2, ewt_cm]
    prospect_pigments: vec4<f32>,
    // [lma_g_cm2, mesophyll_n, wax_roughness, sif_quantum_yield]
    cuticle_sif_params: vec4<f32>,
    // [wind_x_ms, wind_z_ms, canopy_gap_fraction, clumping_omega]
    canopy_wind_gap: vec4<f32>,
    // [fire_surface_temp_k, bark_thick_cm, fire_duration_s, petal_cone_aspect]
    pyrolysis_bark_petal: vec4<f32>,
    // [bryophyte_hydration01, fungal_luciferin_flux, spore_density_conc, dew_contact_deg]
    crypto_fungi_transport: vec4<f32>,
    // [dbh_cm, tree_height_m, wood_rho_gcm3, species_shannon_p]
    stand_allometry_params: vec4<f32>,
    // [archetype_selector_0_14, lens_mode_0_7, tonemap_epistemic_mask, sanctuary_atom_flags]
    dispatch_flags: vec4<u32>,
};

struct FloRadiativeVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct FloProspectBsdfEval {
    refl4: vec4<f32>,
    trans4: vec4<f32>,
    rad4: vec4<f32>,
    sif4: vec4<f32>,
    stokes_qu: vec2<f32>,
};

struct FloCanopyLodState {
    lod_weights: vec3<f32>,
    cdag_cut: f32,
    impo_uv: vec2<f32>,
    cdag_err_px: f32,
    sggx_sigma: f32,
};

struct FloRadiativeEval {
    rad4: vec4<f32>,
    refl4: vec4<f32>,
    trans4: vec4<f32>,
    sif4: vec4<f32>,
    stokes_quv_dolp: vec4<f32>,
    lod_telemetry4: vec4<f32>,
    eco_flux_wm2: vec4<f32>,
    stand_ecology4: vec4<f32>,
    pyro_kelvin_meta: vec4<f32>,
    epistemic_primary: u32,
    sanctuary_redacted: u32,
};

@group(0) @binding(0) var<uniform> flo_u: FloRadiativeTriadUniforms;
@group(0) @binding(1) var<storage, read> flo_m64_atoms: array<M64ConstitutiveAtom>;
@group(0) @binding(2) var<storage, read> flo_incident_emf: array<Emf64WaveAtom>;
@group(0) @binding(3) var<storage, read_write> flo_out_emf: array<Emf64WaveAtom>;

// +1-padded 64-lane workgroup shared-memory tiles (64 + 1 = 65) eliminating shared bank conflicts.
var<workgroup> wg_flo_rad4: array<vec4<f32>, 65>;
var<workgroup> wg_flo_flux4: array<vec4<f32>, 65>;
var<workgroup> wg_flo_quv_sif: array<vec4<f32>, 65>;
var<workgroup> wg_flo_meta: array<u32, 65>;

// Tier-scaled canopy radiative & volumetric spore-transport raymarch step cap from ANVIL_HW_PROFILE (H5..H0).
fn flo_rad_canopy_steps() -> u32 {
    var profile_steps: u32 = 2u;
    if (ANVIL_HW_PROFILE >= 5u) {
        profile_steps = 24u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        profile_steps = 16u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        profile_steps = 10u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        profile_steps = 6u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        profile_steps = 4u;
    }
    let fidelity_adj = select(profile_steps, max(profile_steps >> 1u, 1u), FIDELITY_TIER <= 1u);
    let max_cap = max(MAX_VOLUMETRIC_STEPS, 1u);
    return clamp(min(fidelity_adj, max_cap), 1u, 32u);
}

// Tier-scaled procedural bark/lichen/bryophyte/mycelium fBm octave count across H5..H0.
fn flo_rad_noise_octaves() -> u32 {
    if (ANVIL_HW_PROFILE >= 5u) {
        return 5u;
    }
    if (ANVIL_HW_PROFILE == 4u) {
        return 4u;
    }
    if (ANVIL_HW_PROFILE == 3u) {
        return 3u;
    }
    if (ANVIL_HW_PROFILE >= 1u) {
        return 2u;
    }
    return 1u;
}

// Zero-mean triangular-PDF Interleaved Gradient Noise (IGN) sample in [-1.0, 1.0].
fn flo_rad_ign_dither_triangle(pixel_xy: vec2<f32>, frame_idx: u32) -> f32 {
    let phase0 = f32(frame_idx & 63u);
    let phase1 = f32((frame_idx + 17u) & 63u);
    let n0 = ign_noise(pixel_xy, phase0);
    let n1 = ign_noise(pixel_xy + vec2<f32>(17.0, 31.0), phase1);
    return n0 + n1 - 1.0;
}

// Fail-closed Sanctuary / epistemic provenance predicate for protected field records.
fn flo_rad_is_sanctuary_redacted(atom_epistemic_flags: u32) -> bool {
    let has_protected_flag = ((atom_epistemic_flags & 3u) != 0u) || ((flo_u.dispatch_flags.w & 1u) != 0u);
    let local_grant = (flo_u.dispatch_flags.w & 2u) != 0u;
    return has_protected_flag && (SANCTUARY_VIS_ONLY_GATE || (!local_grant));
}

// Branchless artistic display transform selector (0=AgX, 1=ACES Filmic, 2=PBR Neutral).
fn flo_rad_tonemap_curve(linear_rgb: vec3<f32>, curve_id: u32, exposure_ev: f32) -> vec3<f32> {
    let exposed = max(linear_rgb, vec3<f32>(0.0)) * exp2(clamp(exposure_ev, -10.0, 10.0));
    let agx = tonemap_agx_punchy(exposed);
    let aces = tonemap_aces_filmic_hill(exposed);
    let pbr_n = tonemap_pbr_neutral_branchless(exposed);
    let c01 = select(agx, aces, curve_id == 1u);
    return select(c01, pbr_n, curve_id == 2u);
}

// SGGX anisotropic leaf microflake cross-section & phase function (Heitz et al. 2015).
// Uses strictly positive variance bounds and branchless arithmetic.
fn flo_rad_sggx_microflake(
    n_frame: vec3<f32>,
    t_frame: vec3<f32>,
    b_frame: vec3<f32>,
    v_dir: vec3<f32>,
    l_dir: vec3<f32>,
    h_dir: vec3<f32>,
    sigma_tb_n: vec3<f32>
) -> vec2<f32> {
    let s_t = clamp(sigma_tb_n.x, 0.08, 1.0);
    let s_b = clamp(sigma_tb_n.y, 0.08, 1.0);
    let s_n = clamp(sigma_tb_n.z, 0.08, 1.0);
    let s2 = vec3<f32>(s_t * s_t, s_b * s_b, s_n * s_n);

    let v_loc = vec3<f32>(dot(v_dir, t_frame), dot(v_dir, b_frame), dot(v_dir, n_frame));
    let l_loc = vec3<f32>(dot(l_dir, t_frame), dot(l_dir, b_frame), dot(l_dir, n_frame));
    let h_loc = vec3<f32>(dot(h_dir, t_frame), dot(h_dir, b_frame), dot(h_dir, n_frame));

    let proj_v = sqrt(max(dot(v_loc * v_loc, s2), 1.0e-5));
    let proj_l = sqrt(max(dot(l_loc * l_loc, s2), 1.0e-5));
    let inv_s2 = vec3<f32>(1.0) / s2;
    let quad_h = max(dot(h_loc * h_loc, inv_s2), 1.0e-4);
    let det_sqrt = max(s_t * s_b * s_n, 1.0e-4);
    let d_sggx = 1.0 / (ETALON_PI * det_sqrt * quad_h * quad_h);
    let phase = clamp((0.25 * d_sggx) / max(proj_v + proj_l, 1.0e-3), 0.0, 2.8);
    return vec2<f32>(phase, proj_v);
}

// FLO-16 + FLO-17 + flo25_canopy_lod_crossfade_weights:
// Seamless Cluster-DAG (CDAG) -> 10D Gaussian Surfel (SURF) -> Hemi-Octahedral Impostor (IMPOv2) LOD bridge.
fn flo_rad_eval_canopy_lod(
    screen_px: f32,
    v_dir: vec3<f32>,
    t_frame: vec3<f32>,
    b_frame: vec3<f32>,
    n_frame: vec3<f32>,
    l_dir: vec3<f32>,
    h_dir: vec3<f32>,
    dither01: f32
) -> FloCanopyLodState {
    let weights = flo25_canopy_lod_crossfade_weights(screen_px);
    let w_sum = max(weights.x + weights.y + weights.z, 1.0e-5);
    let norm_w = weights / w_sum;

    let cdag_cut = flo16_canopy_cdag_to_surf_blend(screen_px, clamp(dither01, 0.001, 0.999));
    let impo_uv = flo17_impo_v2_hemi_octa_encode(vec3<f32>(v_dir.x, max(abs(v_dir.y), 0.02), v_dir.z));

    // Monotonic Cluster-DAG geometric screen error bound (eps_parent >= eps_child across LOD transition).
    let lod_t = clamp(screen_px / 112.0, 0.0, 1.0);
    let cdag_err_px = mix(12.0, 0.35, lod_t);

    // SGGX microflake aspect widens smoothly as discrete CDAG leaves merge into Gaussian surfels & IMPOv2.
    let flake_spread = mix(0.24, 0.78, clamp(norm_w.y * 0.75 + norm_w.z, 0.0, 1.0));
    let sggx_res = flo_rad_sggx_microflake(
        n_frame,
        t_frame,
        b_frame,
        v_dir,
        l_dir,
        h_dir,
        vec3<f32>(flake_spread, flake_spread * 0.85, 0.92)
    );

    var st: FloCanopyLodState;
    st.lod_weights = norm_w;
    st.cdag_cut = cdag_cut;
    st.impo_uv = impo_uv;
    st.cdag_err_px = cdag_err_px;
    st.sggx_sigma = sggx_res.x;
    return st;
}

// FLO-20: Biophysical PROSPECT-D 4-lane Spectral BSDF (R + T <= 1 - 1e-5) + Epicuticular Wax Cuticle +
// SGGX Leaf Microflake + 685/740nm Solar-Induced Chlorophyll Fluorescence (SIF) driven by FLO-05 Farquhar FvCB.
fn flo_rad_eval_prospect_bsdf(
    n_adaxial: vec3<f32>,
    t_frame: vec3<f32>,
    b_frame: vec3<f32>,
    v_dir: vec3<f32>,
    l_dir: vec3<f32>,
    is_front_face: bool,
    lambdas_nm: vec4<f32>,
    vein_thick: f32,
    sggx_phase: f32,
    atom: M64ConstitutiveAtom,
    inc_rad4: vec4<f32>,
    has_atom: bool
) -> FloProspectBsdfEval {
    let n = safe_normalize3(select(-n_adaxial, n_adaxial, is_front_face), vec3<f32>(0.0, 0.0, 1.0));
    let v = safe_normalize3(v_dir, vec3<f32>(0.0, 0.0, 1.0));
    let l = safe_normalize3(l_dir, vec3<f32>(0.42, 0.78, 0.45));
    let h = safe_normalize3(v + l, n);

    let moist_por = unpack2x16unorm(atom.moisture_porosity_packed);
    let temp_ita = unpack2x16float(atom.temp_kelvin_ita_packed);
    let opt_ior = unpack2x16float(atom.optical_ior_packed);

    let chl = max(flo_u.prospect_pigments.x, 0.5) * select(1.0, clamp(1.0 - temp_ita.y * 0.003, 0.45, 1.45), has_atom && abs(temp_ita.y) < 120.0);
    let car = max(flo_u.prospect_pigments.y, 0.0);
    let ant = max(flo_u.prospect_pigments.z, 0.0);
    let ewt = clamp(flo_u.prospect_pigments.w * select(1.0, 0.65 + 0.70 * moist_por.x, has_atom), 0.001, 0.08);
    let lma = clamp(flo_u.cuticle_sif_params.x, 0.001, 0.045);
    let mesophyll_n = clamp(flo_u.cuticle_sif_params.y, 1.0, 3.5);
    let vein = clamp(vein_thick, 0.0, 1.0);

    // Branchless d * d Gaussians across visible, red-edge NIR, and SWIR water bands (zero pow(negative)).
    let d_chl_b = (lambdas_nm - vec4<f32>(445.0)) * 0.028;
    let d_chl_r = (lambdas_nm - vec4<f32>(672.0)) * 0.042;
    let d_car = (lambdas_nm - vec4<f32>(465.0)) * 0.032;
    let d_ant = (lambdas_nm - vec4<f32>(538.0)) * 0.036;
    let d_nir_oh = (lambdas_nm - vec4<f32>(970.0)) * 0.015;
    let d_swir_a = (lambdas_nm - vec4<f32>(1450.0)) * 0.006;
    let d_swir_b = (lambdas_nm - vec4<f32>(1610.0)) * 0.005;

    let g_chl = exp(-0.5 * (d_chl_b * d_chl_b)) + exp(-0.5 * (d_chl_r * d_chl_r));
    let g_car = exp(-0.5 * (d_car * d_car));
    let g_ant = exp(-0.5 * (d_ant * d_ant));
    let g_h2o = exp(-0.5 * (d_nir_oh * d_nir_oh)) * 0.18
              + exp(-0.5 * (d_swir_a * d_swir_a))
              + exp(-0.5 * (d_swir_b * d_swir_b)) * 0.65;

    let k_slab = (
        chl * 0.024 * g_chl
      + car * 0.032 * g_car
      + ant * 0.028 * g_ant
      + ewt * 28.0 * g_h2o
      + lma * vec4<f32>(5.5, 4.8, 4.2, 3.2)
    ) * (1.0 + 0.65 * vein);

    // Invoke canonical domain_flora PROSPECT-D SWIR boundary with strictly positive wavelength (>= 1611 nm).
    let prospect_swir_ref = flo20_prospect_leaf_refl_trans4(
        max(lambdas_nm, vec4<f32>(1611.0)),
        chl,
        ewt,
        lma,
        mesophyll_n
    );
    let swir_blend = smoothstep(vec4<f32>(1180.0), vec4<f32>(1610.0), lambdas_nm);

    let tau_layer = exp(-clamp(k_slab / mesophyll_n, vec4<f32>(0.002), vec4<f32>(14.0)));
    let r_int = clamp((0.085 * mesophyll_n) / (1.0 + 0.085 * (mesophyll_n - 1.0)), 0.03, 0.48);
    let refl_vis = clamp(vec4<f32>(r_int) * (vec4<f32>(1.0) + tau_layer * tau_layer * 0.82), vec4<f32>(0.01), vec4<f32>(0.54));
    let trans_vis = clamp((vec4<f32>(1.0) - refl_vis) * tau_layer * 0.96, vec4<f32>(0.0), vec4<f32>(0.99999) - refl_vis);

    let refl4 = mix(refl_vis, prospect_swir_ref[0], swir_blend * 0.5);
    let trans4 = clamp(mix(trans_vis, prospect_swir_ref[1], swir_blend * 0.5), vec4<f32>(0.0), vec4<f32>(0.99999) - refl4);

    let n_dot_l = dot(n, l);
    let front_lit = max(n_dot_l, 0.0);
    let back_lit = max(-n_dot_l, 0.0);
    let n_dot_v = max(dot(n, v), 1.0e-4);
    let n_dot_h = clamp(dot(n, h), 0.0, 1.0);
    let h_dot_v = clamp(dot(h, v), 0.0, 1.0);

    // Botanical epicuticular wax cuticle: dispersive Cauchy IOR + GGX specular + Charlie glaucous bloom sheen.
    let wl_um = clamp(lambdas_nm * 1.0e-3, vec4<f32>(0.32), vec4<f32>(2.4));
    let wax_cauchy4 = vec4<f32>(1.472) + vec4<f32>(0.0042) / (wl_um * wl_um);
    let wax_ior4 = select(
        wax_cauchy4,
        mix(wax_cauchy4, vec4<f32>(clamp(opt_ior.x, 1.32, 1.72)), 0.55),
        has_atom && (opt_ior.x > 1.2)
    );
    let s_ax = cross(n, v);
    let pol_az = select(0.0, atan2(s_ax.y, s_ax.x + 1.0e-6), dot(s_ax, s_ax) > 1.0e-8);
    let fres_wax = emf_fresnel_dielectric_stokes4(h_dot_v, wax_ior4, pol_az);
    let f_schlick = f_schlick_vec3(h_dot_v, vec3<f32>(0.036));
    let f_wax4 = select(vec4<f32>(f_schlick.x), fres_wax.refl4, ANVIL_HW_PROFILE >= 1u);

    let wax_rough = clamp(flo_u.cuticle_sif_params.z, 0.06, 0.92);
    let wax_alpha = wax_rough * wax_rough;
    let d_wax = d_ggx_isotropic(n_dot_h, wax_alpha);
    let v_wax = v_smith_ggx_correlated(n_dot_v, max(front_lit, 1.0e-4), wax_alpha);
    let charlie_glaucous = d_charlie_sheen(n_dot_h, clamp(wax_rough + 0.18, 0.15, 0.95));
    let spec4 = f_wax4 * (d_wax * v_wax * front_lit + (charlie_glaucous * 0.06 + sggx_phase * 0.14) * (0.25 + 0.75 * front_lit));

    let diff4 = (vec4<f32>(1.0) - f_wax4) * refl4 * (front_lit * ETALON_INV_PI);

    // Mesophyll dual-sided transmittance on H1..H5.
    var trans_lobe4 = vec4<f32>(0.0);
    if (ANVIL_HW_PROFILE >= 1u) {
        let cos_tr = max(dot(v, -l), 0.0);
        let tr2 = cos_tr * cos_tr;
        let forward_lobe = select(0.52, 0.35 + 0.65 * (tr2 * tr2), ANVIL_HW_PROFILE >= 2u);
        trans_lobe4 = trans4 * (back_lit * forward_lobe * (1.0 - 0.55 * vein) * ETALON_INV_PI);
    }

    // 685nm (PSII) + 740nm (PSI) Solar-Induced Chlorophyll Fluorescence coupled with FLO-05 Farquhar FvCB.
    var sif4 = vec4<f32>(0.0);
    if (ANVIL_HW_PROFILE >= 2u) {
        let par_wm2 = max(dot(inc_rad4.xyz, vec3<f32>(0.34, 0.36, 0.30)), 0.0) * 185.0 * abs(n_dot_l);
        var sink_par: EmfEcologicalFlux16;
        sink_par.uv_par_nir_lwir_wm2 = vec4<f32>(par_wm2 * 0.12, par_wm2, par_wm2 * 0.85, 310.0);
        let leaf_temp_k = select(
            298.15,
            clamp(temp_ita.x, 265.0, 325.0),
            has_atom && (temp_ita.x > 240.0) && (temp_ita.x < 350.0)
        );
        let fvcb = flo05_farquhar_photosynthesis_rate(sink_par, leaf_temp_k, 28.0, 62.0, 118.0);
        let npq_mod = clamp(1.0 - fvcb.y * 0.08, 0.35, 1.0);
        let absorbed_par = dot(vec3<f32>(1.0) - tau_layer.xyz, vec3<f32>(0.36, 0.24, 0.40)) * abs(n_dot_l);
        let d_685 = (lambdas_nm - vec4<f32>(685.0)) * (1.0 / 12.0);
        let d_740 = (lambdas_nm - vec4<f32>(740.0)) * (1.0 / 20.0);
        let sif_basis4 = exp(-0.5 * (d_685 * d_685)) * 0.46 + exp(-0.5 * (d_740 * d_740)) * 0.68;
        let sif_yield = clamp(flo_u.cuticle_sif_params.w, 0.0, 0.35);
        sif4 = sif_basis4 * (absorbed_par * sif_yield * npq_mod) + vec4<f32>(0.0, 0.0, 0.14, 0.24) * (absorbed_par * sif_yield);
    }

    let rad4 = inc_rad4 * (diff4 + spec4 + trans_lobe4) + sif4 * max(dot(inc_rad4, vec4<f32>(0.25)), 0.1);
    let spec_i = max(dot(inc_rad4 * spec4, vec4<f32>(0.25)), 0.0);

    var out_eval: FloProspectBsdfEval;
    out_eval.refl4 = refl4;
    out_eval.trans4 = trans4;
    out_eval.rad4 = max(rad4, vec4<f32>(0.0));
    out_eval.sif4 = max(sif4, vec4<f32>(0.0));
    out_eval.stokes_qu = fres_wax.stokes_qu_ratio * (spec_i * (1.0 - 0.55 * wax_rough));
    return out_eval;
}

// Unified stage-agnostic evaluator covering 100% of FLO-15..28 across compute and fragment stages.
fn flo_rad_evaluate_core(
    surf_pos: vec3<f32>,
    n_world: vec3<f32>,
    t_world: vec3<f32>,
    v_world: vec3<f32>,
    l_world: vec3<f32>,
    lambdas_nm: vec4<f32>,
    atom: M64ConstitutiveAtom,
    inc_wave: Emf64WaveAtom,
    has_atom: bool,
    has_wave: bool,
    is_front_face: bool,
    archetype_sel: u32,
    fissure_cell_f12: vec2<f32>,
    macro_fbm: f32,
    dither01: f32
) -> FloRadiativeEval {
    let n = safe_normalize3(n_world, vec3<f32>(0.0, 0.0, 1.0));
    let t_raw = safe_normalize3(t_world - n * dot(t_world, n), vec3<f32>(1.0, 0.0, 0.0));
    let b_raw = safe_normalize3(cross(n, t_raw), vec3<f32>(0.0, 1.0, 0.0));
    let v = safe_normalize3(v_world, vec3<f32>(0.0, 0.0, 1.0));
    let l = safe_normalize3(l_world, vec3<f32>(0.42, 0.78, 0.45));
    let h = safe_normalize3(v + l, n);

    let time_s = flo_u.time_exposure_grade.x;
    let irr = max(flo_u.sun_dir_irradiance.w, 0.0);
    let octs = flo_rad_noise_octaves();

    let raw_moist_por = unpack2x16unorm(atom.moisture_porosity_packed);
    let raw_dmg_fat = unpack2x16unorm(atom.damage_fatigue_packed);
    let raw_temp_ita = unpack2x16float(atom.temp_kelvin_ita_packed);
    let raw_fiber = oct_decode_normal(unpack2x16snorm(atom.fiber_axis_oct));

    let moisture01 = select(0.42, clamp(raw_moist_por.x, 0.02, 0.98), has_atom);
    let porosity01 = select(0.28, clamp(raw_moist_por.y, 0.02, 0.98), has_atom);
    let damage01 = select(0.15, clamp(raw_dmg_fat.x, 0.0, 1.0), has_atom);
    let fiber_dir = safe_normalize3(select(t_raw, mix(t_raw, raw_fiber, 0.5), has_atom), t_raw);
    let bitan_dir = safe_normalize3(cross(n, fiber_dir), b_raw);

    let base_rad4 = select(vec4<f32>(1.05, 1.18, 1.10, 0.96), max(inc_wave.stokes_i, vec4<f32>(0.0)), has_wave) * irr;
    let wave_q = select(0.0, dot(inc_wave.stokes_q, vec4<f32>(0.25)), has_wave);
    let wave_u = select(0.0, dot(inc_wave.stokes_u, vec4<f32>(0.25)), has_wave);
    let wave_v = select(0.0, inc_wave.log_lambda_stokes_v.w, has_wave);

    let n_dot_v = max(dot(n, v), 1.0e-4);
    let cos_l = clamp(dot(n, l), 0.0, 1.0);
    let n_dot_h = clamp(dot(n, h), 0.0, 1.0);

    // 1. FLO-16 + FLO-17: Seamless Cluster-DAG -> SURF -> IMPOv2 LOD + SGGX Microflake.
    let screen_px = max(flo_u.cam_pos_lod_px.w, 8.0);
    let lod_st = flo_rad_eval_canopy_lod(screen_px, v, fiber_dir, bitan_dir, n, l, h, dither01);

    // 2. FLO-18: Cohesive meadow honami wind-gust wave modulation.
    let wind_xz = flo_u.canopy_wind_gap.xy;
    let wind_speed = length(wind_xz);
    let wind_dir = select(vec2<f32>(1.0, 0.0), wind_xz / max(wind_speed, 1.0e-4), wind_speed > 1.0e-4);
    let honami = flo18_meadow_blade_honami_gust(surf_pos.xz * 4.5, wind_dir, time_s);

    // 3. FLO-20: Full PROSPECT-D + SGGX + Epicuticular Wax + 685/740nm SIF.
    let vein_mask = clamp(1.0 - smoothstep(0.02, 0.14, abs(fissure_cell_f12.y - fissure_cell_f12.x)), 0.0, 1.0);
    let prospect = flo_rad_eval_prospect_bsdf(
        n,
        fiber_dir,
        bitan_dir,
        v,
        l,
        is_front_face,
        lambdas_nm,
        vein_mask * 0.65,
        lod_st.sggx_sigma,
        atom,
        base_rad4,
        has_atom
    );

    // 4. FLO-19 + FLO-08: Canopy spectral sunfleck shadow & volumetric sublayer Beer-Lambert irradiance.
    let gap_frac = clamp(flo_u.canopy_wind_gap.z, 0.0, 1.0);
    let clumping = clamp(flo_u.canopy_wind_gap.w, 0.3, 1.0);
    let steps = flo_rad_canopy_steps();
    let step_inv = 1.0 / f32(steps);
    var sunfleck_acc4 = vec4<f32>(0.0);
    var spore_acc4 = vec4<f32>(0.0);
    var comp_err4 = vec4<f32>(0.0);

    var top_flux: EmfEcologicalFlux16;
    top_flux.uv_par_nir_lwir_wm2 = vec4<f32>(38.0, 340.0, 290.0, 320.0) * max(irr, 0.1);
    let sub_flux = flo08_canopy_sublayer_flux(top_flux, 2.2, clumping, max(cos_l, 0.12));

    // FLO-27: Airborne pollen & fungal basidiospore transport with Henyey-Greenstein forward scattering.
    let cos_scat = clamp(dot(v, -l), -0.995, 0.995);
    let hg_g = 0.62;
    let hg_denom = max(1.0 + hg_g * hg_g - 2.0 * hg_g * cos_scat, 1.0e-3);
    let hg_phase = (1.0 - hg_g * hg_g) / (4.0 * ETALON_PI * hg_denom * sqrt(hg_denom));
    let spore_conc = clamp(flo_u.crypto_fungi_transport.z, 0.0, 2.0);

    for (var s_i: u32 = 0u; s_i < steps; s_i = s_i + 1u) {
        let depth_t = (f32(s_i) + 0.5) * step_inv;
        let local_gap = clamp(gap_frac * (0.45 + 0.55 * honami) + 0.18 * sin(depth_t * 6.2831 + macro_fbm * 3.0), 0.0, 1.0);
        let sf_trans4 = flo19_canopy_sunfleck_spectral_shadow4(lambdas_nm, local_gap, prospect.trans4);

        let advect_p = surf_pos * 3.2 + vec3<f32>(wind_xz.x, 0.15, wind_xz.y) * time_s * 0.35 + vec3<f32>(0.0, depth_t * 1.4, 0.0);
        let plume_dens = max(0.35 + 0.65 * fbm3d(advect_p, min(octs, 3u)), 0.0) * spore_conc;
        let spore_col4 = vec4<f32>(0.42, 0.76, 0.96, 0.84) * (plume_dens * hg_phase * 0.28);

        if (ENABLE_KULISCH_DETERMINISM || (ANVIL_HW_PROFILE >= 4u)) {
            let y_sf = sf_trans4 * step_inv - comp_err4;
            let t_sf = sunfleck_acc4 + y_sf;
            comp_err4 = (t_sf - sunfleck_acc4) - y_sf;
            sunfleck_acc4 = t_sf;
        } else {
            sunfleck_acc4 += sf_trans4 * step_inv;
        }
        spore_acc4 += spore_col4 * step_inv;
    }

    // 5. FLO-15 + FLO-21: Pyrolysis bark insulation, epicormic resprout, and anisotropic fissured rhytidome.
    let fire_temp_k = select(
        max(flo_u.pyrolysis_bark_petal.x, 295.0),
        max(raw_temp_ita.x, flo_u.pyrolysis_bark_petal.x),
        has_atom && (raw_temp_ita.x > 310.0) && (raw_temp_ita.x < 1200.0)
    );
    let bark_thick_cm = clamp(flo_u.pyrolysis_bark_petal.y, 0.15, 16.0);
    let fire_dur_s = max(flo_u.pyrolysis_bark_petal.z, 1.0);
    let pyro_res = flo15_pyrolysis_bark_insulation_epicormic(fire_temp_k, bark_thick_cm, fire_dur_s);
    let char_mask = clamp((fire_temp_k - 520.0) / 360.0 + damage01 * 0.35, 0.0, 1.0);
    let epicormic_sprout = clamp(pyro_res.y * smoothstep(0.15, 0.55, fissure_cell_f12.x), 0.0, 1.0);

    let fissure_u_raw = fract(surf_pos.x * 3.5 + macro_fbm * 0.35);
    let fissure_u_safe = select(min(fissure_u_raw, 0.49), max(fissure_u_raw, 0.51), fissure_u_raw >= 0.5);
    let bark_ribbon = flo21_bark_rhytidome_ribbon_curl(fissure_u_safe, clamp(1.0 - moisture01, 0.0, 1.0));
    let t_dot_h = dot(fiber_dir, h);
    let b_dot_h = dot(bitan_dir, h);
    let bark_aniso_d = d_ggx_anisotropic(n_dot_h, t_dot_h, b_dot_h, 0.18, 0.62);
    let bark_vis = v_smith_ggx_correlated(n_dot_v, max(cos_l, 1.0e-4), 0.40);
    let bark_base4 = mix(
        vec4<f32>(0.11, 0.18, 0.28, 0.36) * bark_ribbon.y,
        vec4<f32>(0.024, 0.025, 0.026, 0.045),
        char_mask
    );
    let epicormic_shoot4 = vec4<f32>(0.08, 0.36, 0.16, 0.62) * (epicormic_sprout * char_mask * 0.65);
    let bark_rad4 = base_rad4 * (bark_base4 * cos_l * ETALON_INV_PI + vec4<f32>(bark_aniso_d * bark_vis * 0.055 * cos_l)) + base_rad4 * epicormic_shoot4;

    // 6. FLO-22: Floral petal conical epidermal papillae micro-lens retro-velvet + UV nectar guide.
    let cone_aspect = clamp(flo_u.pyrolysis_bark_petal.w, 0.5, 3.0);
    let petal_velvet = flo22_petal_conical_epidermal_velvet(clamp(n_dot_v, 0.02, 0.995), clamp(cos_l, 0.005, 1.0), cone_aspect);
    let petal_pigment4 = mix(vec4<f32>(0.14, 0.24, 0.82, 0.68), vec4<f32>(0.06, 0.42, 0.72, 0.58), clamp(macro_fbm + 0.5, 0.0, 1.0));
    let petal_rad4 = base_rad4 * petal_pigment4 * (petal_velvet * ETALON_INV_PI);

    // 7. FLO-23: Poikilohydric bryophyte (moss carpet) & symbiotic foliose/crustose lichen thallus.
    let bryo_hyd = clamp(flo_u.crypto_fungi_transport.x * 0.7 + moisture01 * 0.3, 0.0, 1.0);
    let dry_bryo4 = vec4<f32>(0.16, 0.34, 0.24, 0.48);
    let moss_albedo4 = flo23_bryophyte_poikilohydric_albedo4(dry_bryo4, bryo_hyd);
    let lichen_areole = smoothstep(0.05, 0.22, fissure_cell_f12.y - fissure_cell_f12.x);
    let lichen_thallus4 = mix(vec4<f32>(0.28, 0.38, 0.32, 0.52), vec4<f32>(0.18, 0.52, 0.46, 0.62), lichen_areole);
    let crypto_albedo4 = mix(moss_albedo4, lichen_thallus4, clamp(porosity01 * 0.65 + 0.25 * lichen_areole, 0.0, 1.0));
    let crypto_rad4 = base_rad4 * crypto_albedo4 * (0.28 + 0.72 * cos_l) * ETALON_INV_PI;

    // 8. FLO-24: Fungal mycelium hyphal network & basidiomycete sporocarp lamellae 525nm bioluminescence.
    let gill_angle = atan2(surf_pos.y, surf_pos.x + 1.0e-5);
    let wl_sym525 = vec4<f32>(525.0) + max(abs(lambdas_nm - vec4<f32>(525.0)), vec4<f32>(1.0e-3));
    let luciferin_flux = max(flo_u.crypto_fungi_transport.y, 0.0);
    let f24_biolum4 = flo24_basidiomycete_lamellae_biolum4(wl_sym525, 24.0, gill_angle, luciferin_flux);
    let hypha_ridge = 1.0 - smoothstep(0.02, 0.11, fissure_cell_f12.y - fissure_cell_f12.x);
    let mycelium_sheen = d_charlie_sheen(n_dot_h, 0.38) * 0.14;
    let sporocarp_sss = max(dot(v, -safe_normalize3(l + n * 0.35, l)), 0.0);
    let sss_lobe = sporocarp_sss * sporocarp_sss * sporocarp_sss;
    let fungi_base4 = mix(vec4<f32>(0.48, 0.54, 0.62, 0.65), vec4<f32>(0.68, 0.74, 0.80, 0.75), hypha_ridge);
    let fungi_rad4 = base_rad4 * (fungi_base4 * (cos_l * 0.75 + sss_lobe * 0.45) * ETALON_INV_PI + vec4<f32>(mycelium_sheen)) + f24_biolum4 * 0.85;

    // 9. FLO-25: Aquatic kelp / seagrass pneumatocyst buoyancy & submerged optical BSDF.
    let kelp_sway = flo25_kelp_pneumatocyst_buoyancy_sway(max(surf_pos.y + 0.6, 0.1), time_s * 1.6 + surf_pos.x * 2.5, max(wind_speed, 0.45));
    let water_atten4 = exp(-vec4<f32>(0.04, 0.12, 0.48, 1.45) * (0.4 + kelp_sway.y * 2.5));
    let kelp_rad4 = base_rad4 * water_atten4 * vec4<f32>(0.12, 0.32, 0.22, 0.38) * (0.35 + 0.65 * cos_l);

    // 10. FLO-26: Epicuticular sessile dewdrop / rainwater contact-angle meniscus + Fresnel glint.
    let contact_deg = clamp(flo_u.crypto_fungi_transport.w, 15.0, 170.0);
    let meniscus = flo26_epicuticular_contact_angle_meniscus(contact_deg, 1.8);
    let dew_dome_slope = clamp(meniscus.y / max(meniscus.x, 1.0e-3), 0.05, 1.8);
    let dew_n = safe_normalize3(n + t_raw * (sin(surf_pos.x * 16.0) * 0.45 * dew_dome_slope), n);
    let dew_h = safe_normalize3(v + l, dew_n);
    let dew_fres = emf_fresnel_dielectric_stokes4(clamp(dot(dew_h, v), 0.0, 1.0), vec4<f32>(1.333), 0.4);
    let dew_spec4 = base_rad4 * dew_fres.refl4 * d_ggx_isotropic(clamp(dot(dew_n, dew_h), 0.0, 1.0), 0.025) * 0.32;
    let dew_rad4 = prospect.rad4 * dew_fres.trans4 + dew_spec4;

    // 11. FLO-27: Eucalyptus kino / amber resin spectral Beer-Lambert absorption + pollen/spore plume.
    let kino_abs4 = flo27_kino_resin_amber_absorption4(lambdas_nm, 1.45);
    let exudate_rad4 = base_rad4 * kino_abs4 * (0.35 + 0.65 * cos_l) + spore_acc4 * irr;

    // 12. FLO-28: Forest stand Chave allometric AGB (kg) & Shannon biodiversity entropy H'.
    let stand_agb_sh = flo28_forest_agb_shannon_diversity(
        max(flo_u.stand_allometry_params.x, 2.0),
        max(flo_u.stand_allometry_params.y, 1.5),
        max(flo_u.stand_allometry_params.z, 0.15),
        clamp(flo_u.stand_allometry_params.w, 0.001, 0.999)
    );

    // Composite radiative canopy + bark + bryophyte/lichen + fungi + spore synthesis.
    let lit_foliar4 = prospect.rad4 * sunfleck_acc4 + spore_acc4 * (0.35 * irr);
    let impo_blend4 = mix(lit_foliar4, base_rad4 * prospect.refl4 * (0.35 + 0.65 * cos_l), lod_st.lod_weights.z * 0.45);
    let composite_rad4 =
          impo_blend4 * 0.46
        + bark_rad4 * 0.16
        + petal_rad4 * 0.08
        + crypto_rad4 * 0.12
        + fungi_rad4 * 0.10
        + dew_spec4 * 0.45
        + exudate_rad4 * 0.08;

    // Selective emphasis across all 14 archetypes FLO-15..28 (0..13) or full composite (14+).
    var mat_rad4 = composite_rad4;
    mat_rad4 = select(mat_rad4, bark_rad4, archetype_sel == 0u);                                    // FLO-15
    mat_rad4 = select(mat_rad4, impo_blend4 * (0.72 + 0.28 * lod_st.cdag_cut), archetype_sel == 1u); // FLO-16
    mat_rad4 = select(mat_rad4, impo_blend4, archetype_sel == 2u);                                   // FLO-17
    mat_rad4 = select(mat_rad4, lit_foliar4 * (0.55 + 0.65 * honami), archetype_sel == 3u);          // FLO-18
    mat_rad4 = select(mat_rad4, base_rad4 * sunfleck_acc4 * prospect.refl4, archetype_sel == 4u);    // FLO-19
    mat_rad4 = select(mat_rad4, prospect.rad4, archetype_sel == 5u);                                 // FLO-20
    mat_rad4 = select(mat_rad4, bark_rad4, archetype_sel == 6u);                                     // FLO-21
    mat_rad4 = select(mat_rad4, petal_rad4, archetype_sel == 7u);                                    // FLO-22
    mat_rad4 = select(mat_rad4, crypto_rad4, archetype_sel == 8u);                                   // FLO-23
    mat_rad4 = select(mat_rad4, fungi_rad4, archetype_sel == 9u);                                    // FLO-24
    mat_rad4 = select(mat_rad4, kelp_rad4, archetype_sel == 10u);                                    // FLO-25
    mat_rad4 = select(mat_rad4, dew_rad4, archetype_sel == 11u);                                     // FLO-26
    mat_rad4 = select(mat_rad4, exudate_rad4, archetype_sel == 12u);                                 // FLO-27
    mat_rad4 = select(mat_rad4, impo_blend4 * (0.65 + 0.35 * clamp(stand_agb_sh.y, 0.1, 1.5)), archetype_sel == 13u); // FLO-28

    // Stokes/Mueller polarization fusion with strict physical passivity I^2 >= Q^2 + U^2 + V^2.
    let total_i = max(dot(mat_rad4, vec4<f32>(0.25)), 1.0e-5);
    let raw_quv = vec3<f32>(
        wave_q * 0.20 + prospect.stokes_qu.x + dot(dew_fres.stokes_qu_ratio, vec2<f32>(0.08, 0.0)),
        wave_u * 0.20 + prospect.stokes_qu.y + dot(dew_fres.stokes_qu_ratio, vec2<f32>(0.0, 0.08)),
        wave_v * 0.15
    );
    let passive_quv = emf_enforce_stokes_passivity(total_i, raw_quv);
    let stokes_out = select(
        vec3<f32>(passive_quv.xy, 0.0),
        passive_quv,
        ENABLE_SPECTRAL_STOKES_EMF || (ANVIL_HW_PROFILE >= 4u)
    );

    let redacted = flo_rad_is_sanctuary_redacted(atom.epistemic_flags);
    let anon_rad4 = vec4<f32>(0.045, 0.045, 0.045, 0.045);
    let safe_stokes = select(stokes_out, vec3<f32>(0.0), redacted);
    let dolp_val = select(clamp(length(safe_stokes.xy) / total_i, 0.0, 1.0), 0.0, redacted);

    let uniform_ep = (flo_u.dispatch_flags.z >> 2u) & 3u;
    let ep_primary = select(uniform_ep, (atom.epistemic_flags >> 2u) & 3u, has_atom && ((atom.epistemic_flags & 0xCu) != 0u));

    let sink1_flux = emf_collapse_ecological_band_flux16(mat_rad4, lambdas_nm, 1.0);
    let eco_total_wm2 = sink1_flux.uv_par_nir_lwir_wm2 + sub_flux.uv_par_nir_lwir_wm2 * 0.1;

    var res_out: FloRadiativeEval;
    res_out.rad4 = select(max(mat_rad4, vec4<f32>(0.0)), anon_rad4, redacted);
    res_out.refl4 = prospect.refl4;
    res_out.trans4 = prospect.trans4;
    res_out.sif4 = select(prospect.sif4, vec4<f32>(0.0), redacted);
    res_out.stokes_quv_dolp = vec4<f32>(safe_stokes, dolp_val);
    res_out.lod_telemetry4 = vec4<f32>(lod_st.lod_weights, lod_st.cdag_err_px);
    res_out.eco_flux_wm2 = select(eco_total_wm2, vec4<f32>(0.0), redacted);
    res_out.stand_ecology4 = vec4<f32>(
        stand_agb_sh.x,
        stand_agb_sh.y,
        clamp(dot(spore_acc4, vec4<f32>(0.25)), 0.0, 4.0),
        bryo_hyd
    );
    res_out.pyro_kelvin_meta = vec4<f32>(
        select(pyro_res.x, 293.15, redacted),
        select(pyro_res.y, 0.0, redacted),
        bark_ribbon.x,
        honami
    );
    res_out.epistemic_primary = ep_primary;
    res_out.sanctuary_redacted = select(0u, 1u, redacted);
    return res_out;
}

// ============================================================================
// STAGE 1 (@compute @workgroup_size(64, 1, 1)):
// Evaluates FLO-15..28 over M64ConstitutiveAtom & Emf64WaveAtom buffers with +1-padded 65-slot tile.
// ============================================================================
@compute @workgroup_size(64, 1, 1)
fn cs_flo_radiative_dispatch(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let out_len = arrayLength(&flo_out_emf);
    if (out_len == 0u) {
        return;
    }
    let is_slot_live = gid.x < out_len;
    let safe_idx = min(gid.x, out_len - 1u);

    let atom_count = arrayLength(&flo_m64_atoms);
    let emf_count = arrayLength(&flo_incident_emf);
    let has_atom = atom_count > 0u;
    let has_wave = emf_count > 0u;
    let atom_offset = flo_u.dispatch_flags.w >> 16u;

    var atom_rec: M64ConstitutiveAtom;
    if (has_atom) {
        atom_rec = flo_m64_atoms[min(safe_idx + atom_offset, atom_count - 1u)];
    } else {
        atom_rec.epistemic_flags = flo_u.dispatch_flags.w & 3u;
    }

    var wave_rec: Emf64WaveAtom;
    if (has_wave) {
        wave_rec = flo_incident_emf[min(safe_idx + atom_offset, emf_count - 1u)];
    } else {
        wave_rec.stokes_i = vec4<f32>(1.05, 1.18, 1.10, 0.96);
    }

    let lane_f = f32(safe_idx);
    let ang = lane_f * VOGEL_GOLDEN_ANGLE_RAD;
    let surf_pos = vec3<f32>(cos(ang) * 0.62, sin(ang) * 0.58, 0.24 * sin(lane_f * 0.25));
    let n_fiber = oct_decode_normal(unpack2x16snorm(atom_rec.fiber_axis_oct));
    let n_world = safe_normalize3(
        select(vec3<f32>(surf_pos.x, surf_pos.y, 0.78), mix(vec3<f32>(0.0, 0.25, 0.96), n_fiber, 0.45), has_atom),
        vec3<f32>(0.0, 0.0, 1.0)
    );
    let t_world = branchless_camera_right(n_world);
    let cam_pos = select(
        flo_u.cam_pos_lod_px.xyz,
        vec3<f32>(0.0, 0.2, 2.4),
        dot(flo_u.cam_pos_lod_px.xyz, flo_u.cam_pos_lod_px.xyz) < 1.0e-5
    );
    let v_world = safe_normalize3(cam_pos - surf_pos, vec3<f32>(0.0, 0.15, 0.98));
    let l_world = safe_normalize3(flo_u.sun_dir_irradiance.xyz, vec3<f32>(0.42, 0.78, 0.45));

    let req_arch = flo_u.dispatch_flags.x;
    let arch_id = select(req_arch, safe_idx % 14u, req_arch >= 14u);
    let lens_eff = select(flo_u.dispatch_flags.y, RENDER_LENS_MODE, RENDER_LENS_MODE != 0u);
    let lambdas_nm = emf_stratified_hero_wavelengths4(
        lens_eff,
        vec2<f32>(lane_f, f32(lid.x)),
        flo_u.time_exposure_grade.x * 60.0,
        select(0.0, 0.45, ANVIL_HW_PROFILE >= 3u)
    );

    let cell_f12 = vec2<f32>(0.18 + 0.24 * fract(lane_f * 0.6180339), 0.44 + 0.22 * fract(lane_f * 0.3819660));
    let macro_n = 0.35 * sin(lane_f * 0.73 + flo_u.time_exposure_grade.x * 0.5);
    let dither01 = fract(lane_f * 0.7548776 + f32(lid.x) * 0.5698403);

    let eval_res = flo_rad_evaluate_core(
        surf_pos,
        n_world,
        t_world,
        v_world,
        l_world,
        lambdas_nm,
        atom_rec,
        wave_rec,
        has_atom,
        has_wave,
        true,
        arch_id,
        cell_f12,
        macro_n,
        dither01
    );

    // Populate +1-padded 65-slot shared-memory tiles (index 64u mirrors lane 63u as conflict-free boundary).
    let tile_tag = (eval_res.sanctuary_redacted << 8u) | (eval_res.epistemic_primary << 5u) | (arch_id & 31u);
    wg_flo_rad4[lid.x] = eval_res.rad4;
    wg_flo_flux4[lid.x] = eval_res.eco_flux_wm2;
    wg_flo_quv_sif[lid.x] = vec4<f32>(eval_res.stokes_quv_dolp.xyz, dot(eval_res.sif4, vec4<f32>(0.25)));
    wg_flo_meta[lid.x] = tile_tag;
    if (lid.x == 63u) {
        wg_flo_rad4[64u] = eval_res.rad4;
        wg_flo_flux4[64u] = eval_res.eco_flux_wm2;
        wg_flo_quv_sif[64u] = wg_flo_quv_sif[63u];
        wg_flo_meta[64u] = tile_tag;
    }
    workgroupBarrier();

    var final_rad4 = eval_res.rad4;
    var final_flux4 = eval_res.eco_flux_wm2;
    var final_quv = eval_res.stokes_quv_dolp.xyz;

    if ((ANVIL_HW_PROFILE >= 3u) && (eval_res.sanctuary_redacted == 0u)) {
        // Cooperative lateral canopy sunfleck & pollen/spore dispersion smoothing across neighbors.
        let prev_i = select(0u, lid.x - 1u, lid.x > 0u);
        let next_i = lid.x + 1u;
        let prev_ok = (wg_flo_meta[prev_i] >> 8u) == 0u;
        let next_ok = (wg_flo_meta[next_i] >> 8u) == 0u;
        let w_prev = select(0.0, 0.14, prev_ok);
        let w_next = select(0.0, 0.14, next_ok);
        let w_self = 1.0 - w_prev - w_next;

        if (ENABLE_KULISCH_DETERMINISM || (ANVIL_HW_PROFILE >= 5u)) {
            let t0 = eval_res.rad4 * w_self;
            let a1 = wg_flo_rad4[prev_i] * w_prev;
            let s1 = t0 + a1;
            let c1 = select((a1 - s1) + t0, (t0 - s1) + a1, abs(t0) >= abs(a1));
            let a2 = wg_flo_rad4[next_i] * w_next;
            let s2 = s1 + a2;
            let c2 = select((a2 - s2) + s1, (s1 - s2) + a2, abs(s1) >= abs(a2));
            final_rad4 = max(s2 + (c1 + c2), vec4<f32>(0.0));
        } else {
            final_rad4 = eval_res.rad4 * w_self + wg_flo_rad4[prev_i] * w_prev + wg_flo_rad4[next_i] * w_next;
        }

        final_flux4 = eval_res.eco_flux_wm2 * w_self
            + wg_flo_flux4[prev_i] * w_prev
            + wg_flo_flux4[next_i] * w_next;
        let coupled_quv = eval_res.stokes_quv_dolp.xyz * w_self
            + wg_flo_quv_sif[prev_i].xyz * w_prev
            + wg_flo_quv_sif[next_i].xyz * w_next;
        let mean_i = max(dot(final_rad4, vec4<f32>(0.25)), 1.0e-5);
        final_quv = emf_enforce_stokes_passivity(mean_i, coupled_quv);
    }

    if (is_slot_live) {
        let sink_metric = select(
            eval_res.stand_ecology4.y,
            dot(final_flux4, vec4<f32>(0.25)) * 1.0e-3,
            EMF_OUTPUT_SINK_MODE == 1u
        );
        var out_emf_rec: Emf64WaveAtom;
        out_emf_rec.stokes_i = final_rad4;
        out_emf_rec.stokes_q = vec4<f32>(final_quv.x);
        out_emf_rec.stokes_u = vec4<f32>(final_quv.y);
        out_emf_rec.log_lambda_stokes_v = vec4<f32>(
            log(max(lambdas_nm.x, 1.0)),
            eval_res.lod_telemetry4.w,
            sink_metric + f32(ASSURANCE_CLASS) * 1.0e-4,
            final_quv.z
        );
        flo_out_emf[gid.x] = out_emf_rec;
    }
}

// ============================================================================
// STAGE 2 (@vertex): Zero-VBO 3-vertex fullscreen triangle.
// ============================================================================
@vertex
fn vs_flo_radiative_fullscreen(@builtin(vertex_index) vid: u32) -> FloRadiativeVsOut {
    var vs_out: FloRadiativeVsOut;
    vs_out.pos = vec4<f32>(fullscreen_triangle_ndc(vid), 0.0, 1.0);
    vs_out.uv = fullscreen_triangle_uv(vid);
    return vs_out;
}

// ============================================================================
// STAGE 3 (@fragment): Unconditional fwidth AA + 14-archetype FLO-15..28 present +
// Oklab perceptual grade + AgX/ACES/PBR-Neutral tonemap + Anvil sRGB + IGN dither.
// Strictly never references var<storage, read_write> or var<workgroup> for H0 WebGL2 parity.
// ============================================================================
@fragment
fn fs_flo_radiative_present(
    vs_in: FloRadiativeVsOut,
    @builtin(front_facing) front_facing: bool
) -> @location(0) vec4<f32> {
    let res = max(flo_u.resolution_frame_dither.xy, vec2<f32>(1.0));
    let aspect = res.x / res.y;
    let p_screen = vec2<f32>((vs_in.uv.x * 2.0 - 1.0) * aspect, 1.0 - vs_in.uv.y * 2.0);
    let time_s = flo_u.time_exposure_grade.x;
    let octs = flo_rad_noise_octaves();

    // Unconditional fragment-only fwidth / dpdx / dpdy analytical AA prior to all branching.
    let leaf_half_w = 0.44 * sqrt(max(1.0 - p_screen.y * p_screen.y * 1.12, 1.0e-4));
    let sd_leaf = abs(p_screen.x) - leaf_half_w;
    let sd_foliar_cap = max(sd_leaf, abs(p_screen.y) - 0.84);
    let sd_orb = length(p_screen) - 0.78;
    let leaf_cov = aa_sdf_coverage(sd_foliar_cap);
    let orb_cov = aa_sdf_coverage(sd_orb);
    let orb_rim = aa_sdf_stroke(sd_orb, 0.0035);
    let midrib_aa = aa_sdf_stroke(p_screen.x, 0.010);
    let lateral_vein_aa = aa_isoline_rings(p_screen.y * 9.5 - abs(p_screen.x) * 13.5, 1.0, 1.15);
    let gill_theta = atan2(p_screen.y, p_screen.x + 1.0e-5);
    let lamellae_aa = aa_isoline_rings(gill_theta * (24.0 / ETALON_TAU), 1.0, 1.2);
    let dew_drop_r = length(p_screen - vec2<f32>(0.18, 0.24)) - 0.095;
    let dew_cov = aa_sdf_coverage(dew_drop_r);
    let dew_rim_aa = aa_sdf_stroke(dew_drop_r, 0.004);
    let seam_rings_aa = aa_isoline_rings((vs_in.uv.x + vs_in.uv.y) * 44.0, 1.0, 1.25);
    let bg_grid_aa = aa_pristine_grid2d(p_screen * 4.5, vec2<f32>(0.015, 0.015));

    let cellular_f12 = worley2d_f1f2(p_screen * 18.0 + vec2<f32>(0.0, time_s * 0.02), 0.86);
    let cell_dx = dpdx(cellular_f12.x);
    let cell_dy = dpdy(cellular_f12.x);
    let cell_fw = max(fwidth(cellular_f12.x), 1.0e-5);
    let cell_edge_aa = 1.0 - smoothstep(0.06 - cell_fw, 0.06 + cell_fw, cellular_f12.y - cellular_f12.x);
    let macro_fbm = fbm2d(p_screen * 7.5 + vec2<f32>(time_s * 0.04, 0.0), octs);
    let fbm_dx = dpdx(macro_fbm);
    let fbm_dy = dpdy(macro_fbm);

    let z_dome = sqrt(max(0.6084 - dot(p_screen, p_screen), 0.002));
    let n_base = safe_normalize3(vec3<f32>(p_screen.x, p_screen.y, z_dome), vec3<f32>(0.0, 0.0, 1.0));
    let relief_bump = vec3<f32>(-cell_dx - fbm_dx * 0.4, -cell_dy - fbm_dy * 0.4, 0.0) * 1.15;
    let n_world = safe_normalize3(n_base + relief_bump * orb_cov, n_base);
    let t_world = safe_normalize3(vec3<f32>(-n_world.y, n_world.x, 0.14 * macro_fbm), vec3<f32>(1.0, 0.0, 0.0));

    let cam_pos = select(
        flo_u.cam_pos_lod_px.xyz,
        vec3<f32>(0.0, 0.2, 2.4),
        dot(flo_u.cam_pos_lod_px.xyz, flo_u.cam_pos_lod_px.xyz) < 1.0e-5
    );
    let surf_pos = vec3<f32>(p_screen * 0.85, z_dome * 0.58);
    let v_world = safe_normalize3(cam_pos - surf_pos, vec3<f32>(0.0, 0.0, 1.0));
    let l_world = safe_normalize3(flo_u.sun_dir_irradiance.xyz, vec3<f32>(0.42, 0.78, 0.45));

    // Read-only storage buffer fetches (lowered by Prism to RGBA32UI usampler2D on H0 WebGL2).
    let atom_count = arrayLength(&flo_m64_atoms);
    let emf_count = arrayLength(&flo_incident_emf);
    let has_atom = atom_count > 0u;
    let has_wave = emf_count > 0u;
    let tile_sel = u32(clamp(floor(vs_in.uv.x * 14.0), 0.0, 13.0));
    let atom_offset = flo_u.dispatch_flags.w >> 16u;

    var atom_rec: M64ConstitutiveAtom;
    if (has_atom) {
        atom_rec = flo_m64_atoms[min(tile_sel + atom_offset, atom_count - 1u)];
    } else {
        atom_rec.epistemic_flags = flo_u.dispatch_flags.w & 3u;
    }

    var wave_rec: Emf64WaveAtom;
    if (has_wave) {
        wave_rec = flo_incident_emf[min(tile_sel + atom_offset, emf_count - 1u)];
    } else {
        wave_rec.stokes_i = vec4<f32>(1.05, 1.18, 1.10, 0.96);
    }

    let req_arch = flo_u.dispatch_flags.x;
    let arch_id = select(req_arch, tile_sel, req_arch >= 14u);
    let lens_mode = select(flo_u.dispatch_flags.y, RENDER_LENS_MODE, RENDER_LENS_MODE != 0u);
    let frame_idx = u32(max(round(flo_u.resolution_frame_dither.z), 0.0));
    let lambdas_nm = emf_stratified_hero_wavelengths4(
        lens_mode,
        vs_in.pos.xy,
        f32(frame_idx & 63u),
        select(0.0, 0.35, ANVIL_HW_PROFILE >= 3u)
    );
    let dither_ign01 = ign_noise(vs_in.pos.xy, f32(frame_idx & 63u));

    let eval_res = flo_rad_evaluate_core(
        surf_pos,
        n_world,
        t_world,
        v_world,
        l_world,
        lambdas_nm,
        atom_rec,
        wave_rec,
        has_atom,
        has_wave,
        front_facing,
        arch_id,
        cellular_f12,
        macro_fbm,
        dither_ign01
    );

    let photopic_rgb = emf_collapse_tristimulus_rgba16f(eval_res.rad4, lambdas_nm, vec4<f32>(1.0)).xyz;
    var wave_samp: EmfWaveSample;
    wave_samp.radiance4 = eval_res.rad4;
    wave_samp.stokes_quv = eval_res.stokes_quv_dolp.xyz;
    wave_samp.kelvin_hint = eval_res.pyro_kelvin_meta.x;
    wave_samp.band_mask = EMF_BAND_ALL_BIOPHYSICAL;
    wave_samp.source_class = EMF_SRC_CONSTITUTIVE_BIOPHYSICAL;

    var specimen_rgb = photopic_rgb;
    if (lens_mode == 1u) {
        // PROSPECT-D Red-Edge NDVI + SWIR Hydration + 685/740nm SIF Fluorescence Lens.
        let r_red = eval_res.refl4.z;
        let r_nir = eval_res.refl4.w;
        let ndvi = (r_nir - r_red) / max(r_nir + r_red, 1.0e-4);
        let sif_mag = clamp(dot(eval_res.sif4, vec4<f32>(0.5)), 0.0, 1.0);
        let ndvi_col = oklab_mix_linear(vec3<f32>(0.68, 0.28, 0.08), vec3<f32>(0.10, 0.88, 0.26), clamp(ndvi * 0.5 + 0.5, 0.0, 1.0));
        specimen_rgb = mix(ndvi_col, vec3<f32>(1.15, 0.22, 0.48), sif_mag);
    } else if (lens_mode == 2u) {
        // Canopy Cluster-DAG (CDAG) -> SURF -> IMPOv2 LOD Regime Diagnostic Lens.
        let lod_rgb = vec3<f32>(
            eval_res.lod_telemetry4.x * 0.92,
            eval_res.lod_telemetry4.y * 0.88,
            eval_res.lod_telemetry4.z * 0.96
        );
        specimen_rgb = mix(photopic_rgb * 0.25, lod_rgb, 0.78);
    } else if (lens_mode == 3u) {
        // Pollinator UV + Petal Velvet & Dewdrop Meniscus Standpoint.
        specimen_rgb = emf_project_standpoint_linear_srgb(
            wave_samp,
            lambdas_nm,
            EMF_STANDPOINT_POLLINATOR_UV_BG,
            seam_rings_aa
        );
    } else if (lens_mode == 4u) {
        // LWIR Thermal & Bark Pyrolysis Cambium Survival Ironbow Lens.
        let cambium_t = clamp((eval_res.pyro_kelvin_meta.x - 290.0) / 80.0, 0.0, 1.0);
        specimen_rgb = emf_thermal_ironbow_linear(cambium_t);
    } else if (lens_mode == 5u) {
        // Stokes Polarimetric Epicuticular Wax & Spore Scattering Lens.
        specimen_rgb = emf_project_standpoint_linear_srgb(
            wave_samp,
            lambdas_nm,
            EMF_STANDPOINT_STOKES_POLARIMETRIC,
            seam_rings_aa
        );
    } else if (lens_mode == 6u) {
        // Forest Stand Ecological Flux (PAR/NIR) & AGB / Shannon Entropy Lens.
        let par_t = clamp(eval_res.eco_flux_wm2.y / 420.0, 0.0, 1.0);
        let div_t = clamp(eval_res.stand_ecology4.y * 0.65, 0.0, 1.0);
        specimen_rgb = oklab_mix_linear(vec3<f32>(0.05, 0.20, 0.14), vec3<f32>(0.32, 0.96, 0.44), par_t) * (0.45 + 0.65 * div_t);
    } else if (lens_mode >= 7u) {
        // Schema-134 Biophysical Passivity & Provenance Audit Lens.
        specimen_rgb = emf_project_standpoint_linear_srgb(
            wave_samp,
            lambdas_nm,
            EMF_STANDPOINT_SCHEMA134_AUDIT,
            seam_rings_aa
        );
    }

    // Analytical AA micro-structure accents (leaf venation, fungal lamellae, cellular lichen borders, dew meniscus).
    let vein_accent = max(midrib_aa, lateral_vein_aa * 0.65) * leaf_cov;
    let bio_struct = mix(specimen_rgb, specimen_rgb * 1.18 + vec3<f32>(0.02, 0.06, 0.03), vein_accent * 0.25 + cell_edge_aa * 0.16);
    let gill_accent = mix(bio_struct, bio_struct + vec3<f32>(0.04, 0.18, 0.08) * lamellae_aa, select(0.0, 0.45, (arch_id == 9u) || (req_arch >= 14u)));
    let dew_accent = mix(gill_accent, gill_accent * 1.15 + vec3<f32>(0.14, 0.18, 0.22) * dew_rim_aa, dew_cov * 0.55);

    let safe_specimen = select(dew_accent, vec3<f32>(0.045, 0.045, 0.045), eval_res.sanctuary_redacted != 0u);
    let specimen_mask = select(orb_cov, max(orb_cov * 0.35, leaf_cov), (arch_id == 5u) || (arch_id == 11u));
    let bg_rgb = mix(vec3<f32>(0.010, 0.018, 0.014), vec3<f32>(0.022, 0.038, 0.028), bg_grid_aa * 0.42);
    let composited = mix(bg_rgb, safe_specimen, specimen_mask) + vec3<f32>(0.08, 0.22, 0.14) * orb_rim * 0.28;

    let graded = grade_oklab_perceptual(
        composited,
        flo_u.time_exposure_grade.y,
        flo_u.time_exposure_grade.z,
        flo_u.time_exposure_grade.w
    );
    let curve_id = flo_u.dispatch_flags.z & 3u;
    let mapped = flo_rad_tonemap_curve(graded, curve_id, 0.0);
    let encode_srgb = (COLOR_OUTPUT_ENCODING == 0u) || (COLOR_OUTPUT_ENCODING == 2u);
    let encoded = select(mapped, linear_to_srgb_exact(mapped), encode_srgb);

    let dither_tri = flo_rad_ign_dither_triangle(vs_in.pos.xy, frame_idx);
    let dither_amp = flo_u.resolution_frame_dither.w / 255.0;
    let dither_rgb = vec3<f32>(dither_tri, -dither_tri * 0.85, dither_tri * 0.92) * dither_amp;
    return vec4<f32>(clamp(encoded + dither_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
