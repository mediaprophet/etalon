// Reference Forged Kernel: BIO-27 (`etalon.bio.multilayer_skin_spectral_bssrdf`) + BIO-30 Sanctuary Shield
// Standard: STD-ETALON-WESL-SOTA-2026-12-12
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

import etalon::anvil::overrides::{
    ANVIL_HW_PROFILE,
    RENDER_LENS_MODE,
    SANCTUARY_VIS_ONLY_GATE,
    ENABLE_SPECTRAL_STOKES_EMF,
    COLOR_OUTPUT_ENCODING
};
import etalon::std::containers::{
    M64ConstitutiveAtom,
    Emf64WaveAtom,
    BifurcationContext16
};
import etalon::std::math::{
    ETALON_INV_PI,
    safe_normalize3,
    branchless_camera_right,
    oct_decode_normal,
    fullscreen_triangle_ndc,
    fullscreen_triangle_uv
};
import etalon::std::noise::{worley2d_f1f2};
import etalon::std::color::{grade_oklab_perceptual, master_display_output};
import etalon::std::pbr::{d_ggx_isotropic, v_smith_ggx_correlated, f_schlick_vec3};
import etalon::std::sdf_aa::{aa_sdf_coverage, aa_sdf_stroke, aa_isoline_rings};
import etalon::std::emf_core::{
    EMF_BAND_ALL_BIOPHYSICAL,
    EMF_SRC_CONSTITUTIVE_BIOPHYSICAL,
    emf_stratified_hero_wavelengths4,
    emf_enforce_stokes_passivity
};
import etalon::std::emf_optics::{emf_fresnel_dielectric_stokes4};
import etalon::std::emf_shifts::{emf_planck_spectral_radiance4};
import etalon::std::emf_observer::{
    EmfWaveSample,
    emf_collapse_tristimulus_rgba16f,
    emf_thermal_ironbow_linear
};

// 16-byte-aligned uniform block (96 bytes, zero unpadded vec3 traps)
struct TissuePhysiologyUniforms {
    melanin_eu: f32,
    melanin_pheo: f32,
    oxy_hb: f32,
    deoxy_hb: f32,
    sebaceous_roughness: f32,
    epidermis_thickness_mm: f32,
    dermis_scatter_scale: f32,
    epistemic_sigma: f32,
    skin_temp_kelvin: f32,
    curvature_inv_mm: f32,
    time_s: f32,
    sanctuary_flags: u32,
    light_dir_intensity: vec4<f32>,
    cam_pos_exposure: vec4<f32>,
    resolution_frame: vec4<f32>,
};

struct Bio27VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct Bio27KmLayer4 {
    refl4: vec4<f32>,
    trans4: vec4<f32>,
};

struct Bio27SpectralEval {
    radiance4: vec4<f32>,
    stokes_quv: vec3<f32>,
    kelvin: f32,
    eff_albedo4: vec4<f32>,
    dipole_mfp_mm: vec3<f32>,
    sanctuary_redacted: u32,
};

@group(0) @binding(0) var<uniform> tissue: TissuePhysiologyUniforms;
@group(0) @binding(1) var<storage, read> bio_m64_atoms: array<M64ConstitutiveAtom>;
@group(0) @binding(2) var<storage, read> bio_incident_emf: array<Emf64WaveAtom>;
@group(0) @binding(3) var<storage, read_write> bio_out_emf: array<Emf64WaveAtom>;

// +1-padded workgroup shared-memory tiles (64 + 1 = 65) eliminating bank conflicts
var<workgroup> bio27_tile_rad4: array<vec4<f32>, 65>;
var<workgroup> bio27_tile_epistemic: array<u32, 65>;
var<workgroup> bio27_tile_mfp: array<vec4<f32>, 65>;

// Hero wavelengths (nm): [450nm Blue, 540nm Green/Hb-alpha, 610nm Orange-Red, 700nm Deep-Red/NIR]
fn bio27_hero_wavelengths4() -> vec4<f32> {
    return vec4<f32>(450.0, 540.0, 610.0, 700.0);
}

// Epidermal spectral absorption coefficient (mm^-1): eumelanin + pheomelanin + baseline stratum corneum
fn bio27_epidermis_absorption_inv_mm(lambda_nm: vec4<f32>, mel_eu: f32, mel_pheo: f32) -> vec4<f32> {
    let wl = clamp(lambda_nm, vec4<f32>(320.0), vec4<f32>(1600.0));
    let mu_eu = 6.6e10 * pow(wl, vec4<f32>(-3.33));
    let mu_pheo = 2.9e14 * pow(wl, vec4<f32>(-4.75));
    let f_eu = clamp(mel_eu, 0.0, 0.45);
    let f_pheo = clamp(mel_pheo, 0.0, 0.45);
    let f_mel_total = clamp(f_eu + f_pheo, 0.002, 0.48);
    let mu_base = vec4<f32>(0.0244) + 8.53 * exp(-(wl - vec4<f32>(154.0)) / 66.2);
    return f_eu * mu_eu + f_pheo * mu_pheo + (1.0 - f_mel_total) * mu_base;
}

// Dermal spectral absorption coefficient (mm^-1): oxy-hemoglobin (418/542/577nm) + deoxy-hemoglobin (430/555/760nm)
fn bio27_dermis_absorption_inv_mm(lambda_nm: vec4<f32>, oxy_hb: f32, deoxy_hb: f32) -> vec4<f32> {
    let d_soret_oxy = (lambda_nm - vec4<f32>(418.0)) * 0.052;
    let d_q_oxy_a = (lambda_nm - vec4<f32>(542.0)) * 0.075;
    let d_q_oxy_b = (lambda_nm - vec4<f32>(577.0)) * 0.085;
    let d_soret_deoxy = (lambda_nm - vec4<f32>(430.0)) * 0.048;
    let d_q_deoxy_a = (lambda_nm - vec4<f32>(555.0)) * 0.052;
    let d_q_deoxy_b = (lambda_nm - vec4<f32>(760.0)) * 0.034;

    let soret_oxy = exp(-0.5 * (d_soret_oxy * d_soret_oxy)) * 13.5;
    let q_oxy = (
        exp(-0.5 * (d_q_oxy_a * d_q_oxy_a)) +
        exp(-0.5 * (d_q_oxy_b * d_q_oxy_b))
    ) * 3.85;
    let soret_deoxy = exp(-0.5 * (d_soret_deoxy * d_soret_deoxy)) * 12.2;
    let q_deoxy = exp(-0.5 * (d_q_deoxy_a * d_q_deoxy_a)) * 4.15
                + exp(-0.5 * (d_q_deoxy_b * d_q_deoxy_b)) * 0.68;
    let c_oxy = clamp(oxy_hb, 0.0005, 0.14);
    let c_deoxy = clamp(deoxy_hb, 0.0005, 0.14);
    let mu_base_derm = vec4<f32>(0.028) + smoothstep(vec4<f32>(900.0), vec4<f32>(1450.0), lambda_nm) * 0.45;
    return c_oxy * (soret_oxy + q_oxy) + c_deoxy * (soret_deoxy + q_deoxy) + mu_base_derm;
}

// Overflow-free two-flux Kubelka-Munk layer reflectance & transmittance (R + T <= 1.0 - 1e-5)
fn bio27_kubelka_munk_layer4(
    mu_a_inv_mm: vec4<f32>,
    mu_s_prime_inv_mm: vec4<f32>,
    thickness_mm: f32
) -> Bio27KmLayer4 {
    let k_km = 2.0 * max(mu_a_inv_mm, vec4<f32>(1.0e-5));
    let s_km = max(0.75 * max(mu_s_prime_inv_mm, vec4<f32>(0.02)), vec4<f32>(1.0e-4));
    let a = vec4<f32>(1.0) + k_km / s_km;
    let b = sqrt(max(a * a - vec4<f32>(1.0), vec4<f32>(1.0e-6)));
    let d = clamp(thickness_mm, 0.005, 12.0);
    let bsd = clamp(b * s_km * d, vec4<f32>(1.0e-5), vec4<f32>(24.0));
    let e1 = exp(-bsd);
    let e2 = e1 * e1;
    let denom = max(a * (vec4<f32>(1.0) - e2) + b * (vec4<f32>(1.0) + e2), vec4<f32>(1.0e-5));

    var out: Bio27KmLayer4;
    out.refl4 = clamp((vec4<f32>(1.0) - e2) / denom, vec4<f32>(0.0), vec4<f32>(0.99999));
    out.trans4 = clamp((2.0 * b * e1) / denom, vec4<f32>(0.0), vec4<f32>(0.99999) - out.refl4);
    return out;
}

// Jensen et al. dipole diffusion BSSRDF radial reflectance kernel (mm^-2)
fn bio27_dipole_diffusion_bssrdf(
    r_mm: f32,
    mu_a: vec3<f32>,
    mu_s_prime: vec3<f32>,
    ior_rel: f32
) -> vec3<f32> {
    let mu_t_p = max(mu_a + mu_s_prime, vec3<f32>(0.02));
    let alpha_p = mu_s_prime / mu_t_p;
    let eta = clamp(ior_rel, 1.05, 1.85);
    let f_dr = clamp(-1.440 / (eta * eta) + 0.710 / eta + 0.668 + 0.0636 * eta, 0.02, 0.92);
    let a_bound = (1.0 + f_dr) / max(1.0 - f_dr, 0.02);
    let d_diff = 1.0 / (3.0 * mu_t_p);
    let sigma_tr = sqrt(max(mu_a / max(d_diff, vec3<f32>(1.0e-4)), vec3<f32>(1.0e-4)));
    let z_r = 1.0 / mu_t_p;
    let z_v = z_r * (1.0 + (4.0 / 3.0) * a_bound);
    let r2 = max(r_mm * r_mm, 1.0e-4);
    let d_r = sqrt(vec3<f32>(r2) + z_r * z_r);
    let d_v = sqrt(vec3<f32>(r2) + z_v * z_v);
    let term_r = z_r * (vec3<f32>(1.0) + sigma_tr * d_r) * exp(-sigma_tr * d_r) / max(d_r * d_r * d_r, vec3<f32>(1.0e-5));
    let term_v = z_v * (vec3<f32>(1.0) + sigma_tr * d_v) * exp(-sigma_tr * d_v) / max(d_v * d_v * d_v, vec3<f32>(1.0e-5));
    return clamp((alpha_p * (0.25 * ETALON_INV_PI)) * (term_r + term_v), vec3<f32>(0.0), vec3<f32>(4.0));
}

// Decodes M64ConstitutiveAtom packed epistemic metadata into BifurcationContext16
fn bio27_epistemic_from_atom(atom: M64ConstitutiveAtom) -> BifurcationContext16 {
    var ctx: BifurcationContext16;
    ctx.mask_low = atom.epistemic_flags;
    ctx.mask_high = atom.ontology_qhash_low;
    ctx.epistemic_primary = (atom.epistemic_flags >> 2u) & 3u;
    ctx.confidence_alpha = clamp(1.0 - clamp(tissue.epistemic_sigma, 0.0, 1.0), 0.0, 1.0);
    return ctx;
}

// Fail-closed BIO-30 Sanctuary Natural-Person Gate predicate
fn bio27_is_sanctuary_redacted(atom_epistemic_flags: u32) -> bool {
    let is_natural_person = ((tissue.sanctuary_flags & 1u) != 0u) || ((atom_epistemic_flags & 3u) != 0u);
    let explicit_clinical_session = (tissue.sanctuary_flags & 2u) != 0u;
    return is_natural_person && (SANCTUARY_VIS_ONLY_GATE || (!explicit_clinical_session));
}

// Pure stage-agnostic tissue spectral evaluation (valid in both @compute and @fragment)
fn evaluate_tissue_spectral_core(
    n_world: vec3<f32>,
    v_world: vec3<f32>,
    l_world: vec3<f32>,
    lambdas_nm: vec4<f32>,
    atom: M64ConstitutiveAtom,
    wave: Emf64WaveAtom,
    epistemic: BifurcationContext16
) -> Bio27SpectralEval {
    let n = safe_normalize3(n_world, vec3<f32>(0.0, 1.0, 0.0));
    let v = safe_normalize3(v_world, vec3<f32>(0.0, 0.0, 1.0));
    let l = safe_normalize3(l_world, vec3<f32>(0.0, 1.0, 0.0));
    let h = safe_normalize3(l + v, n);

    let n_dot_l = dot(n, l);
    let front_l = max(n_dot_l, 0.0);
    let n_dot_v = max(dot(n, v), 1.0e-4);
    let n_dot_h = clamp(dot(n, h), 0.0, 1.0);
    let h_dot_v = clamp(dot(h, v), 0.0, 1.0);

    // Unpack Matter-64 physiological properties (temp_kelvin, ita, moisture, ior)
    let temp_ita = unpack2x16float(atom.temp_kelvin_ita_packed);
    let moist_por = unpack2x16unorm(atom.moisture_porosity_packed);
    let opt_ior = unpack2x16float(atom.optical_ior_packed);
    let skin_kelvin = select(tissue.skin_temp_kelvin, temp_ita.x, temp_ita.x > 180.0 && temp_ita.x < 380.0);
    let stratum_ior = select(1.46, clamp(opt_ior.x, 1.33, 1.65), opt_ior.x > 1.2);
    let hydration = clamp(moist_por.x, 0.05, 0.95);

    // GGX sebaceous lipid clearcoat + Smith correlated visibility + dielectric Stokes Fresnel
    let rough_seb = clamp(tissue.sebaceous_roughness * mix(1.0, 0.72, hydration), 0.045, 0.92);
    let alpha_seb = rough_seb * rough_seb;
    let d_ggx = d_ggx_isotropic(n_dot_h, alpha_seb);
    let vis_smith = v_smith_ggx_correlated(n_dot_v, max(front_l, 1.0e-4), alpha_seb);
    let s_axis = cross(n, v);
    let pol_az = select(0.0, atan2(s_axis.y, s_axis.x + 1.0e-6), dot(s_axis, s_axis) > 1.0e-8);
    let fres_coat = emf_fresnel_dielectric_stokes4(h_dot_v, vec4<f32>(stratum_ior), pol_az);
    let spec_coat4 = fres_coat.refl4 * (d_ggx * vis_smith * front_l);

    // Epidermal & dermal absorption + reduced scattering
    let ita_scale = clamp(1.0 - temp_ita.y * 0.004, 0.35, 1.65);
    let mel_eu = clamp(tissue.melanin_eu * ita_scale, 0.001, 0.44);
    let mel_pheo = clamp(tissue.melanin_pheo, 0.0, 0.35);
    let mu_epi = bio27_epidermis_absorption_inv_mm(lambdas_nm, mel_eu, mel_pheo);
    let mu_derm = bio27_dermis_absorption_inv_mm(lambdas_nm, tissue.oxy_hb, tissue.deoxy_hb);
    let scat_scale = clamp(tissue.dermis_scatter_scale, 0.25, 3.0);
    let mu_s_prime = 2.2 * scat_scale * pow(clamp(lambdas_nm, vec4<f32>(320.0), vec4<f32>(1600.0)) / 550.0, vec4<f32>(-1.42));

    let d_epi_mm = clamp(tissue.epidermis_thickness_mm, 0.02, 0.45);
    let path_epi = d_epi_mm / max(n_dot_v, 0.18);
    let km_epi = bio27_kubelka_munk_layer4(mu_epi, mu_s_prime * 0.65, path_epi);
    let km_derm = bio27_kubelka_munk_layer4(mu_derm, mu_s_prime, 1.6);

    // Subsurface dipole mean free path for red/green/blue dermal transport
    let mfp_rgb = 1.0 / sqrt(max(3.0 * mu_derm.zyx * (mu_derm.zyx + mu_s_prime.zyx), vec3<f32>(0.02)));
    let dipole_tap = bio27_dipole_diffusion_bssrdf(0.38 / max(tissue.curvature_inv_mm, 0.15), mu_derm.zyx, mu_s_prime.zyx, stratum_ior);

    // Coupled two-layer Kubelka-Munk + dipole BSSRDF effective reflectance (strictly passive <= 1.0)
    let two_layer_denom = max(vec4<f32>(1.0) - km_epi.refl4 * km_derm.refl4, vec4<f32>(0.05));
    let km_coupled4 = clamp(
        km_epi.refl4 + (km_epi.trans4 * km_epi.trans4 * km_derm.refl4) / two_layer_denom,
        vec4<f32>(0.0),
        vec4<f32>(0.999)
    );

    let wave_rad4 = max(wave.stokes_i, vec4<f32>(0.0)) * max(tissue.light_dir_intensity.w, 0.0);
    let wrap_sss = clamp((n_dot_l + 0.36 * clamp(tissue.curvature_inv_mm, 0.15, 2.2)) / 1.36, 0.0, 1.0);

    var rad4 = vec4<f32>(0.0);
    var stokes_quv = vec3<f32>(0.0);

    if (ANVIL_HW_PROFILE >= 4u) {
        // H5 Exhibition Cinema & H4 Workstation: Multi-layer Kubelka-Munk + Dipole BSSRDF + Stokes EMF-64
        let dipole_w4 = vec4<f32>(dipole_tap.z, dipole_tap.y, dipole_tap.x, dipole_tap.x * 1.15);
        let sss_lobe4 = clamp(mix(km_coupled4, km_coupled4 * (0.65 + 0.55 * dipole_w4), 0.45), vec4<f32>(0.0), vec4<f32>(0.999));
        let diff_term4 = wave_rad4 * sss_lobe4 * fres_coat.trans4 * wrap_sss * ETALON_INV_PI;
        let spec_term4 = wave_rad4 * spec_coat4;
        rad4 = diff_term4 + spec_term4;

        let spec_i = dot(spec_term4, vec4<f32>(0.25));
        let depol = clamp(1.0 - 0.65 * rough_seb, 0.15, 1.0);
        let raw_quv = vec3<f32>(fres_coat.stokes_qu_ratio * (spec_i * depol), wave.log_lambda_stokes_v.w * 0.15 * spec_i);
        let i_total = max(dot(rad4, vec4<f32>(0.25)), 1.0e-6);
        let enforced = emf_enforce_stokes_passivity(i_total, raw_quv);
        stokes_quv = select(vec3<f32>(enforced.xy, 0.0), enforced, ENABLE_SPECTRAL_STOKES_EMF || (ANVIL_HW_PROFILE == 5u));
    } else if (ANVIL_HW_PROFILE >= 1u) {
        // H3 Hybrid, H2 iGPU & H1 Mobile: Dual-lobe Kubelka-Munk wrap SSS + GGX sebaceous coat
        let wrap_r = clamp((n_dot_l + 0.42 * clamp(tissue.curvature_inv_mm, 0.15, 2.0)) / 1.42, 0.0, 1.0);
        let wrap_gb = clamp((n_dot_l + 0.16) / 1.16, 0.0, 1.0);
        let lobe4 = vec4<f32>(wrap_gb, wrap_gb, wrap_r, wrap_r);
        let diff_term4 = wave_rad4 * km_coupled4 * fres_coat.trans4 * lobe4 * ETALON_INV_PI;
        let spec_term4 = wave_rad4 * spec_coat4;
        rad4 = diff_term4 + spec_term4;
        let spec_i = dot(spec_term4, vec4<f32>(0.25));
        stokes_quv = vec3<f32>(fres_coat.stokes_qu_ratio * (spec_i * 0.5), 0.0);
    } else {
        // H0 Browser WASM / WebGL2 Baseline: Analytic wrap diffuse + Schlick clearcoat proxy
        let fast_wrap = clamp((n_dot_l + 0.30) * 0.76923, 0.0, 1.0);
        let f_schlick = f_schlick_vec3(h_dot_v, vec3<f32>(0.036));
        let fast_alb4 = clamp(km_coupled4, vec4<f32>(0.02), vec4<f32>(0.92));
        rad4 = wave_rad4 * (fast_alb4 * fast_wrap * (1.0 - f_schlick.x) * ETALON_INV_PI + vec4<f32>(f_schlick.x * 0.25 * front_l));
        stokes_quv = vec3<f32>(0.0);
    }

    // Enforce BIO-30 Sanctuary fail-closed zero-egress silhouette override
    let redacted = bio27_is_sanctuary_redacted(epistemic.mask_low);
    let anon_rad4 = vec4<f32>(0.045, 0.045, 0.045, 0.045);

    var out: Bio27SpectralEval;
    out.radiance4 = select(max(rad4, vec4<f32>(0.0)), anon_rad4, redacted);
    out.stokes_quv = select(stokes_quv, vec3<f32>(0.0), redacted);
    out.kelvin = select(skin_kelvin, 293.15, redacted);
    out.eff_albedo4 = select(km_coupled4, vec4<f32>(0.045), redacted);
    out.dipole_mfp_mm = select(mfp_rgb, vec3<f32>(0.25), redacted);
    out.sanctuary_redacted = select(0u, 1u, redacted);
    return out;
}

// Fragment-stage tissue evaluator with uniform fwidth analytical AA epistemic seam lens
fn evaluate_tissue_shading(
    n_world: vec3<f32>,
    v_world: vec3<f32>,
    l_world: vec3<f32>,
    screen_xy: vec2<f32>,
    epistemic: BifurcationContext16,
    atom_idx: u32,
    emf_idx: u32
) -> vec4<f32> {
    // Compute fwidth-based AA seam isolines unconditionally before any non-uniform control flow
    let seam_phase = (screen_xy.x + screen_xy.y) * 0.0625;
    let seam_rings = aa_isoline_rings(seam_phase, 1.0, 1.25);
    let conf_field = screen_xy.x * 0.015625;
    let fw_conf = max(fwidth(conf_field), 1.0e-5);
    let stipple_aa = 1.0 - smoothstep(0.45 - fw_conf, 0.45 + fw_conf, fract(seam_phase));

    let atom_count = arrayLength(&bio_m64_atoms);
    let emf_count = arrayLength(&bio_incident_emf);
    var atom: M64ConstitutiveAtom;
    if (atom_count > 0u) {
        atom = bio_m64_atoms[min(atom_idx, atom_count - 1u)];
    } else {
        atom.epistemic_flags = epistemic.mask_low;
    }

    var wave: Emf64WaveAtom;
    if (emf_count > 0u) {
        wave = bio_incident_emf[min(emf_idx, emf_count - 1u)];
    } else {
        wave.stokes_i = vec4<f32>(1.15, 1.25, 1.18, 0.92);
        wave.stokes_q = vec4<f32>(0.0);
        wave.stokes_u = vec4<f32>(0.0);
        wave.log_lambda_stokes_v = vec4<f32>(log(450.0), 0.15, 10.0, 0.0);
    }

    let lambdas_nm = bio27_hero_wavelengths4();
    let eval_res = evaluate_tissue_spectral_core(n_world, v_world, l_world, lambdas_nm, atom, wave, epistemic);

    if (RENDER_LENS_MODE == 1u) {
        // Epistemic Honesty Seam Lens: Empirical=Green, Hypothesis=Blue, Counterfactual=Amber, Fictional=Purple
        var seam_rgb = vec3<f32>(0.70, 0.20, 0.80);
        seam_rgb = select(seam_rgb, vec3<f32>(0.18, 0.78, 0.32), epistemic.epistemic_primary == 0u);
        seam_rgb = select(seam_rgb, vec3<f32>(0.20, 0.45, 0.92), epistemic.epistemic_primary == 1u);
        seam_rgb = select(seam_rgb, vec3<f32>(0.92, 0.52, 0.12), epistemic.epistemic_primary == 2u);
        let unc_sigma = clamp(max(1.0 - epistemic.confidence_alpha, tissue.epistemic_sigma), 0.0, 1.0);
        let seam_highlight = clamp(unc_sigma * 1.5, 0.0, 1.0);
        let hatched = mix(seam_rgb, seam_rgb * (0.42 + 0.58 * mix(1.0 - seam_rings, stipple_aa, 0.5)), seam_highlight);
        let redacted_col = vec3<f32>(0.045, 0.045, 0.045);
        return vec4<f32>(select(hatched, redacted_col, eval_res.sanctuary_redacted != 0u), 1.0);
    }

    if (RENDER_LENS_MODE == 2u) {
        // LWIR 8-14um Endotherm Thermal Emission Lens (BIO-29)
        let lwir_wl = vec4<f32>(8600.0, 10000.0, 11400.0, 12800.0);
        let lwir_rad4 = vec4<f32>(0.98) * emf_planck_spectral_radiance4(lwir_wl, eval_res.kelvin, 310.0);
        let t_norm = clamp((dot(lwir_rad4, vec4<f32>(0.25)) - 0.35) / 1.15, 0.0, 1.0);
        let therm_rgb = emf_thermal_ironbow_linear(t_norm);
        let redacted_col = vec3<f32>(0.045, 0.045, 0.045);
        return vec4<f32>(select(therm_rgb, redacted_col, eval_res.sanctuary_redacted != 0u), 1.0);
    }

    let tristim = emf_collapse_tristimulus_rgba16f(eval_res.radiance4, lambdas_nm, vec4<f32>(1.0));
    return vec4<f32>(tristim.xyz, 1.0);
}

@compute @workgroup_size(64, 1, 1)
fn cs_bio27_tissue_batch(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let out_count = arrayLength(&bio_out_emf);
    if (out_count == 0u) {
        return;
    }
    let is_active = gid.x < out_count;
    let safe_idx = min(gid.x, out_count - 1u);

    let atom_count = arrayLength(&bio_m64_atoms);
    let emf_count = arrayLength(&bio_incident_emf);
    var atom: M64ConstitutiveAtom;
    if (atom_count > 0u) {
        atom = bio_m64_atoms[min(safe_idx, atom_count - 1u)];
    }
    var wave: Emf64WaveAtom;
    if (emf_count > 0u) {
        wave = bio_incident_emf[min(safe_idx, emf_count - 1u)];
    } else {
        wave.stokes_i = vec4<f32>(1.1, 1.2, 1.15, 0.9);
    }

    let n_fiber = oct_decode_normal(unpack2x16snorm(atom.fiber_axis_oct));
    let n_world = safe_normalize3(mix(vec3<f32>(0.0, 1.0, 0.0), n_fiber, 0.35), vec3<f32>(0.0, 1.0, 0.0));
    let v_world = safe_normalize3(tissue.cam_pos_exposure.xyz, vec3<f32>(0.0, 0.25, 1.0));
    let l_world = safe_normalize3(tissue.light_dir_intensity.xyz, vec3<f32>(0.45, 0.80, 0.35));

    let lambdas_nm = bio27_hero_wavelengths4();
    let epistemic = bio27_epistemic_from_atom(atom);
    let eval_res = evaluate_tissue_spectral_core(n_world, v_world, l_world, lambdas_nm, atom, wave, epistemic);

    // Cooperative +1-padded workgroup shared memory tile for lateral BSSRDF dipole coupling
    bio27_tile_rad4[lid.x] = eval_res.radiance4;
    bio27_tile_epistemic[lid.x] = (epistemic.epistemic_primary & 3u) | (eval_res.sanctuary_redacted << 8u);
    bio27_tile_mfp[lid.x] = vec4<f32>(eval_res.dipole_mfp_mm, 1.0);
    if (lid.x == 0u) {
        bio27_tile_rad4[64u] = eval_res.radiance4;
        bio27_tile_epistemic[64u] = bio27_tile_epistemic[0u];
        bio27_tile_mfp[64u] = bio27_tile_mfp[0u];
    }
    workgroupBarrier();

    var final_rad4 = eval_res.radiance4;
    if (ANVIL_HW_PROFILE >= 3u && eval_res.sanctuary_redacted == 0u) {
        let left_i = select(0u, lid.x - 1u, lid.x > 0u);
        let right_i = min(lid.x + 1u, 63u);
        let self_tag = bio27_tile_epistemic[lid.x];
        // Enforce strict BifurcationContext seam lock + zero Sanctuary leakage across neighbors
        let w_left = select(0.0, 0.16, bio27_tile_epistemic[left_i] == self_tag);
        let w_right = select(0.0, 0.16, bio27_tile_epistemic[right_i] == self_tag);
        let w_self = 1.0 - w_left - w_right;
        let mfp_atten = exp(-0.45 / max(bio27_tile_mfp[lid.x].x, 0.08));
        let lateral = bio27_tile_rad4[left_i] * w_left + bio27_tile_rad4[right_i] * w_right;
        final_rad4 = eval_res.radiance4 * w_self + lateral * mfp_atten;
    }

    if (is_active) {
        var out_wave: Emf64WaveAtom;
        out_wave.stokes_i = final_rad4;
        out_wave.stokes_q = vec4<f32>(eval_res.stokes_quv.x);
        out_wave.stokes_u = vec4<f32>(eval_res.stokes_quv.y);
        out_wave.log_lambda_stokes_v = vec4<f32>(
            log(450.0),
            0.1472,
            clamp(eval_res.dipole_mfp_mm.x, 0.05, 8.0),
            eval_res.stokes_quv.z
        );
        bio_out_emf[gid.x] = out_wave;
    }
}

@vertex
fn vs_bio27_fullscreen(@builtin(vertex_index) vid: u32) -> Bio27VsOut {
    var out: Bio27VsOut;
    out.pos = vec4<f32>(fullscreen_triangle_ndc(vid), 0.0, 1.0);
    out.uv = fullscreen_triangle_uv(vid);
    return out;
}

@fragment
fn fs_bio27_tissue(in: Bio27VsOut) -> @location(0) vec4<f32> {
    let res = max(tissue.resolution_frame.xy, vec2<f32>(1.0));
    let aspect = res.x / res.y;
    let p_screen = vec2<f32>((in.uv.x * 2.0 - 1.0) * aspect, 1.0 - in.uv.y * 2.0);

    // Unconditional fwidth AA derivatives computed prior to any branches
    let sd_patch = length(p_screen) - 0.72;
    let cov_patch = aa_sdf_coverage(sd_patch);
    let rim_patch = aa_sdf_stroke(sd_patch, 0.003);
    let pore_cells = worley2d_f1f2(p_screen * 18.0 + vec2<f32>(0.0, tissue.time_s * 0.02), 0.85);
    let pore_grad_x = dpdx(pore_cells.x);
    let pore_grad_y = dpdy(pore_cells.x);

    let z_sph = sqrt(max(0.5184 - dot(p_screen, p_screen), 0.002));
    let n_base = safe_normalize3(vec3<f32>(p_screen.x, p_screen.y, z_sph), vec3<f32>(0.0, 0.0, 1.0));
    let micro_bump = vec3<f32>(-pore_grad_x, -pore_grad_y, 0.0) * 1.4;
    let n_world = safe_normalize3(n_base + micro_bump * cov_patch, n_base);

    let cam_pos = select(tissue.cam_pos_exposure.xyz, vec3<f32>(0.0, 0.0, 2.2), dot(tissue.cam_pos_exposure.xyz, tissue.cam_pos_exposure.xyz) < 1.0e-5);
    let surf_pos = vec3<f32>(p_screen, z_sph * 0.6);
    let v_world = safe_normalize3(cam_pos - surf_pos, vec3<f32>(0.0, 0.0, 1.0));
    let l_world = safe_normalize3(tissue.light_dir_intensity.xyz, vec3<f32>(0.48, 0.74, 0.46));

    let atom_idx = u32(max(floor(in.uv.x * 16.0), 0.0));
    var epistemic: BifurcationContext16;
    epistemic.mask_low = tissue.sanctuary_flags;
    epistemic.mask_high = 0u;
    epistemic.epistemic_primary = (tissue.sanctuary_flags >> 2u) & 3u;
    epistemic.confidence_alpha = clamp(1.0 - clamp(tissue.epistemic_sigma, 0.0, 1.0), 0.0, 1.0);

    let shaded = evaluate_tissue_shading(n_world, v_world, l_world, in.pos.xy, epistemic, atom_idx, atom_idx);
    let bg_rgb = vec3<f32>(0.015, 0.018, 0.024);
    let composited = mix(bg_rgb, shaded.xyz, cov_patch) + vec3<f32>(0.08, 0.16, 0.22) * rim_patch * 0.35;

    let graded = grade_oklab_perceptual(composited, tissue.cam_pos_exposure.w, 1.04, 1.02);
    let tonemap_mode = (tissue.sanctuary_flags >> 4u) & 3u;
    let encode_srgb = (COLOR_OUTPUT_ENCODING == 0u);
    let out_rgb = master_display_output(
        graded,
        tonemap_mode,
        in.pos.xy,
        tissue.resolution_frame.z,
        tissue.resolution_frame.w,
        encode_srgb
    );
    return vec4<f32>(out_rgb, 1.0);
}
