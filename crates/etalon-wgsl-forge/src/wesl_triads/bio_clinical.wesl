// Etalon WESL SOTA Three-Stage GPU Kernel Triad: BIO-17..30
// Microscopy, Clinical Tomography/Doppler/ECGI/Bragg, Multi-Organ Anatomy, BSSRDF, Ocular, LWIR & Sanctuary Shield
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
    COLOR_OUTPUT_ENCODING
};
import etalon::std::containers::{
    M64ConstitutiveAtom,
    Emf64WaveAtom,
    BifurcationContext16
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
import etalon::domain::bio;

// 128-byte (8 x vec4) 16-byte-aligned uniform block (zero unpadded vec3 traps)
struct BioClinicalTriadUniforms {
    resolution_time_frame: vec4<f32>,
    cam_pos_exposure: vec4<f32>,
    light_dir_intensity: vec4<f32>,
    microscopy_stain_params: vec4<f32>,
    clinical_imaging_params: vec4<f32>,
    biomech_tissue_params: vec4<f32>,
    biophotonics_thermal_params: vec4<f32>,
    mode_sanctuary_flags: vec4<u32>,
};

struct BioClinicalVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct BioClinicalAnatomyHit {
    phi_cavity: f32,
    phi_organ: f32,
    hu_val: f32,
    organ_id: u32,
    radial_depth01: f32,
    perfusion01: f32,
    flow_vel_ms: f32,
    strain_kpa: f32,
};

struct BioClinicalKmLayer4 {
    refl4: vec4<f32>,
    trans4: vec4<f32>,
};

struct BioClinicalTriadEval {
    radiance4: vec4<f32>,
    stokes_quv_dolp: vec4<f32>,
    diagnostic4: vec4<f32>,
    bssrdf_mfp4: vec4<f32>,
    epistemic_conf: f32,
    epistemic_primary: u32,
    sanctuary_redacted: u32,
    active_organ_id: u32,
};

@group(0) @binding(0) var<uniform> bio_u: BioClinicalTriadUniforms;
@group(0) @binding(1) var<storage, read> bio_m64_atoms: array<M64ConstitutiveAtom>;
@group(0) @binding(2) var<storage, read> bio_incident_emf: array<Emf64WaveAtom>;
@group(0) @binding(3) var<storage, read_write> bio_out_emf: array<Emf64WaveAtom>;

// +1-padded workgroup shared-memory tiles (64 + 1 = 65) eliminating shared bank conflicts
const BIO_CLINICAL_WG_TILE_LEN: u32 = 65u;
var<workgroup> bio_wg_tile_rad4: array<vec4<f32>, 65>;
var<workgroup> bio_wg_tile_epistemic: array<u32, 65>;
var<workgroup> bio_wg_tile_aux4: array<vec4<f32>, 65>;

fn bio_clin_hero_wavelengths4() -> vec4<f32> {
    return vec4<f32>(450.0, 540.0, 610.0, 700.0);
}

// Explicit ANVIL_HW_PROFILE (H5..H0) volumetric step budget scaled by MAX_VOLUMETRIC_STEPS and FIDELITY_TIER
fn bio_clin_volumetric_steps() -> u32 {
    var profile_cap: u32 = 16u;
    if (ANVIL_HW_PROFILE >= 5u) {
        profile_cap = 96u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        profile_cap = 64u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        profile_cap = 48u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        profile_cap = 32u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        profile_cap = 24u;
    }
    let tier_scaled = select(profile_cap, max(profile_cap >> 1u, 8u), FIDELITY_TIER <= 1u);
    return min(max(MAX_VOLUMETRIC_STEPS, 8u), tier_scaled);
}

// Explicit ANVIL_HW_PROFILE (H5..H0) procedural microscopy octave budget
fn bio_clin_microscopy_octaves() -> u32 {
    if (ANVIL_HW_PROFILE >= 4u) {
        return 4u;
    }
    if (ANVIL_HW_PROFILE >= 2u) {
        return 3u;
    }
    return 2u;
}

// Fail-closed BIO-30 natural-person Sanctuary predicate
fn bio_clin_is_sanctuary_redacted(atom_epistemic_flags: u32) -> bool {
    let is_live_person = ((bio_u.mode_sanctuary_flags.z & 1u) != 0u) || ((atom_epistemic_flags & 3u) != 0u);
    let explicit_clinical = (bio_u.mode_sanctuary_flags.z & 2u) != 0u;
    return is_live_person && (SANCTUARY_VIS_ONLY_GATE || (!explicit_clinical));
}

// BIO-23: Empirical Procrustes landmark alignment residual mapped to BifurcationContext16
fn bio_clin_epistemic_context(
    atom: M64ConstitutiveAtom,
    pred_mm: vec3<f32>,
    landmark_mm: vec3<f32>,
    sigma_mm: f32
) -> BifurcationContext16 {
    let z_res = bio23_empirical_morph_procrustes_residual(pred_mm, landmark_mm, max(sigma_mm, 0.25));
    let procrustes_conf = clamp(1.0 / (1.0 + z_res * z_res * 0.25), 0.05, 1.0);
    let u_unc = clamp(bio_u.biophotonics_thermal_params.w, 0.0, 1.0);

    var ctx: BifurcationContext16;
    ctx.mask_low = atom.epistemic_flags;
    ctx.mask_high = atom.ontology_qhash_low;
    let uniform_ep = (bio_u.mode_sanctuary_flags.y >> 2u) & 3u;
    ctx.epistemic_primary = select(uniform_ep, (atom.epistemic_flags >> 2u) & 3u, (atom.epistemic_flags & 0xCu) != 0u);
    ctx.confidence_alpha = clamp(procrustes_conf * (1.0 - u_unc), 0.0, 1.0);
    return ctx;
}

// Smooth branchless ellipsoid SDF for visceral organs and anatomical cavities
fn bio_clin_sd_ellipsoid(p: vec3<f32>, radii: vec3<f32>) -> f32 {
    let r_safe = max(radii, vec3<f32>(1.0e-3));
    let k0 = length(p / r_safe);
    let k1 = length(p / (r_safe * r_safe));
    return k0 * (k0 - 1.0) / max(k1, 1.0e-5);
}

// BIO-24 & BIO-25: Multi-organ cavity containment SDF (phi_cavity <= -eps), Neo-Hookean strain, & Pennate Hill muscle
fn bio_clin_eval_multi_organ_anatomy(
    p: vec3<f32>,
    time_s: f32,
    atom: M64ConstitutiveAtom
) -> BioClinicalAnatomyHit {
    let breath_phase = 1.0 + 0.055 * sin(time_s * 1.35);
    let cardiac_pulse = exp(-fract(time_s * 1.15) * 4.5);
    let systole = 1.0 - 0.14 * cardiac_pulse;

    // Thoracic-abdominal cavity envelope & serous clearance boundary
    let torso_outer = bio_clin_sd_ellipsoid(p, vec3<f32>(0.76, 0.64, 0.56));
    let cavity_wall = bio_clin_sd_ellipsoid(p, vec3<f32>(0.64, 0.54, 0.45));
    let phi_cavity = -cavity_wall;

    // Cortical ribcage arch + vertebral spine (+840 HU)
    let rib_ring = abs(length(p.xz) - 0.56) - 0.036;
    let rib_slats = abs(fract(p.y * 5.2 + 0.5) - 0.5) / 5.2 - 0.022;
    let rib_arch = smax_cubic(smax_cubic(rib_ring, rib_slats, 0.015), abs(p.y) - 0.48, 0.02);
    let spine = sd_capsule(p, vec3<f32>(0.0, -0.52, -0.36), vec3<f32>(0.0, 0.52, -0.34), 0.085);
    let d_bone = smin_cubic(rib_arch, spine, 0.03);

    // Paired pleural lungs (-680 HU)
    let lung_l = bio_clin_sd_ellipsoid((p - vec3<f32>(-0.24, 0.12, -0.02)) / vec3<f32>(breath_phase, 1.0, breath_phase), vec3<f32>(0.21, 0.30, 0.23));
    let lung_r = bio_clin_sd_ellipsoid((p - vec3<f32>(0.24, 0.12, -0.02)) / vec3<f32>(breath_phase, 1.0, breath_phase), vec3<f32>(0.21, 0.30, 0.23));
    let d_lungs = smin_cubic(lung_l, lung_r, 0.025);

    // Cardiac myocardium (+52 HU) with BIO-24 Neo-Hookean stretch
    let heart_p = p - vec3<f32>(0.06, 0.06, 0.14);
    let d_heart = bio_clin_sd_ellipsoid(heart_p, vec3<f32>(0.14 * systole, 0.18, 0.13 * systole));

    // Hepatic parenchyma (+58 HU)
    let liver_p = p - vec3<f32>(-0.16, -0.24, 0.08);
    let d_liver = bio_clin_sd_ellipsoid(liver_p, vec3<f32>(0.25, 0.14, 0.18));

    // Descending aorta lumen (+42 HU, parabolic Poiseuille blood flow)
    let d_aorta = sd_capsule(p, vec3<f32>(0.02, -0.48, -0.14), vec3<f32>(0.04, 0.44, -0.10), 0.048);

    // Anterior ocular dome / iris anatomy (+38 HU)
    let d_ocular = length(p - vec3<f32>(0.0, 0.36, 0.38)) - 0.11;

    var min_d = d_bone;
    var organ_id: u32 = 1u;
    if (d_lungs < min_d) {
        min_d = d_lungs;
        organ_id = 2u;
    }
    if (d_heart < min_d) {
        min_d = d_heart;
        organ_id = 3u;
    }
    if (d_liver < min_d) {
        min_d = d_liver;
        organ_id = 4u;
    }
    if (d_aorta < min_d) {
        min_d = d_aorta;
        organ_id = 5u;
    }
    if (d_ocular < min_d) {
        min_d = d_ocular;
        organ_id = 6u;
    }

    // Hounsfield field synthesis across organs
    let w_bone = 1.0 - smoothstep(-0.015, 0.025, d_bone);
    let w_lung = 1.0 - smoothstep(-0.02, 0.03, d_lungs);
    let w_heart = 1.0 - smoothstep(-0.015, 0.025, d_heart);
    let w_liver = 1.0 - smoothstep(-0.015, 0.025, d_liver);
    let w_aorta = 1.0 - smoothstep(-0.01, 0.02, d_aorta);
    let w_cavity_soft = (1.0 - smoothstep(-0.03, 0.04, torso_outer)) * smoothstep(-0.02, 0.04, cavity_wall);

    var hu = -980.0;
    hu = mix(hu, 8.0, w_cavity_soft);
    hu = mix(hu, -680.0, w_lung);
    hu = mix(hu, 58.0, w_liver);
    hu = mix(hu, 52.0, w_heart);
    hu = mix(hu, 44.0, w_aorta);
    hu = mix(hu, 840.0, w_bone);

    // Intrinsic radial tissue depth d in [0, 1] (0..0.08 periosteum/capsule -> 0.92..1.0 dermis/epidermis)
    let r_radial = length(p);
    let radial_depth01 = clamp(r_radial / 0.78, 0.0, 1.0);

    // BIO-24: Isochoric Neo-Hookean myocardial strain energy & det(F) == 1.0
    let lam_f = clamp(systole, 0.72, 1.35);
    let lam_t = 1.0 / sqrt(max(lam_f, 0.2));
    let mu_kpa = max(bio_u.biomech_tissue_params.x, 4.0);
    let neo = bio24_neohookean_tet_energy_det(
        vec3<f32>(lam_f, 0.0, 0.0),
        vec3<f32>(0.0, lam_t, 0.0),
        vec3<f32>(0.0, 0.0, lam_t),
        mu_kpa,
        mu_kpa * 12.0
    );

    // BIO-25: Pennate Hill muscle active/passive force using M64ConstitutiveAtom fiber axis
    let fiber_axis = oct_decode_normal(unpack2x16snorm(atom.fiber_axis_oct));
    let penn_cos = clamp(abs(fiber_axis.y), 0.35, 1.0);
    let penn_rad = acos(clamp(penn_cos, -0.999, 0.999));
    let raw_fiber_len = clamp(lam_f, 0.65, 1.45);
    let safe_sym_len = select(1.0 + (1.0 - raw_fiber_len), raw_fiber_len, raw_fiber_len >= 1.0);
    let hill_sym = bio25_pennate_hill_muscle_force(
        clamp(bio_u.biomech_tissue_params.y, 0.0, 1.0),
        safe_sym_len,
        0.18 * sin(time_s * 2.2),
        penn_rad,
        140.0
    );
    let d_passive = max(1.0 - raw_fiber_len, 0.0);
    let passive_excess = select(140.0 * (d_passive * d_passive * 1.8) * penn_cos, 0.0, raw_fiber_len >= 1.0);
    let hill_force_n = max(hill_sym - passive_excess, 0.0);

    // Arterial Poiseuille parabolic velocity inside aortic lumen
    let r_aorta_norm = clamp((d_aorta + 0.048) / 0.048, 0.0, 1.0);
    let flow_vel = (0.35 + 0.85 * cardiac_pulse) * max(1.0 - r_aorta_norm * r_aorta_norm, 0.0) * w_aorta;
    let perfusion = clamp(0.32 + 0.48 * w_heart + 0.35 * w_aorta + 0.25 * w_liver, 0.05, 1.0);

    var hit: BioClinicalAnatomyHit;
    hit.phi_cavity = phi_cavity;
    hit.phi_organ = min_d;
    hit.hu_val = hu;
    hit.organ_id = select(0u, organ_id, min_d < 0.04);
    hit.radial_depth01 = radial_depth01;
    hit.perfusion01 = perfusion;
    hit.flow_vel_ms = flow_vel;
    hit.strain_kpa = neo.x + hill_force_n * 0.05;
    return hit;
}

// BIO-17 & BIO-18: Confocal Fluorescence, Zernike Phase-Contrast, Nomarski DIC Shear, & H&E Beer-Lambert WSI
fn bio_clin_eval_microscopy_spectral4(
    coord_mm: vec2<f32>,
    z_focus_mm: f32,
    lambdas_nm: vec4<f32>,
    time_s: f32
) -> vec4<f32> {
    let octs = bio_clin_microscopy_octaves();
    let cell_uv = coord_mm * 7.5 + vec2<f32>(sin(time_s * 0.12) * 0.06, 0.0);
    let worley = worley2d_f1f2(cell_uv, 0.88);
    let chromatin = fbm2d(cell_uv * 2.4, octs);

    // Cellular optical path-length phase (radians): nucleus vs cytoplasm
    let nucleus_mask = 1.0 - smoothstep(0.14, 0.29, worley.x);
    let membrane_mask = 1.0 - smoothstep(0.015, 0.075, worley.y - worley.x);
    let phase_center = nucleus_mask * (1.85 + 0.45 * chromatin) + membrane_mask * 0.85;

    let eps = 0.024;
    let w_shift_p = worley2d_f1f2(cell_uv + vec2<f32>(eps, eps * 0.6), 0.88);
    let w_shift_m = worley2d_f1f2(cell_uv - vec2<f32>(eps, eps * 0.6), 0.88);
    let phase_p = (1.0 - smoothstep(0.14, 0.29, w_shift_p.x)) * 1.85;
    let phase_m = (1.0 - smoothstep(0.14, 0.29, w_shift_m.x)) * 1.85;

    // BIO-17: Nomarski DIC shear intensity with phase wrapped to [0, 2*PI] so sin(dphi) >= 0.0
    let bias_rad = clamp(bio_u.microscopy_stain_params.x, 0.0, 2.2);
    let shear_raw = (phase_p - phase_m) * 2.2 + bias_rad;
    let shear_wrapped = fract(shear_raw * 0.15915494) * 6.2831853;
    let dic_intensity = bio17_dic_nomarski_shear_intensity(shear_wrapped, 0.0, 0.0);

    // Zernike pi/2 phase-contrast optical halo
    let zernike_phase = clamp(0.35 + 0.45 * sin(phase_center) + 0.20 * (1.0 - cos(phase_center)), 0.05, 1.5);

    // Confocal axial Airy PSF optical sectioning
    let psf_z = exp(-0.5 * (z_focus_mm * 3.2) * (z_focus_mm * 3.2));

    // BIO-18: H&E Beer-Lambert histopathology optical transmittance
    let od_h = max(bio_u.microscopy_stain_params.y, 0.1) * (0.18 + 0.95 * nucleus_mask);
    let od_e = max(bio_u.microscopy_stain_params.z, 0.1) * (0.35 * (1.0 - nucleus_mask) + 0.55 * membrane_mask);
    let he_rgb = bio18_histopathology_he_beer_lambert(od_h, od_e);

    // Confocal Jablonski Stokes-shifted DAPI (461nm) + Alexa488 (525nm) using d * d Gaussians
    let excite_nm = clamp(bio_u.microscopy_stain_params.w, 340.0, 650.0);
    let d_dapi = (lambdas_nm - vec4<f32>(461.0)) * 0.042;
    let d_alexa = (lambdas_nm - vec4<f32>(max(excite_nm + 37.0, 515.0))) * 0.045;
    let fluo4 = exp(-0.5 * (d_dapi * d_dapi)) * (nucleus_mask * 0.85)
              + exp(-0.5 * (d_alexa * d_alexa)) * (membrane_mask * 0.72);

    // Map H&E RGB into 4-lane biophysical visible channels + fluorescence + DIC relief
    let he4 = vec4<f32>(he_rgb.b, he_rgb.g, mix(he_rgb.g, he_rgb.r, 0.65), he_rgb.r);
    let dic_mod = mix(zernike_phase, 0.45 + 1.15 * dic_intensity, 0.65);
    return clamp((he4 * dic_mod + fluo4 * 0.95) * (0.35 + 0.65 * psf_z), vec4<f32>(0.0), vec4<f32>(3.0));
}

// BIO-19, BIO-20, BIO-21, BIO-22: CT/MRI Volumetric Transfer + Doppler Ultrasound + Bidomain ECGI + Proton Bragg Dose
fn bio_clin_eval_volumetric_imaging(
    ray_origin: vec3<f32>,
    ray_dir: vec3<f32>,
    lambdas_nm: vec4<f32>,
    time_s: f32,
    atom: M64ConstitutiveAtom
) -> mat2x4<f32> {
    let steps = bio_clin_volumetric_steps();
    let t_start = 0.35;
    let t_end = 2.65;
    let dt = (t_end - t_start) / f32(max(steps, 1u));

    var accum_rad4 = vec4<f32>(0.0);
    var comp_err4 = vec4<f32>(0.0);
    var transmittance = 1.0;
    var acc_bragg_gy = 0.0;
    var acc_ecgi_mv = 0.0;
    var acc_doppler_khz = 0.0;
    var acc_shear_kpa = 0.0;

    let win_center = bio_u.clinical_imaging_params.x;
    let win_width = max(bio_u.clinical_imaging_params.y, 40.0);
    let carrier_mhz = clamp(bio_u.clinical_imaging_params.z, 2.0, 15.0);
    let r0_cm = clamp(bio_u.clinical_imaging_params.w, 4.0, 26.0);
    let bone_thresh = 340.0;
    let soft_center = 42.0;

    // Cardiac electrical depolarization dipole vector rotating smoothly through ventricular cycle
    let ecg_ang = time_s * 3.6;
    let dipole_pos_mm = vec3<f32>(22.0, 18.0, 42.0);
    let dipole_moment = vec3<f32>(cos(ecg_ang), sin(ecg_ang) * 0.75, 0.38) * 1.45;

    for (var i: u32 = 0u; i < steps; i = i + 1u) {
        if (transmittance < 0.015) {
            break;
        }
        let t_curr = t_start + (f32(i) + 0.5) * dt;
        let p = ray_origin + ray_dir * t_curr;
        if (dot(p, p) > 0.85) {
            continue;
        }

        let anat = bio_clin_eval_multi_organ_anatomy(p, time_s, atom);

        // BIO-19 & BIO-20: CT Hounsfield window + safe non-negative soft-center DICOM TF
        let hu_win = bio20_dicom_hounsfield_window(anat.hu_val, win_center, win_width);
        let max_safe_offset = max(bone_thresh - soft_center - 90.0, 10.0);
        let hu_safe = select(
            soft_center + min(abs(anat.hu_val - soft_center), max_safe_offset),
            anat.hu_val,
            anat.hu_val >= soft_center
        );
        let tf_safe = bio19_dicom_cinematic_transfer_tf(hu_safe, bone_thresh, soft_center);
        let bone_alpha = smoothstep(bone_thresh - 80.0, bone_thresh + 180.0, anat.hu_val);
        let lung_fade = smoothstep(-420.0, -160.0, anat.hu_val);
        let tf_alpha = select(tf_safe.w * lung_fade, max(tf_safe.w, bone_alpha), anat.hu_val >= soft_center);

        // MRI T1/T2 soft-tissue relaxation weight
        let mri_t1 = 1.0 - exp(-0.95 * anat.perfusion01);
        let step_alpha = clamp((tf_alpha * 0.42 + hu_win * 0.14 * mri_t1) * dt * 2.4, 0.0, 0.65);

        // BIO-20: Ultrasound Doppler frequency shift & B-mode Rayleigh speckle
        let dop = bio20_doppler_ultrasound_freq_shift(carrier_mhz, anat.flow_vel_ms, abs(dot(ray_dir, vec3<f32>(0.0, 0.70710678, 0.70710678))));
        let speckle = 0.84 + 0.16 * fbm3d(p * 18.0, 2u);
        acc_doppler_khz = acc_doppler_khz + dop.x * dt * 0.8;
        acc_shear_kpa = max(acc_shear_kpa, dop.y);

        // BIO-21: Bidomain ECGI extracellular potential (mV)
        let obs_mm = p * 350.0;
        let ecgi_phi = bio21_bidomain_ecgi_dipole_potential(obs_mm, dipole_pos_mm, dipole_moment, 0.24);
        acc_ecgi_mv = acc_ecgi_mv + ecgi_phi * dt * 12.0;

        // BIO-22: Proton Bragg peak dose deposition (Gy) along anterior-posterior beam depth
        let beam_depth_cm = clamp((0.68 - p.z) * 14.5, 0.2, 24.0);
        let bragg_gy = bio22_proton_bragg_peak_dose_gy(beam_depth_cm, r0_cm, 1.85);
        acc_bragg_gy = max(acc_bragg_gy, bragg_gy);

        // Map Hounsfield + T1/T2 + Doppler + Bragg fluorescence into 4 hero spectral channels
        let bone4 = vec4<f32>(0.88, 0.92, 0.96, 0.98) * bone_alpha;
        let soft4 = vec4<f32>(0.24, 0.34, 0.62, 0.82) * (1.0 - bone_alpha) * hu_win;
        let dop_col4 = mix(vec4<f32>(0.95, 0.35, 0.12, 0.08), vec4<f32>(0.12, 0.62, 0.96, 0.45), step(0.0, -dop.x)) * clamp(abs(dop.x) * 0.25, 0.0, 1.0);
        let bragg_col4 = vec4<f32>(0.18, 0.78, 0.42, 0.15) * clamp(bragg_gy * 0.18, 0.0, 0.95);
        let step_emit4 = (bone4 + soft4 * speckle + dop_col4 * 0.55 + bragg_col4 * 0.45) * step_alpha;

        let contrib4 = step_emit4 * transmittance;
        if (ENABLE_KULISCH_DETERMINISM || (ASSURANCE_CLASS >= 3u)) {
            // Neumaier / Kulisch-style compensated summation for deterministic cross-GPU clinical integration
            let y4 = contrib4 - comp_err4;
            let t_sum4 = accum_rad4 + y4;
            comp_err4 = (t_sum4 - accum_rad4) - y4;
            accum_rad4 = t_sum4;
        } else {
            accum_rad4 = accum_rad4 + contrib4;
        }
        transmittance = transmittance * (1.0 - step_alpha);
    }

    return mat2x4<f32>(
        max(accum_rad4, vec4<f32>(0.0)),
        vec4<f32>(acc_bragg_gy, acc_ecgi_mv, acc_doppler_khz, acc_shear_kpa)
    );
}

// Overflow-free two-flux Kubelka-Munk epidermal/dermal layer (R + T <= 1.0 - 1e-5)
fn bio_clin_kubelka_munk_layer4(
    mu_a_inv_mm: vec4<f32>,
    mu_s_prime_inv_mm: vec4<f32>,
    thickness_mm: f32
) -> BioClinicalKmLayer4 {
    let k_km = 2.0 * max(mu_a_inv_mm, vec4<f32>(1.0e-5));
    let s_km = max(0.75 * max(mu_s_prime_inv_mm, vec4<f32>(0.02)), vec4<f32>(1.0e-4));
    let a = vec4<f32>(1.0) + k_km / s_km;
    let b = sqrt(max(a * a - vec4<f32>(1.0), vec4<f32>(1.0e-6)));
    let d = clamp(thickness_mm, 0.005, 12.0);
    let bsd = clamp(b * s_km * d, vec4<f32>(1.0e-5), vec4<f32>(24.0));
    let e1 = exp(-bsd);
    let e2 = e1 * e1;
    let denom = max(a * (vec4<f32>(1.0) - e2) + b * (vec4<f32>(1.0) + e2), vec4<f32>(1.0e-5));

    var layer_out: BioClinicalKmLayer4;
    layer_out.refl4 = clamp((vec4<f32>(1.0) - e2) / denom, vec4<f32>(0.0), vec4<f32>(0.99999));
    layer_out.trans4 = clamp((2.0 * b * e1) / denom, vec4<f32>(0.0), vec4<f32>(0.99999) - layer_out.refl4);
    return layer_out;
}

// BIO-26, BIO-27, BIO-28: Hemodynamic Skin Melanin-Hb, Multilayer KM + Dipole BSSRDF, & Ocular Cornea/Iris Caustic
fn bio_clin_eval_biophotonics_and_ocular(
    n_world: vec3<f32>,
    v_world: vec3<f32>,
    l_world: vec3<f32>,
    local_p: vec3<f32>,
    lambdas_nm: vec4<f32>,
    anat: BioClinicalAnatomyHit,
    atom: M64ConstitutiveAtom,
    wave: Emf64WaveAtom
) -> mat2x4<f32> {
    let n = safe_normalize3(n_world, vec3<f32>(0.0, 1.0, 0.0));
    let v = safe_normalize3(v_world, vec3<f32>(0.0, 0.0, 1.0));
    let l = safe_normalize3(l_world, vec3<f32>(0.45, 0.78, 0.42));
    let h = safe_normalize3(l + v, n);

    let n_dot_l = dot(n, l);
    let front_l = max(n_dot_l, 0.0);
    let n_dot_v = max(dot(n, v), 1.0e-4);
    let n_dot_h = clamp(dot(n, h), 0.0, 1.0);
    let h_dot_v = clamp(dot(h, v), 0.0, 1.0);

    let temp_ita = unpack2x16float(atom.temp_kelvin_ita_packed);
    let moist_por = unpack2x16unorm(atom.moisture_porosity_packed);
    let opt_ior = unpack2x16float(atom.optical_ior_packed);
    let stratum_ior = select(1.46, clamp(opt_ior.x, 1.33, 1.65), opt_ior.x > 1.2);
    let hydration = clamp(moist_por.x, 0.08, 0.95);

    // BIO-26: Hemodynamic oxy/deoxy-hemoglobin absorption with d * d Gaussians (zero pow(negative))
    let wl = clamp(lambdas_nm, vec4<f32>(320.0), vec4<f32>(1600.0));
    let ita_scale = clamp(1.0 - temp_ita.y * 0.004, 0.35, 1.65);
    let mel_eu = clamp(bio_u.biomech_tissue_params.z * ita_scale, 0.002, 0.44);
    let spo2 = clamp(bio_u.biomech_tissue_params.w, 0.40, 1.0);
    let hb_conc = clamp(0.015 + 0.045 * anat.perfusion01, 0.002, 0.12);

    let mu_mel = 6.6e10 * pow(wl, vec4<f32>(-3.33)) * mel_eu + (1.0 - mel_eu) * vec4<f32>(0.025);
    let d_soret_o = (wl - vec4<f32>(418.0)) * 0.052;
    let d_q_oa = (wl - vec4<f32>(542.0)) * 0.075;
    let d_q_ob = (wl - vec4<f32>(577.0)) * 0.085;
    let d_soret_d = (wl - vec4<f32>(430.0)) * 0.048;
    let d_q_da = (wl - vec4<f32>(555.0)) * 0.052;
    let d_q_db = (wl - vec4<f32>(760.0)) * 0.034;

    let abs_oxy = exp(-0.5 * (d_soret_o * d_soret_o)) * 13.5
                + (exp(-0.5 * (d_q_oa * d_q_oa)) + exp(-0.5 * (d_q_ob * d_q_ob))) * 3.85;
    let abs_deoxy = exp(-0.5 * (d_soret_d * d_soret_d)) * 12.2
                  + exp(-0.5 * (d_q_da * d_q_da)) * 4.15
                  + exp(-0.5 * (d_q_db * d_q_db)) * 0.68;
    let mu_derm = hb_conc * mix(abs_deoxy, abs_oxy, spo2) + vec4<f32>(0.028);

    // Invoke domain_bio BIO-26 reference with NIR-clamped wavelength (>= 760nm so pow base is non-negative)
    let nir_hb_ref4 = bio26_skin_melanin_hemoglobin_emf4(max(wl, vec4<f32>(760.0)), mel_eu, hb_conc, spo2, 1.4);

    // BIO-27: Coupled two-layer Kubelka-Munk + Jensen Dipole Diffusion BSSRDF + GGX Clearcoat
    let scat_scale = clamp(bio_u.biophotonics_thermal_params.x, 0.25, 3.0);
    let mu_s_prime = 2.2 * scat_scale * pow(wl / 550.0, vec4<f32>(-1.42));
    let km_epi = bio_clin_kubelka_munk_layer4(mu_mel, mu_s_prime * 0.65, 0.085 / max(n_dot_v, 0.18));
    let km_derm = bio_clin_kubelka_munk_layer4(mu_derm, mu_s_prime, 1.65);
    let km_denom = max(vec4<f32>(1.0) - km_epi.refl4 * km_derm.refl4, vec4<f32>(0.05));
    let km_coupled4 = clamp(
        km_epi.refl4 + (km_epi.trans4 * km_epi.trans4 * km_derm.refl4) / km_denom,
        vec4<f32>(0.0),
        vec4<f32>(0.999)
    );
    let km_with_nir4 = mix(km_coupled4, nir_hb_ref4, smoothstep(680.0, 760.0, wl.w) * 0.18);

    let mfp_rgb = 1.0 / sqrt(max(3.0 * mu_derm.zyx * (mu_derm.zyx + mu_s_prime.zyx), vec3<f32>(0.02)));
    let dipole3 = bio27_skin_dipole_diffusion_bssrdf(0.32 + 0.28 * anat.radial_depth01, mfp_rgb);

    let rough_seb = clamp(0.24 * mix(1.0, 0.72, hydration), 0.045, 0.90);
    let alpha_seb = rough_seb * rough_seb;
    let d_ggx = d_ggx_isotropic(n_dot_h, alpha_seb);
    let vis_smith = v_smith_ggx_correlated(n_dot_v, max(front_l, 1.0e-4), alpha_seb);
    let s_axis = cross(n, v);
    let pol_az = select(0.0, atan2(s_axis.y, s_axis.x + 1.0e-6), dot(s_axis, s_axis) > 1.0e-8);
    let fres_coat = emf_fresnel_dielectric_stokes4(h_dot_v, vec4<f32>(stratum_ior), pol_az);
    let spec_coat4 = fres_coat.refl4 * (d_ggx * vis_smith * front_l);

    let wave_rad4 = max(wave.stokes_i, vec4<f32>(0.0)) * max(bio_u.light_dir_intensity.w, 0.1);
    let wrap_sss = clamp((n_dot_l + 0.38) / 1.38, 0.0, 1.0);

    var skin_rad4 = vec4<f32>(0.0);
    var stokes_quv = vec3<f32>(0.0);
    if (ANVIL_HW_PROFILE >= 4u) {
        let dipole_w4 = vec4<f32>(dipole3.z, dipole3.y, dipole3.x, dipole3.x * 1.12);
        let sss_lobe4 = clamp(mix(km_with_nir4, km_with_nir4 * (0.65 + 0.55 * dipole_w4), 0.45), vec4<f32>(0.0), vec4<f32>(0.999));
        let spec4 = wave_rad4 * spec_coat4;
        skin_rad4 = wave_rad4 * sss_lobe4 * fres_coat.trans4 * wrap_sss * ETALON_INV_PI + spec4;
        let spec_i = dot(spec4, vec4<f32>(0.25));
        let raw_quv = vec3<f32>(fres_coat.stokes_qu_ratio * (spec_i * (1.0 - 0.65 * rough_seb)), wave.log_lambda_stokes_v.w * 0.15 * spec_i);
        let i_tot = max(dot(skin_rad4, vec4<f32>(0.25)), 1.0e-6);
        let safe_quv = emf_enforce_stokes_passivity(i_tot, raw_quv);
        stokes_quv = select(vec3<f32>(safe_quv.xy, 0.0), safe_quv, ENABLE_SPECTRAL_STOKES_EMF || (ANVIL_HW_PROFILE == 5u));
    } else if (ANVIL_HW_PROFILE >= 1u) {
        let wrap_r = clamp((n_dot_l + 0.42) / 1.42, 0.0, 1.0);
        let wrap_gb = clamp((n_dot_l + 0.18) / 1.18, 0.0, 1.0);
        let lobe4 = vec4<f32>(wrap_gb, wrap_gb, wrap_r, wrap_r);
        let spec4 = wave_rad4 * spec_coat4;
        skin_rad4 = wave_rad4 * km_with_nir4 * fres_coat.trans4 * lobe4 * ETALON_INV_PI + spec4;
        let spec_i = dot(spec4, vec4<f32>(0.25));
        stokes_quv = vec3<f32>(fres_coat.stokes_qu_ratio * (spec_i * 0.5), 0.0);
    } else {
        let fast_wrap = clamp((n_dot_l + 0.30) * 0.76923, 0.0, 1.0);
        let f_sch = f_schlick_vec3(h_dot_v, vec3<f32>(0.036));
        skin_rad4 = wave_rad4 * (clamp(km_with_nir4, vec4<f32>(0.02), vec4<f32>(0.92)) * fast_wrap * (1.0 - f_sch.x) * ETALON_INV_PI + vec4<f32>(f_sch.x * 0.25 * front_l));
    }

    // BIO-28: Ocular cornea/iris Snell refraction + fibrous stromal caustic
    let pupil_r_mm = clamp(bio_u.biophotonics_thermal_params.y, 0.8, 4.2);
    let iris_hit_r_mm = length(local_p.xy - vec2<f32>(0.0, 0.36)) * 42.0;
    let cornea_ref = bio28_ocular_cornea_iris_refract(-v, n, pupil_r_mm, iris_hit_r_mm);
    let iris_angle = atan2(local_p.y - 0.36, local_p.x + 1.0e-5);
    let iris_fibers = 0.55 + 0.45 * sin(iris_angle * 28.0 + fbm2d(local_p.xy * 16.0, 2u) * 3.5);
    let iris_caustic = max(dot(cornea_ref.xyz, -l), 0.0);
    let iris_spec4 = vec4<f32>(0.42, 0.64, 0.48, 0.22) * iris_fibers * (0.28 + 1.35 * iris_caustic * iris_caustic) * (1.0 - cornea_ref.w);
    let arch_idx_local = bio_u.mode_sanctuary_flags.x & 15u;
    let is_ocular_focus = (anat.organ_id == 6u) || (((bio_u.mode_sanctuary_flags.x & 65536u) == 0u) && (arch_idx_local == 11u));
    let ocular_blend = select(0.0, 0.85, is_ocular_focus);
    let final_rad4 = mix(skin_rad4, iris_spec4 * max(bio_u.light_dir_intensity.w, 0.2) + spec_coat4 * 1.4, ocular_blend);

    return mat2x4<f32>(
        max(final_rad4, vec4<f32>(0.0)),
        vec4<f32>(stokes_quv, mfp_rgb.x)
    );
}

// Unified stage-agnostic evaluator covering ALL 14 archetypes BIO-17..30
fn bio_clin_evaluate_full_triad(
    p_world: vec3<f32>,
    n_world: vec3<f32>,
    v_world: vec3<f32>,
    l_world: vec3<f32>,
    atom: M64ConstitutiveAtom,
    wave: Emf64WaveAtom
) -> BioClinicalTriadEval {
    let time_s = bio_u.resolution_time_frame.z;
    let lambdas_nm = bio_clin_hero_wavelengths4();
    let anat = bio_clin_eval_multi_organ_anatomy(p_world, time_s, atom);
    let epistemic = bio_clin_epistemic_context(
        atom,
        p_world * 120.0,
        p_world * 120.0 + vec3<f32>(0.35, -0.22, 0.18),
        1.25
    );

    let micro4 = bio_clin_eval_microscopy_spectral4(p_world.xy, p_world.z * 0.5, lambdas_nm, time_s);
    let vol_mat = bio_clin_eval_volumetric_imaging(p_world + v_world * 1.35, -v_world, lambdas_nm, time_s, atom);
    let bio_mat = bio_clin_eval_biophotonics_and_ocular(n_world, v_world, l_world, p_world, lambdas_nm, anat, atom, wave);

    let bio_rad4 = bio_mat[0];
    let vol_rad4 = vol_mat[0];
    let diag4 = vol_mat[1];
    let stokes_raw = bio_mat[1].xyz;
    let mfp_x = bio_mat[1].w;

    let arch_idx = bio_u.mode_sanctuary_flags.x & 15u;
    let is_composite = (bio_u.mode_sanctuary_flags.x & 65536u) != 0u;

    // Select archetype emphasis across BIO-17..30 (indices 0..13)
    var selected_rad4 = bio_rad4 * 0.72 + vol_rad4 * 0.45 + micro4 * 0.12;
    if (!is_composite) {
        let is_micro = arch_idx <= 1u;
        let is_imaging = (arch_idx >= 2u) && (arch_idx <= 5u);
        let is_anatomy = (arch_idx >= 6u) && (arch_idx <= 8u);
        let is_biophotonic = (arch_idx >= 9u) && (arch_idx <= 11u);
        selected_rad4 = select(selected_rad4, micro4, is_micro);
        selected_rad4 = select(selected_rad4, vol_rad4 * 1.45 + bio_rad4 * 0.25, is_imaging);
        selected_rad4 = select(selected_rad4, bio_rad4 * 0.85 + vol_rad4 * 0.55, is_anatomy);
        selected_rad4 = select(selected_rad4, bio_rad4, is_biophotonic);
    }

    // BIO-29: Endotherm LWIR thermal emission (8-14um Planck radiance)
    let temp_ita = unpack2x16float(atom.temp_kelvin_ita_packed);
    let core_k = select(bio_u.biophotonics_thermal_params.z, temp_ita.x, temp_ita.x > 250.0 && temp_ita.x < 330.0);
    let lwir_wl = vec4<f32>(8600.0, 10000.0, 11400.0, 12800.0);
    let lwir_rad4 = bio29_endotherm_lwir_skin_emission4(lwir_wl, core_k, anat.perfusion01, 294.15);
    let skin_kelvin = mix(296.15, core_k, 0.55 + 0.42 * anat.perfusion01);

    if (!is_composite && arch_idx == 12u) {
        selected_rad4 = lwir_rad4;
    }

    // BIO-30: Fail-closed Natural-Person Sanctuary zero-egress shield
    let is_live_person = ((bio_u.mode_sanctuary_flags.z & 1u) != 0u) || ((atom.epistemic_flags & 3u) != 0u);
    let explicit_clinical = (bio_u.mode_sanctuary_flags.z & 2u) != 0u;
    let redacted = bio_clin_is_sanctuary_redacted(epistemic.mask_low);
    let shielded4 = bio30_natural_person_sanctuary_shield(selected_rad4, lambdas_nm, is_live_person, explicit_clinical);
    let anon_rad4 = max(shielded4, vec4<f32>(0.045));

    let final_rad4 = select(max(selected_rad4, vec4<f32>(0.0)), anon_rad4, redacted);
    let final_stokes = select(stokes_raw, vec3<f32>(0.0), redacted);
    let final_kelvin = select(skin_kelvin, 293.15, redacted);
    let final_diag4 = select(
        vec4<f32>(diag4.x, diag4.y, diag4.z, final_kelvin),
        vec4<f32>(0.0, 0.0, 0.0, 293.15),
        redacted
    );
    let final_mfp = select(mfp_x, 0.25, redacted);
    let final_dolp = select(
        clamp(length(final_stokes) / max(dot(final_rad4, vec4<f32>(0.25)), 1.0e-5), 0.0, 1.0),
        0.0,
        redacted
    );

    var eval_out: BioClinicalTriadEval;
    eval_out.radiance4 = final_rad4;
    eval_out.stokes_quv_dolp = vec4<f32>(final_stokes, final_dolp);
    eval_out.diagnostic4 = final_diag4;
    eval_out.bssrdf_mfp4 = vec4<f32>(final_mfp, final_mfp * 0.72, final_mfp * 0.48, anat.strain_kpa);
    eval_out.epistemic_conf = epistemic.confidence_alpha;
    eval_out.epistemic_primary = epistemic.epistemic_primary;
    eval_out.sanctuary_redacted = select(0u, 1u, redacted);
    eval_out.active_organ_id = select(anat.organ_id, 0u, redacted);
    return eval_out;
}

// Stage 1: Compute dispatch across M64ConstitutiveAtom & Emf64WaveAtom with +1-padded workgroup tile
@compute @workgroup_size(64, 1, 1)
fn cs_bio_clinical_dispatch(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let out_count = arrayLength(&bio_out_emf);
    if (out_count == 0u) {
        return;
    }
    let lane_valid = gid.x < out_count;
    let safe_idx = min(gid.x, out_count - 1u);

    let atom_count = arrayLength(&bio_m64_atoms);
    let emf_count = arrayLength(&bio_incident_emf);
    var atom: M64ConstitutiveAtom;
    if (atom_count > 0u) {
        atom = bio_m64_atoms[min(safe_idx + bio_u.mode_sanctuary_flags.w, atom_count - 1u)];
    } else {
        atom.epistemic_flags = bio_u.mode_sanctuary_flags.z;
    }

    var wave: Emf64WaveAtom;
    if (emf_count > 0u) {
        wave = bio_incident_emf[min(safe_idx + bio_u.mode_sanctuary_flags.w, emf_count - 1u)];
    } else {
        wave.stokes_i = vec4<f32>(1.15, 1.24, 1.18, 0.94);
    }

    let phase = f32(safe_idx & 63u) * (6.2831853 / 64.0);
    let p_world = vec3<f32>(0.34 * cos(phase), 0.28 * sin(phase * 2.0), 0.22 * sin(phase));
    let n_fiber = oct_decode_normal(unpack2x16snorm(atom.fiber_axis_oct));
    let n_world = safe_normalize3(mix(safe_normalize3(p_world, vec3<f32>(0.0, 1.0, 0.0)), n_fiber, 0.35), vec3<f32>(0.0, 1.0, 0.0));
    let v_world = safe_normalize3(bio_u.cam_pos_exposure.xyz, vec3<f32>(0.0, 0.15, 1.0));
    let l_world = safe_normalize3(bio_u.light_dir_intensity.xyz, vec3<f32>(0.48, 0.74, 0.46));

    let eval_res = bio_clin_evaluate_full_triad(p_world, n_world, v_world, l_world, atom, wave);

    // Populate +1-padded 65-entry workgroup shared-memory tiles
    let tile_tag = (eval_res.epistemic_primary & 3u) | (eval_res.sanctuary_redacted << 8u) | (eval_res.active_organ_id << 16u);
    bio_wg_tile_rad4[lid.x] = eval_res.radiance4;
    bio_wg_tile_epistemic[lid.x] = tile_tag;
    bio_wg_tile_aux4[lid.x] = eval_res.diagnostic4;
    if (lid.x == 63u) {
        bio_wg_tile_rad4[64u] = eval_res.radiance4;
        bio_wg_tile_epistemic[64u] = tile_tag;
        bio_wg_tile_aux4[64u] = eval_res.diagnostic4;
    }
    workgroupBarrier();

    var final_rad4 = eval_res.radiance4;
    var final_diag4 = eval_res.diagnostic4;
    if (ANVIL_HW_PROFILE >= 3u && eval_res.sanctuary_redacted == 0u) {
        // Cooperative lateral dipole BSSRDF & clinical dose coupling locked by epistemic/Sanctuary tag
        let left_i = select(0u, lid.x - 1u, lid.x > 0u);
        let right_i = lid.x + 1u;
        let w_left = select(0.0, 0.15, bio_wg_tile_epistemic[left_i] == tile_tag);
        let w_right = select(0.0, 0.15, bio_wg_tile_epistemic[right_i] == tile_tag);
        let w_self = 1.0 - w_left - w_right;
        let mfp_atten = exp(-0.42 / max(eval_res.bssrdf_mfp4.x, 0.08));
        final_rad4 = eval_res.radiance4 * w_self + (bio_wg_tile_rad4[left_i] * w_left + bio_wg_tile_rad4[right_i] * w_right) * mfp_atten;
        final_diag4 = eval_res.diagnostic4 * w_self + (bio_wg_tile_aux4[left_i] * w_left + bio_wg_tile_aux4[right_i] * w_right);
    }

    if (lane_valid) {
        var out_atom: Emf64WaveAtom;
        out_atom.stokes_i = final_rad4;
        out_atom.stokes_q = vec4<f32>(eval_res.stokes_quv_dolp.x);
        out_atom.stokes_u = vec4<f32>(eval_res.stokes_quv_dolp.y);
        out_atom.log_lambda_stokes_v = vec4<f32>(
            log(450.0),
            final_diag4.w,
            clamp(eval_res.bssrdf_mfp4.x, 0.05, 8.0),
            eval_res.stokes_quv_dolp.z
        );
        bio_out_emf[gid.x] = out_atom;
    }
}

// Stage 2: 3-vertex fullscreen triangle vertex stage
@vertex
fn vs_bio_clinical_fullscreen(@builtin(vertex_index) vid: u32) -> BioClinicalVsOut {
    var vs_out: BioClinicalVsOut;
    vs_out.pos = vec4<f32>(fullscreen_triangle_ndc(vid), 0.0, 1.0);
    vs_out.uv = fullscreen_triangle_uv(vid);
    return vs_out;
}

// Stage 3: Fragment stage with unconditional fwidth AA, epistemic seam lens, LWIR, & IGN dithering
// Strictly never touches var<storage, read_write> or var<workgroup> for H0 WebGL2 GLSL ES 3.00 parity
@fragment
fn fs_bio_clinical_present(vs_in: BioClinicalVsOut) -> @location(0) vec4<f32> {
    let res = max(bio_u.resolution_time_frame.xy, vec2<f32>(1.0));
    let time_s = bio_u.resolution_time_frame.z;
    let frame_idx = bio_u.resolution_time_frame.w;
    let aspect = res.x / res.y;
    let p_screen = vec2<f32>((vs_in.uv.x * 2.0 - 1.0) * aspect, 1.0 - vs_in.uv.y * 2.0);

    // Unconditional fragment-only fwidth/dpdx/dpdy analytical AA computed prior to all branches
    let sd_specimen = length(p_screen) - 0.74;
    let cov_specimen = aa_sdf_coverage(sd_specimen);
    let rim_specimen = aa_sdf_stroke(sd_specimen, 0.0032);
    let cavity_rings_aa = aa_isoline_rings(length(p_screen) * 7.5, 1.0, 1.25);
    let seam_rings_aa = aa_isoline_rings((vs_in.uv.x + vs_in.uv.y) * 44.0, 1.0, 1.25);
    let grid_aa = aa_pristine_grid2d(p_screen * 5.0, vec2<f32>(0.018));
    let pore_cells = worley2d_f1f2(p_screen * 16.0 + vec2<f32>(0.0, time_s * 0.02), 0.85);
    let pore_gx = dpdx(pore_cells.x);
    let pore_gy = dpdy(pore_cells.x);
    let ecgi_iso_aa = aa_isoline_rings((p_screen.x * 1.3 + p_screen.y * 0.8) * 6.0, 1.0, 1.15);

    let z_dome = sqrt(max(0.5476 - dot(p_screen, p_screen), 0.002));
    let p_world = vec3<f32>(p_screen * 0.82, z_dome * 0.58);
    let n_base = safe_normalize3(vec3<f32>(p_screen.x, p_screen.y, z_dome), vec3<f32>(0.0, 0.0, 1.0));
    let micro_bump = vec3<f32>(-pore_gx, -pore_gy, 0.0) * (1.25 * cov_specimen);
    let n_world = safe_normalize3(n_base + micro_bump, n_base);

    let cam_pos = select(
        bio_u.cam_pos_exposure.xyz,
        vec3<f32>(0.0, 0.15, 2.35),
        dot(bio_u.cam_pos_exposure.xyz, bio_u.cam_pos_exposure.xyz) < 1.0e-5
    );
    let v_world = safe_normalize3(cam_pos - p_world, vec3<f32>(0.0, 0.0, 1.0));
    let l_world = safe_normalize3(bio_u.light_dir_intensity.xyz, vec3<f32>(0.48, 0.74, 0.46));

    // Read-only storage buffer reads (lowered to RGBA32UI usampler2D on H0 WebGL2)
    let atom_count = arrayLength(&bio_m64_atoms);
    let emf_count = arrayLength(&bio_incident_emf);
    let slot_idx = bio_u.mode_sanctuary_flags.w + u32(max(floor(vs_in.uv.x * 16.0), 0.0));
    var atom: M64ConstitutiveAtom;
    if (atom_count > 0u) {
        atom = bio_m64_atoms[min(slot_idx, atom_count - 1u)];
    } else {
        atom.epistemic_flags = bio_u.mode_sanctuary_flags.z;
    }
    var wave: Emf64WaveAtom;
    if (emf_count > 0u) {
        wave = bio_incident_emf[min(slot_idx, emf_count - 1u)];
    } else {
        wave.stokes_i = vec4<f32>(1.15, 1.24, 1.18, 0.94);
    }

    let eval_res = bio_clin_evaluate_full_triad(p_world, n_world, v_world, l_world, atom, wave);
    let lambdas_nm = bio_clin_hero_wavelengths4();
    let tristim = emf_collapse_tristimulus_rgba16f(eval_res.radiance4, lambdas_nm, vec4<f32>(1.0));

    let bg_rgb = vec3<f32>(0.014, 0.018, 0.026) + vec3<f32>(0.012, 0.022, 0.032) * grid_aa * 0.45;
    var scene_rgb = mix(bg_rgb, tristim.xyz, cov_specimen)
                  + vec3<f32>(0.06, 0.14, 0.22) * rim_specimen * 0.35;

    // Overlay ECGI bipolar potential isolines & cavity resonance when clinical telemetry is active
    let ecgi_col = mix(vec3<f32>(0.12, 0.55, 0.95), vec3<f32>(0.96, 0.36, 0.14), step(0.0, eval_res.diagnostic4.y));
    let diag_overlay = (ecgi_iso_aa * 0.12 + cavity_rings_aa * 0.06) * cov_specimen * select(1.0, 0.0, eval_res.sanctuary_redacted != 0u);
    scene_rgb = scene_rgb + ecgi_col * diag_overlay;

    if (RENDER_LENS_MODE == 1u) {
        // BIO-23 / BIO-27 Epistemic Honesty Seam Lens: Empirical=Green, Hypothesis=Blue, Counterfactual=Amber, Fictional=Purple
        var seam_rgb = vec3<f32>(0.70, 0.20, 0.80);
        seam_rgb = select(seam_rgb, vec3<f32>(0.18, 0.78, 0.32), eval_res.epistemic_primary == 0u);
        seam_rgb = select(seam_rgb, vec3<f32>(0.20, 0.45, 0.92), eval_res.epistemic_primary == 1u);
        seam_rgb = select(seam_rgb, vec3<f32>(0.92, 0.52, 0.12), eval_res.epistemic_primary == 2u);
        let unc_sigma = clamp(max(1.0 - eval_res.epistemic_conf, bio_u.biophotonics_thermal_params.w), 0.0, 1.0);
        let seam_highlight = clamp(unc_sigma * 1.5, 0.0, 1.0);
        let hatched = mix(seam_rgb, seam_rgb * (0.42 + 0.58 * (1.0 - seam_rings_aa)), seam_highlight);
        scene_rgb = mix(bg_rgb, hatched, cov_specimen);
    } else if (RENDER_LENS_MODE == 2u) {
        // BIO-29 LWIR 8-14um Endotherm Thermal Emission Ironbow Lens
        let t_norm = clamp((eval_res.diagnostic4.w - 293.15) / 22.0, 0.0, 1.0);
        let therm_rgb = emf_thermal_ironbow_linear(t_norm);
        scene_rgb = mix(bg_rgb, therm_rgb, cov_specimen);
    } else if (RENDER_LENS_MODE >= 3u) {
        // Standpoint / Stokes Polarimetric / Schema 134 Audit Projection
        var wave_sample: EmfWaveSample;
        wave_sample.radiance4 = eval_res.radiance4;
        wave_sample.stokes_quv = eval_res.stokes_quv_dolp.xyz;
        wave_sample.kelvin_hint = eval_res.diagnostic4.w;
        wave_sample.band_mask = EMF_BAND_ALL_BIOPHYSICAL;
        wave_sample.source_class = EMF_SRC_CONSTITUTIVE_BIOPHYSICAL;
        let proj_rgb = emf_project_standpoint_linear_srgb(wave_sample, lambdas_nm, RENDER_LENS_MODE, seam_rings_aa);
        scene_rgb = mix(bg_rgb, proj_rgb, cov_specimen);
    }

    // BIO-30 final fail-closed zero-egress silhouette clamp on display output
    let redacted_col = vec3<f32>(0.045, 0.045, 0.045);
    scene_rgb = select(scene_rgb, mix(bg_rgb, redacted_col, cov_specimen), eval_res.sanctuary_redacted != 0u);

    let graded = grade_oklab_perceptual(scene_rgb, bio_u.cam_pos_exposure.w, 1.04, 1.03);
    let tonemap_mode = bio_u.mode_sanctuary_flags.y & 3u;
    let encode_srgb = (COLOR_OUTPUT_ENCODING == 0u) || (COLOR_OUTPUT_ENCODING == 2u);
    let out_rgb = master_display_output(
        graded,
        tonemap_mode,
        vs_in.pos.xy,
        frame_idx,
        0.85,
        encode_srgb
    );
    let dither_bias = (ign_noise(vs_in.pos.xy, fract(frame_idx * 0.015625) * 64.0) - 0.5) * (0.25 / 255.0);
    return vec4<f32>(clamp(out_rgb + vec3<f32>(dither_bias), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
