struct ArtisticDebugUniforms {
    resolution_time: vec4<f32>,
    camera_orbit_zoom: vec4<f32>,
    exposure_contrast_chroma_grain: vec4<f32>,
    sun_elev_azim_rough_sss: vec4<f32>,
    warp_spring_cutaway_lens: vec4<f32>,
    tonemap_epistemic_flags: vec4<u32>,
}

struct M64ConstitutiveAtom {
    density_kg_m3: f32,
    bulk_modulus_pa: f32,
    shear_modulus_pa: f32,
    viscosity_pas: f32,
    fiber_axis_oct: u32,
    anisotropy_ratio: f32,
    moisture_porosity_packed: u32,
    thermal_packed: u32,
    electrochem_packed: u32,
    damage_fatigue_packed: u32,
    optical_ior_packed: u32,
    ontology_qhash_low: u32,
    ontology_qhash_high: u32,
    epistemic_flags: u32,
    temp_kelvin_ita_packed: u32,
    reserved_crc32c: u32,
}

struct Emf64WaveAtom {
    stokes_i: vec4<f32>,
    stokes_q: vec4<f32>,
    stokes_u: vec4<f32>,
    log_lambda_stokes_v: vec4<f32>,
}

struct EmfCellRecord64 {
    lane0: vec4<f32>,
    lane1: vec4<f32>,
    lane2: vec4<f32>,
    lane3: vec4<f32>,
}

struct EmfSurfaceSpectrum64 {
    e0_visible_basis: vec4<f32>,
    e1_bio_optical: vec4<f32>,
    e2_polarimetric_rf: vec4<f32>,
    schema134_provenance: vec4<u32>,
}

struct SpectralPacket {
    wavelengths_nm: vec4<f32>,
    radiance: vec4<f32>,
    phase_rad: vec4<f32>,
    polarization: vec4<f32>,
}

struct EmfMediumProfile {
    cauchy_sellmeier: vec4<f32>,
    absorption_basis: vec4<f32>,
    dispersion_mods: vec4<f32>,
}

struct EmfEcologicalFlux16 {
    uv_par_nir_lwir_wm2: vec4<f32>,
}

struct Qac64AcousticAtom {
    pressure_bands_pa: vec4<f32>,
    particle_vel_imp: vec4<f32>,
    sh_hoa_order1: vec4<f32>,
    doppler_haptic: vec4<f32>,
}

struct PgaMotor3D {
    rotor: vec4<f32>,
    translator: vec4<f32>,
}

struct BifurcationContext16 {
    mask_low: u32,
    mask_high: u32,
    epistemic_primary: u32,
    confidence_alpha: f32,
}

struct GaussianSurfel10D {
    pos_radius: vec4<f32>,
    cov_rot_scale: vec4<u32>,
    spectral_epistemic: vec4<u32>,
}

struct ImpostorRecord64 {
    bounds_center_rad: vec4<f32>,
    atlas_uv_rect: vec4<f32>,
    frame_grid_wind: vec4<u32>,
    spectral_tint_sh: vec4<u32>,
}

struct InstanceOverride8 {
    physiological_f16x2: u32,
    epistemic_wardrobe_u32: u32,
}

struct PrevisGuidePacket64 {
    flick_timestamp_lo_hi: vec2<u32>,
    shot_index_and_flags: u32,
    cryptomatte_char_seed: u32,
    focal_mm_tstop_shutter: vec4<f32>,
    line_of_action_axis: vec4<f32>,
    prev_cam_enu_delta: vec4<f32>,
}

struct QuantumOrbitalShell64 {
    center_bohr_l: vec4<f32>,
    exponents_alpha: vec4<f32>,
    contraction_coeff: vec4<f32>,
    mo_density_meta: vec4<f32>,
}
