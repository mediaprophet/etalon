#[cfg(feature = "prism-validate")]
use core::mem::{align_of, offset_of, size_of};

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

#[cfg(feature = "prism-validate")]
use crate::layout_verifier::{
    verify_wgsl_struct_layout, LayoutMismatchError, VerifiedStructLayout,
};

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct ArtisticDebugUniforms {
    pub resolution_time: [f32; 4],
    pub camera_orbit_zoom: [f32; 4],
    pub exposure_contrast_chroma_grain: [f32; 4],
    pub sun_elev_azim_rough_sss: [f32; 4],
    pub warp_spring_cutaway_lens: [f32; 4],
    pub tonemap_epistemic_flags: [u32; 4],
}

impl Default for ArtisticDebugUniforms {
    fn default() -> Self {
        Self {
            resolution_time: [1280.0, 720.0, 0.0, 0.0166667],
            camera_orbit_zoom: [0.35, 0.22, 1.0, 0.0],
            exposure_contrast_chroma_grain: [0.0, 1.05, 1.08, 0.85],
            sun_elev_azim_rough_sss: [0.42, 0.78, 0.24, 0.55],
            warp_spring_cutaway_lens: [1.65, 6.0, 0.0, 0.0],
            tonemap_epistemic_flags: [0, 0, 1, 0],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct M64ConstitutiveAtom {
    pub density_kg_m3: f32,
    pub bulk_modulus_pa: f32,
    pub shear_modulus_pa: f32,
    pub viscosity_pas: f32,
    pub fiber_axis_oct: u32,
    pub anisotropy_ratio: f32,
    pub moisture_porosity_packed: u32,
    pub thermal_packed: u32,
    pub electrochem_packed: u32,
    pub damage_fatigue_packed: u32,
    pub optical_ior_packed: u32,
    pub ontology_qhash_low: u32,
    pub ontology_qhash_high: u32,
    pub epistemic_flags: u32,
    pub temp_kelvin_ita_packed: u32,
    pub reserved_crc32c: u32,
}

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct Emf64WaveAtom {
    pub stokes_i: [f32; 4],
    pub stokes_q: [f32; 4],
    pub stokes_u: [f32; 4],
    pub log_lambda_stokes_v: [f32; 4],
}

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct EmfCellRecord64 {
    pub lane0: [f32; 4],
    pub lane1: [f32; 4],
    pub lane2: [f32; 4],
    pub lane3: [f32; 4],
}

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct EmfSurfaceSpectrum64 {
    pub e0_visible_basis: [f32; 4],
    pub e1_bio_optical: [f32; 4],
    pub e2_polarimetric_rf: [f32; 4],
    pub schema134_provenance: [u32; 4],
}

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct SpectralPacket {
    pub wavelengths_nm: [f32; 4],
    pub radiance: [f32; 4],
    pub phase_rad: [f32; 4],
    pub polarization: [f32; 4],
}

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct EmfMediumProfile {
    pub cauchy_sellmeier: [f32; 4],
    pub absorption_basis: [f32; 4],
    pub dispersion_mods: [f32; 4],
}

fn solve_reg_3x3(mut ata: [[f64; 3]; 3], atb: [f64; 3]) -> Option<[f64; 3]> {
    ata[0][0] += 1.0e-11;
    ata[1][1] += 1.0e-11;
    ata[2][2] += 1.0e-11;
    let det = ata[0][0] * (ata[1][1] * ata[2][2] - ata[1][2] * ata[2][1])
        - ata[0][1] * (ata[1][0] * ata[2][2] - ata[1][2] * ata[2][0])
        + ata[0][2] * (ata[1][0] * ata[2][1] - ata[1][1] * ata[2][0]);
    if !det.is_finite() || det.abs() < 1.0e-18 {
        return None;
    }
    let inv = 1.0 / det;
    let x0 = atb[0] * (ata[1][1] * ata[2][2] - ata[1][2] * ata[2][1])
        - ata[0][1] * (atb[1] * ata[2][2] - ata[1][2] * atb[2])
        + ata[0][2] * (atb[1] * ata[2][1] - ata[1][1] * atb[2]);
    let x1 = ata[0][0] * (atb[1] * ata[2][2] - ata[1][2] * atb[2])
        - atb[0] * (ata[1][0] * ata[2][2] - ata[1][2] * ata[2][0])
        + ata[0][2] * (ata[1][0] * atb[2] - atb[1] * ata[2][0]);
    let x2 = ata[0][0] * (ata[1][1] * atb[2] - atb[1] * ata[2][1])
        - ata[0][1] * (ata[1][0] * atb[2] - atb[1] * ata[2][0])
        + atb[0] * (ata[1][0] * ata[2][1] - ata[1][1] * ata[2][0]);
    Some([x0 * inv, x1 * inv, x2 * inv])
}

impl EmfMediumProfile {
    pub fn fit_cauchy_from_ior_samples(
        samples_nm_ior: &[(f32, f32)],
        absorption_sigma_scale: f32,
        temp_kelvin: f32,
    ) -> Self {
        let mut ata = [[0.0f64; 3]; 3];
        let mut atb = [0.0f64; 3];
        for &(lambda_nm, n_val) in samples_nm_ior {
            let wl_um = (lambda_nm.clamp(250.0, 14_000.0) as f64) * 1.0e-3;
            let inv_l2 = 1.0 / (wl_um * wl_um);
            let phi = [1.0, inv_l2, inv_l2 * inv_l2];
            let n64 = n_val as f64;
            for r in 0..3 {
                atb[r] += phi[r] * n64;
                for c in 0..3 {
                    ata[r][c] += phi[r] * phi[c];
                }
            }
        }
        let coeffs_um = solve_reg_3x3(ata, atb).unwrap_or([1.333, 0.0032, 0.0]);
        Self {
            cauchy_sellmeier: [
                coeffs_um[0] as f32,
                (coeffs_um[1] * 1.0e6) as f32,
                (coeffs_um[2] * 1.0e12) as f32,
                0.0,
            ],
            absorption_basis: [0.0, 0.0, 0.0, absorption_sigma_scale],
            dispersion_mods: [0.0, temp_kelvin, 0.0, 0.0],
        }
    }
}

impl EmfSurfaceSpectrum64 {
    pub fn pack_lwir_emissivity_dt(emissivity: f32, dt_k: f32) -> f32 {
        let q_eps = (emissivity.clamp(0.0, 1.0) * 2047.0).round() as u32;
        let q_dt = ((dt_k + 32.0) / 0.03125).round().clamp(0.0, 4095.0) as u32;
        let code = (1u32 << 23) | ((q_eps & 2047) << 12) | (q_dt & 4095);
        code as f32
    }

    pub fn fit_from_emf_spd(
        vis_samples_nm_refl: &[(f32, f32)],
        tau_vis: f32,
        uv_350_refl: f32,
        nir_850_refl: f32,
        swir_1610_refl: f32,
        lwir_emissivity: f32,
        dt_k: f32,
        band_mask: u32,
        source_class: u32,
    ) -> Self {
        let mut ata = [[0.0f64; 3]; 3];
        let mut atb = [0.0f64; 3];
        for &(lambda_nm, refl) in vis_samples_nm_refl {
            let r = (refl.clamp(0.004, 0.996)) as f64;
            let f_target = (2.0 * r - 1.0) / (2.0 * (r * (1.0 - r)).sqrt());
            let u = (((lambda_nm as f64) - 380.0) / 400.0).clamp(0.0, 1.0);
            let phi = [u * u, u, 1.0];
            for row in 0..3 {
                atb[row] += phi[row] * f_target;
                for col in 0..3 {
                    ata[row][col] += phi[row] * phi[col];
                }
            }
        }
        let jh = solve_reg_3x3(ata, atb).unwrap_or([0.0, 0.0, 0.0]);
        Self {
            e0_visible_basis: [
                jh[0] as f32,
                jh[1] as f32,
                jh[2] as f32,
                tau_vis.clamp(0.0, 1.0),
            ],
            e1_bio_optical: [
                uv_350_refl.clamp(0.0, 1.0),
                nir_850_refl.clamp(0.0, 1.0),
                swir_1610_refl.clamp(0.0, 1.0),
                Self::pack_lwir_emissivity_dt(lwir_emissivity, dt_k),
            ],
            e2_polarimetric_rf: [0.0, 0.0, 0.0, 0.0],
            schema134_provenance: [
                band_mask & EMF_BAND_ALL_BIOPHYSICAL,
                source_class,
                293_150,
                0,
            ],
        }
    }
}

pub const EMF_BAND_NONE: u32 = 0;
pub const EMF_BAND_UV_A: u32 = 1 << 0;
pub const EMF_BAND_PAR_VISIBLE: u32 = 1 << 1;
pub const EMF_BAND_NIR_RED_EDGE: u32 = 1 << 2;
pub const EMF_BAND_SWIR_HYDRATION: u32 = 1 << 3;
pub const EMF_BAND_LWIR_THERMAL: u32 = 1 << 4;
pub const EMF_BAND_STOKES_POLARIMETRIC: u32 = 1 << 5;
pub const EMF_BAND_RF_ATTENUATION: u32 = 1 << 6;
pub const EMF_BAND_ALL_BIOPHYSICAL: u32 = 0x7F;

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct Qac64AcousticAtom {
    pub pressure_bands_pa: [f32; 4],
    pub particle_vel_imp: [f32; 4],
    pub sh_hoa_order1: [f32; 4],
    pub doppler_haptic: [f32; 4],
}

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct PgaMotor3D {
    pub rotor: [f32; 4],
    pub translator: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct BifurcationContext16 {
    pub mask_low: u32,
    pub mask_high: u32,
    pub epistemic_primary: u32,
    pub confidence_alpha: f32,
}

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct GaussianSurfel10D {
    pub pos_radius: [f32; 4],
    pub cov_rot_scale: [u32; 4],
    pub spectral_epistemic: [u32; 4],
}

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct ImpostorRecord64 {
    pub bounds_center_rad: [f32; 4],
    pub atlas_uv_rect: [f32; 4],
    pub frame_grid_wind: [u32; 4],
    pub spectral_tint_sh: [u32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable, Serialize, Deserialize)]
pub struct InstanceOverride8 {
    pub physiological_f16x2: u32,
    pub epistemic_wardrobe_u32: u32,
}

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct PrevisGuidePacket64 {
    pub flick_timestamp_lo_hi: [u32; 2],
    pub shot_index_and_flags: u32,
    pub cryptomatte_char_seed: u32,
    pub focal_mm_tstop_shutter: [f32; 4],
    pub line_of_action_axis: [f32; 4],
    pub prev_cam_enu_delta: [f32; 4],
}

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct QuantumOrbitalShell64 {
    pub center_bohr_l: [f32; 4],
    pub exponents_alpha: [f32; 4],
    pub contraction_coeff: [f32; 4],
    pub mo_density_meta: [f32; 4],
}

#[cfg(feature = "prism-validate")]
pub fn verify_all_wesl_stdlib_layouts() -> Result<Vec<VerifiedStructLayout>, LayoutMismatchError> {
    let src = super::WESL_CONTAINERS_SRC;
    let mut out = Vec::with_capacity(12);

    out.push(verify_wgsl_struct_layout(
        src,
        "ArtisticDebugUniforms",
        size_of::<ArtisticDebugUniforms>(),
        align_of::<ArtisticDebugUniforms>(),
        &[
            (
                "resolution_time",
                offset_of!(ArtisticDebugUniforms, resolution_time),
            ),
            (
                "camera_orbit_zoom",
                offset_of!(ArtisticDebugUniforms, camera_orbit_zoom),
            ),
            (
                "exposure_contrast_chroma_grain",
                offset_of!(ArtisticDebugUniforms, exposure_contrast_chroma_grain),
            ),
            (
                "sun_elev_azim_rough_sss",
                offset_of!(ArtisticDebugUniforms, sun_elev_azim_rough_sss),
            ),
            (
                "warp_spring_cutaway_lens",
                offset_of!(ArtisticDebugUniforms, warp_spring_cutaway_lens),
            ),
            (
                "tonemap_epistemic_flags",
                offset_of!(ArtisticDebugUniforms, tonemap_epistemic_flags),
            ),
        ],
    )?);

    out.push(verify_wgsl_struct_layout(
        src,
        "M64ConstitutiveAtom",
        size_of::<M64ConstitutiveAtom>(),
        align_of::<M64ConstitutiveAtom>(),
        &[
            (
                "density_kg_m3",
                offset_of!(M64ConstitutiveAtom, density_kg_m3),
            ),
            (
                "bulk_modulus_pa",
                offset_of!(M64ConstitutiveAtom, bulk_modulus_pa),
            ),
            (
                "shear_modulus_pa",
                offset_of!(M64ConstitutiveAtom, shear_modulus_pa),
            ),
            (
                "viscosity_pas",
                offset_of!(M64ConstitutiveAtom, viscosity_pas),
            ),
            (
                "fiber_axis_oct",
                offset_of!(M64ConstitutiveAtom, fiber_axis_oct),
            ),
            (
                "anisotropy_ratio",
                offset_of!(M64ConstitutiveAtom, anisotropy_ratio),
            ),
            (
                "moisture_porosity_packed",
                offset_of!(M64ConstitutiveAtom, moisture_porosity_packed),
            ),
            (
                "thermal_packed",
                offset_of!(M64ConstitutiveAtom, thermal_packed),
            ),
            (
                "electrochem_packed",
                offset_of!(M64ConstitutiveAtom, electrochem_packed),
            ),
            (
                "damage_fatigue_packed",
                offset_of!(M64ConstitutiveAtom, damage_fatigue_packed),
            ),
            (
                "optical_ior_packed",
                offset_of!(M64ConstitutiveAtom, optical_ior_packed),
            ),
            (
                "ontology_qhash_low",
                offset_of!(M64ConstitutiveAtom, ontology_qhash_low),
            ),
            (
                "ontology_qhash_high",
                offset_of!(M64ConstitutiveAtom, ontology_qhash_high),
            ),
            (
                "epistemic_flags",
                offset_of!(M64ConstitutiveAtom, epistemic_flags),
            ),
            (
                "temp_kelvin_ita_packed",
                offset_of!(M64ConstitutiveAtom, temp_kelvin_ita_packed),
            ),
            (
                "reserved_crc32c",
                offset_of!(M64ConstitutiveAtom, reserved_crc32c),
            ),
        ],
    )?);

    out.push(verify_wgsl_struct_layout(
        src,
        "Emf64WaveAtom",
        size_of::<Emf64WaveAtom>(),
        align_of::<Emf64WaveAtom>(),
        &[
            ("stokes_i", offset_of!(Emf64WaveAtom, stokes_i)),
            ("stokes_q", offset_of!(Emf64WaveAtom, stokes_q)),
            ("stokes_u", offset_of!(Emf64WaveAtom, stokes_u)),
            (
                "log_lambda_stokes_v",
                offset_of!(Emf64WaveAtom, log_lambda_stokes_v),
            ),
        ],
    )?);

    out.push(verify_wgsl_struct_layout(
        src,
        "EmfCellRecord64",
        size_of::<EmfCellRecord64>(),
        align_of::<EmfCellRecord64>(),
        &[
            ("lane0", offset_of!(EmfCellRecord64, lane0)),
            ("lane1", offset_of!(EmfCellRecord64, lane1)),
            ("lane2", offset_of!(EmfCellRecord64, lane2)),
            ("lane3", offset_of!(EmfCellRecord64, lane3)),
        ],
    )?);

    out.push(verify_wgsl_struct_layout(
        src,
        "EmfSurfaceSpectrum64",
        size_of::<EmfSurfaceSpectrum64>(),
        align_of::<EmfSurfaceSpectrum64>(),
        &[
            (
                "e0_visible_basis",
                offset_of!(EmfSurfaceSpectrum64, e0_visible_basis),
            ),
            (
                "e1_bio_optical",
                offset_of!(EmfSurfaceSpectrum64, e1_bio_optical),
            ),
            (
                "e2_polarimetric_rf",
                offset_of!(EmfSurfaceSpectrum64, e2_polarimetric_rf),
            ),
            (
                "schema134_provenance",
                offset_of!(EmfSurfaceSpectrum64, schema134_provenance),
            ),
        ],
    )?);

    out.push(verify_wgsl_struct_layout(
        src,
        "SpectralPacket",
        size_of::<SpectralPacket>(),
        align_of::<SpectralPacket>(),
        &[
            ("wavelengths_nm", offset_of!(SpectralPacket, wavelengths_nm)),
            ("radiance", offset_of!(SpectralPacket, radiance)),
            ("phase_rad", offset_of!(SpectralPacket, phase_rad)),
            ("polarization", offset_of!(SpectralPacket, polarization)),
        ],
    )?);

    out.push(verify_wgsl_struct_layout(
        src,
        "EmfMediumProfile",
        size_of::<EmfMediumProfile>(),
        align_of::<EmfMediumProfile>(),
        &[
            (
                "cauchy_sellmeier",
                offset_of!(EmfMediumProfile, cauchy_sellmeier),
            ),
            (
                "absorption_basis",
                offset_of!(EmfMediumProfile, absorption_basis),
            ),
            (
                "dispersion_mods",
                offset_of!(EmfMediumProfile, dispersion_mods),
            ),
        ],
    )?);

    out.push(verify_wgsl_struct_layout(
        src,
        "Qac64AcousticAtom",
        size_of::<Qac64AcousticAtom>(),
        align_of::<Qac64AcousticAtom>(),
        &[
            (
                "pressure_bands_pa",
                offset_of!(Qac64AcousticAtom, pressure_bands_pa),
            ),
            (
                "particle_vel_imp",
                offset_of!(Qac64AcousticAtom, particle_vel_imp),
            ),
            (
                "sh_hoa_order1",
                offset_of!(Qac64AcousticAtom, sh_hoa_order1),
            ),
            (
                "doppler_haptic",
                offset_of!(Qac64AcousticAtom, doppler_haptic),
            ),
        ],
    )?);

    out.push(verify_wgsl_struct_layout(
        src,
        "PgaMotor3D",
        size_of::<PgaMotor3D>(),
        align_of::<PgaMotor3D>(),
        &[
            ("rotor", offset_of!(PgaMotor3D, rotor)),
            ("translator", offset_of!(PgaMotor3D, translator)),
        ],
    )?);

    out.push(verify_wgsl_struct_layout(
        src,
        "BifurcationContext16",
        size_of::<BifurcationContext16>(),
        align_of::<BifurcationContext16>(),
        &[
            ("mask_low", offset_of!(BifurcationContext16, mask_low)),
            ("mask_high", offset_of!(BifurcationContext16, mask_high)),
            (
                "epistemic_primary",
                offset_of!(BifurcationContext16, epistemic_primary),
            ),
            (
                "confidence_alpha",
                offset_of!(BifurcationContext16, confidence_alpha),
            ),
        ],
    )?);

    out.push(verify_wgsl_struct_layout(
        src,
        "GaussianSurfel10D",
        size_of::<GaussianSurfel10D>(),
        align_of::<GaussianSurfel10D>(),
        &[
            ("pos_radius", offset_of!(GaussianSurfel10D, pos_radius)),
            (
                "cov_rot_scale",
                offset_of!(GaussianSurfel10D, cov_rot_scale),
            ),
            (
                "spectral_epistemic",
                offset_of!(GaussianSurfel10D, spectral_epistemic),
            ),
        ],
    )?);

    out.push(verify_wgsl_struct_layout(
        src,
        "ImpostorRecord64",
        size_of::<ImpostorRecord64>(),
        align_of::<ImpostorRecord64>(),
        &[
            (
                "bounds_center_rad",
                offset_of!(ImpostorRecord64, bounds_center_rad),
            ),
            ("atlas_uv_rect", offset_of!(ImpostorRecord64, atlas_uv_rect)),
            (
                "frame_grid_wind",
                offset_of!(ImpostorRecord64, frame_grid_wind),
            ),
            (
                "spectral_tint_sh",
                offset_of!(ImpostorRecord64, spectral_tint_sh),
            ),
        ],
    )?);

    out.push(verify_wgsl_struct_layout(
        src,
        "InstanceOverride8",
        size_of::<InstanceOverride8>(),
        align_of::<InstanceOverride8>(),
        &[
            (
                "physiological_f16x2",
                offset_of!(InstanceOverride8, physiological_f16x2),
            ),
            (
                "epistemic_wardrobe_u32",
                offset_of!(InstanceOverride8, epistemic_wardrobe_u32),
            ),
        ],
    )?);

    out.push(verify_wgsl_struct_layout(
        src,
        "PrevisGuidePacket64",
        size_of::<PrevisGuidePacket64>(),
        align_of::<PrevisGuidePacket64>(),
        &[
            (
                "flick_timestamp_lo_hi",
                offset_of!(PrevisGuidePacket64, flick_timestamp_lo_hi),
            ),
            (
                "shot_index_and_flags",
                offset_of!(PrevisGuidePacket64, shot_index_and_flags),
            ),
            (
                "cryptomatte_char_seed",
                offset_of!(PrevisGuidePacket64, cryptomatte_char_seed),
            ),
            (
                "focal_mm_tstop_shutter",
                offset_of!(PrevisGuidePacket64, focal_mm_tstop_shutter),
            ),
            (
                "line_of_action_axis",
                offset_of!(PrevisGuidePacket64, line_of_action_axis),
            ),
            (
                "prev_cam_enu_delta",
                offset_of!(PrevisGuidePacket64, prev_cam_enu_delta),
            ),
        ],
    )?);

    out.push(verify_wgsl_struct_layout(
        src,
        "QuantumOrbitalShell64",
        size_of::<QuantumOrbitalShell64>(),
        align_of::<QuantumOrbitalShell64>(),
        &[
            (
                "center_bohr_l",
                offset_of!(QuantumOrbitalShell64, center_bohr_l),
            ),
            (
                "exponents_alpha",
                offset_of!(QuantumOrbitalShell64, exponents_alpha),
            ),
            (
                "contraction_coeff",
                offset_of!(QuantumOrbitalShell64, contraction_coeff),
            ),
            (
                "mo_density_meta",
                offset_of!(QuantumOrbitalShell64, mo_density_meta),
            ),
        ],
    )?);

    Ok(out)
}
