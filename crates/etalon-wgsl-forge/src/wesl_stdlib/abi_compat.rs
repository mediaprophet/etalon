//! Canonical spec §3 ABI accessors, bit-packing helpers, and size/alignment
//! verification for the Etalon WESL standard library host container structs.
//!
//! Copyright (c) 2026 Timothy Charles Holborn (CC BY-NC-ND 4.0).

use core::mem::{align_of, size_of};

use bytemuck::Pod;

use super::emf_sinks::EmfEcologicalFlux16;
use super::host_types::{
    ArtisticDebugUniforms, BifurcationContext16, Emf64WaveAtom, EmfCellRecord64, EmfMediumProfile,
    EmfSurfaceSpectrum64, GaussianSurfel10D, ImpostorRecord64, InstanceOverride8,
    M64ConstitutiveAtom, PgaMotor3D, PrevisGuidePacket64, Qac64AcousticAtom, QuantumOrbitalShell64,
    SpectralPacket,
};

/// IEEE-754 binary16 to binary32 conversion matching WGSL `unpack2x16float` semantics.
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits as u32) >> 10) & 0x1F;
    let frac = (bits as u32) & 0x03FF;

    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let f32_exp = ((e + 127) as u32) << 23;
            sign | f32_exp | (m << 13)
        }
    } else if exp == 0x1F {
        let f32_frac = if frac == 0 {
            0
        } else {
            (frac << 13) | 0x0040_0000
        };
        sign | 0x7F80_0000 | f32_frac
    } else {
        let f32_exp = (exp + 112) << 23;
        sign | f32_exp | (frac << 13)
    };

    f32::from_bits(out_bits)
}

/// IEEE-754 binary32 to binary16 conversion (round-to-nearest-even) matching WGSL `pack2x16float`.
#[inline]
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if frac == 0 {
            return sign | 0x7C00;
        }
        let nan_frac = ((frac >> 13) as u16).max(1);
        return sign | 0x7E00 | nan_frac;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased) as u32;
        let mant = 0x0080_0000 | frac;
        let round_bit = 1u32 << (shift + 12);
        let mut half_frac = mant >> (shift + 13);
        let rem = mant & ((round_bit << 1) - 1);
        if rem > round_bit || (rem == round_bit && (half_frac & 1) != 0) {
            half_frac += 1;
        }
        return sign | (half_frac as u16);
    }

    let half_exp = ((unbiased + 15) as u32) << 10;
    let half_frac = frac >> 13;
    let rem = frac & 0x1FFF;
    let rounded = if rem > 0x1000 || (rem == 0x1000 && (half_frac & 1) != 0) {
        half_exp + half_frac + 1
    } else {
        half_exp + half_frac
    };
    sign | (rounded as u16)
}

/// Packs two `f32` values into a `u32` as `[lo_f16, hi_f16]` (WGSL `pack2x16float`).
#[inline]
pub fn pack_f16x2(lo: f32, hi: f32) -> u32 {
    (f32_to_f16_bits(lo) as u32) | ((f32_to_f16_bits(hi) as u32) << 16)
}

/// Unpacks a `u32` encoded by WGSL `pack2x16float` into `(lo, hi)`.
#[inline]
pub fn unpack_f16x2(packed: u32) -> (f32, f32) {
    (
        f16_bits_to_f32((packed & 0xFFFF) as u16),
        f16_bits_to_f32((packed >> 16) as u16),
    )
}

/// Packs two `[0.0, 1.0]` values into `u32` matching WGSL `pack2x16unorm`.
#[inline]
pub fn pack_unorm16x2(lo: f32, hi: f32) -> u32 {
    let a = (lo.clamp(0.0, 1.0) * 65535.0).round() as u32;
    let b = (hi.clamp(0.0, 1.0) * 65535.0).round() as u32;
    (a & 0xFFFF) | ((b & 0xFFFF) << 16)
}

/// Unpacks a `u32` encoded by WGSL `pack2x16unorm` into `(lo, hi)` in `[0.0, 1.0]`.
#[inline]
pub fn unpack_unorm16x2(packed: u32) -> (f32, f32) {
    let a = (packed & 0xFFFF) as f32 / 65535.0;
    let b = ((packed >> 16) & 0xFFFF) as f32 / 65535.0;
    (a, b)
}

/// Packs two `[-1.0, 1.0]` values into `u32` matching WGSL `pack2x16snorm`.
#[inline]
pub fn pack_snorm16x2(lo: f32, hi: f32) -> u32 {
    let a = (lo.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16 as u32;
    let b = (hi.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16 as u32;
    a | (b << 16)
}

/// Unpacks a `u32` encoded by WGSL `pack2x16snorm` into `(lo, hi)` in `[-1.0, 1.0]`.
#[inline]
pub fn unpack_snorm16x2(packed: u32) -> (f32, f32) {
    let a = (((packed & 0xFFFF) as u16 as i16) as f32 / 32767.0).clamp(-1.0, 1.0);
    let b = ((((packed >> 16) & 0xFFFF) as u16 as i16) as f32 / 32767.0).clamp(-1.0, 1.0);
    (a, b)
}

/// Trait providing canonical WESL container metadata and raw ABI byte views.
pub trait CanonicalAbiStruct: Pod {
    const WGSL_NAME: &'static str;
    const EXPECTED_SIZE: usize;
    const EXPECTED_ALIGN: usize;

    #[inline]
    fn as_abi_bytes(&self) -> &[u8] {
        bytemuck::bytes_of(self)
    }
}

impl CanonicalAbiStruct for M64ConstitutiveAtom {
    const WGSL_NAME: &'static str = "M64ConstitutiveAtom";
    const EXPECTED_SIZE: usize = 64;
    const EXPECTED_ALIGN: usize = 4;
}

impl CanonicalAbiStruct for Emf64WaveAtom {
    const WGSL_NAME: &'static str = "Emf64WaveAtom";
    const EXPECTED_SIZE: usize = 64;
    const EXPECTED_ALIGN: usize = 16;
}

impl CanonicalAbiStruct for Qac64AcousticAtom {
    const WGSL_NAME: &'static str = "Qac64AcousticAtom";
    const EXPECTED_SIZE: usize = 64;
    const EXPECTED_ALIGN: usize = 16;
}

impl CanonicalAbiStruct for GaussianSurfel10D {
    const WGSL_NAME: &'static str = "GaussianSurfel10D";
    const EXPECTED_SIZE: usize = 48;
    const EXPECTED_ALIGN: usize = 16;
}

impl CanonicalAbiStruct for BifurcationContext16 {
    const WGSL_NAME: &'static str = "BifurcationContext16";
    const EXPECTED_SIZE: usize = 16;
    const EXPECTED_ALIGN: usize = 4;
}

impl CanonicalAbiStruct for PgaMotor3D {
    const WGSL_NAME: &'static str = "PgaMotor3D";
    const EXPECTED_SIZE: usize = 32;
    const EXPECTED_ALIGN: usize = 16;
}

impl CanonicalAbiStruct for EmfEcologicalFlux16 {
    const WGSL_NAME: &'static str = "EmfEcologicalFlux16";
    const EXPECTED_SIZE: usize = 16;
    const EXPECTED_ALIGN: usize = 16;
}

impl M64ConstitutiveAtom {
    /// Unpacks `(temp_kelvin, ita_degrees)` from `temp_kelvin_ita_packed`.
    #[inline]
    pub fn m64_temp_kelvin_and_ita(&self) -> (f32, f32) {
        unpack_f16x2(self.temp_kelvin_ita_packed)
    }

    /// Packs `(temp_kelvin, ita_degrees)` into `temp_kelvin_ita_packed`.
    #[inline]
    pub fn set_m64_temp_kelvin_and_ita(&mut self, temp_kelvin: f32, ita_degrees: f32) {
        self.temp_kelvin_ita_packed = pack_f16x2(temp_kelvin, ita_degrees);
    }

    /// Reconstructs the 64-bit ontology QHash from `(ontology_qhash_low, ontology_qhash_high)`.
    #[inline]
    pub fn m64_ontology_qhash(&self) -> u64 {
        (self.ontology_qhash_low as u64) | ((self.ontology_qhash_high as u64) << 32)
    }

    /// Stores a 64-bit ontology QHash into `(ontology_qhash_low, ontology_qhash_high)`.
    #[inline]
    pub fn set_m64_ontology_qhash(&mut self, qhash: u64) {
        self.ontology_qhash_low = (qhash & 0xFFFF_FFFF) as u32;
        self.ontology_qhash_high = (qhash >> 32) as u32;
    }

    /// Unpacks `(moisture, porosity)` in `[0.0, 1.0]` from `moisture_porosity_packed`.
    #[inline]
    pub fn m64_moisture_and_porosity(&self) -> (f32, f32) {
        unpack_unorm16x2(self.moisture_porosity_packed)
    }

    /// Packs `(moisture, porosity)` in `[0.0, 1.0]` into `moisture_porosity_packed`.
    #[inline]
    pub fn set_m64_moisture_and_porosity(&mut self, moisture: f32, porosity: f32) {
        self.moisture_porosity_packed = pack_unorm16x2(moisture, porosity);
    }

    /// Unpacks `(damage, fatigue)` in `[0.0, 1.0]` from `damage_fatigue_packed`.
    #[inline]
    pub fn m64_damage_and_fatigue(&self) -> (f32, f32) {
        unpack_unorm16x2(self.damage_fatigue_packed)
    }

    /// Packs `(damage, fatigue)` in `[0.0, 1.0]` into `damage_fatigue_packed`.
    #[inline]
    pub fn set_m64_damage_and_fatigue(&mut self, damage: f32, fatigue: f32) {
        self.damage_fatigue_packed = pack_unorm16x2(damage, fatigue);
    }

    /// Unpacks `(ior_real, extinction_k)` from `optical_ior_packed`.
    #[inline]
    pub fn m64_optical_ior(&self) -> (f32, f32) {
        unpack_f16x2(self.optical_ior_packed)
    }

    /// Packs `(ior_real, extinction_k)` into `optical_ior_packed`.
    #[inline]
    pub fn set_m64_optical_ior(&mut self, ior_real: f32, extinction_k: f32) {
        self.optical_ior_packed = pack_f16x2(ior_real, extinction_k);
    }

    /// Decodes the octahedral-encoded unit fiber axis matching `etalon::std::math::oct_decode_normal`.
    #[inline]
    pub fn m64_fiber_axis(&self) -> [f32; 3] {
        let (ex, ey) = unpack_snorm16x2(self.fiber_axis_oct);
        let z = 1.0 - ex.abs() - ey.abs();
        let t = (-z).max(0.0);
        let x = ex + if ex >= 0.0 { -t } else { t };
        let y = ey + if ey >= 0.0 { -t } else { t };
        let inv_len = 1.0 / (x * x + y * y + z * z).sqrt().max(1.0e-10);
        [x * inv_len, y * inv_len, z * inv_len]
    }

    /// Encodes a 3D unit fiber axis into `fiber_axis_oct` matching `etalon::std::math::oct_encode_normal`.
    #[inline]
    pub fn set_m64_fiber_axis(&mut self, axis: [f32; 3]) {
        let l1 = (axis[0].abs() + axis[1].abs() + axis[2].abs()).max(1.0e-6);
        let px = axis[0] / l1;
        let py = axis[1] / l1;
        let (ox, oy) = if axis[2] >= 0.0 {
            (px, py)
        } else {
            let sx = if px >= 0.0 { 1.0 } else { -1.0 };
            let sy = if py >= 0.0 { 1.0 } else { -1.0 };
            ((1.0 - py.abs()) * sx, (1.0 - px.abs()) * sy)
        };
        self.fiber_axis_oct = pack_snorm16x2(ox, oy);
    }
}

impl Emf64WaveAtom {
    /// Returns the 4-lane `[log_lambda, ..., stokes_v]` spectral/polarimetric metadata vector.
    #[inline]
    pub fn emf_log_lambda_meta(&self) -> [f32; 4] {
        self.log_lambda_stokes_v
    }

    /// Sets the 4-lane `[log_lambda, ..., stokes_v]` metadata vector.
    #[inline]
    pub fn set_emf_log_lambda_meta(&mut self, meta: [f32; 4]) {
        self.log_lambda_stokes_v = meta;
    }

    /// Computes per-lane degree of linear polarization `sqrt(Q^2 + U^2) / max(I, 1e-6)` clamped to `[0, 1]`.
    #[inline]
    pub fn emf_degree_of_linear_polarization(&self) -> [f32; 4] {
        let mut out = [0.0f32; 4];
        for i in 0..4 {
            let denom = self.stokes_i[i].max(1.0e-6);
            let mag =
                (self.stokes_q[i] * self.stokes_q[i] + self.stokes_u[i] * self.stokes_u[i]).sqrt();
            out[i] = (mag / denom).clamp(0.0, 1.0);
        }
        out
    }

    /// Returns total intensity summed across the four Stokes I spectral lanes.
    #[inline]
    pub fn emf_total_intensity(&self) -> f32 {
        self.stokes_i[0] + self.stokes_i[1] + self.stokes_i[2] + self.stokes_i[3]
    }
}

impl Qac64AcousticAtom {
    /// Returns `(particle_velocity_m_s, acoustic_impedance_rayl)` from `particle_vel_imp`.
    #[inline]
    pub fn qac_particle_velocity_and_impedance(&self) -> ([f32; 3], f32) {
        (
            [
                self.particle_vel_imp[0],
                self.particle_vel_imp[1],
                self.particle_vel_imp[2],
            ],
            self.particle_vel_imp[3],
        )
    }

    /// Computes broadband Sound Pressure Level in dB SPL (re 20 uPa) from `pressure_bands_pa`.
    #[inline]
    pub fn qac_spl_db(&self) -> f32 {
        let mean_sq = 0.25
            * (self.pressure_bands_pa[0] * self.pressure_bands_pa[0]
                + self.pressure_bands_pa[1] * self.pressure_bands_pa[1]
                + self.pressure_bands_pa[2] * self.pressure_bands_pa[2]
                + self.pressure_bands_pa[3] * self.pressure_bands_pa[3]);
        let rms = mean_sq.sqrt().max(2.0e-10);
        20.0 * (rms / 20.0e-6).log10()
    }

    /// Returns first-order Ambisonics spherical harmonic coefficients `[W, Y, Z, X]`.
    #[inline]
    pub fn qac_hoa_order1(&self) -> [f32; 4] {
        self.sh_hoa_order1
    }

    /// Returns `(doppler_ratio, [haptic_freq_hz, haptic_amp, phase_rad])` from `doppler_haptic`.
    #[inline]
    pub fn qac_doppler_and_haptic(&self) -> (f32, [f32; 3]) {
        (
            self.doppler_haptic[0],
            [
                self.doppler_haptic[1],
                self.doppler_haptic[2],
                self.doppler_haptic[3],
            ],
        )
    }
}

impl GaussianSurfel10D {
    /// Returns the 3D world-space center of the 10D Gaussian surfel.
    #[inline]
    pub fn surfel_position(&self) -> [f32; 3] {
        [self.pos_radius[0], self.pos_radius[1], self.pos_radius[2]]
    }

    /// Returns the support radius of the 10D Gaussian surfel.
    #[inline]
    pub fn surfel_radius(&self) -> f32 {
        self.pos_radius[3]
    }

    /// Returns the epistemic provenance/flags word stored in `spectral_epistemic[3]`.
    #[inline]
    pub fn surfel_epistemic_flags(&self) -> u32 {
        self.spectral_epistemic[3]
    }

    /// Unpacks the four `f16x2` covariance rotation and scale lanes from `cov_rot_scale`.
    #[inline]
    pub fn surfel_cov_rot_scale_f16(&self) -> [[f32; 2]; 4] {
        let mut out = [[0.0f32; 2]; 4];
        for i in 0..4 {
            let (lo, hi) = unpack_f16x2(self.cov_rot_scale[i]);
            out[i] = [lo, hi];
        }
        out
    }
}

impl BifurcationContext16 {
    /// Reconstructs the 64-bit active bifurcation branch bitmask.
    #[inline]
    pub fn bifurcation_mask64(&self) -> u64 {
        (self.mask_low as u64) | ((self.mask_high as u64) << 32)
    }

    /// Stores a 64-bit active bifurcation branch bitmask.
    #[inline]
    pub fn set_bifurcation_mask64(&mut self, mask: u64) {
        self.mask_low = (mask & 0xFFFF_FFFF) as u32;
        self.mask_high = (mask >> 32) as u32;
    }

    /// Returns `true` when `branch_bit < 64` and that bit is set in the 64-bit branch mask.
    #[inline]
    pub fn is_branch_active(&self, branch_bit: u32) -> bool {
        if branch_bit >= 64 {
            return false;
        }
        ((self.bifurcation_mask64() >> branch_bit) & 1) != 0
    }

    /// Returns `confidence_alpha` clamped to `[0.0, 1.0]`.
    #[inline]
    pub fn confidence_clamped(&self) -> f32 {
        self.confidence_alpha.clamp(0.0, 1.0)
    }
}

impl PgaMotor3D {
    /// Returns the identity rigid-body motor in 3D Projective Geometric Algebra.
    #[inline]
    pub const fn identity() -> Self {
        Self {
            rotor: [1.0, 0.0, 0.0, 0.0],
            translator: [0.0, 0.0, 0.0, 0.0],
        }
    }

    /// Returns all 8 scalar components `[rotor(0..4), translator(0..4)]` in canonical PGA order.
    #[inline]
    pub const fn pga_scalar_components(&self) -> [f32; 8] {
        [
            self.rotor[0],
            self.rotor[1],
            self.rotor[2],
            self.rotor[3],
            self.translator[0],
            self.translator[1],
            self.translator[2],
            self.translator[3],
        ]
    }

    /// Constructs a `PgaMotor3D` from its 8 canonical scalar components.
    #[inline]
    pub const fn from_pga_scalar_components(c: [f32; 8]) -> Self {
        Self {
            rotor: [c[0], c[1], c[2], c[3]],
            translator: [c[4], c[5], c[6], c[7]],
        }
    }

    /// Applies the motor rotor and translation vector to a 3D point, matching
    /// `etalon::std::math::pga_apply_rotor_translation`.
    #[inline]
    pub fn pga_transform_point(&self, p: [f32; 3]) -> [f32; 3] {
        let qw = self.rotor[0];
        let qx = self.rotor[1];
        let qy = self.rotor[2];
        let qz = self.rotor[3];
        let tx = 2.0 * (qy * p[2] - qz * p[1]);
        let ty = 2.0 * (qz * p[0] - qx * p[2]);
        let tz = 2.0 * (qx * p[1] - qy * p[0]);
        let cx = qy * tz - qz * ty;
        let cy = qz * tx - qx * tz;
        let cz = qx * ty - qy * tx;
        [
            p[0] + qw * tx + cx + self.translator[0],
            p[1] + qw * ty + cy + self.translator[1],
            p[2] + qw * tz + cz + self.translator[2],
        ]
    }
}

/// Summary of verified canonical ABI sizes and alignments for all 16 `containers.wesl` structs.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CanonicalAbiSizeReport {
    pub atoms_64b_count: usize,
    pub total_structs_verified: usize,
}

/// Verifies exact `size_of` and `align_of` contracts for all 16 canonical WESL container structs
/// in `containers.wesl` (9x 64-byte atoms plus 96B, 48B, 32B, 16B, and 8B companion structs).
pub fn verify_canonical_64b_abi_sizes() -> Result<CanonicalAbiSizeReport, &'static str> {
    const CHECKS: &[(&str, usize, usize, usize, usize)] = &[
        (
            "M64ConstitutiveAtom",
            size_of::<M64ConstitutiveAtom>(),
            64,
            align_of::<M64ConstitutiveAtom>(),
            4,
        ),
        (
            "Emf64WaveAtom",
            size_of::<Emf64WaveAtom>(),
            64,
            align_of::<Emf64WaveAtom>(),
            16,
        ),
        (
            "EmfCellRecord64",
            size_of::<EmfCellRecord64>(),
            64,
            align_of::<EmfCellRecord64>(),
            16,
        ),
        (
            "EmfSurfaceSpectrum64",
            size_of::<EmfSurfaceSpectrum64>(),
            64,
            align_of::<EmfSurfaceSpectrum64>(),
            16,
        ),
        (
            "SpectralPacket",
            size_of::<SpectralPacket>(),
            64,
            align_of::<SpectralPacket>(),
            16,
        ),
        (
            "Qac64AcousticAtom",
            size_of::<Qac64AcousticAtom>(),
            64,
            align_of::<Qac64AcousticAtom>(),
            16,
        ),
        (
            "ImpostorRecord64",
            size_of::<ImpostorRecord64>(),
            64,
            align_of::<ImpostorRecord64>(),
            16,
        ),
        (
            "PrevisGuidePacket64",
            size_of::<PrevisGuidePacket64>(),
            64,
            align_of::<PrevisGuidePacket64>(),
            16,
        ),
        (
            "QuantumOrbitalShell64",
            size_of::<QuantumOrbitalShell64>(),
            64,
            align_of::<QuantumOrbitalShell64>(),
            16,
        ),
        (
            "ArtisticDebugUniforms",
            size_of::<ArtisticDebugUniforms>(),
            96,
            align_of::<ArtisticDebugUniforms>(),
            16,
        ),
        (
            "EmfMediumProfile",
            size_of::<EmfMediumProfile>(),
            48,
            align_of::<EmfMediumProfile>(),
            16,
        ),
        (
            "GaussianSurfel10D",
            size_of::<GaussianSurfel10D>(),
            48,
            align_of::<GaussianSurfel10D>(),
            16,
        ),
        (
            "PgaMotor3D",
            size_of::<PgaMotor3D>(),
            32,
            align_of::<PgaMotor3D>(),
            16,
        ),
        (
            "BifurcationContext16",
            size_of::<BifurcationContext16>(),
            16,
            align_of::<BifurcationContext16>(),
            4,
        ),
        (
            "EmfEcologicalFlux16",
            size_of::<EmfEcologicalFlux16>(),
            16,
            align_of::<EmfEcologicalFlux16>(),
            16,
        ),
        (
            "InstanceOverride8",
            size_of::<InstanceOverride8>(),
            8,
            align_of::<InstanceOverride8>(),
            4,
        ),
    ];

    let mut atoms_64b_count = 0usize;
    for &(name, actual_size, expected_size, actual_align, expected_align) in CHECKS {
        if actual_size != expected_size || actual_align != expected_align {
            return Err(name);
        }
        if expected_size == 64 {
            atoms_64b_count += 1;
        }
    }

    Ok(CanonicalAbiSizeReport {
        atoms_64b_count,
        total_structs_verified: CHECKS.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_abi_sizes_and_alignments_match_containers_wesl() {
        let report = verify_canonical_64b_abi_sizes()
            .expect("all 16 containers.wesl structs must match canonical size and alignment");
        assert_eq!(report.atoms_64b_count, 9);
        assert_eq!(report.total_structs_verified, 16);

        assert_eq!(size_of::<M64ConstitutiveAtom>(), 64);
        assert_eq!(align_of::<M64ConstitutiveAtom>(), 4);
        assert_eq!(size_of::<Emf64WaveAtom>(), 64);
        assert_eq!(align_of::<Emf64WaveAtom>(), 16);
        assert_eq!(size_of::<Qac64AcousticAtom>(), 64);
        assert_eq!(align_of::<Qac64AcousticAtom>(), 16);
        assert_eq!(size_of::<GaussianSurfel10D>(), 48);
        assert_eq!(align_of::<GaussianSurfel10D>(), 16);
        assert_eq!(size_of::<PgaMotor3D>(), 32);
        assert_eq!(align_of::<PgaMotor3D>(), 16);
        assert_eq!(size_of::<BifurcationContext16>(), 16);
        assert_eq!(align_of::<BifurcationContext16>(), 4);
        assert_eq!(size_of::<EmfEcologicalFlux16>(), 16);
        assert_eq!(align_of::<EmfEcologicalFlux16>(), 16);
    }

    #[test]
    fn m64_constitutive_atom_accessors_round_trip() {
        let mut atom = M64ConstitutiveAtom::default();
        atom.set_m64_temp_kelvin_and_ita(310.25, 28.5);
        let (temp_k, ita_deg) = atom.m64_temp_kelvin_and_ita();
        assert!((temp_k - 310.25).abs() < 0.25);
        assert!((ita_deg - 28.5).abs() < 0.05);

        let qhash = 0xDEAD_BEEF_CAFE_BABEu64;
        atom.set_m64_ontology_qhash(qhash);
        assert_eq!(atom.m64_ontology_qhash(), qhash);

        atom.set_m64_moisture_and_porosity(0.35, 0.72);
        let (moisture, porosity) = atom.m64_moisture_and_porosity();
        assert!((moisture - 0.35).abs() < 1.0e-4);
        assert!((porosity - 0.72).abs() < 1.0e-4);

        atom.set_m64_optical_ior(1.45, 0.012);
        let (ior, k) = atom.m64_optical_ior();
        assert!((ior - 1.45).abs() < 2.0e-3);
        assert!((k - 0.012).abs() < 1.0e-4);

        let axis = [0.57735026, -0.57735026, 0.57735026];
        atom.set_m64_fiber_axis(axis);
        let decoded = atom.m64_fiber_axis();
        for i in 0..3 {
            assert!((decoded[i] - axis[i]).abs() < 5.0e-4);
        }
        assert_eq!(atom.as_abi_bytes().len(), 64);
    }

    #[test]
    fn emf_qac_surfel_bifurcation_and_pga_accessors_work() {
        let mut emf = Emf64WaveAtom {
            stokes_i: [2.0, 4.0, 2.0, 2.0],
            stokes_q: [1.0, 0.0, 0.0, 0.0],
            stokes_u: [0.0, 4.0, 0.0, 0.0],
            log_lambda_stokes_v: [0.0; 4],
        };
        emf.set_emf_log_lambda_meta([6.2, 6.3, 6.4, 0.15]);
        assert_eq!(emf.emf_log_lambda_meta(), [6.2, 6.3, 6.4, 0.15]);
        assert!((emf.emf_total_intensity() - 10.0).abs() < 1.0e-6);
        let dolp = emf.emf_degree_of_linear_polarization();
        assert!((dolp[0] - 0.5).abs() < 1.0e-5);
        assert!((dolp[1] - 1.0).abs() < 1.0e-5);

        let qac = Qac64AcousticAtom {
            pressure_bands_pa: [0.2, 0.2, 0.2, 0.2],
            particle_vel_imp: [0.1, -0.2, 0.3, 413.3],
            sh_hoa_order1: [1.0, 0.25, -0.5, 0.75],
            doppler_haptic: [1.02, 180.0, 0.65, 1.57],
        };
        let (vel, imp) = qac.qac_particle_velocity_and_impedance();
        assert_eq!(vel, [0.1, -0.2, 0.3]);
        assert!((imp - 413.3).abs() < 1.0e-4);
        assert!((qac.qac_spl_db() - 80.0).abs() < 0.05);
        assert_eq!(qac.qac_hoa_order1(), [1.0, 0.25, -0.5, 0.75]);
        assert_eq!(qac.qac_doppler_and_haptic(), (1.02, [180.0, 0.65, 1.57]));

        let surfel = GaussianSurfel10D {
            pos_radius: [1.0, 2.0, 3.0, 0.5],
            cov_rot_scale: [
                pack_f16x2(1.0, 0.0),
                pack_f16x2(0.0, 0.0),
                pack_f16x2(0.25, 0.5),
                pack_f16x2(0.75, 1.0),
            ],
            spectral_epistemic: [0, 0, 0, 0xA5],
        };
        assert_eq!(surfel.surfel_position(), [1.0, 2.0, 3.0]);
        assert_eq!(surfel.surfel_radius(), 0.5);
        assert_eq!(surfel.surfel_epistemic_flags(), 0xA5);
        let cov = surfel.surfel_cov_rot_scale_f16();
        assert!((cov[2][0] - 0.25).abs() < 1.0e-3);
        assert!((cov[2][1] - 0.5).abs() < 1.0e-3);

        let mut bif = BifurcationContext16 {
            mask_low: 0,
            mask_high: 0,
            epistemic_primary: 3,
            confidence_alpha: 1.4,
        };
        bif.set_bifurcation_mask64((1u64 << 5) | (1u64 << 42));
        assert!(bif.is_branch_active(5));
        assert!(bif.is_branch_active(42));
        assert!(!bif.is_branch_active(7));
        assert!(!bif.is_branch_active(64));
        assert_eq!(bif.confidence_clamped(), 1.0);

        let motor = PgaMotor3D::from_pga_scalar_components([
            core::f32::consts::FRAC_1_SQRT_2,
            0.0,
            0.0,
            core::f32::consts::FRAC_1_SQRT_2,
            10.0,
            20.0,
            30.0,
            0.0,
        ]);
        assert_eq!(motor.pga_scalar_components()[4], 10.0);
        let transformed = motor.pga_transform_point([1.0, 0.0, 0.0]);
        assert!((transformed[0] - 10.0).abs() < 1.0e-5);
        assert!((transformed[1] - 21.0).abs() < 1.0e-5);
        assert!((transformed[2] - 30.0).abs() < 1.0e-5);
    }
}
