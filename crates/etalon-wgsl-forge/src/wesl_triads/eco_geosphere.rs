//! SOTA Three-Stage GPU Kernel Triad (`etalon::triads::eco_geosphere`) covering 100% of
//! `ECO-01..16` (Planetary Geodesy, Stratigraphy, Pedology, Cryosphere, SWE Hydrology &
//! 4-Cascade Shared-Memory Cooley-Tukey/Stockham JONSWAP Ocean IFFT).
//!
//! Standard: `STD-ETALON-WESL-SOTA-2026-12-12`
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

#[cfg(feature = "prism-validate")]
use core::mem::{align_of, offset_of, size_of};
use std::collections::BTreeMap;

#[cfg(feature = "prism-validate")]
use anvil_gpu::AnvilPipelineOverrides;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

#[cfg(feature = "prism-validate")]
use crate::layout_verifier::{
    verify_wgsl_struct_layout, LayoutMismatchError, VerifiedStructLayout,
};
use crate::wesl_domains::catalog::{
    STRATUM_L0_CONTINUUM_FIELD, STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM,
    STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
};
use crate::wesl_domains::register_etalon_domain_modules;
use crate::wesl_linker::{LinkedWeslShader, WeslError, WeslModuleRegistry};
use crate::wesl_stdlib::abi_compat::CanonicalAbiStruct;
#[cfg(feature = "prism-validate")]
use crate::wesl_stdlib::anvil_bridge::{specialize_wesl_for_anvil, SpecializedAnvilOutputs};

/// Canonical WESL module path for [`WESL_TRIAD_ECO_GEOSPHERE_SRC`].
pub const WESL_TRIAD_ECO_GEOSPHERE_MODULE: &str = "etalon::triads::eco_geosphere";

/// Raw WESL source for `etalon::triads::eco_geosphere`.
pub const WESL_TRIAD_ECO_GEOSPHERE_SRC: &str = include_str!("eco_geosphere.wesl");

/// First canonical catalog `opcode_u8` in `ECO-01..16` (`ECO-01 = 0x62 = 98`, `ECO-16 = 0x71 = 113`).
pub const ECO_GEOSPHERE_BASE_OPCODE_U8: u32 = 98;

/// Ordered list of all 16 planetary geodesy, stratigraphy, pedology, cryosphere, SWE hydrology,
/// and JONSWAP ocean IFFT archetype codes covered by this triad.
pub const ECO_GEOSPHERE_ARCHETYPE_CODES: [&str; 16] = [
    "ECO-01", "ECO-02", "ECO-03", "ECO-04", "ECO-05", "ECO-06", "ECO-07", "ECO-08", "ECO-09",
    "ECO-10", "ECO-11", "ECO-12", "ECO-13", "ECO-14", "ECO-15", "ECO-16",
];

/// Sorted `@compute @workgroup_size(64, 1, 1)` entry points forming the three-stage triad.
pub const ECO_GEOSPHERE_TRIAD_ENTRY_POINTS: [&str; 3] = [
    "cs_eco_geosphere_stage0_gather",
    "cs_eco_geosphere_stage1_solve",
    "cs_eco_geosphere_stage2_spectral",
];

/// Interpret `dispatch_meta[0]` as a local `0..=15` ECO index instead of canonical `98..=113`.
pub const ECO_DISPATCH_FLAG_LOCAL_OPCODE_0_15: u32 = 1u32 << 0;

/// Override uniform opcode per-atom using `(atom.epistemic_flags >> 16) & 0xFF`.
pub const ECO_DISPATCH_FLAG_PER_ATOM_OPCODE: u32 = 1u32 << 1;

/// Always execute the shared-memory JONSWAP ocean Stockham IFFT cascade pass in Stage 1.
pub const ECO_DISPATCH_FLAG_COMPOSITE_OCEAN_FFT: u32 = 1u32 << 2;

/// Blend directional 4-component Gerstner waves with the Stockham FFT cascades (`H0` assist).
pub const ECO_DISPATCH_FLAG_GERSTNER_ASSIST: u32 = 1u32 << 3;

/// Compute stage within the `etalon::triads::eco_geosphere` GPU kernel triad.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EcoGeosphereTriadStage {
    Stage0Gather = 0,
    Stage1Solve = 1,
    Stage2SpectralEmit = 2,
}

impl EcoGeosphereTriadStage {
    /// Returns the WGSL `@compute` entry-point name for this triad stage.
    #[inline]
    pub const fn entry_point(self) -> &'static str {
        match self {
            Self::Stage0Gather => "cs_eco_geosphere_stage0_gather",
            Self::Stage1Solve => "cs_eco_geosphere_stage1_solve",
            Self::Stage2SpectralEmit => "cs_eco_geosphere_stage2_spectral",
        }
    }
}

/// Canonical metadata record for each of the 16 `ECO-01..16` archetypes dispatched by the triad.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct EcoGeosphereArchetypeSpec {
    pub local_index: u8,
    pub opcode_u8: u8,
    pub code: &'static str,
    pub canonical_spec_name: &'static str,
    pub domain_kernel_fn: &'static str,
    pub l0_l6_mask: u8,
    pub requires_sanctuary_gate: bool,
}

/// Full metadata table for `ECO-01..16` synchronized with `wesl_domains::archetype_table` and `catalog`.
pub const ECO_GEOSPHERE_ARCHETYPE_SPECS: [EcoGeosphereArchetypeSpec; 16] = [
    EcoGeosphereArchetypeSpec {
        local_index: 0,
        opcode_u8: 0x62,
        code: "ECO-01",
        canonical_spec_name: "etalon.eco.floating_origin_ecef_enu_rebase",
        domain_kernel_fn: "eco01_df64_sub_rebase",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD | STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
        requires_sanctuary_gate: false,
    },
    EcoGeosphereArchetypeSpec {
        local_index: 1,
        opcode_u8: 0x63,
        code: "ECO-02",
        canonical_spec_name: "etalon.eco.spherical_clipmap_cdag_terrain",
        domain_kernel_fn: "eco02_clipmap_ring_morph_uv",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD | STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
        requires_sanctuary_gate: false,
    },
    EcoGeosphereArchetypeSpec {
        local_index: 2,
        opcode_u8: 0x64,
        code: "ECO-03",
        canonical_spec_name: "etalon.eco.karst_cave_sdfb_speleothem",
        domain_kernel_fn: "eco03_karst_speleothem_calcite_growth",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD | STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
        requires_sanctuary_gate: false,
    },
    EcoGeosphereArchetypeSpec {
        local_index: 3,
        opcode_u8: 0x65,
        code: "ECO-04",
        canonical_spec_name: "etalon.eco.richards_vadose_moisture_poromech",
        domain_kernel_fn: "eco04_richards_hydraulic_conductivity",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM
            | STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
        requires_sanctuary_gate: false,
    },
    EcoGeosphereArchetypeSpec {
        local_index: 4,
        opcode_u8: 0x66,
        code: "ECO-05",
        canonical_spec_name: "etalon.eco.hydraulic_fluvial_alluvial_erosion",
        domain_kernel_fn: "eco05_vadose_shields_erosion",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM
            | STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
        requires_sanctuary_gate: false,
    },
    EcoGeosphereArchetypeSpec {
        local_index: 5,
        opcode_u8: 0x67,
        code: "ECO-06",
        canonical_spec_name: "etalon.eco.petrology_mineral_mica_glint_bsdf",
        domain_kernel_fn: "eco06_mica_mineral_flake_glint",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM
            | STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
        requires_sanctuary_gate: false,
    },
    EcoGeosphereArchetypeSpec {
        local_index: 6,
        opcode_u8: 0x68,
        code: "ECO-07",
        canonical_spec_name: "etalon.eco.fatigue_corrosion_patina_weathering",
        domain_kernel_fn: "eco07_patina_copper_verdigris_refl4",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM
            | STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
        requires_sanctuary_gate: false,
    },
    EcoGeosphereArchetypeSpec {
        local_index: 7,
        opcode_u8: 0x69,
        code: "ECO-08",
        canonical_spec_name: "etalon.eco.dynamic_weather_puddle_snow_rime",
        domain_kernel_fn: "eco08_puddle_snow_accumulation_mask",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM
            | STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
        requires_sanctuary_gate: false,
    },
    EcoGeosphereArchetypeSpec {
        local_index: 8,
        opcode_u8: 0x6A,
        code: "ECO-09",
        canonical_spec_name: "etalon.eco.snowpack_metamorphism_subsurface_glint",
        domain_kernel_fn: "eco09_snowpack_albedo_grain_aging4",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM
            | STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
        requires_sanctuary_gate: false,
    },
    EcoGeosphereArchetypeSpec {
        local_index: 9,
        opcode_u8: 0x6B,
        code: "ECO-10",
        canonical_spec_name: "etalon.eco.glacier_ice_birefringence_cracks",
        domain_kernel_fn: "eco10_glacier_birefringence_retardance",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM
            | STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
        requires_sanctuary_gate: false,
    },
    EcoGeosphereArchetypeSpec {
        local_index: 10,
        opcode_u8: 0x6C,
        code: "ECO-11",
        canonical_spec_name: "etalon.eco.geomorphon_twi_utci_analytic_lens",
        domain_kernel_fn: "eco11_topographic_wetness_index",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM
            | STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
        requires_sanctuary_gate: false,
    },
    EcoGeosphereArchetypeSpec {
        local_index: 11,
        opcode_u8: 0x6D,
        code: "ECO-12",
        canonical_spec_name: "etalon.eco.saint_venant_swe_flood_rivers",
        domain_kernel_fn: "eco12_manning_river_velocity_ms",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM
            | STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
        requires_sanctuary_gate: false,
    },
    EcoGeosphereArchetypeSpec {
        local_index: 12,
        opcode_u8: 0x6E,
        code: "ECO-13",
        canonical_spec_name: "etalon.eco.mpm_sph_splash_whitewater_fsi",
        domain_kernel_fn: "eco13_whitewater_weber_foam_spawn",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM
            | STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
        requires_sanctuary_gate: false,
    },
    EcoGeosphereArchetypeSpec {
        local_index: 13,
        opcode_u8: 0x6F,
        code: "ECO-14",
        canonical_spec_name: "etalon.eco.jonswap_fft_ocean_swell_chop",
        domain_kernel_fn: "eco14_jonswap_omni_spectrum",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM
            | STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
        requires_sanctuary_gate: false,
    },
    EcoGeosphereArchetypeSpec {
        local_index: 14,
        opcode_u8: 0x70,
        code: "ECO-15",
        canonical_spec_name: "etalon.eco.nearshore_boussinesq_breaking_surf",
        domain_kernel_fn: "eco15_nearshore_shoaling_breaker_height",
        l0_l6_mask: STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM
            | STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
        requires_sanctuary_gate: false,
    },
    EcoGeosphereArchetypeSpec {
        local_index: 15,
        opcode_u8: 0x71,
        code: "ECO-16",
        canonical_spec_name: "etalon.eco.water_surface_polarized_caustic_bsdf",
        domain_kernel_fn: "eco16_water_polarized_brewster_fresnel4",
        l0_l6_mask: STRATUM_L0_CONTINUUM_FIELD | STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
        requires_sanctuary_gate: false,
    },
];

/// 160-byte (`10 x vec4`) 16-byte-aligned Rust POD mirror of `EcoGeosphereTriadUniforms`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct EcoGeosphereTriadUniforms {
    /// `[archetype_opcode, requested_iterations, stage_hint_and_frame, dispatch_flags]`
    pub dispatch_meta: [u32; 4],
    /// `[element_count, grid_nx, grid_ny, prng_seed]`
    pub domain_counts_seed: [u32; 4],
    /// `[origin_ecef_x_hi_m, origin_ecef_y_hi_m, origin_ecef_z_hi_m, dt_s]`
    pub geodesy_origin_hi_dt: [f32; 4],
    /// `[origin_ecef_x_lo_m, origin_ecef_y_lo_m, origin_ecef_z_lo_m, time_s]`
    pub geodesy_origin_lo_time: [f32; 4],
    /// `[air_temp_c, precip_mm, humidity01, exposure_years]`
    pub climate_cryo_params: [f32; 4],
    /// `[vg_k_sat_ms, vg_m, grain_d50_m, calcite_drip_hz]`
    pub pedology_karst_params: [f32; 4],
    /// `[gravity_ms2, manning_n, sea_level_m, cell_dx_m]`
    pub hydro_swe_params: [f32; 4],
    /// `[wind_speed_ms, wind_dir_rad, fetch_km, patch_base_scale_m]`
    pub ocean_jonswap_params: [f32; 4],
    /// `[water_temp_c, salinity_psu, chl_mg_m3, cdom_a440]`
    pub water_optics_params: [f32; 4],
    /// `[ring_half_m, cam_azim_rad, sun_elev_rad, optical_gain]`
    pub spectral_cam_params: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<EcoGeosphereTriadUniforms>() == 160);
const _: () = assert!(core::mem::align_of::<EcoGeosphereTriadUniforms>() == 16);

impl CanonicalAbiStruct for EcoGeosphereTriadUniforms {
    const WGSL_NAME: &'static str = "EcoGeosphereTriadUniforms";
    const EXPECTED_SIZE: usize = 160;
    const EXPECTED_ALIGN: usize = 16;
}

impl Default for EcoGeosphereTriadUniforms {
    fn default() -> Self {
        Self::for_opcode_stage(
            ECO_GEOSPHERE_BASE_OPCODE_U8,
            EcoGeosphereTriadStage::Stage0Gather,
            64,
        )
    }
}

impl EcoGeosphereTriadUniforms {
    /// Constructs calibrated planetary/hydrosphere triad uniforms for a canonical `ECO-01..16` opcode (`98..=113`).
    pub fn for_opcode_stage(
        canonical_opcode_u8: u32,
        stage: EcoGeosphereTriadStage,
        element_count: u32,
    ) -> Self {
        let clamped_op = canonical_opcode_u8.clamp(
            ECO_GEOSPHERE_BASE_OPCODE_U8,
            ECO_GEOSPHERE_BASE_OPCODE_U8 + 15,
        );
        // Default origin: Sydney Harbor WGS84 (-33.8568 deg, 151.2153 deg, 0.0 m) split to DF64
        let (orig_hi, orig_lo) = wgs84_geodetic_to_df64_ecef(-33.8568, 151.2153, 0.0);
        Self {
            dispatch_meta: [clamped_op, 0, stage as u32, 0],
            domain_counts_seed: [element_count, 8, 8, 0xEC05_4A91],
            geodesy_origin_hi_dt: [orig_hi[0], orig_hi[1], orig_hi[2], 1.0 / 60.0],
            geodesy_origin_lo_time: [orig_lo[0], orig_lo[1], orig_lo[2], 0.0],
            climate_cryo_params: [14.5, 4.2, 0.72, 12.0],
            pedology_karst_params: [1.4e-4, 0.31, 0.0025, 1.8],
            hydro_swe_params: [9.80665, 0.032, 0.0, 2.0],
            ocean_jonswap_params: [11.5, 0.58, 180.0, 240.0],
            water_optics_params: [18.5, 35.0, 0.65, 0.14],
            spectral_cam_params: [256.0, 0.78, 0.45, 2.25],
        }
    }

    /// Constructs triad uniforms from an archetype code (`"ECO-01"` .. `"ECO-16"`).
    pub fn from_archetype_code(
        code: &str,
        stage: EcoGeosphereTriadStage,
        element_count: u32,
    ) -> Option<Self> {
        let idx = ECO_GEOSPHERE_ARCHETYPE_CODES
            .iter()
            .position(|&c| c == code)?;
        Some(Self::for_opcode_stage(
            ECO_GEOSPHERE_BASE_OPCODE_U8 + idx as u32,
            stage,
            element_count,
        ))
    }

    /// Sets the WGS84 geodetic floating origin (`lat_deg`, `lon_deg`, `height_m`) in exact DF64 `(hi, lo)` form.
    pub fn with_wgs84_origin_geodetic(mut self, lat_deg: f64, lon_deg: f64, height_m: f64) -> Self {
        let (hi, lo) = wgs84_geodetic_to_df64_ecef(lat_deg, lon_deg, height_m);
        self.geodesy_origin_hi_dt[0] = hi[0];
        self.geodesy_origin_hi_dt[1] = hi[1];
        self.geodesy_origin_hi_dt[2] = hi[2];
        self.geodesy_origin_lo_time[0] = lo[0];
        self.geodesy_origin_lo_time[1] = lo[1];
        self.geodesy_origin_lo_time[2] = lo[2];
        self
    }

    /// Configures JONSWAP wind/fetch/base patch length parameters (`ECO-14`).
    pub fn with_ocean_jonswap(
        mut self,
        wind_speed_ms: f32,
        wind_dir_rad: f32,
        fetch_km: f32,
        patch_base_scale_m: f32,
    ) -> Self {
        self.ocean_jonswap_params = [
            wind_speed_ms.max(0.5),
            wind_dir_rad,
            fetch_km.max(1.0),
            patch_base_scale_m.max(8.0),
        ];
        self
    }

    /// Updates the triad stage hint and temporal frame index packed in `dispatch_meta[2]`.
    #[inline]
    pub fn set_stage_and_frame(&mut self, stage: EcoGeosphereTriadStage, frame_index: u32) {
        self.dispatch_meta[2] = ((frame_index & 0x3FFF_FFFF) << 2) | (stage as u32 & 3);
    }

    /// Resolves the `0..=15` index within `ECO-01..16` for uniform dispatch.
    #[inline]
    pub fn archetype_local_index(&self) -> usize {
        if (self.dispatch_meta[3] & ECO_DISPATCH_FLAG_LOCAL_OPCODE_0_15) != 0 {
            (self.dispatch_meta[0] & 15) as usize
        } else {
            self.dispatch_meta[0]
                .clamp(
                    ECO_GEOSPHERE_BASE_OPCODE_U8,
                    ECO_GEOSPHERE_BASE_OPCODE_U8 + 15,
                )
                .saturating_sub(ECO_GEOSPHERE_BASE_OPCODE_U8) as usize
        }
    }
}

/// 80-byte (`5 x vec4`) 16-byte-aligned Rust POD mirror of `EcoGeosphereStateAtom`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct EcoGeosphereStateAtom {
    /// `[x_enu_m, y_elev_or_bed_m, z_enu_m, h_depth_or_sdf_phi]`
    pub pos_elev_scalar: [f32; 4],
    /// `[vx_or_hu_or_dx, vy_or_eta_or_slope, vz_or_hv_or_dz, rate_or_jacobian]`
    pub vel_discharge_grad: [f32; 4],
    /// `[moisture_se_or_foam, temp_c_or_grain_um, ice_or_calcite_m, twi_or_stress]`
    pub phys_fields_a: [f32; 4],
    /// `[df64_lo_x, df64_lo_y, df64_lo_z, residual_or_caustic]`
    pub phys_fields_b: [f32; 4],
    /// `[eco_local_idx_0_15, stage_mask, packed_litho_flags, epistemic_tag]`
    pub triad_meta_u32: [u32; 4],
}

const _: () = assert!(core::mem::size_of::<EcoGeosphereStateAtom>() == 80);
const _: () = assert!(core::mem::align_of::<EcoGeosphereStateAtom>() == 16);

impl CanonicalAbiStruct for EcoGeosphereStateAtom {
    const WGSL_NAME: &'static str = "EcoGeosphereStateAtom";
    const EXPECTED_SIZE: usize = 80;
    const EXPECTED_ALIGN: usize = 16;
}

/// Registers `etalon::triads::eco_geosphere` inside an existing [`WeslModuleRegistry`].
pub fn register_eco_geosphere_triad(registry: &mut WeslModuleRegistry) -> Result<(), WeslError> {
    registry.register_or_replace(
        WESL_TRIAD_ECO_GEOSPHERE_MODULE,
        WESL_TRIAD_ECO_GEOSPHERE_SRC,
    )
}

/// Links `etalon::triads::eco_geosphere` together with `etalon::anvil::overrides`,
/// `etalon::std::*`, and `etalon::domain::eco`.
pub fn link_eco_geosphere_triad(
    flags: &BTreeMap<String, bool>,
) -> Result<LinkedWeslShader, WeslError> {
    let mut registry = WeslModuleRegistry::new();
    register_etalon_domain_modules(&mut registry)?;
    register_eco_geosphere_triad(&mut registry)?;
    registry.link(WESL_TRIAD_ECO_GEOSPHERE_MODULE, flags)
}

/// Verifies that `EcoGeosphereTriadUniforms` (160B) and `EcoGeosphereStateAtom` (80B) match
/// the linked WGSL layouts computed by Prism's `Layouter`.
#[cfg(feature = "prism-validate")]
pub fn verify_eco_geosphere_triad_layouts() -> Result<Vec<VerifiedStructLayout>, LayoutMismatchError>
{
    let linked = link_eco_geosphere_triad(&BTreeMap::new())
        .map_err(|err| LayoutMismatchError::WgslParse(err.to_string()))?;
    let wgsl = &linked.wgsl;

    let mut verified = Vec::with_capacity(2);
    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "EcoGeosphereTriadUniforms",
        size_of::<EcoGeosphereTriadUniforms>(),
        align_of::<EcoGeosphereTriadUniforms>(),
        &[
            (
                "dispatch_meta",
                offset_of!(EcoGeosphereTriadUniforms, dispatch_meta),
            ),
            (
                "domain_counts_seed",
                offset_of!(EcoGeosphereTriadUniforms, domain_counts_seed),
            ),
            (
                "geodesy_origin_hi_dt",
                offset_of!(EcoGeosphereTriadUniforms, geodesy_origin_hi_dt),
            ),
            (
                "geodesy_origin_lo_time",
                offset_of!(EcoGeosphereTriadUniforms, geodesy_origin_lo_time),
            ),
            (
                "climate_cryo_params",
                offset_of!(EcoGeosphereTriadUniforms, climate_cryo_params),
            ),
            (
                "pedology_karst_params",
                offset_of!(EcoGeosphereTriadUniforms, pedology_karst_params),
            ),
            (
                "hydro_swe_params",
                offset_of!(EcoGeosphereTriadUniforms, hydro_swe_params),
            ),
            (
                "ocean_jonswap_params",
                offset_of!(EcoGeosphereTriadUniforms, ocean_jonswap_params),
            ),
            (
                "water_optics_params",
                offset_of!(EcoGeosphereTriadUniforms, water_optics_params),
            ),
            (
                "spectral_cam_params",
                offset_of!(EcoGeosphereTriadUniforms, spectral_cam_params),
            ),
        ],
    )?);

    verified.push(verify_wgsl_struct_layout(
        wgsl,
        "EcoGeosphereStateAtom",
        size_of::<EcoGeosphereStateAtom>(),
        align_of::<EcoGeosphereStateAtom>(),
        &[
            (
                "pos_elev_scalar",
                offset_of!(EcoGeosphereStateAtom, pos_elev_scalar),
            ),
            (
                "vel_discharge_grad",
                offset_of!(EcoGeosphereStateAtom, vel_discharge_grad),
            ),
            (
                "phys_fields_a",
                offset_of!(EcoGeosphereStateAtom, phys_fields_a),
            ),
            (
                "phys_fields_b",
                offset_of!(EcoGeosphereStateAtom, phys_fields_b),
            ),
            (
                "triad_meta_u32",
                offset_of!(EcoGeosphereStateAtom, triad_meta_u32),
            ),
        ],
    )?);

    Ok(verified)
}

/// Links and specializes `etalon::triads::eco_geosphere` for an [`AnvilPipelineOverrides`] target.
#[cfg(feature = "prism-validate")]
pub fn specialize_eco_geosphere_triad_for_anvil(
    overrides: &AnvilPipelineOverrides,
    flags: &BTreeMap<String, bool>,
) -> Result<SpecializedAnvilOutputs, WeslError> {
    let linked = link_eco_geosphere_triad(flags)?;
    specialize_wesl_for_anvil(&linked.wgsl, overrides)
}

/// Converts WGS84 geodetic `(lat_deg, lon_deg, height_m)` to exact DF64 `(ecef_hi, ecef_lo)` in meters.
pub fn wgs84_geodetic_to_df64_ecef(
    lat_deg: f64,
    lon_deg: f64,
    height_m: f64,
) -> ([f32; 3], [f32; 3]) {
    const WGS84_A: f64 = 6_378_137.0;
    const WGS84_F: f64 = 1.0 / 298.257_223_563;
    const WGS84_E2: f64 = WGS84_F * (2.0 - WGS84_F);

    let lat = lat_deg.to_radians();
    let lon = lon_deg.to_radians();
    let (sin_lat, cos_lat) = lat.sin_cos();
    let (sin_lon, cos_lon) = lon.sin_cos();
    let prime_v = WGS84_A / (1.0 - WGS84_E2 * sin_lat * sin_lat).sqrt();

    let x64 = (prime_v + height_m) * cos_lat * cos_lon;
    let y64 = (prime_v + height_m) * cos_lat * sin_lon;
    let z64 = (prime_v * (1.0 - WGS84_E2) + height_m) * sin_lat;

    let split_df64 = |val: f64| -> (f32, f32) {
        let hi = val as f32;
        let lo = (val - f64::from(hi)) as f32;
        (hi, lo)
    };
    let (x_hi, x_lo) = split_df64(x64);
    let (y_hi, y_lo) = split_df64(y64);
    let (z_hi, z_lo) = split_df64(z64);
    ([x_hi, y_hi, z_hi], [x_lo, y_lo, z_lo])
}

/// CPU reference oracle matching `eco01_df64_sub_rebase` (`ECO-01`).
pub fn evaluate_df64_sub_rebase_cpu(
    pos_hi: [f32; 3],
    pos_lo: [f32; 3],
    origin_hi: [f32; 3],
    origin_lo: [f32; 3],
) -> [f32; 3] {
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let d_hi = pos_hi[c] - origin_hi[c];
        let err_hi = (pos_hi[c] - (d_hi + origin_hi[c])) - (origin_hi[c] - (pos_hi[c] - d_hi));
        let d_lo = (pos_lo[c] - origin_lo[c]) + err_hi;
        out[c] = d_hi + d_lo;
    }
    out
}

/// CPU reference oracle matching `eco09_swe_hydrostatic_rusanov_flux` (`ECO-12`).
pub fn evaluate_swe_rusanov_flux_cpu(
    h_l: f32,
    hu_l: f32,
    z_l: f32,
    h_r: f32,
    hu_r: f32,
    z_r: f32,
    gravity: f32,
) -> (f32, f32) {
    let z_star = z_l.max(z_r);
    let h_l_rec = (h_l + z_l - z_star).max(0.0);
    let h_r_rec = (h_r + z_r - z_star).max(0.0);
    let u_l = if h_l > 1.0e-5 { hu_l / h_l } else { 0.0 };
    let u_r = if h_r > 1.0e-5 { hu_r / h_r } else { 0.0 };
    let q_l = h_l_rec * u_l;
    let q_r = h_r_rec * u_r;
    let s_max =
        (u_l.abs() + (gravity * h_l_rec).sqrt()).max(u_r.abs() + (gravity * h_r_rec).sqrt());
    let flux_h = 0.5 * (q_l + q_r) - 0.5 * s_max * (h_r_rec - h_l_rec);
    let flux_hu = 0.5
        * (q_l * u_l
            + 0.5 * gravity * h_l_rec * h_l_rec
            + q_r * u_r
            + 0.5 * gravity * h_r_rec * h_r_rec)
        - 0.5 * s_max * (q_r - q_l);
    (flux_h, flux_hu)
}

/// CPU reference oracle matching the 3-stage Stockham 8-point radix-2 IFFT (`ECO-14`).
pub fn evaluate_stockham_8pt_ifft_cpu(input: [[f32; 2]; 8]) -> [[f32; 2]; 8] {
    let mut src = input;
    let mut dst = [[0.0f32; 2]; 8];
    for s in 0..3u32 {
        let stride = 1u32 << s;
        for j in 0..8u32 {
            let p = j & (stride - 1);
            let r = j >> s;
            let q = r >> 1;
            let is_lower = (r & 1) != 0;
            let ie = (q * stride + p) as usize;
            let io = ie + 4;
            let angle = core::f32::consts::TAU * (p as f32) / ((stride * 2) as f32);
            let (sa, ca) = angle.sin_cos();
            let b = src[io];
            let tw_b = [ca * b[0] - sa * b[1], ca * b[1] + sa * b[0]];
            let a = src[ie];
            dst[j as usize] = if is_lower {
                [a[0] - tw_b[0], a[1] - tw_b[1]]
            } else {
                [a[0] + tw_b[0], a[1] + tw_b[1]]
            };
        }
        src = dst;
    }
    src
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wesl_domains::catalog::canonical_256_archetype_catalog;

    #[test]
    fn eco_geosphere_pod_layouts_opcodes_and_catalog_match() {
        assert_eq!(core::mem::size_of::<EcoGeosphereTriadUniforms>(), 160);
        assert_eq!(core::mem::align_of::<EcoGeosphereTriadUniforms>(), 16);
        assert_eq!(core::mem::size_of::<EcoGeosphereStateAtom>(), 80);
        assert_eq!(core::mem::align_of::<EcoGeosphereStateAtom>(), 16);

        assert_eq!(ECO_GEOSPHERE_ARCHETYPE_CODES.len(), 16);
        assert_eq!(ECO_GEOSPHERE_ARCHETYPE_CODES[0], "ECO-01");
        assert_eq!(ECO_GEOSPHERE_ARCHETYPE_CODES[15], "ECO-16");

        let catalog = canonical_256_archetype_catalog();
        for (i, spec) in ECO_GEOSPHERE_ARCHETYPE_SPECS.iter().enumerate() {
            assert_eq!(spec.local_index as usize, i);
            assert_eq!(spec.code, ECO_GEOSPHERE_ARCHETYPE_CODES[i]);
            let cat_entry = &catalog[ECO_GEOSPHERE_BASE_OPCODE_U8 as usize + i];
            assert_eq!(cat_entry.opcode_u8, spec.opcode_u8);
            assert_eq!(cat_entry.code, spec.code);
            assert_eq!(cat_entry.canonical_spec_name, spec.canonical_spec_name);
            assert_eq!(cat_entry.wesl_kernel_fn, spec.domain_kernel_fn);
            assert_eq!(cat_entry.l0_l6_mask, spec.l0_l6_mask);
            assert_eq!(
                cat_entry.requires_sanctuary_gate,
                spec.requires_sanctuary_gate
            );
            assert!(
                WESL_TRIAD_ECO_GEOSPHERE_SRC.contains(spec.domain_kernel_fn),
                "triad source must invoke `{}` for `{}`",
                spec.domain_kernel_fn,
                spec.code
            );

            let mut u = EcoGeosphereTriadUniforms::from_archetype_code(
                spec.code,
                EcoGeosphereTriadStage::Stage1Solve,
                256,
            )
            .expect("all ECO-01..16 codes must resolve")
            .with_wgs84_origin_geodetic(-33.8568, 151.2153, 12.5)
            .with_ocean_jonswap(14.0, 0.75, 220.0, 240.0);
            assert_eq!(u.archetype_local_index(), i);
            u.set_stage_and_frame(EcoGeosphereTriadStage::Stage2SpectralEmit, 11);
            assert_eq!(u.dispatch_meta[2], (11 << 2) | 2);

            let bytes = u.as_abi_bytes();
            assert_eq!(bytes.len(), 160);
            assert_eq!(*bytemuck::from_bytes::<EcoGeosphereTriadUniforms>(bytes), u);
        }

        let st = EcoGeosphereStateAtom {
            pos_elev_scalar: [12.0, 4.5, -8.0, 1.35],
            vel_discharge_grad: [0.4, 0.25, -0.3, 0.98],
            phys_fields_a: [0.65, 18.5, 35.0, 4.2],
            phys_fields_b: [0.001, -0.002, 0.0005, 1.4],
            triad_meta_u32: [13, 7, 0x0102_0304, 1],
        };
        let st_bytes = st.as_abi_bytes();
        assert_eq!(st_bytes.len(), 80);
        assert_eq!(*bytemuck::from_bytes::<EcoGeosphereStateAtom>(st_bytes), st);
    }

    #[test]
    fn eco_geosphere_cpu_geodesy_swe_and_stockham_ifft_invariants() {
        // 1. ECO-01: DF64 WGS84 rebase retains sub-millimeter precision at 6,378 km ECEF
        let (orig_hi, orig_lo) = wgs84_geodetic_to_df64_ecef(0.0, 0.0, 0.0);
        let (pt_hi, pt_lo) = wgs84_geodetic_to_df64_ecef(0.0, 0.0, 0.125);
        let enu = evaluate_df64_sub_rebase_cpu(pt_hi, pt_lo, orig_hi, orig_lo);
        assert!(
            (enu[0] - 0.125).abs() < 1.0e-5,
            "DF64 WGS84 vertical rebase drifted: {}",
            enu[0]
        );

        // 2. ECO-12: Well-balanced Audusse/Rusanov SWE lake-at-rest invariant (zero spurious flux)
        let (fh, fhu) = evaluate_swe_rusanov_flux_cpu(3.5, 0.0, 1.5, 2.0, 0.0, 3.0, 9.80665);
        assert!(fh.abs() < 1.0e-6, "lake-at-rest mass flux leaked: {fh}");
        assert!(
            (fhu - 0.5 * 9.80665 * 2.0 * 2.0).abs() < 1.0e-4,
            "hydrostatic reconstructed momentum flux mismatch: {fhu}"
        );

        // 3. ECO-14: Stockham 8-point radix-2 IFFT matches exact analytical DFT on Hermitian input
        let mut spec = [[0.0f32; 2]; 8];
        spec[1] = [0.75, -0.35];
        spec[7] = [0.75, 0.35];
        spec[2] = [0.25, 0.40];
        spec[6] = [0.25, -0.40];
        let spatial = evaluate_stockham_8pt_ifft_cpu(spec);
        for (n, val) in spatial.iter().enumerate() {
            assert!(
                val[1].abs() < 1.0e-5,
                "Hermitian IFFT lane {n} produced non-zero imaginary part {}",
                val[1]
            );
            let t1 = core::f32::consts::TAU * (n as f32) / 8.0;
            let expected_re = 2.0 * (0.75 * t1.cos() + 0.35 * t1.sin())
                + 2.0 * (0.25 * (2.0 * t1).cos() - 0.40 * (2.0 * t1).sin());
            assert!(
                (val[0] - expected_re).abs() < 1.0e-4,
                "Stockham IFFT lane {n} mismatch: got {}, expected {expected_re}",
                val[0]
            );
        }
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn eco_geosphere_prism_wgsl_struct_layouts_match_rust_pods() {
        let verified = verify_eco_geosphere_triad_layouts()
            .expect("eco_geosphere WGSL structs must match Rust POD layouts");
        assert_eq!(verified.len(), 2);

        assert_eq!(verified[0].struct_name, "EcoGeosphereTriadUniforms");
        assert_eq!(verified[0].size, 160);
        assert_eq!(verified[0].align, 16);
        assert_eq!(
            verified[0]
                .fields
                .iter()
                .map(|f| f.offset)
                .collect::<Vec<_>>(),
            vec![0, 16, 32, 48, 64, 80, 96, 112, 128, 144]
        );

        assert_eq!(verified[1].struct_name, "EcoGeosphereStateAtom");
        assert_eq!(verified[1].size, 80);
        assert_eq!(verified[1].align, 16);
        assert_eq!(
            verified[1]
                .fields
                .iter()
                .map(|f| f.offset)
                .collect::<Vec<_>>(),
            vec![0, 16, 32, 48, 64]
        );
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn eco_geosphere_triad_validates_wgsl_and_spirv() {
        use crate::wesl_linker::{validate_linked_multi_backend, MultiBackendValidationConfig};

        let linked = link_eco_geosphere_triad(&BTreeMap::new())
            .expect("etalon::triads::eco_geosphere must link cleanly");
        assert!(!linked.wgsl.contains("import "));
        let cfg = MultiBackendValidationConfig {
            validate_glsl_es300: false,
            ..Default::default()
        };
        let report = validate_linked_multi_backend(&linked.wgsl, &cfg)
            .expect("eco_geosphere compute triad must pass WGSL and SPIR-V validation");
        assert_eq!(report.entry_points, ECO_GEOSPHERE_TRIAD_ENTRY_POINTS);
        assert_eq!(report.binding_count, 6);
        let spirv = report.spirv_words.expect("SPIR-V words must be emitted");
        assert_eq!(spirv.first().copied(), Some(0x0723_0203));
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn eco_geosphere_triad_specializes_across_h0_h3_h5_with_distinct_spirv() {
        use crate::wesl_stdlib::anvil_bridge::ANVIL_OVERRIDE_NAMES;
        use anvil_gpu::{AnvilHwProfile, AssuranceClass, ColabWorkerProfile, EmfSinkOverride};

        let flags = BTreeMap::new();
        let h0 = AnvilPipelineOverrides::for_mobile_webgl2_h0(
            false,
            EmfSinkOverride::Sink0TristimulusDisplayHdr,
        );
        let h3 = AnvilPipelineOverrides::for_colab_worker(
            ColabWorkerProfile::ProfileBHighRamQ42,
            AssuranceClass::A2Schema134Biophysical,
            EmfSinkOverride::Sink0TristimulusDisplayHdr,
        );
        let h5 = AnvilPipelineOverrides::for_colab_worker(
            ColabWorkerProfile::ProfileA2A100H100Master,
            AssuranceClass::A4EvidentiaryKulisch,
            EmfSinkOverride::Sink0TristimulusDisplayHdr,
        );

        assert_eq!(h0.anvil_hw_profile, AnvilHwProfile::H0WasmWebGl2);
        assert_eq!(h3.anvil_hw_profile, AnvilHwProfile::H3DesktopDgpu);
        assert_eq!(h5.anvil_hw_profile, AnvilHwProfile::H5ExhibitionCinema);

        let out_h0 =
            specialize_eco_geosphere_triad_for_anvil(&h0, &flags).expect("H0 eco triad specialize");
        let out_h3 =
            specialize_eco_geosphere_triad_for_anvil(&h3, &flags).expect("H3 eco triad specialize");
        let out_h5 =
            specialize_eco_geosphere_triad_for_anvil(&h5, &flags).expect("H5 eco triad specialize");

        let all = [&out_h0, &out_h3, &out_h5];
        let mut spv_hashes = Vec::with_capacity(all.len());
        for out in all {
            assert_eq!(out.spirv_words.first().copied(), Some(0x0723_0203));
            assert_eq!(out.entry_points, ECO_GEOSPHERE_TRIAD_ENTRY_POINTS);
            assert!(out.glsl_es300_sources.is_empty());
            assert_eq!(out.pipeline_constants.len(), 18);
            assert_eq!(out.applied_override_keys.len(), 18);
            for name in ANVIL_OVERRIDE_NAMES {
                assert!(out.pipeline_constants.contains_key(name));
                assert!(out.applied_override_keys.iter().any(|k| k.as_str() == name));
            }
            let spv_bytes: &[u8] = bytemuck::cast_slice(&out.spirv_words);
            spv_hashes.push(blake3::hash(spv_bytes).to_hex().to_string());
        }

        for i in 0..all.len() {
            for j in (i + 1)..all.len() {
                assert_ne!(
                    all[i].spirv_words, all[j].spirv_words,
                    "profiles {:?} and {:?} must specialize to distinct SPIR-V binaries",
                    all[i].hw_profile, all[j].hw_profile
                );
                assert_ne!(
                    spv_hashes[i], spv_hashes[j],
                    "profiles {:?} and {:?} must produce distinct SPIR-V BLAKE3 digests",
                    all[i].hw_profile, all[j].hw_profile
                );
                assert_ne!(
                    all[i].specialized_digest, all[j].specialized_digest,
                    "profiles {:?} and {:?} must produce distinct Anvil specialized digests",
                    all[i].hw_profile, all[j].hw_profile
                );
            }
        }

        let out_h5_repeat = specialize_eco_geosphere_triad_for_anvil(&h5, &flags)
            .expect("H5 eco triad repeat specialize");
        assert_eq!(out_h5, out_h5_repeat);
    }
}
