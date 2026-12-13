use crate::FORGE_CACHE_MAGIC;

pub const STRATUM_L0_CONTINUUM_FIELD: u8 = 1 << 0;
pub const STRATUM_L1_RIGID_ARTICULATED_KINETICS: u8 = 1 << 1;
pub const STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM: u8 = 1 << 2;
pub const STRATUM_L3_MOLECULAR_CHEMICAL_KINETICS: u8 = 1 << 3;
pub const STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS: u8 = 1 << 4;
pub const STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY: u8 = 1 << 5;
pub const STRATUM_L6_QUANTUM_PHYSICS: u8 = 1 << 6;

pub const SINK_MASK_DISPLAY_HDR0: u8 = 1 << 0;
pub const SINK_MASK_ECOLOGICAL_AGENTS1: u8 = 1 << 1;
pub const SINK_MASK_SCIENTIFIC_CUBE2: u8 = 1 << 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DomainStratum {
    OutMastering,
    BioSanctuary,
    FaunaUmwelt,
    FloraCanopy,
    EcoPlenum,
    CosmosRelativistic,
    SenseMetrological,
    QuantumL6,
    PoiesisMadeWorld,
    StudioStorytelling,
    VectorTypographyUi,
}

impl DomainStratum {
    pub const fn prefix(self) -> &'static str {
        match self {
            Self::OutMastering => "OUT",
            Self::BioSanctuary => "BIO",
            Self::FaunaUmwelt => "FAU",
            Self::FloraCanopy => "FLO",
            Self::EcoPlenum => "ECO",
            Self::CosmosRelativistic => "COS",
            Self::SenseMetrological => "SEN",
            Self::QuantumL6 => "QNT",
            Self::PoiesisMadeWorld => "POI",
            Self::StudioStorytelling => "STU",
            Self::VectorTypographyUi => "VEC",
        }
    }

    pub const fn forge_namespace(self) -> &'static str {
        match self {
            Self::OutMastering => "etalon.out",
            Self::BioSanctuary => "etalon.bio",
            Self::FaunaUmwelt => "etalon.fauna",
            Self::FloraCanopy => "etalon.flora",
            Self::EcoPlenum => "etalon.eco",
            Self::CosmosRelativistic => "etalon.cosmos",
            Self::SenseMetrological => "etalon.sense",
            Self::QuantumL6 => "etalon.quantum",
            Self::PoiesisMadeWorld => "etalon.poiesis",
            Self::StudioStorytelling => "etalon.studio",
            Self::VectorTypographyUi => "etalon.vector",
        }
    }

    pub const fn wesl_module(self) -> &'static str {
        match self {
            Self::OutMastering => super::WESL_DOMAIN_OUT_MODULE,
            Self::BioSanctuary => super::WESL_DOMAIN_BIO_MODULE,
            Self::FaunaUmwelt => super::WESL_DOMAIN_FAUNA_MODULE,
            Self::FloraCanopy => super::WESL_DOMAIN_FLORA_MODULE,
            Self::EcoPlenum => super::WESL_DOMAIN_ECO_MODULE,
            Self::CosmosRelativistic => super::WESL_DOMAIN_COSMOS_MODULE,
            Self::SenseMetrological => super::WESL_DOMAIN_SENSE_MODULE,
            Self::QuantumL6 => super::WESL_DOMAIN_QUANTUM_MODULE,
            Self::PoiesisMadeWorld => super::WESL_DOMAIN_POIESIS_MODULE,
            Self::StudioStorytelling => super::WESL_DOMAIN_STUDIO_MODULE,
            Self::VectorTypographyUi => super::WESL_DOMAIN_VECTOR_MODULE,
        }
    }

    pub const fn archetype_count(self) -> usize {
        match self {
            Self::OutMastering => 6,
            Self::BioSanctuary => 30,
            Self::FaunaUmwelt => 34,
            Self::FloraCanopy => 28,
            Self::EcoPlenum => 32,
            Self::CosmosRelativistic => 24,
            Self::SenseMetrological => 14,
            Self::QuantumL6 => 14,
            Self::PoiesisMadeWorld => 22,
            Self::StudioStorytelling => 28,
            Self::VectorTypographyUi => 24,
        }
    }
}

pub const ALL_DOMAIN_STRATA: [DomainStratum; 11] = [
    DomainStratum::OutMastering,
    DomainStratum::BioSanctuary,
    DomainStratum::FaunaUmwelt,
    DomainStratum::FloraCanopy,
    DomainStratum::EcoPlenum,
    DomainStratum::CosmosRelativistic,
    DomainStratum::SenseMetrological,
    DomainStratum::QuantumL6,
    DomainStratum::PoiesisMadeWorld,
    DomainStratum::StudioStorytelling,
    DomainStratum::VectorTypographyUi,
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArchetypeDescriptor {
    pub opcode_u8: u8,
    pub code: String,
    pub forge_name: String,
    pub wesl_module: &'static str,
    pub stratum: DomainStratum,
    pub l0_l6_mask: u8,
    pub emf_sink_mask: u8,
    pub supports_mobile_webgl2_h0: bool,
    pub requires_sanctuary_gate: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForgeDomainCertificate {
    pub magic: [u8; 8],
    pub archetype_count: u16,
    pub domain_count: u8,
    pub catalog_crc32c: u32,
    pub wesl_sources_crc32c: u32,
}

pub fn crc32c_castagnoli(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0x82F6_3B78 & mask);
        }
    }
    !crc
}

fn classify_archetype_metadata(
    stratum: DomainStratum,
    index_1based: usize,
) -> (&'static str, u8, u8, bool, bool) {
    match (stratum, index_1based) {
        (DomainStratum::OutMastering, 1) => (
            "aces_spectral_gamut_tonemap",
            STRATUM_L0_CONTINUUM_FIELD,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),
        (DomainStratum::OutMastering, 2) => (
            "exhibition_fulldome_equirect_ledwall",
            STRATUM_L0_CONTINUUM_FIELD,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),
        (DomainStratum::OutMastering, 3) => (
            "plenoptic_5d_quilt_and_slm_cgh",
            STRATUM_L0_CONTINUUM_FIELD,
            SINK_MASK_DISPLAY_HDR0,
            false,
            false,
        ),
        (DomainStratum::OutMastering, 4) => (
            "temporal_upsample_foveated_xr",
            STRATUM_L0_CONTINUUM_FIELD,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),
        (DomainStratum::OutMastering, 5) => (
            "sensory_overload_duty_of_care_filter",
            STRATUM_L0_CONTINUUM_FIELD,
            SINK_MASK_DISPLAY_HDR0,
            true,
            true,
        ),
        (DomainStratum::OutMastering, _) => (
            "webgl2_single_tu_compat_atlas",
            STRATUM_L0_CONTINUUM_FIELD,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),

        (DomainStratum::BioSanctuary, 1..=6) => (
            "macromolecular_connolly_pb_fret",
            STRATUM_L3_MOLECULAR_CHEMICAL_KINETICS,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),
        (DomainStratum::BioSanctuary, 24..=25) => (
            "viscohyperelastic_organ_tet_xpbd",
            STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM | STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
            SINK_MASK_DISPLAY_HDR0,
            true,
            true,
        ),
        (DomainStratum::BioSanctuary, 30) => (
            "natural_person_sanctuary_shield",
            STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
            SINK_MASK_DISPLAY_HDR0,
            true,
            true,
        ),
        (DomainStratum::BioSanctuary, _) => (
            "cellular_tissue_clinical_tomography_emf",
            STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
            SINK_MASK_DISPLAY_HDR0,
            true,
            true,
        ),

        (DomainStratum::FaunaUmwelt, 1 | 3 | 5 | 10..=12) => (
            "pga_featherstone_exoskeleton_kinetics",
            STRATUM_L1_RIGID_ARTICULATED_KINETICS,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),
        (DomainStratum::FaunaUmwelt, 2 | 4 | 6..=9 | 13..=14) => (
            "muscular_hydrostat_cosserat_undulatory",
            STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),
        (DomainStratum::FaunaUmwelt, 32) => (
            "avian_cryptochrome_radical_pair_compass",
            STRATUM_L6_QUANTUM_PHYSICS | STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
            SINK_MASK_ECOLOGICAL_AGENTS1,
            true,
            false,
        ),
        (DomainStratum::FaunaUmwelt, 27..=34) => (
            "sink1_ecological_sensory_umwelt",
            STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
            SINK_MASK_ECOLOGICAL_AGENTS1 | SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),
        (DomainStratum::FaunaUmwelt, _) => (
            "marschner_groom_bouligand_stokes_emf",
            STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),

        (DomainStratum::FloraCanopy, 5 | 7 | 15 | 27) => (
            "sink1_farquhar_foliar_photosynthesis",
            STRATUM_L3_MOLECULAR_CHEMICAL_KINETICS | STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
            SINK_MASK_ECOLOGICAL_AGENTS1,
            true,
            false,
        ),
        (DomainStratum::FloraCanopy, 8..=10 | 25 | 28) => (
            "sink1_canopy_radiative_cdag_surf_impo",
            STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
            SINK_MASK_ECOLOGICAL_AGENTS1 | SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),
        (DomainStratum::FloraCanopy, 11..=14) => (
            "anelastic_vogel_branch_wind_sway",
            STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),
        (DomainStratum::FloraCanopy, _) => (
            "prospect_d_foliar_multiband_emf_bsdf",
            STRATUM_L4_CELLULAR_TISSUE_MORPHOGENESIS,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),

        (DomainStratum::EcoPlenum, 1..=3 | 16..=22 | 29..=32) => (
            "df64_atmosphere_sky_qac64_wavefield",
            STRATUM_L0_CONTINUUM_FIELD | STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),
        (DomainStratum::EcoPlenum, 28) => (
            "sink1_planck_wildfire_radiative_flux",
            STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM | STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
            SINK_MASK_ECOLOGICAL_AGENTS1 | SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),
        (DomainStratum::EcoPlenum, _) => (
            "vadose_shields_swe_jonswap_hydrology",
            STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM | STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),

        (DomainStratum::CosmosRelativistic, 1..=4) => (
            "symplectic_barnes_hut_orbital_kinetics",
            STRATUM_L1_RIGID_ARTICULATED_KINETICS,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),
        (DomainStratum::CosmosRelativistic, 5..=6) => (
            "mhd_solar_corona_planetary_fluid",
            STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),
        (DomainStratum::CosmosRelativistic, 10..=11) => (
            "galactic_filament_planetary_ring_lod",
            STRATUM_L5_ECOLOGICAL_GEOMORPHIC_PLANETARY,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),
        (DomainStratum::CosmosRelativistic, _) => (
            "kerr_newman_geodesic_doppler_stokes_emf",
            STRATUM_L0_CONTINUUM_FIELD,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),

        (DomainStratum::SenseMetrological, 4) => (
            "sink2_hyperspectral_enmap_aviris_unmix",
            STRATUM_L0_CONTINUUM_FIELD,
            SINK_MASK_SCIENTIFIC_CUBE2,
            false,
            false,
        ),
        (DomainStratum::SenseMetrological, 12) => (
            "sanctuary_selfhood_early_z_spatial_veil",
            STRATUM_L0_CONTINUUM_FIELD,
            SINK_MASK_DISPLAY_HDR0,
            true,
            true,
        ),
        (DomainStratum::SenseMetrological, 13..=14) => (
            "epistemic_josang_gum_kulisch_superacc",
            STRATUM_L0_CONTINUUM_FIELD,
            SINK_MASK_DISPLAY_HDR0,
            true,
            true,
        ),
        (DomainStratum::SenseMetrological, _) => (
            "lidar_sar_gpr_dvs_gorkov_anchor92",
            STRATUM_L0_CONTINUUM_FIELD,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),

        (DomainStratum::QuantumL6, _) => (
            "gto_obara_saika_elf_tdse_wigner_zeeman",
            STRATUM_L6_QUANTUM_PHYSICS,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),

        (DomainStratum::PoiesisMadeWorld, 8) => (
            "sink1_uv_photodegradation_galvanic_aging",
            STRATUM_L0_CONTINUUM_FIELD | STRATUM_L3_MOLECULAR_CHEMICAL_KINETICS,
            SINK_MASK_ECOLOGICAL_AGENTS1,
            true,
            false,
        ),
        (DomainStratum::PoiesisMadeWorld, 10..=12 | 16) => (
            "bijective_brep_sdfb_engineering_cutaway",
            STRATUM_L1_RIGID_ARTICULATED_KINETICS,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),
        (DomainStratum::PoiesisMadeWorld, 4 | 9 | 13..=15 | 21..=22) => (
            "woven_cloth_fea_kirchhoff_lwir_stress",
            STRATUM_L2_SOFT_BODY_FLUID_CONTINUUM,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),
        (DomainStratum::PoiesisMadeWorld, _) => (
            "complex_ior_conductor_dispersive_glass_emf",
            STRATUM_L0_CONTINUUM_FIELD,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),

        (DomainStratum::StudioStorytelling, 1..=4 | 9) => (
            "skl2_rbf_52facs_rig_180deg_continuity",
            STRATUM_L1_RIGID_ARTICULATED_KINETICS,
            SINK_MASK_DISPLAY_HDR0,
            true,
            true,
        ),
        (DomainStratum::StudioStorytelling, 5..=8) => (
            "previs_6channel_aov_guide_sink0_mrt",
            STRATUM_L0_CONTINUUM_FIELD,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),
        (DomainStratum::StudioStorytelling, 27) => (
            "gate_story_v3_harding_3hz_flash_qc",
            STRATUM_L0_CONTINUUM_FIELD,
            SINK_MASK_DISPLAY_HDR0,
            true,
            true,
        ),
        (DomainStratum::StudioStorytelling, _) => (
            "rayquery_3dgs_deep_exr_oklab_continuity",
            STRATUM_L0_CONTINUUM_FIELD,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),

        (DomainStratum::VectorTypographyUi, 7..=8) => (
            "hdr16f_acescg_vector_over_video_blend",
            STRATUM_L0_CONTINUUM_FIELD,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),
        (DomainStratum::VectorTypographyUi, 24) => (
            "c2pa_qecp_provenance_disclosure_aura",
            STRATUM_L0_CONTINUUM_FIELD,
            SINK_MASK_DISPLAY_HDR0,
            true,
            true,
        ),
        (DomainStratum::VectorTypographyUi, _) => (
            "bezier_oklab_coons_32script_msdf_charts",
            STRATUM_L0_CONTINUUM_FIELD,
            SINK_MASK_DISPLAY_HDR0,
            true,
            false,
        ),
    }
}

pub fn canonical_256_archetype_catalog() -> Vec<ArchetypeDescriptor> {
    let mut out = Vec::with_capacity(256);
    let mut opcode: usize = 0;
    for stratum in ALL_DOMAIN_STRATA {
        let count = stratum.archetype_count();
        for idx in 1..=count {
            let (
                slug,
                l0_l6_mask,
                emf_sink_mask,
                supports_mobile_webgl2_h0,
                requires_sanctuary_gate,
            ) = classify_archetype_metadata(stratum, idx);
            let code = format!("{}-{idx:02}", stratum.prefix());
            let forge_name = format!("{}.{slug}_{idx:02}", stratum.forge_namespace());
            out.push(ArchetypeDescriptor {
                opcode_u8: opcode as u8,
                code,
                forge_name,
                wesl_module: stratum.wesl_module(),
                stratum,
                l0_l6_mask,
                emf_sink_mask,
                supports_mobile_webgl2_h0,
                requires_sanctuary_gate,
            });
            opcode += 1;
        }
    }
    debug_assert_eq!(opcode, 256);
    out
}

pub fn seal_domain_forge_certificate() -> ForgeDomainCertificate {
    let catalog = canonical_256_archetype_catalog();
    let mut manifest_bytes = Vec::with_capacity(catalog.len() * 64);
    for entry in &catalog {
        manifest_bytes.push(entry.opcode_u8);
        manifest_bytes.extend_from_slice(entry.code.as_bytes());
        manifest_bytes.push(b':');
        manifest_bytes.extend_from_slice(entry.forge_name.as_bytes());
        manifest_bytes.push(entry.l0_l6_mask);
        manifest_bytes.push(entry.emf_sink_mask);
    }

    let mut src_bytes = Vec::new();
    for (mod_path, src) in super::ALL_WESL_DOMAIN_MODULES {
        src_bytes.extend_from_slice(mod_path.as_bytes());
        src_bytes.extend_from_slice(src.as_bytes());
    }

    ForgeDomainCertificate {
        magic: FORGE_CACHE_MAGIC,
        archetype_count: catalog.len() as u16,
        domain_count: ALL_DOMAIN_STRATA.len() as u8,
        catalog_crc32c: crc32c_castagnoli(&manifest_bytes),
        wesl_sources_crc32c: crc32c_castagnoli(&src_bytes),
    }
}
