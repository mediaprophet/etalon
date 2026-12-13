use std::collections::BTreeMap;
#[cfg(feature = "prism-validate")]
use std::mem::{align_of, offset_of, size_of};

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

#[cfg(feature = "prism-validate")]
use crate::layout_verifier::{
    verify_wgsl_struct_layout, LayoutMismatchError, VerifiedStructLayout,
};

use super::host_types::{EmfSurfaceSpectrum64, EMF_BAND_ALL_BIOPHYSICAL};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u32)]
pub enum EmfConsumerSinkMode {
    TristimulusDisplayHdr = 0,
    EcologicalBandIntegrals = 1,
    OfflineScientificHyperspectralExport = 2,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EmfVramContract {
    Rgba16FloatTristimulus,
    StorageBufferEcologicalFlux16,
    StorageBufferHyperspectralCube { band_count: u32 },
    WebGl2SwapchainRgba8Dithered,
    WebGl2FboRgba16Float,
    WebGl2FboRgbm8Tristimulus,
    WebGl2FboEcologicalFluxFloat16 { storage_usampler2d_units: u8 },
    WebGl2FboEcologicalFluxLogRgba8 { storage_usampler2d_units: u8 },
    WebGl2MultiPassHyperspectralFbo { band_count: u32, passes_4lane: u32 },
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmfMobileWebGl2Capabilities {
    pub has_ext_color_buffer_half_float: bool,
    pub has_ext_color_buffer_float: bool,
    pub max_combined_texture_units: u8,
    pub max_uniform_block_bytes: u32,
    pub needs_intermediate_hdr_fbo: bool,
}

impl Default for EmfMobileWebGl2Capabilities {
    fn default() -> Self {
        Self {
            has_ext_color_buffer_half_float: false,
            has_ext_color_buffer_float: false,
            max_combined_texture_units: 14,
            max_uniform_block_bytes: 16_384,
            needs_intermediate_hdr_fbo: false,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmfSinkRouteDecision {
    pub sink_mode: EmfConsumerSinkMode,
    pub vram_contract: EmfVramContract,
    pub bytes_per_element: u32,
}

impl EmfConsumerSinkMode {
    pub fn route(self, requested_hyperspectral_bands: u32) -> EmfSinkRouteDecision {
        match self {
            Self::TristimulusDisplayHdr => EmfSinkRouteDecision {
                sink_mode: self,
                vram_contract: EmfVramContract::Rgba16FloatTristimulus,
                bytes_per_element: 8,
            },
            Self::EcologicalBandIntegrals => EmfSinkRouteDecision {
                sink_mode: self,
                vram_contract: EmfVramContract::StorageBufferEcologicalFlux16,
                bytes_per_element: 16,
            },
            Self::OfflineScientificHyperspectralExport => {
                let bands = requested_hyperspectral_bands.clamp(8, 512);
                EmfSinkRouteDecision {
                    sink_mode: self,
                    vram_contract: EmfVramContract::StorageBufferHyperspectralCube {
                        band_count: bands,
                    },
                    bytes_per_element: bands * 4,
                }
            }
        }
    }

    pub fn route_for_webgl2_mobile(
        self,
        caps: EmfMobileWebGl2Capabilities,
        requested_hyperspectral_bands: u32,
    ) -> EmfSinkRouteDecision {
        match self {
            Self::TristimulusDisplayHdr => {
                if !caps.needs_intermediate_hdr_fbo {
                    EmfSinkRouteDecision {
                        sink_mode: self,
                        vram_contract: EmfVramContract::WebGl2SwapchainRgba8Dithered,
                        bytes_per_element: 4,
                    }
                } else if caps.has_ext_color_buffer_half_float || caps.has_ext_color_buffer_float {
                    EmfSinkRouteDecision {
                        sink_mode: self,
                        vram_contract: EmfVramContract::WebGl2FboRgba16Float,
                        bytes_per_element: 8,
                    }
                } else {
                    EmfSinkRouteDecision {
                        sink_mode: self,
                        vram_contract: EmfVramContract::WebGl2FboRgbm8Tristimulus,
                        bytes_per_element: 4,
                    }
                }
            }
            Self::EcologicalBandIntegrals => {
                if caps.has_ext_color_buffer_float || caps.has_ext_color_buffer_half_float {
                    EmfSinkRouteDecision {
                        sink_mode: self,
                        vram_contract: EmfVramContract::WebGl2FboEcologicalFluxFloat16 {
                            storage_usampler2d_units: 1,
                        },
                        bytes_per_element: 8,
                    }
                } else {
                    EmfSinkRouteDecision {
                        sink_mode: self,
                        vram_contract: EmfVramContract::WebGl2FboEcologicalFluxLogRgba8 {
                            storage_usampler2d_units: 1,
                        },
                        bytes_per_element: 4,
                    }
                }
            }
            Self::OfflineScientificHyperspectralExport => {
                let bands = requested_hyperspectral_bands.clamp(8, 512);
                let passes = bands.div_ceil(4);
                let bpp = if caps.has_ext_color_buffer_float {
                    4
                } else {
                    2
                };
                EmfSinkRouteDecision {
                    sink_mode: self,
                    vram_contract: EmfVramContract::WebGl2MultiPassHyperspectralFbo {
                        band_count: bands,
                        passes_4lane: passes,
                    },
                    bytes_per_element: bands * bpp,
                }
            }
        }
    }

    pub fn populate_wesl_flags(self, flags: &mut BTreeMap<String, bool>, mobile_webgl2: bool) {
        flags.insert(
            "EMF_SINK_ECOLOGICAL_AGENTS".to_string(),
            self == Self::EcologicalBandIntegrals,
        );
        flags.insert(
            "EMF_SINK_HYPERSPECTRAL_EXPORT".to_string(),
            self == Self::OfflineScientificHyperspectralExport,
        );
        flags.insert("MOBILE_WEBGL2_PROFILE".to_string(), mobile_webgl2);
    }
}

#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct EmfEcologicalFlux16 {
    pub uv_par_nir_lwir_wm2: [f32; 4],
}

#[cfg(feature = "prism-validate")]
pub fn verify_emf_ecological_flux_layout() -> Result<VerifiedStructLayout, LayoutMismatchError> {
    verify_wgsl_struct_layout(
        super::WESL_CONTAINERS_SRC,
        "EmfEcologicalFlux16",
        size_of::<EmfEcologicalFlux16>(),
        align_of::<EmfEcologicalFlux16>(),
        &[(
            "uv_par_nir_lwir_wm2",
            offset_of!(EmfEcologicalFlux16, uv_par_nir_lwir_wm2),
        )],
    )
}

fn wyman_cmf_xyz(lambda_nm: f32) -> [f32; 3] {
    let x1 = 1.056 * (-0.5 * ((lambda_nm - 599.8) / 43.2).powi(2)).exp();
    let x2 = 0.362 * (-0.5 * ((lambda_nm - 442.0) / 32.0).powi(2)).exp();
    let x3 = -0.065 * (-0.5 * ((lambda_nm - 501.1) / 20.4).powi(2)).exp();
    let y1 = 0.821 * (-0.5 * ((lambda_nm - 568.8) / 46.9).powi(2)).exp();
    let y2 = 0.286 * (-0.5 * ((lambda_nm - 530.9) / 16.3).powi(2)).exp();
    let z1 = 1.217 * (-0.5 * ((lambda_nm - 437.0) / 11.8).powi(2)).exp();
    let z2 = 0.681 * (-0.5 * ((lambda_nm - 459.0) / 26.0).powi(2)).exp();
    [
        (x1 + x2 + x3).max(0.0),
        (y1 + y2).max(0.0),
        (z1 + z2).max(0.0),
    ]
}

pub fn eval_emf_surface_reflectance(surface: &EmfSurfaceSpectrum64, lambda_nm: f32) -> f32 {
    let u = ((lambda_nm - 380.0) * 0.0025).clamp(0.0, 1.0);
    let e0 = surface.e0_visible_basis;
    let f = u * (e0[0] * u + e0[1]) + e0[2];
    let r_vis = 0.5 + 0.5 * f / (1.0 + f * f).sqrt();

    let e1 = surface.e1_bio_optical;
    let smooth = |a: f32, b: f32, x: f32| -> f32 {
        let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let w_uv = 1.0 - smooth(360.0, 405.0, lambda_nm);
    let w_nir = smooth(710.0, 790.0, lambda_nm) * (1.0 - smooth(1100.0, 1380.0, lambda_nm));
    let w_swir = smooth(1180.0, 1450.0, lambda_nm) * (1.0 - smooth(2600.0, 4200.0, lambda_nm));
    let mut r = r_vis * (1.0 - w_uv) + e1[0] * w_uv;
    r = r * (1.0 - w_nir) + e1[1] * w_nir;
    r = r * (1.0 - w_swir) + e1[2] * w_swir;
    r.clamp(0.002, 0.998)
}

pub fn integrate_surface_xyz_under_spd(
    surface: &EmfSurfaceSpectrum64,
    illuminant_fn: impl Fn(f32) -> f32,
) -> [f32; 3] {
    let mut acc = [0.0f32; 3];
    let mut white = [0.0f32; 3];
    for step in 0..80 {
        let wl = 382.5 + (step as f32) * 5.0;
        let ill = illuminant_fn(wl);
        let refl = eval_emf_surface_reflectance(surface, wl);
        let cmf = wyman_cmf_xyz(wl);
        for c in 0..3 {
            acc[c] += refl * ill * cmf[c];
            white[c] += ill * cmf[c];
        }
    }
    [
        0.95047 * acc[0] / white[0].max(1.0e-6),
        1.00000 * acc[1] / white[1].max(1.0e-6),
        1.08883 * acc[2] / white[2].max(1.0e-6),
    ]
}

pub fn build_metameric_eucalyptus_and_iron_soil_pair(
) -> (EmfSurfaceSpectrum64, EmfSurfaceSpectrum64) {
    // Dry Eucalyptus leaf litter: concave olive-tan peak near 585nm (7.6% blue, 23% olive, 52% NIR lignin/cellulose red-edge)
    let eucalyptus_litter = EmfSurfaceSpectrum64 {
        e0_visible_basis: [-3.8, 3.9, -2.05, 0.08],
        e1_bio_optical: [
            0.04,
            0.52,
            0.28,
            EmfSurfaceSpectrum64::pack_lwir_emissivity_dt(0.95, 1.5),
        ],
        e2_polarimetric_rf: [0.08, 0.0, 0.0, 0.25],
        schema134_provenance: [EMF_BAND_ALL_BIOPHYSICAL, 1, 0, 0],
    };

    // Calibrate iron-oxide soil (convex c0 > 0: 515nm green dip + steep >610nm ferric red rise & low 0.19 NIR) to match noon XYZ
    let noon = |wl: f32| -> f32 {
        let x: f32 = 1.438777e7 / (wl * 5778.0);
        let xref: f32 = 1.438777e7 / (555.0 * 5778.0);
        ((555.0 / wl).powi(5)) * ((xref.exp() - 1.0) / (x.exp() - 1.0))
    };
    let target_xyz = integrate_surface_xyz_under_spd(&eucalyptus_litter, noon);

    let mut best_soil = EmfSurfaceSpectrum64::default();
    let mut best_err = f32::MAX;
    for i_c0 in 0..18 {
        let c0 = 1.0 + (i_c0 as f32) * 0.7;
        for i_c1 in 0..50 {
            let c1 = -12.0 + (i_c1 as f32) * 0.40;
            for i_c2 in 0..50 {
                let c2 = -3.4 + (i_c2 as f32) * 0.08;
                let cand = EmfSurfaceSpectrum64 {
                    e0_visible_basis: [c0, c1, c2, 0.0],
                    e1_bio_optical: [
                        0.18,
                        0.19,
                        0.34,
                        EmfSurfaceSpectrum64::pack_lwir_emissivity_dt(0.92, 6.5),
                    ],
                    e2_polarimetric_rf: [0.14, 0.0, 0.0, 0.85],
                    schema134_provenance: [EMF_BAND_ALL_BIOPHYSICAL, 0, 0, 0],
                };
                let xyz = integrate_surface_xyz_under_spd(&cand, noon);
                let err = (xyz[0] - target_xyz[0]).powi(2)
                    + (xyz[1] - target_xyz[1]).powi(2)
                    + (xyz[2] - target_xyz[2]).powi(2);
                if err < best_err {
                    best_err = err;
                    best_soil = cand;
                }
            }
        }
    }
    (eucalyptus_litter, best_soil)
}
