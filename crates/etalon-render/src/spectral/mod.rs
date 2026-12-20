//! Spectral colour, continuous EMF basis, metamer fibre, gamut mapping, LUT inversion, and deferred resolve.

pub mod basis;
pub mod blend;
pub mod colour_kernel;
pub mod deferred_resolve;
pub mod gamut;
#[cfg(test)]
pub mod harness;
pub mod kernel;
pub mod lut;
pub mod matter64_emf;
pub mod metamer;
pub mod oracle;
pub mod sigma;

pub use crate::emf::{
    validate_standpoint_epistemic_admission, EmfBandValidityMask, EmfEpistemicSourceClass,
    EpistemicBandViolation,
};
pub use basis::*;
pub use blend::*;
pub use colour_kernel::*;
pub use deferred_resolve::{
    evaluate_cmf_xyz, evaluate_deferred_resolve_pixel, generate_hero_wavelengths,
    DeferredCameraParams, GBufferPixel, ResolvedLight, DEFERRED_RESOLVE_WGSL,
};
pub use gamut::*;
pub use kernel::*;
pub use lut::*;
pub use matter64_emf::*;
pub use metamer::*;
pub use oracle::*;
pub use sigma::{sigma_to_cie_xyz, sigma_to_linear_rgb};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spectral_reexports_unified_wyman_cmf_and_epistemic_guard() {
        let cmf_scalar = evaluate_cie1931_wyman_xyz(550.0);
        let cmf_vec4 = evaluate_wyman_cmf([550.0, 550.0, 550.0, 550.0]);
        let (dx, dy, dz) = evaluate_cmf_xyz([550.0, 550.0, 550.0, 550.0]);
        assert!((cmf_scalar[0] - cmf_vec4.x[0]).abs() < 1e-6);
        assert!((cmf_scalar[1] - cmf_vec4.y[0]).abs() < 1e-6);
        assert!((cmf_scalar[2] - cmf_vec4.z[0]).abs() < 1e-6);
        assert!((cmf_scalar[0] - dx[0]).abs() < 1e-6);
        assert!((cmf_scalar[1] - dy[0]).abs() < 1e-6);
        assert!((cmf_scalar[2] - dz[0]).abs() < 1e-6);
        assert!(DEFERRED_RESOLVE_WGSL.contains(CIE1931_WYMAN_WGSL));

        assert_eq!(
            validate_standpoint_epistemic_admission(
                EmfEpistemicSourceClass::InferredMetamericVisibleOnly,
                EmfBandValidityMask::VIS_ONLY,
                EmfBandValidityMask::PAR_VISIBLE,
            ),
            Ok(())
        );
        assert!(validate_standpoint_epistemic_admission(
            EmfEpistemicSourceClass::InferredMetamericVisibleOnly,
            EmfBandValidityMask::VIS_ONLY,
            EmfBandValidityMask::NDVI,
        )
        .is_err());
    }
}
