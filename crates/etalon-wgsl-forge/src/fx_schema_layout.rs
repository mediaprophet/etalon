// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0

use core::mem::{align_of, offset_of, size_of};

#[cfg(feature = "prism-validate")]
use crate::layout_verifier::{
    verify_wgsl_struct_layout, LayoutMismatchError, VerifiedStructLayout,
};

pub const MAT6_SLAB_WGSL_SOURCE: &str = r#"
struct Mat6SlabWgsl {
    matter_id: u32,
    slab_kind_and_flags: u32,
    thickness_um: f32,
    ior: f32,
    roughness: f32,
    coverage: f32,
    base_tint_r: f32,
    base_tint_g: f32,
    base_tint_b: f32,
    emissive_role_and_unit: u32,
    emission_value: f32,
    anisotropy: f32,
    scattering_albedo: f32,
    detail_scale_m: f32,
    reserved0: u32,
    reserved1: u32,
};
"#;

pub const FX_EMISSIVE_PARAMS_WGSL_SOURCE: &str = r#"
struct FxEmissiveParamsWgsl {
    emission_rgb: vec3<f32>,
    emission_value: f32,
    role_and_unit: u32,
    flags: u32,
    color_temp_k: f32,
    falloff_radius_m: f32,
};
"#;

#[repr(C, align(4))]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Mat6SlabWgsl {
    pub matter_id: u32,
    pub slab_kind_and_flags: u32,
    pub thickness_um: f32,
    pub ior: f32,
    pub roughness: f32,
    pub coverage: f32,
    pub base_tint_r: f32,
    pub base_tint_g: f32,
    pub base_tint_b: f32,
    pub emissive_role_and_unit: u32,
    pub emission_value: f32,
    pub anisotropy: f32,
    pub scattering_albedo: f32,
    pub detail_scale_m: f32,
    pub reserved0: u32,
    pub reserved1: u32,
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FxEmissiveParamsWgsl {
    pub emission_rgb: [f32; 3],
    pub emission_value: f32,
    pub role_and_unit: u32,
    pub flags: u32,
    pub color_temp_k: f32,
    pub falloff_radius_m: f32,
}

const _: () = assert!(size_of::<Mat6SlabWgsl>() == 64);
const _: () = assert!(align_of::<Mat6SlabWgsl>() == 4);
const _: () = assert!(size_of::<FxEmissiveParamsWgsl>() == 32);
const _: () = assert!(align_of::<FxEmissiveParamsWgsl>() == 16);

#[cfg(feature = "prism-validate")]
pub fn verify_mat6_slab_wgsl_layout() -> Result<VerifiedStructLayout, LayoutMismatchError> {
    verify_wgsl_struct_layout(
        MAT6_SLAB_WGSL_SOURCE,
        "Mat6SlabWgsl",
        size_of::<Mat6SlabWgsl>(),
        align_of::<Mat6SlabWgsl>(),
        &[
            ("matter_id", offset_of!(Mat6SlabWgsl, matter_id)),
            (
                "slab_kind_and_flags",
                offset_of!(Mat6SlabWgsl, slab_kind_and_flags),
            ),
            ("thickness_um", offset_of!(Mat6SlabWgsl, thickness_um)),
            ("ior", offset_of!(Mat6SlabWgsl, ior)),
            ("roughness", offset_of!(Mat6SlabWgsl, roughness)),
            ("coverage", offset_of!(Mat6SlabWgsl, coverage)),
            ("base_tint_r", offset_of!(Mat6SlabWgsl, base_tint_r)),
            ("base_tint_g", offset_of!(Mat6SlabWgsl, base_tint_g)),
            ("base_tint_b", offset_of!(Mat6SlabWgsl, base_tint_b)),
            (
                "emissive_role_and_unit",
                offset_of!(Mat6SlabWgsl, emissive_role_and_unit),
            ),
            ("emission_value", offset_of!(Mat6SlabWgsl, emission_value)),
            ("anisotropy", offset_of!(Mat6SlabWgsl, anisotropy)),
            (
                "scattering_albedo",
                offset_of!(Mat6SlabWgsl, scattering_albedo),
            ),
            ("detail_scale_m", offset_of!(Mat6SlabWgsl, detail_scale_m)),
            ("reserved0", offset_of!(Mat6SlabWgsl, reserved0)),
            ("reserved1", offset_of!(Mat6SlabWgsl, reserved1)),
        ],
    )
}

#[cfg(feature = "prism-validate")]
pub fn verify_fx_emissive_params_wgsl_layout() -> Result<VerifiedStructLayout, LayoutMismatchError>
{
    verify_wgsl_struct_layout(
        FX_EMISSIVE_PARAMS_WGSL_SOURCE,
        "FxEmissiveParamsWgsl",
        size_of::<FxEmissiveParamsWgsl>(),
        align_of::<FxEmissiveParamsWgsl>(),
        &[
            (
                "emission_rgb",
                offset_of!(FxEmissiveParamsWgsl, emission_rgb),
            ),
            (
                "emission_value",
                offset_of!(FxEmissiveParamsWgsl, emission_value),
            ),
            (
                "role_and_unit",
                offset_of!(FxEmissiveParamsWgsl, role_and_unit),
            ),
            ("flags", offset_of!(FxEmissiveParamsWgsl, flags)),
            (
                "color_temp_k",
                offset_of!(FxEmissiveParamsWgsl, color_temp_k),
            ),
            (
                "falloff_radius_m",
                offset_of!(FxEmissiveParamsWgsl, falloff_radius_m),
            ),
        ],
    )
}

#[cfg(all(test, feature = "prism-validate"))]
mod tests {
    use super::*;

    #[test]
    fn mat6_slab_wgsl_matches_64b_contract() {
        let verified = verify_mat6_slab_wgsl_layout().expect("Mat6SlabWgsl layout must match");
        assert_eq!(verified.size, 64);
        assert_eq!(verified.align, 4);
        assert_eq!(verified.fields.len(), 16);
        assert_eq!(verified.fields[0].offset, 0);
        assert_eq!(verified.fields[1].offset, 4);
        assert_eq!(verified.fields[6].offset, 24);
        assert_eq!(verified.fields[9].offset, 36);
        assert_eq!(verified.fields[13].offset, 52);
        assert_eq!(verified.fields[14].offset, 56);
        assert_eq!(verified.fields[15].offset, 60);
    }

    #[test]
    fn fx_emissive_params_wgsl_matches_32b_contract() {
        let verified = verify_fx_emissive_params_wgsl_layout()
            .expect("FxEmissiveParamsWgsl layout must match");
        assert_eq!(verified.size, 32);
        assert_eq!(verified.align, 16);
        assert_eq!(verified.fields[0].offset, 0);
        assert_eq!(verified.fields[1].offset, 12);
        assert_eq!(verified.fields[2].offset, 16);
        assert_eq!(verified.fields[3].offset, 20);
        assert_eq!(verified.fields[4].offset, 24);
        assert_eq!(verified.fields[5].offset, 28);
    }
}
