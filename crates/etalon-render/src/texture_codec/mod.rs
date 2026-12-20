//! Zero-heap texture codec, KTX2 container inspection, CPU mip reduction, streaming planners,
//! cross-ISA SIMD block encoders, Prism compute shaders, and `EmfObserverStandpoint` projection.
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

pub mod block_encode_simd;
pub mod cpu_mips;
pub mod emf_standpoint;
pub mod exr_half;
pub mod gpu_block_encode;
pub mod ktx2;
pub mod ktx2_rgba8;
pub mod stream_policy;
pub mod streaming_plan;
pub mod svt_pyramid;
pub mod svt_streamer;
pub mod transcode;

pub use block_encode_simd::{
    compressed_16b_byte_len, encode_bc3_block, encode_bc3_image_into, encode_bc4_channel_block,
    encode_bc5_block, encode_bc5_from_rgba8_into, encode_bc5_image_into,
    encode_eac_r11_channel_block, encode_eac_rg11_block, encode_eac_rg11_from_rg8_into,
    encode_eac_rg11_image_into, encode_etc2_rgba8_block, encode_etc2_rgba8_image_into, psnr_rgba8,
    psnr_u11_pairs, psnr_u8_channels, BlockEncodeError,
};
pub use cpu_mips::{
    downsample_alpha_mask_level_into, downsample_rgba8_level_into, CpuTextureMipError,
    CpuTextureMipSemantic,
};
pub use emf_standpoint::{
    project_and_compress_standpoint_slice_into, project_emf_planes_to_rgba8_into,
    required_standpoint_output_bytes, validate_standpoint_epistemic_admission, BandValidityMask,
    DisplayGamut, EmfBandValidityMask, EmfEpistemicSourceClass, EmfObserverStandpoint,
    EmfSpectralPlaneAccumulator, EmfSurfacePlanesView, EpistemicBandViolation,
    StandpointCompressionTarget, StandpointProjectionError,
};
pub use exr_half::{
    decode_exr_half_rgba, encode_exr_half_rgba_scanline, encode_exr_half_rgba_tiled,
    exr_half_to_rgba8_srgb, f16_bits_to_f32, f32_to_f16_bits, ExrHalfError, ExrHalfImage,
    OPENEXR_MAGIC,
};
pub use gpu_block_encode::{
    GpuBlockEncodeFormat, GpuBlockEncodeParams, BC3_ENCODE_WGSL, BC5_ENCODE_WGSL,
    EAC_RG11_ENCODE_WGSL, ETC2_RGBA8_ENCODE_WGSL,
};
pub use ktx2::{
    select_hardware_compressed_format, HardwareCompressedUploadFormat, Ktx2ColorSpace,
    Ktx2Document, Ktx2Error, Ktx2Level, Ktx2Supercompression, Ktx2TranscodeSource, KTX2_IDENTIFIER,
};
pub use ktx2_rgba8::{
    decode_ktx2_rgba8_base_level, decode_ktx2_rgba8_base_level_with_scratch,
    inspect_ktx2_rgba8_base_level, inspect_ktx2_rgba8_base_level_with_compression, Rgba8Ktx2Error,
    Rgba8Ktx2Format, Rgba8Ktx2Image, VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM,
};
pub use stream_policy::{
    plan_texture_residency, plan_texture_residency_lifecycle, plan_texture_residency_partial,
    TextureStreamAction, TextureStreamActionKind, TextureStreamBudget, TextureStreamDemand,
    TextureStreamLifecycleAction, TextureStreamLifecycleActionKind, TextureStreamLifecyclePlan,
    TextureStreamPartialPlan, TextureStreamPlanError,
};
pub use streaming_plan::{
    decode_rgba8_ktx2_mip_into, reserve_texture_mip, rgba8_ktx2_mip_candidate, select_texture_mip,
    DecodedKtx2Mip, Ktx2MipCandidateError, Ktx2MipDecodeError, TextureMipBackendCost,
    TextureMipBudget, TextureMipCandidate, TextureMipSelection,
};
pub use svt_pyramid::{
    build_svt_ktx2_from_mips, build_svt_ktx2_from_rgba8, parse_svt_ktx2_spec,
    plan_uastc_transcode_target, slice_svt_ktx2_global_tile_with_gutter_rgba8,
    slice_svt_ktx2_tile_rgba8, slice_svt_ktx2_tile_with_gutter_rgba8, SvtPyramidError,
    SvtPyramidSpec, SvtTargetFormat, SvtTileAddress, SVT_KVD_TILE_SIZE, SVT_KVD_UDIM_COLS,
    SVT_KVD_UDIM_ROWS, SVT_KVD_VIRTUAL_HEIGHT, SVT_KVD_VIRTUAL_WIDTH, SVT_MAX_VIRTUAL_DIM,
};
pub use svt_streamer::{
    decode_gpu_feedback_rgba16u, AnvilSvtTier, AnvilSvtTierBudget, SvtFeedbackRequest, SvtPageSlot,
    SvtPageTable, SvtPhysicalPageCache, SvtStreamTelemetry, SVT_TILE_GUTTER,
};
pub use transcode::{
    decode_astc_4x4_block, decode_bc1_block, decode_bc3_block, decode_bc4_channel_block,
    decode_bc5_block, decode_bc5_block_f32, decode_bc5_image_into, decode_bc7_block,
    decode_compressed_image_to_rgba8, decode_eac_r11_channel_block, decode_eac_rg11_block,
    decode_eac_rg11_image_into, decode_etc2_eac_rgba_block, transcode_ktx2_into,
    CompressedBlockFormat, TranscodeError, TranscodeTargetFormat, TranscodedTextureInfo,
};
