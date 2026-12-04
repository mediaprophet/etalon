//! Platform-agnostic spatial math, PGA motors, camera projection, physics primitives, and scene graph.

pub mod camera;
pub mod camera_controllers;
pub mod pga;
pub mod physics;
pub mod scene_graph;
pub mod simd;
pub mod telemetry;

pub use simd::{
    invert_affine_3x4, invert_rigid_orthonormal, mul_affine_3x4, simd_cross3, simd_dot4,
    simd_eval_4lane_horner, simd_eval_horner_slice, simd_mat4_mul, simd_mat4_transform_vec4,
    simd_max4, simd_min4, simd_quat_mul, simd_rgba_pack_u8x4, simd_rgba_pack_u8x4_soa, SimdF32x4,
    SimdU32x4,
};
