//! Cross-ISA `HotZeroHeap` 16-byte-aligned SIMD spatial math and batch packing kernels.
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

#![allow(unsafe_code)]

use bytemuck::{Pod, Zeroable};
use core::ops::{Add, Mul, Neg, Sub};

/// 16-byte-aligned 4-lane single-precision vector (`HotZeroHeap`, zero allocation).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SimdF32x4(pub [f32; 4]);

/// 16-byte-aligned 4-lane 32-bit unsigned integer vector (`HotZeroHeap`, zero allocation).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct SimdU32x4(pub [u32; 4]);

const _: () = {
    assert!(core::mem::size_of::<SimdF32x4>() == 16);
    assert!(core::mem::align_of::<SimdF32x4>() == 16);
    assert!(core::mem::size_of::<SimdU32x4>() == 16);
    assert!(core::mem::align_of::<SimdU32x4>() == 16);
};

#[cfg(target_arch = "x86_64")]
#[inline]
const fn shuffle4(l0: i32, l1: i32, l2: i32, l3: i32) -> i32 {
    (l0 & 3) | ((l1 & 3) << 2) | ((l2 & 3) << 4) | ((l3 & 3) << 6)
}

impl SimdF32x4 {
    pub const ZERO: Self = Self([0.0; 4]);
    pub const ONE: Self = Self([1.0; 4]);

    #[inline]
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self([x, y, z, w])
    }

    #[inline]
    pub const fn splat(v: f32) -> Self {
        Self([v, v, v, v])
    }

    #[inline]
    pub const fn from_array(lanes: [f32; 4]) -> Self {
        Self(lanes)
    }

    #[inline]
    pub const fn to_array(self) -> [f32; 4] {
        self.0
    }

    #[inline]
    pub const fn from_vec3(v: [f32; 3], w: f32) -> Self {
        Self([v[0], v[1], v[2], w])
    }

    #[inline]
    pub const fn to_vec3(self) -> [f32; 3] {
        [self.0[0], self.0[1], self.0[2]]
    }

    #[inline]
    pub fn splat_x(self) -> Self {
        Self::splat(self.0[0])
    }

    #[inline]
    pub fn splat_y(self) -> Self {
        Self::splat(self.0[1])
    }

    #[inline]
    pub fn splat_z(self) -> Self {
        Self::splat(self.0[2])
    }

    #[inline]
    pub fn splat_w(self) -> Self {
        Self::splat(self.0[3])
    }

    /// Lane-wise addition `self + rhs`.
    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            return unsafe { x86::sse2_add4(self, rhs) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return unsafe { neon::neon_add4(self, rhs) };
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return wasm::wasm_add4(self, rhs);
        }
        #[allow(unreachable_code)]
        scalar_add4(self, rhs)
    }

    /// Lane-wise subtraction `self - rhs`.
    #[inline]
    pub fn sub(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            return unsafe { x86::sse2_sub4(self, rhs) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return unsafe { neon::neon_sub4(self, rhs) };
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return wasm::wasm_sub4(self, rhs);
        }
        #[allow(unreachable_code)]
        scalar_sub4(self, rhs)
    }

    /// Lane-wise multiplication `self * rhs`.
    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            return unsafe { x86::sse2_mul4(self, rhs) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return unsafe { neon::neon_mul4(self, rhs) };
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return wasm::wasm_mul4(self, rhs);
        }
        #[allow(unreachable_code)]
        scalar_mul4(self, rhs)
    }

    /// Lane-wise fused multiply-add `self * b + c` (uses hardware FMA when detected).
    #[inline]
    pub fn mul_add(self, b: Self, c: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                return unsafe { x86::fma_mul_add4(self, b, c) };
            }
            return unsafe { x86::sse2_add4(x86::sse2_mul4(self, b), c) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return unsafe { neon::neon_mul_add4(self, b, c) };
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return wasm::wasm_add4(wasm::wasm_mul4(self, b), c);
        }
        #[allow(unreachable_code)]
        scalar_mul_add4(self, b, c)
    }

    /// Lane-wise absolute value `|self|`.
    #[inline]
    pub fn abs(self) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            return unsafe { x86::sse2_abs4(self) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return unsafe { neon::neon_abs4(self) };
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return wasm::wasm_abs4(self);
        }
        #[allow(unreachable_code)]
        scalar_abs4(self)
    }

    /// Lane-wise minimum.
    #[inline]
    pub fn min(self, rhs: Self) -> Self {
        simd_min4(self, rhs)
    }

    /// Lane-wise maximum.
    #[inline]
    pub fn max(self, rhs: Self) -> Self {
        simd_max4(self, rhs)
    }

    /// Lane-wise clamp into `[lo, hi]`.
    #[inline]
    pub fn clamp(self, lo: Self, hi: Self) -> Self {
        self.max(lo).min(hi)
    }

    /// 4-lane dot product.
    #[inline]
    pub fn dot(self, rhs: Self) -> f32 {
        simd_dot4(self, rhs)
    }

    /// 3-lane dot product over `[x, y, z]` ignoring lane 3.
    #[inline]
    pub fn dot3(self, rhs: Self) -> f32 {
        let a = Self([self.0[0], self.0[1], self.0[2], 0.0]);
        let b = Self([rhs.0[0], rhs.0[1], rhs.0[2], 0.0]);
        simd_dot4(a, b)
    }

    /// 3D cross product over `[x, y, z]`; lane 3 of the result is `0.0`.
    #[inline]
    pub fn cross3(self, rhs: Self) -> Self {
        Self::from_vec3(simd_cross3(self.to_vec3(), rhs.to_vec3()), 0.0)
    }

    /// Horizontal sum of all four lanes.
    #[inline]
    pub fn hadd(self) -> f32 {
        simd_dot4(self, Self::ONE)
    }

    /// Evaluates polynomial `coeffs[0] + coeffs[1]*x + ...` across all 4 lanes via Horner's method.
    #[inline]
    pub fn eval_horner(self, coeffs: &[f32]) -> Self {
        simd_eval_4lane_horner(self, coeffs)
    }

    /// Clamps `[0.0, 1.0]` RGBA lanes and packs into `[u8; 4]`.
    #[inline]
    pub fn pack_rgba_u8x4(self) -> [u8; 4] {
        simd_rgba_pack_u8x4(self)
    }
}

impl Add for SimdF32x4 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        SimdF32x4::add(self, rhs)
    }
}

impl Sub for SimdF32x4 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        SimdF32x4::sub(self, rhs)
    }
}

impl Mul for SimdF32x4 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        SimdF32x4::mul(self, rhs)
    }
}

impl Neg for SimdF32x4 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::ZERO.sub(self)
    }
}

impl From<[f32; 4]> for SimdF32x4 {
    #[inline]
    fn from(lanes: [f32; 4]) -> Self {
        Self(lanes)
    }
}

impl From<SimdF32x4> for [f32; 4] {
    #[inline]
    fn from(v: SimdF32x4) -> Self {
        v.0
    }
}

impl SimdU32x4 {
    pub const ZERO: Self = Self([0; 4]);

    #[inline]
    pub const fn new(a: u32, b: u32, c: u32, d: u32) -> Self {
        Self([a, b, c, d])
    }

    #[inline]
    pub const fn splat(v: u32) -> Self {
        Self([v, v, v, v])
    }

    #[inline]
    pub const fn from_array(lanes: [u32; 4]) -> Self {
        Self(lanes)
    }

    #[inline]
    pub const fn to_array(self) -> [u32; 4] {
        self.0
    }

    /// Wrapping lane-wise addition.
    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            return unsafe { x86::sse2_u32_add4(self, rhs) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return unsafe { neon::neon_u32_add4(self, rhs) };
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return wasm::wasm_u32_add4(self, rhs);
        }
        #[allow(unreachable_code)]
        Self([
            self.0[0].wrapping_add(rhs.0[0]),
            self.0[1].wrapping_add(rhs.0[1]),
            self.0[2].wrapping_add(rhs.0[2]),
            self.0[3].wrapping_add(rhs.0[3]),
        ])
    }

    /// Lane-wise bitwise AND.
    #[inline]
    pub fn bitand(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            return unsafe { x86::sse2_u32_and4(self, rhs) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return unsafe { neon::neon_u32_and4(self, rhs) };
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return wasm::wasm_u32_and4(self, rhs);
        }
        #[allow(unreachable_code)]
        Self([
            self.0[0] & rhs.0[0],
            self.0[1] & rhs.0[1],
            self.0[2] & rhs.0[2],
            self.0[3] & rhs.0[3],
        ])
    }

    /// Lane-wise bitwise OR.
    #[inline]
    pub fn bitor(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            return unsafe { x86::sse2_u32_or4(self, rhs) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return unsafe { neon::neon_u32_or4(self, rhs) };
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return wasm::wasm_u32_or4(self, rhs);
        }
        #[allow(unreachable_code)]
        Self([
            self.0[0] | rhs.0[0],
            self.0[1] | rhs.0[1],
            self.0[2] | rhs.0[2],
            self.0[3] | rhs.0[3],
        ])
    }

    /// Lane-wise bitwise XOR.
    #[inline]
    pub fn bitxor(self, rhs: Self) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            return unsafe { x86::sse2_u32_xor4(self, rhs) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return unsafe { neon::neon_u32_xor4(self, rhs) };
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return wasm::wasm_u32_xor4(self, rhs);
        }
        #[allow(unreachable_code)]
        Self([
            self.0[0] ^ rhs.0[0],
            self.0[1] ^ rhs.0[1],
            self.0[2] ^ rhs.0[2],
            self.0[3] ^ rhs.0[3],
        ])
    }

    /// Lane-wise logical shift left; shifts `>= 32` yield zero across all ISAs.
    #[inline]
    pub fn shl(self, shift: u32) -> Self {
        if shift >= 32 {
            return Self::ZERO;
        }
        #[cfg(target_arch = "x86_64")]
        {
            return unsafe { x86::sse2_u32_shl4(self, shift) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return unsafe { neon::neon_u32_shl4(self, shift) };
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return wasm::wasm_u32_shl4(self, shift);
        }
        #[allow(unreachable_code)]
        Self([
            self.0[0] << shift,
            self.0[1] << shift,
            self.0[2] << shift,
            self.0[3] << shift,
        ])
    }

    /// Lane-wise logical shift right; shifts `>= 32` yield zero across all ISAs.
    #[inline]
    pub fn shr(self, shift: u32) -> Self {
        if shift >= 32 {
            return Self::ZERO;
        }
        #[cfg(target_arch = "x86_64")]
        {
            return unsafe { x86::sse2_u32_shr4(self, shift) };
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return unsafe { neon::neon_u32_shr4(self, shift) };
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return wasm::wasm_u32_shr4(self, shift);
        }
        #[allow(unreachable_code)]
        Self([
            self.0[0] >> shift,
            self.0[1] >> shift,
            self.0[2] >> shift,
            self.0[3] >> shift,
        ])
    }

    /// Lane-wise unsigned minimum.
    #[inline]
    pub fn min(self, rhs: Self) -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return unsafe { neon::neon_u32_min4(self, rhs) };
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return wasm::wasm_u32_min4(self, rhs);
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                return unsafe { x86::sse41_u32_min4(self, rhs) };
            }
        }
        #[allow(unreachable_code)]
        Self([
            self.0[0].min(rhs.0[0]),
            self.0[1].min(rhs.0[1]),
            self.0[2].min(rhs.0[2]),
            self.0[3].min(rhs.0[3]),
        ])
    }

    /// Lane-wise unsigned maximum.
    #[inline]
    pub fn max(self, rhs: Self) -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return unsafe { neon::neon_u32_max4(self, rhs) };
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return wasm::wasm_u32_max4(self, rhs);
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("sse4.1") {
                return unsafe { x86::sse41_u32_max4(self, rhs) };
            }
        }
        #[allow(unreachable_code)]
        Self([
            self.0[0].max(rhs.0[0]),
            self.0[1].max(rhs.0[1]),
            self.0[2].max(rhs.0[2]),
            self.0[3].max(rhs.0[3]),
        ])
    }

    /// Packs clamped `[0..=255]` lanes `[r, g, b, a]` into RGBA little-endian `u32`.
    #[inline]
    pub fn pack_rgba_u8x4(self) -> u32 {
        let r = self.0[0].min(255);
        let g = self.0[1].min(255);
        let b = self.0[2].min(255);
        let a = self.0[3].min(255);
        r | (g << 8) | (b << 16) | (a << 24)
    }
}

impl From<[u32; 4]> for SimdU32x4 {
    #[inline]
    fn from(lanes: [u32; 4]) -> Self {
        Self(lanes)
    }
}

impl From<SimdU32x4> for [u32; 4] {
    #[inline]
    fn from(v: SimdU32x4) -> Self {
        v.0
    }
}

// ── Public safe HotZeroHeap SIMD operations ─────────────────────────────────

/// Lane-wise minimum of two `SimdF32x4` vectors.
#[inline]
pub fn simd_min4(a: SimdF32x4, b: SimdF32x4) -> SimdF32x4 {
    #[cfg(target_arch = "x86_64")]
    {
        return unsafe { x86::sse2_min4(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return unsafe { neon::neon_min4(a, b) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return wasm::wasm_min4(a, b);
    }
    #[allow(unreachable_code)]
    scalar_min4(a, b)
}

/// Lane-wise maximum of two `SimdF32x4` vectors.
#[inline]
pub fn simd_max4(a: SimdF32x4, b: SimdF32x4) -> SimdF32x4 {
    #[cfg(target_arch = "x86_64")]
    {
        return unsafe { x86::sse2_max4(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return unsafe { neon::neon_max4(a, b) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return wasm::wasm_max4(a, b);
    }
    #[allow(unreachable_code)]
    scalar_max4(a, b)
}

/// 4-lane dot product `a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w`.
#[inline]
pub fn simd_dot4(a: SimdF32x4, b: SimdF32x4) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        return unsafe { x86::sse2_dot4(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return unsafe { neon::neon_dot4(a, b) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return wasm::wasm_dot4(a, b);
    }
    #[allow(unreachable_code)]
    scalar_dot4(a, b)
}

/// Branchless 3D cross product `a × b`.
#[inline]
pub fn simd_cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    #[cfg(target_arch = "x86_64")]
    {
        return unsafe { x86::sse2_cross3(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return unsafe { neon::neon_cross3(a, b) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return wasm::wasm_cross3(a, b);
    }
    #[allow(unreachable_code)]
    scalar_cross3(a, b)
}

/// Hamilton product of two quaternions stored as `[w, x, y, z]`.
#[inline]
pub fn simd_quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        return unsafe { x86::sse2_quat_mul(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return unsafe { neon::neon_quat_mul(a, b) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return wasm::wasm_quat_mul(a, b);
    }
    #[allow(unreachable_code)]
    scalar_quat_mul(a, b)
}

/// Column-major matrix-vector product `m * v`.
#[inline]
pub fn simd_mat4_transform_vec4(m: [[f32; 4]; 4], v: [f32; 4]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return unsafe { x86::fma_mat4_transform_vec4(m, v) };
        }
        return unsafe { x86::sse2_mat4_transform_vec4(m, v) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return unsafe { neon::neon_mat4_transform_vec4(m, v) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return wasm::wasm_mat4_transform_vec4(m, v);
    }
    #[allow(unreachable_code)]
    scalar_mat4_transform_vec4(m, v)
}

/// Column-major 4x4 matrix product `a * b`.
#[inline]
pub fn simd_mat4_mul(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return unsafe { x86::avx2_fma_mat4_mul(a, b) };
        }
        return unsafe { x86::sse2_mat4_mul(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return unsafe { neon::neon_mat4_mul(a, b) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return wasm::wasm_mat4_mul(a, b);
    }
    #[allow(unreachable_code)]
    scalar_mat4_mul(a, b)
}

/// Evaluates `coeffs[0] + coeffs[1]*x + ...` for 4 lanes simultaneously via Horner's method.
#[inline]
pub fn simd_eval_4lane_horner(x: SimdF32x4, coeffs: &[f32]) -> SimdF32x4 {
    if coeffs.is_empty() {
        return SimdF32x4::ZERO;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return unsafe { x86::fma_eval_4lane_horner(x, coeffs) };
        }
        return unsafe { x86::sse2_eval_4lane_horner(x, coeffs) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return unsafe { neon::neon_eval_4lane_horner(x, coeffs) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return wasm::wasm_eval_4lane_horner(x, coeffs);
    }
    #[allow(unreachable_code)]
    scalar_eval_4lane_horner(x, coeffs)
}

/// Evaluates `coeffs[0] + coeffs[1]*x + ...` over a slice into `out` (zero heap allocation).
#[inline]
pub fn simd_eval_horner_slice(xs: &[f32], coeffs: &[f32], out: &mut [f32]) {
    let n = xs.len().min(out.len());
    if n == 0 {
        return;
    }
    if coeffs.is_empty() {
        out[..n].fill(0.0);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe { x86::avx2_fma_eval_horner_slice(xs, coeffs, out, n) };
            return;
        }
    }
    let mut i = 0usize;
    while i + 4 <= n {
        let vx = SimdF32x4([xs[i], xs[i + 1], xs[i + 2], xs[i + 3]]);
        let vy = simd_eval_4lane_horner(vx, coeffs);
        out[i] = vy.0[0];
        out[i + 1] = vy.0[1];
        out[i + 2] = vy.0[2];
        out[i + 3] = vy.0[3];
        i += 4;
    }
    while i < n {
        let x = xs[i];
        let mut acc = coeffs[coeffs.len() - 1];
        let mut k = coeffs.len() - 1;
        while k > 0 {
            k -= 1;
            acc = acc * x + coeffs[k];
        }
        out[i] = acc;
        i += 1;
    }
}

/// Clamps `[0.0, 1.0]` RGBA float lanes (`NaN` -> `0`) and packs into `[r, g, b, a]` bytes.
#[inline]
pub fn simd_rgba_pack_u8x4(rgba: SimdF32x4) -> [u8; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        return unsafe { x86::sse2_rgba_pack_u8x4(rgba) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return unsafe { neon::neon_rgba_pack_u8x4(rgba) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return wasm::wasm_rgba_pack_u8x4(rgba);
    }
    #[allow(unreachable_code)]
    scalar_rgba_pack_u8x4(rgba)
}

/// Packs 4 SoA pixels `(r, g, b, a)` into 4 packed little-endian `0xAABBGGRR` words.
#[inline]
pub fn simd_rgba_pack_u8x4_soa(
    r: SimdF32x4,
    g: SimdF32x4,
    b: SimdF32x4,
    a: SimdF32x4,
) -> SimdU32x4 {
    #[cfg(target_arch = "x86_64")]
    {
        return unsafe { x86::sse2_rgba_pack_u8x4_soa(r, g, b, a) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return unsafe { neon::neon_rgba_pack_u8x4_soa(r, g, b, a) };
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return wasm::wasm_rgba_pack_u8x4_soa(r, g, b, a);
    }
    #[allow(unreachable_code)]
    scalar_rgba_pack_u8x4_soa(r, g, b, a)
}

// ── Rigid & affine 3x4 fast paths (column-major `[[f32; 4]; 4]`) ───────────

/// Fast inverse of a column-major rigid orthonormal matrix `[R | t; 0 0 0 1]`.
///
/// Computes `[R^T | -R^T t; 0 0 0 1]` without 4x4 cofactor expansion.
#[inline]
pub fn invert_rigid_orthonormal(m: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let c0 = SimdF32x4([m[0][0], m[0][1], m[0][2], 0.0]);
    let c1 = SimdF32x4([m[1][0], m[1][1], m[1][2], 0.0]);
    let c2 = SimdF32x4([m[2][0], m[2][1], m[2][2], 0.0]);
    let t = SimdF32x4([m[3][0], m[3][1], m[3][2], 0.0]);

    let inv_t = [
        -simd_dot4(c0, t),
        -simd_dot4(c1, t),
        -simd_dot4(c2, t),
        1.0,
    ];

    [
        [m[0][0], m[1][0], m[2][0], 0.0],
        [m[0][1], m[1][1], m[2][1], 0.0],
        [m[0][2], m[1][2], m[2][2], 0.0],
        inv_t,
    ]
}

/// Fast inverse of a general column-major affine matrix `[A | t; 0 0 0 1]`.
///
/// Returns `None` if the upper-left 3x3 linear block is singular or non-finite.
#[inline]
pub fn invert_affine_3x4(m: [[f32; 4]; 4]) -> Option<[[f32; 4]; 4]> {
    let c0 = [m[0][0], m[0][1], m[0][2]];
    let c1 = [m[1][0], m[1][1], m[1][2]];
    let c2 = [m[2][0], m[2][1], m[2][2]];

    let r0 = simd_cross3(c1, c2);
    let r1 = simd_cross3(c2, c0);
    let r2 = simd_cross3(c0, c1);

    let det = simd_dot4(SimdF32x4::from_vec3(c0, 0.0), SimdF32x4::from_vec3(r0, 0.0));
    if !det.is_finite() || det.abs() <= 1e-18 {
        return None;
    }
    let inv_det = 1.0 / det;
    if !inv_det.is_finite() {
        return None;
    }

    let s = SimdF32x4::splat(inv_det);
    let ic0 = SimdF32x4([r0[0], r1[0], r2[0], 0.0]).mul(s);
    let ic1 = SimdF32x4([r0[1], r1[1], r2[1], 0.0]).mul(s);
    let ic2 = SimdF32x4([r0[2], r1[2], r2[2], 0.0]).mul(s);

    let mut it = ic0.mul(SimdF32x4::splat(m[3][0]));
    it = ic1.mul_add(SimdF32x4::splat(m[3][1]), it);
    it = -(ic2.mul_add(SimdF32x4::splat(m[3][2]), it));
    it.0[3] = 1.0;

    let out = [ic0.0, ic1.0, ic2.0, it.0];
    if out.iter().flatten().all(|v| v.is_finite()) {
        Some(out)
    } else {
        None
    }
}

/// Fast column-major product of two affine matrices `[A3 | ta; 0 0 0 1] * [B3 | tb; 0 0 0 1]`.
#[inline]
pub fn mul_affine_3x4(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let a0 = SimdF32x4([a[0][0], a[0][1], a[0][2], 0.0]);
    let a1 = SimdF32x4([a[1][0], a[1][1], a[1][2], 0.0]);
    let a2 = SimdF32x4([a[2][0], a[2][1], a[2][2], 0.0]);
    let a3 = SimdF32x4([a[3][0], a[3][1], a[3][2], 1.0]);

    let transform_dir = |col: [f32; 4]| -> [f32; 4] {
        let acc = a0.mul(SimdF32x4::splat(col[0]));
        let acc = a1.mul_add(SimdF32x4::splat(col[1]), acc);
        let mut out = a2.mul_add(SimdF32x4::splat(col[2]), acc);
        out.0[3] = 0.0;
        out.0
    };

    let t_acc = a0.mul_add(SimdF32x4::splat(b[3][0]), a3);
    let t_acc = a1.mul_add(SimdF32x4::splat(b[3][1]), t_acc);
    let mut t_out = a2.mul_add(SimdF32x4::splat(b[3][2]), t_acc);
    t_out.0[3] = 1.0;

    [
        transform_dir(b[0]),
        transform_dir(b[1]),
        transform_dir(b[2]),
        t_out.0,
    ]
}

// ── Deterministic non-contracted fp_precise scalar reference functions ───────

/// Deterministic non-contracted `fp_precise` lane-wise addition.
#[inline]
pub fn scalar_add4(a: SimdF32x4, b: SimdF32x4) -> SimdF32x4 {
    SimdF32x4([
        a.0[0] + b.0[0],
        a.0[1] + b.0[1],
        a.0[2] + b.0[2],
        a.0[3] + b.0[3],
    ])
}

/// Deterministic non-contracted `fp_precise` lane-wise subtraction.
#[inline]
pub fn scalar_sub4(a: SimdF32x4, b: SimdF32x4) -> SimdF32x4 {
    SimdF32x4([
        a.0[0] - b.0[0],
        a.0[1] - b.0[1],
        a.0[2] - b.0[2],
        a.0[3] - b.0[3],
    ])
}

/// Deterministic non-contracted `fp_precise` lane-wise multiplication.
#[inline]
pub fn scalar_mul4(a: SimdF32x4, b: SimdF32x4) -> SimdF32x4 {
    SimdF32x4([
        a.0[0] * b.0[0],
        a.0[1] * b.0[1],
        a.0[2] * b.0[2],
        a.0[3] * b.0[3],
    ])
}

/// Deterministic non-contracted `fp_precise` multiply-add `(a * b) + c`.
#[inline]
pub fn scalar_mul_add4(a: SimdF32x4, b: SimdF32x4, c: SimdF32x4) -> SimdF32x4 {
    SimdF32x4([
        (a.0[0] * b.0[0]) + c.0[0],
        (a.0[1] * b.0[1]) + c.0[1],
        (a.0[2] * b.0[2]) + c.0[2],
        (a.0[3] * b.0[3]) + c.0[3],
    ])
}

/// Deterministic `fp_precise` lane-wise absolute value.
#[inline]
pub fn scalar_abs4(a: SimdF32x4) -> SimdF32x4 {
    SimdF32x4([a.0[0].abs(), a.0[1].abs(), a.0[2].abs(), a.0[3].abs()])
}

/// Deterministic `fp_precise` lane-wise minimum.
#[inline]
pub fn scalar_min4(a: SimdF32x4, b: SimdF32x4) -> SimdF32x4 {
    SimdF32x4([
        if a.0[0] < b.0[0] { a.0[0] } else { b.0[0] },
        if a.0[1] < b.0[1] { a.0[1] } else { b.0[1] },
        if a.0[2] < b.0[2] { a.0[2] } else { b.0[2] },
        if a.0[3] < b.0[3] { a.0[3] } else { b.0[3] },
    ])
}

/// Deterministic `fp_precise` lane-wise maximum.
#[inline]
pub fn scalar_max4(a: SimdF32x4, b: SimdF32x4) -> SimdF32x4 {
    SimdF32x4([
        if a.0[0] > b.0[0] { a.0[0] } else { b.0[0] },
        if a.0[1] > b.0[1] { a.0[1] } else { b.0[1] },
        if a.0[2] > b.0[2] { a.0[2] } else { b.0[2] },
        if a.0[3] > b.0[3] { a.0[3] } else { b.0[3] },
    ])
}

/// Deterministic non-contracted `fp_precise` 4-lane dot product.
#[inline]
pub fn scalar_dot4(a: SimdF32x4, b: SimdF32x4) -> f32 {
    let p0 = a.0[0] * b.0[0];
    let p1 = a.0[1] * b.0[1];
    let p2 = a.0[2] * b.0[2];
    let p3 = a.0[3] * b.0[3];
    (p0 + p2) + (p1 + p3)
}

/// Deterministic non-contracted `fp_precise` 3D cross product.
#[inline]
pub fn scalar_cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        (a[1] * b[2]) - (a[2] * b[1]),
        (a[2] * b[0]) - (a[0] * b[2]),
        (a[0] * b[1]) - (a[1] * b[0]),
    ]
}

/// Deterministic non-contracted `fp_precise` quaternion product `[w, x, y, z]`.
#[inline]
pub fn scalar_quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        (((a[0] * b[0]) - (a[1] * b[1])) - (a[2] * b[2])) - (a[3] * b[3]),
        (((a[0] * b[1]) + (a[1] * b[0])) + (a[2] * b[3])) - (a[3] * b[2]),
        (((a[0] * b[2]) - (a[1] * b[3])) + (a[2] * b[0])) + (a[3] * b[1]),
        (((a[0] * b[3]) + (a[1] * b[2])) - (a[2] * b[1])) + (a[3] * b[0]),
    ]
}

/// Deterministic non-contracted `fp_precise` column-major `m * v`.
#[inline]
pub fn scalar_mat4_transform_vec4(m: [[f32; 4]; 4], v: [f32; 4]) -> [f32; 4] {
    [
        (((m[0][0] * v[0]) + (m[1][0] * v[1])) + (m[2][0] * v[2])) + (m[3][0] * v[3]),
        (((m[0][1] * v[0]) + (m[1][1] * v[1])) + (m[2][1] * v[2])) + (m[3][1] * v[3]),
        (((m[0][2] * v[0]) + (m[1][2] * v[1])) + (m[2][2] * v[2])) + (m[3][2] * v[3]),
        (((m[0][3] * v[0]) + (m[1][3] * v[1])) + (m[2][3] * v[2])) + (m[3][3] * v[3]),
    ]
}

/// Deterministic non-contracted `fp_precise` column-major `a * b`.
#[inline]
pub fn scalar_mat4_mul(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    [
        scalar_mat4_transform_vec4(a, b[0]),
        scalar_mat4_transform_vec4(a, b[1]),
        scalar_mat4_transform_vec4(a, b[2]),
        scalar_mat4_transform_vec4(a, b[3]),
    ]
}

/// Deterministic non-contracted `fp_precise` 4-lane Horner polynomial evaluator.
#[inline]
pub fn scalar_eval_4lane_horner(x: SimdF32x4, coeffs: &[f32]) -> SimdF32x4 {
    if coeffs.is_empty() {
        return SimdF32x4::ZERO;
    }
    let mut acc = SimdF32x4::splat(coeffs[coeffs.len() - 1]);
    let mut i = coeffs.len() - 1;
    while i > 0 {
        i -= 1;
        acc = scalar_mul_add4(acc, x, SimdF32x4::splat(coeffs[i]));
    }
    acc
}

/// Deterministic `fp_precise` RGBA float `[0.0, 1.0]` pack (`NaN` -> `0`).
#[inline]
pub fn scalar_rgba_pack_u8x4(rgba: SimdF32x4) -> [u8; 4] {
    let pack = |v: f32| -> u8 {
        if v.is_nan() {
            return 0;
        }
        let c = if v < 0.0 {
            0.0
        } else if v > 1.0 {
            1.0
        } else {
            v
        };
        ((c * 255.0) + 0.5) as u8
    };
    [
        pack(rgba.0[0]),
        pack(rgba.0[1]),
        pack(rgba.0[2]),
        pack(rgba.0[3]),
    ]
}

/// Deterministic `fp_precise` 4-pixel SoA RGBA pack into little-endian `u32` words.
#[inline]
pub fn scalar_rgba_pack_u8x4_soa(
    r: SimdF32x4,
    g: SimdF32x4,
    b: SimdF32x4,
    a: SimdF32x4,
) -> SimdU32x4 {
    let p0 = scalar_rgba_pack_u8x4(SimdF32x4([r.0[0], g.0[0], b.0[0], a.0[0]]));
    let p1 = scalar_rgba_pack_u8x4(SimdF32x4([r.0[1], g.0[1], b.0[1], a.0[1]]));
    let p2 = scalar_rgba_pack_u8x4(SimdF32x4([r.0[2], g.0[2], b.0[2], a.0[2]]));
    let p3 = scalar_rgba_pack_u8x4(SimdF32x4([r.0[3], g.0[3], b.0[3], a.0[3]]));
    SimdU32x4([
        u32::from_le_bytes(p0),
        u32::from_le_bytes(p1),
        u32::from_le_bytes(p2),
        u32::from_le_bytes(p3),
    ])
}

// ── x86_64 backend (SSE2 baseline + runtime AVX2/FMA/SSE4.1) ───────────────

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{shuffle4, SimdF32x4, SimdU32x4};
    use core::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse2_add4(a: SimdF32x4, b: SimdF32x4) -> SimdF32x4 {
        let mut out = SimdF32x4::ZERO;
        let va = _mm_load_ps(a.0.as_ptr());
        let vb = _mm_load_ps(b.0.as_ptr());
        _mm_store_ps(out.0.as_mut_ptr(), _mm_add_ps(va, vb));
        out
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse2_sub4(a: SimdF32x4, b: SimdF32x4) -> SimdF32x4 {
        let mut out = SimdF32x4::ZERO;
        let va = _mm_load_ps(a.0.as_ptr());
        let vb = _mm_load_ps(b.0.as_ptr());
        _mm_store_ps(out.0.as_mut_ptr(), _mm_sub_ps(va, vb));
        out
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse2_mul4(a: SimdF32x4, b: SimdF32x4) -> SimdF32x4 {
        let mut out = SimdF32x4::ZERO;
        let va = _mm_load_ps(a.0.as_ptr());
        let vb = _mm_load_ps(b.0.as_ptr());
        _mm_store_ps(out.0.as_mut_ptr(), _mm_mul_ps(va, vb));
        out
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn fma_mul_add4(a: SimdF32x4, b: SimdF32x4, c: SimdF32x4) -> SimdF32x4 {
        let mut out = SimdF32x4::ZERO;
        let va = _mm_load_ps(a.0.as_ptr());
        let vb = _mm_load_ps(b.0.as_ptr());
        let vc = _mm_load_ps(c.0.as_ptr());
        _mm_store_ps(out.0.as_mut_ptr(), _mm_fmadd_ps(va, vb, vc));
        out
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse2_abs4(a: SimdF32x4) -> SimdF32x4 {
        let mut out = SimdF32x4::ZERO;
        let va = _mm_load_ps(a.0.as_ptr());
        let mask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFF_FFFF_u32 as i32));
        _mm_store_ps(out.0.as_mut_ptr(), _mm_and_ps(va, mask));
        out
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse2_min4(a: SimdF32x4, b: SimdF32x4) -> SimdF32x4 {
        let mut out = SimdF32x4::ZERO;
        let va = _mm_load_ps(a.0.as_ptr());
        let vb = _mm_load_ps(b.0.as_ptr());
        _mm_store_ps(out.0.as_mut_ptr(), _mm_min_ps(va, vb));
        out
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse2_max4(a: SimdF32x4, b: SimdF32x4) -> SimdF32x4 {
        let mut out = SimdF32x4::ZERO;
        let va = _mm_load_ps(a.0.as_ptr());
        let vb = _mm_load_ps(b.0.as_ptr());
        _mm_store_ps(out.0.as_mut_ptr(), _mm_max_ps(va, vb));
        out
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse2_dot4(a: SimdF32x4, b: SimdF32x4) -> f32 {
        let va = _mm_load_ps(a.0.as_ptr());
        let vb = _mm_load_ps(b.0.as_ptr());
        let prod = _mm_mul_ps(va, vb);
        let shuf1 = _mm_shuffle_ps::<{ shuffle4(2, 3, 0, 1) }>(prod, prod);
        let sum1 = _mm_add_ps(prod, shuf1);
        let shuf2 = _mm_shuffle_ps::<{ shuffle4(1, 0, 3, 2) }>(sum1, sum1);
        let sum2 = _mm_add_ss(sum1, shuf2);
        _mm_cvtss_f32(sum2)
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse2_cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        let a_al = SimdF32x4([a[0], a[1], a[2], 0.0]);
        let b_al = SimdF32x4([b[0], b[1], b[2], 0.0]);
        let va = _mm_load_ps(a_al.0.as_ptr());
        let vb = _mm_load_ps(b_al.0.as_ptr());
        let a_yzx = _mm_shuffle_ps::<{ shuffle4(1, 2, 0, 3) }>(va, va);
        let b_yzx = _mm_shuffle_ps::<{ shuffle4(1, 2, 0, 3) }>(vb, vb);
        let a_zxy = _mm_shuffle_ps::<{ shuffle4(2, 0, 1, 3) }>(va, va);
        let b_zxy = _mm_shuffle_ps::<{ shuffle4(2, 0, 1, 3) }>(vb, vb);
        let res = _mm_sub_ps(_mm_mul_ps(a_yzx, b_zxy), _mm_mul_ps(a_zxy, b_yzx));
        let mut out = SimdF32x4::ZERO;
        _mm_store_ps(out.0.as_mut_ptr(), res);
        [out.0[0], out.0[1], out.0[2]]
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse2_quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        let a_al = SimdF32x4(a);
        let b_al = SimdF32x4(b);
        let va = _mm_load_ps(a_al.0.as_ptr());
        let vb = _mm_load_ps(b_al.0.as_ptr());

        let s1 = _mm_castsi128_ps(_mm_setr_epi32(
            0x8000_0000_u32 as i32,
            0,
            0x8000_0000_u32 as i32,
            0,
        ));
        let s2 = _mm_castsi128_ps(_mm_setr_epi32(
            0x8000_0000_u32 as i32,
            0,
            0,
            0x8000_0000_u32 as i32,
        ));
        let s3 = _mm_castsi128_ps(_mm_setr_epi32(
            0x8000_0000_u32 as i32,
            0x8000_0000_u32 as i32,
            0,
            0,
        ));

        let aw = _mm_shuffle_ps::<{ shuffle4(0, 0, 0, 0) }>(va, va);
        let ax = _mm_shuffle_ps::<{ shuffle4(1, 1, 1, 1) }>(va, va);
        let ay = _mm_shuffle_ps::<{ shuffle4(2, 2, 2, 2) }>(va, va);
        let az = _mm_shuffle_ps::<{ shuffle4(3, 3, 3, 3) }>(va, va);

        let b1 = _mm_xor_ps(_mm_shuffle_ps::<{ shuffle4(1, 0, 3, 2) }>(vb, vb), s1);
        let b2 = _mm_xor_ps(_mm_shuffle_ps::<{ shuffle4(2, 3, 0, 1) }>(vb, vb), s2);
        let b3 = _mm_xor_ps(_mm_shuffle_ps::<{ shuffle4(3, 2, 1, 0) }>(vb, vb), s3);

        let mut acc = _mm_mul_ps(aw, vb);
        acc = _mm_add_ps(acc, _mm_mul_ps(ax, b1));
        acc = _mm_add_ps(acc, _mm_mul_ps(ay, b2));
        acc = _mm_add_ps(acc, _mm_mul_ps(az, b3));

        let mut out = SimdF32x4::ZERO;
        _mm_store_ps(out.0.as_mut_ptr(), acc);
        out.0
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse2_mat4_transform_vec4(m: [[f32; 4]; 4], v: [f32; 4]) -> [f32; 4] {
        let c0 = _mm_loadu_ps(m[0].as_ptr());
        let c1 = _mm_loadu_ps(m[1].as_ptr());
        let c2 = _mm_loadu_ps(m[2].as_ptr());
        let c3 = _mm_loadu_ps(m[3].as_ptr());

        let v_al = SimdF32x4(v);
        let vv = _mm_load_ps(v_al.0.as_ptr());
        let v0 = _mm_shuffle_ps::<{ shuffle4(0, 0, 0, 0) }>(vv, vv);
        let v1 = _mm_shuffle_ps::<{ shuffle4(1, 1, 1, 1) }>(vv, vv);
        let v2 = _mm_shuffle_ps::<{ shuffle4(2, 2, 2, 2) }>(vv, vv);
        let v3 = _mm_shuffle_ps::<{ shuffle4(3, 3, 3, 3) }>(vv, vv);

        let mut acc = _mm_mul_ps(c0, v0);
        acc = _mm_add_ps(acc, _mm_mul_ps(c1, v1));
        acc = _mm_add_ps(acc, _mm_mul_ps(c2, v2));
        acc = _mm_add_ps(acc, _mm_mul_ps(c3, v3));

        let mut out = SimdF32x4::ZERO;
        _mm_store_ps(out.0.as_mut_ptr(), acc);
        out.0
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn fma_mat4_transform_vec4(m: [[f32; 4]; 4], v: [f32; 4]) -> [f32; 4] {
        let c0 = _mm_loadu_ps(m[0].as_ptr());
        let c1 = _mm_loadu_ps(m[1].as_ptr());
        let c2 = _mm_loadu_ps(m[2].as_ptr());
        let c3 = _mm_loadu_ps(m[3].as_ptr());

        let v_al = SimdF32x4(v);
        let vv = _mm_load_ps(v_al.0.as_ptr());
        let v0 = _mm_shuffle_ps::<{ shuffle4(0, 0, 0, 0) }>(vv, vv);
        let v1 = _mm_shuffle_ps::<{ shuffle4(1, 1, 1, 1) }>(vv, vv);
        let v2 = _mm_shuffle_ps::<{ shuffle4(2, 2, 2, 2) }>(vv, vv);
        let v3 = _mm_shuffle_ps::<{ shuffle4(3, 3, 3, 3) }>(vv, vv);

        let mut acc = _mm_mul_ps(c0, v0);
        acc = _mm_fmadd_ps(c1, v1, acc);
        acc = _mm_fmadd_ps(c2, v2, acc);
        acc = _mm_fmadd_ps(c3, v3, acc);

        let mut out = SimdF32x4::ZERO;
        _mm_store_ps(out.0.as_mut_ptr(), acc);
        out.0
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse2_mat4_mul(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
        let a0 = _mm_loadu_ps(a[0].as_ptr());
        let a1 = _mm_loadu_ps(a[1].as_ptr());
        let a2 = _mm_loadu_ps(a[2].as_ptr());
        let a3 = _mm_loadu_ps(a[3].as_ptr());

        let mut out = [[0.0_f32; 4]; 4];
        for col in 0..4 {
            let bc = _mm_loadu_ps(b[col].as_ptr());
            let b0 = _mm_shuffle_ps::<{ shuffle4(0, 0, 0, 0) }>(bc, bc);
            let b1 = _mm_shuffle_ps::<{ shuffle4(1, 1, 1, 1) }>(bc, bc);
            let b2 = _mm_shuffle_ps::<{ shuffle4(2, 2, 2, 2) }>(bc, bc);
            let b3 = _mm_shuffle_ps::<{ shuffle4(3, 3, 3, 3) }>(bc, bc);
            let mut acc = _mm_mul_ps(a0, b0);
            acc = _mm_add_ps(acc, _mm_mul_ps(a1, b1));
            acc = _mm_add_ps(acc, _mm_mul_ps(a2, b2));
            acc = _mm_add_ps(acc, _mm_mul_ps(a3, b3));
            _mm_storeu_ps(out[col].as_mut_ptr(), acc);
        }
        out
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn avx2_fma_mat4_mul(
        a: [[f32; 4]; 4],
        b: [[f32; 4]; 4],
    ) -> [[f32; 4]; 4] {
        let a0_128 = _mm_loadu_ps(a[0].as_ptr());
        let a1_128 = _mm_loadu_ps(a[1].as_ptr());
        let a2_128 = _mm_loadu_ps(a[2].as_ptr());
        let a3_128 = _mm_loadu_ps(a[3].as_ptr());

        let a0 = _mm256_set_m128(a0_128, a0_128);
        let a1 = _mm256_set_m128(a1_128, a1_128);
        let a2 = _mm256_set_m128(a2_128, a2_128);
        let a3 = _mm256_set_m128(a3_128, a3_128);

        let b01 = _mm256_loadu_ps(b[0].as_ptr());
        let b23 = _mm256_loadu_ps(b[2].as_ptr());

        let mut c01 = _mm256_mul_ps(a0, _mm256_permute_ps::<{ shuffle4(0, 0, 0, 0) }>(b01));
        c01 = _mm256_fmadd_ps(a1, _mm256_permute_ps::<{ shuffle4(1, 1, 1, 1) }>(b01), c01);
        c01 = _mm256_fmadd_ps(a2, _mm256_permute_ps::<{ shuffle4(2, 2, 2, 2) }>(b01), c01);
        c01 = _mm256_fmadd_ps(a3, _mm256_permute_ps::<{ shuffle4(3, 3, 3, 3) }>(b01), c01);

        let mut c23 = _mm256_mul_ps(a0, _mm256_permute_ps::<{ shuffle4(0, 0, 0, 0) }>(b23));
        c23 = _mm256_fmadd_ps(a1, _mm256_permute_ps::<{ shuffle4(1, 1, 1, 1) }>(b23), c23);
        c23 = _mm256_fmadd_ps(a2, _mm256_permute_ps::<{ shuffle4(2, 2, 2, 2) }>(b23), c23);
        c23 = _mm256_fmadd_ps(a3, _mm256_permute_ps::<{ shuffle4(3, 3, 3, 3) }>(b23), c23);

        let mut out = [[0.0_f32; 4]; 4];
        _mm256_storeu_ps(out[0].as_mut_ptr(), c01);
        _mm256_storeu_ps(out[2].as_mut_ptr(), c23);
        out
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse2_eval_4lane_horner(x: SimdF32x4, coeffs: &[f32]) -> SimdF32x4 {
        let vx = _mm_load_ps(x.0.as_ptr());
        let mut acc = _mm_set1_ps(coeffs[coeffs.len() - 1]);
        let mut i = coeffs.len() - 1;
        while i > 0 {
            i -= 1;
            acc = _mm_add_ps(_mm_mul_ps(acc, vx), _mm_set1_ps(coeffs[i]));
        }
        let mut out = SimdF32x4::ZERO;
        _mm_store_ps(out.0.as_mut_ptr(), acc);
        out
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn fma_eval_4lane_horner(x: SimdF32x4, coeffs: &[f32]) -> SimdF32x4 {
        let vx = _mm_load_ps(x.0.as_ptr());
        let mut acc = _mm_set1_ps(coeffs[coeffs.len() - 1]);
        let mut i = coeffs.len() - 1;
        while i > 0 {
            i -= 1;
            acc = _mm_fmadd_ps(acc, vx, _mm_set1_ps(coeffs[i]));
        }
        let mut out = SimdF32x4::ZERO;
        _mm_store_ps(out.0.as_mut_ptr(), acc);
        out
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn avx2_fma_eval_horner_slice(
        xs: &[f32],
        coeffs: &[f32],
        out: &mut [f32],
        n: usize,
    ) {
        let mut i = 0usize;
        while i + 8 <= n {
            let vx = _mm256_loadu_ps(xs.as_ptr().add(i));
            let mut acc = _mm256_set1_ps(coeffs[coeffs.len() - 1]);
            let mut k = coeffs.len() - 1;
            while k > 0 {
                k -= 1;
                acc = _mm256_fmadd_ps(acc, vx, _mm256_set1_ps(coeffs[k]));
            }
            _mm256_storeu_ps(out.as_mut_ptr().add(i), acc);
            i += 8;
        }
        while i + 4 <= n {
            let vx = _mm_loadu_ps(xs.as_ptr().add(i));
            let mut acc = _mm_set1_ps(coeffs[coeffs.len() - 1]);
            let mut k = coeffs.len() - 1;
            while k > 0 {
                k -= 1;
                acc = _mm_fmadd_ps(acc, vx, _mm_set1_ps(coeffs[k]));
            }
            _mm_storeu_ps(out.as_mut_ptr().add(i), acc);
            i += 4;
        }
        while i < n {
            let x = xs[i];
            let mut acc = coeffs[coeffs.len() - 1];
            let mut k = coeffs.len() - 1;
            while k > 0 {
                k -= 1;
                acc = acc * x + coeffs[k];
            }
            out[i] = acc;
            i += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    unsafe fn sse2_quantize_unorm8(v: __m128) -> __m128i {
        let zero = _mm_setzero_ps();
        let one = _mm_set1_ps(1.0);
        let scale = _mm_set1_ps(255.0);
        let half = _mm_set1_ps(0.5);
        let non_nan = _mm_cmpeq_ps(v, v);
        let clean = _mm_and_ps(v, non_nan);
        let clamped = _mm_min_ps(_mm_max_ps(clean, zero), one);
        let scaled = _mm_add_ps(_mm_mul_ps(clamped, scale), half);
        _mm_cvttps_epi32(scaled)
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse2_rgba_pack_u8x4(rgba: SimdF32x4) -> [u8; 4] {
        let v = _mm_load_ps(rgba.0.as_ptr());
        let ints = sse2_quantize_unorm8(v);
        let p16 = _mm_packs_epi32(ints, ints);
        let p8 = _mm_packus_epi16(p16, p16);
        (_mm_cvtsi128_si32(p8) as u32).to_le_bytes()
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse2_rgba_pack_u8x4_soa(
        r: SimdF32x4,
        g: SimdF32x4,
        b: SimdF32x4,
        a: SimdF32x4,
    ) -> SimdU32x4 {
        let ru = sse2_quantize_unorm8(_mm_load_ps(r.0.as_ptr()));
        let gu = sse2_quantize_unorm8(_mm_load_ps(g.0.as_ptr()));
        let bu = sse2_quantize_unorm8(_mm_load_ps(b.0.as_ptr()));
        let au = sse2_quantize_unorm8(_mm_load_ps(a.0.as_ptr()));
        let rg = _mm_or_si128(ru, _mm_slli_epi32::<8>(gu));
        let ba = _mm_or_si128(_mm_slli_epi32::<16>(bu), _mm_slli_epi32::<24>(au));
        let packed = _mm_or_si128(rg, ba);
        let mut out = SimdU32x4::ZERO;
        _mm_store_si128(out.0.as_mut_ptr().cast::<__m128i>(), packed);
        out
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse2_u32_add4(a: SimdU32x4, b: SimdU32x4) -> SimdU32x4 {
        let mut out = SimdU32x4::ZERO;
        let va = _mm_load_si128(a.0.as_ptr().cast::<__m128i>());
        let vb = _mm_load_si128(b.0.as_ptr().cast::<__m128i>());
        _mm_store_si128(
            out.0.as_mut_ptr().cast::<__m128i>(),
            _mm_add_epi32(va, vb),
        );
        out
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse2_u32_and4(a: SimdU32x4, b: SimdU32x4) -> SimdU32x4 {
        let mut out = SimdU32x4::ZERO;
        let va = _mm_load_si128(a.0.as_ptr().cast::<__m128i>());
        let vb = _mm_load_si128(b.0.as_ptr().cast::<__m128i>());
        _mm_store_si128(
            out.0.as_mut_ptr().cast::<__m128i>(),
            _mm_and_si128(va, vb),
        );
        out
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse2_u32_or4(a: SimdU32x4, b: SimdU32x4) -> SimdU32x4 {
        let mut out = SimdU32x4::ZERO;
        let va = _mm_load_si128(a.0.as_ptr().cast::<__m128i>());
        let vb = _mm_load_si128(b.0.as_ptr().cast::<__m128i>());
        _mm_store_si128(out.0.as_mut_ptr().cast::<__m128i>(), _mm_or_si128(va, vb));
        out
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse2_u32_xor4(a: SimdU32x4, b: SimdU32x4) -> SimdU32x4 {
        let mut out = SimdU32x4::ZERO;
        let va = _mm_load_si128(a.0.as_ptr().cast::<__m128i>());
        let vb = _mm_load_si128(b.0.as_ptr().cast::<__m128i>());
        _mm_store_si128(
            out.0.as_mut_ptr().cast::<__m128i>(),
            _mm_xor_si128(va, vb),
        );
        out
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse2_u32_shl4(a: SimdU32x4, shift: u32) -> SimdU32x4 {
        let mut out = SimdU32x4::ZERO;
        let va = _mm_load_si128(a.0.as_ptr().cast::<__m128i>());
        let cnt = _mm_cvtsi32_si128(shift as i32);
        _mm_store_si128(
            out.0.as_mut_ptr().cast::<__m128i>(),
            _mm_sll_epi32(va, cnt),
        );
        out
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    pub(super) unsafe fn sse2_u32_shr4(a: SimdU32x4, shift: u32) -> SimdU32x4 {
        let mut out = SimdU32x4::ZERO;
        let va = _mm_load_si128(a.0.as_ptr().cast::<__m128i>());
        let cnt = _mm_cvtsi32_si128(shift as i32);
        _mm_store_si128(
            out.0.as_mut_ptr().cast::<__m128i>(),
            _mm_srl_epi32(va, cnt),
        );
        out
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn sse41_u32_min4(a: SimdU32x4, b: SimdU32x4) -> SimdU32x4 {
        let mut out = SimdU32x4::ZERO;
        let va = _mm_load_si128(a.0.as_ptr().cast::<__m128i>());
        let vb = _mm_load_si128(b.0.as_ptr().cast::<__m128i>());
        _mm_store_si128(
            out.0.as_mut_ptr().cast::<__m128i>(),
            _mm_min_epu32(va, vb),
        );
        out
    }

    #[inline]
    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn sse41_u32_max4(a: SimdU32x4, b: SimdU32x4) -> SimdU32x4 {
        let mut out = SimdU32x4::ZERO;
        let va = _mm_load_si128(a.0.as_ptr().cast::<__m128i>());
        let vb = _mm_load_si128(b.0.as_ptr().cast::<__m128i>());
        _mm_store_si128(
            out.0.as_mut_ptr().cast::<__m128i>(),
            _mm_max_epu32(va, vb),
        );
        out
    }
}

// ── aarch64 NEON backend ────────────────────────────────────────────────────

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{SimdF32x4, SimdU32x4};
    use core::arch::aarch64::*;

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon_add4(a: SimdF32x4, b: SimdF32x4) -> SimdF32x4 {
        let mut out = SimdF32x4::ZERO;
        let va = vld1q_f32(a.0.as_ptr());
        let vb = vld1q_f32(b.0.as_ptr());
        vst1q_f32(out.0.as_mut_ptr(), vaddq_f32(va, vb));
        out
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon_sub4(a: SimdF32x4, b: SimdF32x4) -> SimdF32x4 {
        let mut out = SimdF32x4::ZERO;
        let va = vld1q_f32(a.0.as_ptr());
        let vb = vld1q_f32(b.0.as_ptr());
        vst1q_f32(out.0.as_mut_ptr(), vsubq_f32(va, vb));
        out
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon_mul4(a: SimdF32x4, b: SimdF32x4) -> SimdF32x4 {
        let mut out = SimdF32x4::ZERO;
        let va = vld1q_f32(a.0.as_ptr());
        let vb = vld1q_f32(b.0.as_ptr());
        vst1q_f32(out.0.as_mut_ptr(), vmulq_f32(va, vb));
        out
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon_mul_add4(a: SimdF32x4, b: SimdF32x4, c: SimdF32x4) -> SimdF32x4 {
        let mut out = SimdF32x4::ZERO;
        let va = vld1q_f32(a.0.as_ptr());
        let vb = vld1q_f32(b.0.as_ptr());
        let vc = vld1q_f32(c.0.as_ptr());
        vst1q_f32(out.0.as_mut_ptr(), vfmaq_f32(vc, va, vb));
        out
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon_abs4(a: SimdF32x4) -> SimdF32x4 {
        let mut out = SimdF32x4::ZERO;
        let va = vld1q_f32(a.0.as_ptr());
        vst1q_f32(out.0.as_mut_ptr(), vabsq_f32(va));
        out
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon_min4(a: SimdF32x4, b: SimdF32x4) -> SimdF32x4 {
        let mut out = SimdF32x4::ZERO;
        let va = vld1q_f32(a.0.as_ptr());
        let vb = vld1q_f32(b.0.as_ptr());
        vst1q_f32(out.0.as_mut_ptr(), vminq_f32(va, vb));
        out
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon_max4(a: SimdF32x4, b: SimdF32x4) -> SimdF32x4 {
        let mut out = SimdF32x4::ZERO;
        let va = vld1q_f32(a.0.as_ptr());
        let vb = vld1q_f32(b.0.as_ptr());
        vst1q_f32(out.0.as_mut_ptr(), vmaxq_f32(va, vb));
        out
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon_dot4(a: SimdF32x4, b: SimdF32x4) -> f32 {
        let va = vld1q_f32(a.0.as_ptr());
        let vb = vld1q_f32(b.0.as_ptr());
        vaddvq_f32(vmulq_f32(va, vb))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon_cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        let a_al = SimdF32x4([a[0], a[1], a[2], 0.0]);
        let b_al = SimdF32x4([b[0], b[1], b[2], 0.0]);
        let va = vld1q_f32(a_al.0.as_ptr());
        let vb = vld1q_f32(b_al.0.as_ptr());

        let a_yzx = vcombine_f32(
            vext_f32::<1>(vget_low_f32(va), vget_high_f32(va)),
            vget_low_f32(va),
        );
        let b_yzx = vcombine_f32(
            vext_f32::<1>(vget_low_f32(vb), vget_high_f32(vb)),
            vget_low_f32(vb),
        );
        let a_zxy = vextq_f32::<1>(a_yzx, a_yzx);
        let b_zxy = vextq_f32::<1>(b_yzx, b_yzx);

        let prod = vmulq_f32(a_yzx, b_zxy);
        let res = vmlsq_f32(prod, a_zxy, b_yzx);
        let mut out = SimdF32x4::ZERO;
        vst1q_f32(out.0.as_mut_ptr(), res);
        [out.0[0], out.0[1], out.0[2]]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon_quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        const S1: SimdU32x4 = SimdU32x4([0x8000_0000, 0, 0x8000_0000, 0]);
        const S2: SimdU32x4 = SimdU32x4([0x8000_0000, 0, 0, 0x8000_0000]);
        const S3: SimdU32x4 = SimdU32x4([0x8000_0000, 0x8000_0000, 0, 0]);

        let a_al = SimdF32x4(a);
        let b_al = SimdF32x4(b);
        let va = vld1q_f32(a_al.0.as_ptr());
        let vb = vld1q_f32(b_al.0.as_ptr());

        let b_2301 = vextq_f32::<2>(vb, vb);
        let b_1032 = vrev64q_f32(vb);
        let b_3210 = vrev64q_f32(b_2301);

        let b1 = vreinterpretq_f32_u32(veorq_u32(
            vreinterpretq_u32_f32(b_1032),
            vld1q_u32(S1.0.as_ptr()),
        ));
        let b2 = vreinterpretq_f32_u32(veorq_u32(
            vreinterpretq_u32_f32(b_2301),
            vld1q_u32(S2.0.as_ptr()),
        ));
        let b3 = vreinterpretq_f32_u32(veorq_u32(
            vreinterpretq_u32_f32(b_3210),
            vld1q_u32(S3.0.as_ptr()),
        ));

        let mut acc = vmulq_laneq_f32::<0>(vb, va);
        acc = vfmaq_laneq_f32::<1>(acc, b1, va);
        acc = vfmaq_laneq_f32::<2>(acc, b2, va);
        acc = vfmaq_laneq_f32::<3>(acc, b3, va);

        let mut out = SimdF32x4::ZERO;
        vst1q_f32(out.0.as_mut_ptr(), acc);
        out.0
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon_mat4_transform_vec4(m: [[f32; 4]; 4], v: [f32; 4]) -> [f32; 4] {
        let c0 = vld1q_f32(m[0].as_ptr());
        let c1 = vld1q_f32(m[1].as_ptr());
        let c2 = vld1q_f32(m[2].as_ptr());
        let c3 = vld1q_f32(m[3].as_ptr());
        let v_al = SimdF32x4(v);
        let vv = vld1q_f32(v_al.0.as_ptr());

        let mut acc = vmulq_laneq_f32::<0>(c0, vv);
        acc = vfmaq_laneq_f32::<1>(acc, c1, vv);
        acc = vfmaq_laneq_f32::<2>(acc, c2, vv);
        acc = vfmaq_laneq_f32::<3>(acc, c3, vv);

        let mut out = SimdF32x4::ZERO;
        vst1q_f32(out.0.as_mut_ptr(), acc);
        out.0
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon_mat4_mul(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
        let a0 = vld1q_f32(a[0].as_ptr());
        let a1 = vld1q_f32(a[1].as_ptr());
        let a2 = vld1q_f32(a[2].as_ptr());
        let a3 = vld1q_f32(a[3].as_ptr());

        let mut out = [[0.0_f32; 4]; 4];
        for col in 0..4 {
            let bc = vld1q_f32(b[col].as_ptr());
            let mut acc = vmulq_laneq_f32::<0>(a0, bc);
            acc = vfmaq_laneq_f32::<1>(acc, a1, bc);
            acc = vfmaq_laneq_f32::<2>(acc, a2, bc);
            acc = vfmaq_laneq_f32::<3>(acc, a3, bc);
            vst1q_f32(out[col].as_mut_ptr(), acc);
        }
        out
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon_eval_4lane_horner(x: SimdF32x4, coeffs: &[f32]) -> SimdF32x4 {
        let vx = vld1q_f32(x.0.as_ptr());
        let mut acc = vdupq_n_f32(coeffs[coeffs.len() - 1]);
        let mut i = coeffs.len() - 1;
        while i > 0 {
            i -= 1;
            acc = vfmaq_f32(vdupq_n_f32(coeffs[i]), acc, vx);
        }
        let mut out = SimdF32x4::ZERO;
        vst1q_f32(out.0.as_mut_ptr(), acc);
        out
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn neon_quantize_unorm8(v: float32x4_t) -> uint32x4_t {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let scale = vdupq_n_f32(255.0);
        let half = vdupq_n_f32(0.5);
        let non_nan = vceqq_f32(v, v);
        let clean = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(v), non_nan));
        let clamped = vminq_f32(vmaxq_f32(clean, zero), one);
        let scaled = vfmaq_f32(half, clamped, scale);
        vcvtq_u32_f32(scaled)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon_rgba_pack_u8x4(rgba: SimdF32x4) -> [u8; 4] {
        let v = vld1q_f32(rgba.0.as_ptr());
        let ints = neon_quantize_unorm8(v);
        let n16 = vqmovn_u32(ints);
        let n8 = vqmovn_u16(vcombine_u16(n16, n16));
        let mut bytes = [0_u8; 8];
        vst1_u8(bytes.as_mut_ptr(), n8);
        [bytes[0], bytes[1], bytes[2], bytes[3]]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon_rgba_pack_u8x4_soa(
        r: SimdF32x4,
        g: SimdF32x4,
        b: SimdF32x4,
        a: SimdF32x4,
    ) -> SimdU32x4 {
        let ru = neon_quantize_unorm8(vld1q_f32(r.0.as_ptr()));
        let gu = neon_quantize_unorm8(vld1q_f32(g.0.as_ptr()));
        let bu = neon_quantize_unorm8(vld1q_f32(b.0.as_ptr()));
        let au = neon_quantize_unorm8(vld1q_f32(a.0.as_ptr()));
        let rg = vorrq_u32(ru, vshlq_n_u32::<8>(gu));
        let ba = vorrq_u32(vshlq_n_u32::<16>(bu), vshlq_n_u32::<24>(au));
        let packed = vorrq_u32(rg, ba);
        let mut out = SimdU32x4::ZERO;
        vst1q_u32(out.0.as_mut_ptr(), packed);
        out
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon_u32_add4(a: SimdU32x4, b: SimdU32x4) -> SimdU32x4 {
        let mut out = SimdU32x4::ZERO;
        let va = vld1q_u32(a.0.as_ptr());
        let vb = vld1q_u32(b.0.as_ptr());
        vst1q_u32(out.0.as_mut_ptr(), vaddq_u32(va, vb));
        out
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon_u32_and4(a: SimdU32x4, b: SimdU32x4) -> SimdU32x4 {
        let mut out = SimdU32x4::ZERO;
        let va = vld1q_u32(a.0.as_ptr());
        let vb = vld1q_u32(b.0.as_ptr());
        vst1q_u32(out.0.as_mut_ptr(), vandq_u32(va, vb));
        out
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon_u32_or4(a: SimdU32x4, b: SimdU32x4) -> SimdU32x4 {
        let mut out = SimdU32x4::ZERO;
        let va = vld1q_u32(a.0.as_ptr());
        let vb = vld1q_u32(b.0.as_ptr());
        vst1q_u32(out.0.as_mut_ptr(), vorrq_u32(va, vb));
        out
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon_u32_xor4(a: SimdU32x4, b: SimdU32x4) -> SimdU32x4 {
        let mut out = SimdU32x4::ZERO;
        let va = vld1q_u32(a.0.as_ptr());
        let vb = vld1q_u32(b.0.as_ptr());
        vst1q_u32(out.0.as_mut_ptr(), veorq_u32(va, vb));
        out
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon_u32_shl4(a: SimdU32x4, shift: u32) -> SimdU32x4 {
        let mut out = SimdU32x4::ZERO;
        let va = vld1q_u32(a.0.as_ptr());
        let vs = vdupq_n_s32(shift as i32);
        vst1q_u32(out.0.as_mut_ptr(), vshlq_u32(va, vs));
        out
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon_u32_shr4(a: SimdU32x4, shift: u32) -> SimdU32x4 {
        let mut out = SimdU32x4::ZERO;
        let va = vld1q_u32(a.0.as_ptr());
        let vs = vdupq_n_s32(-(shift as i32));
        vst1q_u32(out.0.as_mut_ptr(), vshlq_u32(va, vs));
        out
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon_u32_min4(a: SimdU32x4, b: SimdU32x4) -> SimdU32x4 {
        let mut out = SimdU32x4::ZERO;
        let va = vld1q_u32(a.0.as_ptr());
        let vb = vld1q_u32(b.0.as_ptr());
        vst1q_u32(out.0.as_mut_ptr(), vminq_u32(va, vb));
        out
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon_u32_max4(a: SimdU32x4, b: SimdU32x4) -> SimdU32x4 {
        let mut out = SimdU32x4::ZERO;
        let va = vld1q_u32(a.0.as_ptr());
        let vb = vld1q_u32(b.0.as_ptr());
        vst1q_u32(out.0.as_mut_ptr(), vmaxq_u32(va, vb));
        out
    }
}

// ── wasm32 simd128 backend ──────────────────────────────────────────────────

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm {
    use super::{SimdF32x4, SimdU32x4};
    use core::arch::wasm32::*;

    #[inline]
    fn load_f32x4(v: SimdF32x4) -> v128 {
        unsafe { v128_load(v.0.as_ptr().cast::<v128>()) }
    }

    #[inline]
    fn store_f32x4(v: v128) -> SimdF32x4 {
        let mut out = SimdF32x4::ZERO;
        unsafe { v128_store(out.0.as_mut_ptr().cast::<v128>(), v) };
        out
    }

    #[inline]
    fn load_u32x4(v: SimdU32x4) -> v128 {
        unsafe { v128_load(v.0.as_ptr().cast::<v128>()) }
    }

    #[inline]
    fn store_u32x4(v: v128) -> SimdU32x4 {
        let mut out = SimdU32x4::ZERO;
        unsafe { v128_store(out.0.as_mut_ptr().cast::<v128>(), v) };
        out
    }

    #[inline]
    pub(super) fn wasm_add4(a: SimdF32x4, b: SimdF32x4) -> SimdF32x4 {
        store_f32x4(f32x4_add(load_f32x4(a), load_f32x4(b)))
    }

    #[inline]
    pub(super) fn wasm_sub4(a: SimdF32x4, b: SimdF32x4) -> SimdF32x4 {
        store_f32x4(f32x4_sub(load_f32x4(a), load_f32x4(b)))
    }

    #[inline]
    pub(super) fn wasm_mul4(a: SimdF32x4, b: SimdF32x4) -> SimdF32x4 {
        store_f32x4(f32x4_mul(load_f32x4(a), load_f32x4(b)))
    }

    #[inline]
    pub(super) fn wasm_abs4(a: SimdF32x4) -> SimdF32x4 {
        store_f32x4(f32x4_abs(load_f32x4(a)))
    }

    #[inline]
    pub(super) fn wasm_min4(a: SimdF32x4, b: SimdF32x4) -> SimdF32x4 {
        store_f32x4(f32x4_pmin(load_f32x4(b), load_f32x4(a)))
    }

    #[inline]
    pub(super) fn wasm_max4(a: SimdF32x4, b: SimdF32x4) -> SimdF32x4 {
        store_f32x4(f32x4_pmax(load_f32x4(b), load_f32x4(a)))
    }

    #[inline]
    pub(super) fn wasm_dot4(a: SimdF32x4, b: SimdF32x4) -> f32 {
        let prod = f32x4_mul(load_f32x4(a), load_f32x4(b));
        let s1 = i32x4_shuffle::<2, 3, 0, 1>(prod, prod);
        let sum1 = f32x4_add(prod, s1);
        let s2 = i32x4_shuffle::<1, 0, 3, 2>(sum1, sum1);
        f32x4_extract_lane::<0>(f32x4_add(sum1, s2))
    }

    #[inline]
    pub(super) fn wasm_cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        let va = load_f32x4(SimdF32x4::from_vec3(a, 0.0));
        let vb = load_f32x4(SimdF32x4::from_vec3(b, 0.0));
        let a_yzx = i32x4_shuffle::<1, 2, 0, 3>(va, va);
        let b_yzx = i32x4_shuffle::<1, 2, 0, 3>(vb, vb);
        let a_zxy = i32x4_shuffle::<2, 0, 1, 3>(va, va);
        let b_zxy = i32x4_shuffle::<2, 0, 1, 3>(vb, vb);
        let res = f32x4_sub(f32x4_mul(a_yzx, b_zxy), f32x4_mul(a_zxy, b_yzx));
        store_f32x4(res).to_vec3()
    }

    #[inline]
    pub(super) fn wasm_quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        const S1: SimdU32x4 = SimdU32x4([0x8000_0000, 0, 0x8000_0000, 0]);
        const S2: SimdU32x4 = SimdU32x4([0x8000_0000, 0, 0, 0x8000_0000]);
        const S3: SimdU32x4 = SimdU32x4([0x8000_0000, 0x8000_0000, 0, 0]);

        let va = load_f32x4(SimdF32x4(a));
        let vb = load_f32x4(SimdF32x4(b));

        let aw = i32x4_shuffle::<0, 0, 0, 0>(va, va);
        let ax = i32x4_shuffle::<1, 1, 1, 1>(va, va);
        let ay = i32x4_shuffle::<2, 2, 2, 2>(va, va);
        let az = i32x4_shuffle::<3, 3, 3, 3>(va, va);

        let b1 = v128_xor(i32x4_shuffle::<1, 0, 3, 2>(vb, vb), load_u32x4(S1));
        let b2 = v128_xor(i32x4_shuffle::<2, 3, 0, 1>(vb, vb), load_u32x4(S2));
        let b3 = v128_xor(i32x4_shuffle::<3, 2, 1, 0>(vb, vb), load_u32x4(S3));

        let mut acc = f32x4_mul(aw, vb);
        acc = f32x4_add(acc, f32x4_mul(ax, b1));
        acc = f32x4_add(acc, f32x4_mul(ay, b2));
        acc = f32x4_add(acc, f32x4_mul(az, b3));
        store_f32x4(acc).0
    }

    #[inline]
    pub(super) fn wasm_mat4_transform_vec4(m: [[f32; 4]; 4], v: [f32; 4]) -> [f32; 4] {
        let c0 = load_f32x4(SimdF32x4(m[0]));
        let c1 = load_f32x4(SimdF32x4(m[1]));
        let c2 = load_f32x4(SimdF32x4(m[2]));
        let c3 = load_f32x4(SimdF32x4(m[3]));
        let vv = load_f32x4(SimdF32x4(v));

        let v0 = i32x4_shuffle::<0, 0, 0, 0>(vv, vv);
        let v1 = i32x4_shuffle::<1, 1, 1, 1>(vv, vv);
        let v2 = i32x4_shuffle::<2, 2, 2, 2>(vv, vv);
        let v3 = i32x4_shuffle::<3, 3, 3, 3>(vv, vv);

        let mut acc = f32x4_mul(c0, v0);
        acc = f32x4_add(acc, f32x4_mul(c1, v1));
        acc = f32x4_add(acc, f32x4_mul(c2, v2));
        acc = f32x4_add(acc, f32x4_mul(c3, v3));
        store_f32x4(acc).0
    }

    #[inline]
    pub(super) fn wasm_mat4_mul(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
        let a0 = load_f32x4(SimdF32x4(a[0]));
        let a1 = load_f32x4(SimdF32x4(a[1]));
        let a2 = load_f32x4(SimdF32x4(a[2]));
        let a3 = load_f32x4(SimdF32x4(a[3]));

        let mut out = [[0.0_f32; 4]; 4];
        for col in 0..4 {
            let bc = load_f32x4(SimdF32x4(b[col]));
            let b0 = i32x4_shuffle::<0, 0, 0, 0>(bc, bc);
            let b1 = i32x4_shuffle::<1, 1, 1, 1>(bc, bc);
            let b2 = i32x4_shuffle::<2, 2, 2, 2>(bc, bc);
            let b3 = i32x4_shuffle::<3, 3, 3, 3>(bc, bc);
            let mut acc = f32x4_mul(a0, b0);
            acc = f32x4_add(acc, f32x4_mul(a1, b1));
            acc = f32x4_add(acc, f32x4_mul(a2, b2));
            acc = f32x4_add(acc, f32x4_mul(a3, b3));
            out[col] = store_f32x4(acc).0;
        }
        out
    }

    #[inline]
    pub(super) fn wasm_eval_4lane_horner(x: SimdF32x4, coeffs: &[f32]) -> SimdF32x4 {
        let vx = load_f32x4(x);
        let mut acc = f32x4_splat(coeffs[coeffs.len() - 1]);
        let mut i = coeffs.len() - 1;
        while i > 0 {
            i -= 1;
            acc = f32x4_add(f32x4_mul(acc, vx), f32x4_splat(coeffs[i]));
        }
        store_f32x4(acc)
    }

    #[inline]
    fn wasm_quantize_unorm8(v: v128) -> v128 {
        let zero = f32x4_splat(0.0);
        let one = f32x4_splat(1.0);
        let scale = f32x4_splat(255.0);
        let half = f32x4_splat(0.5);
        let clean = v128_and(v, f32x4_eq(v, v));
        let clamped_lo = f32x4_pmax(clean, zero);
        let clamped = f32x4_pmin(clamped_lo, one);
        let scaled = f32x4_add(f32x4_mul(clamped, scale), half);
        u32x4_trunc_sat_f32x4(scaled)
    }

    #[inline]
    pub(super) fn wasm_rgba_pack_u8x4(rgba: SimdF32x4) -> [u8; 4] {
        let ints = wasm_quantize_unorm8(load_f32x4(rgba));
        let p16 = i16x8_narrow_i32x4(ints, ints);
        let p8 = u8x16_narrow_i16x8(p16, p16);
        u32x4_extract_lane::<0>(p8).to_le_bytes()
    }

    #[inline]
    pub(super) fn wasm_rgba_pack_u8x4_soa(
        r: SimdF32x4,
        g: SimdF32x4,
        b: SimdF32x4,
        a: SimdF32x4,
    ) -> SimdU32x4 {
        let ru = wasm_quantize_unorm8(load_f32x4(r));
        let gu = wasm_quantize_unorm8(load_f32x4(g));
        let bu = wasm_quantize_unorm8(load_f32x4(b));
        let au = wasm_quantize_unorm8(load_f32x4(a));
        let rg = v128_or(ru, i32x4_shl(gu, 8));
        let ba = v128_or(i32x4_shl(bu, 16), i32x4_shl(au, 24));
        store_u32x4(v128_or(rg, ba))
    }

    #[inline]
    pub(super) fn wasm_u32_add4(a: SimdU32x4, b: SimdU32x4) -> SimdU32x4 {
        store_u32x4(i32x4_add(load_u32x4(a), load_u32x4(b)))
    }

    #[inline]
    pub(super) fn wasm_u32_and4(a: SimdU32x4, b: SimdU32x4) -> SimdU32x4 {
        store_u32x4(v128_and(load_u32x4(a), load_u32x4(b)))
    }

    #[inline]
    pub(super) fn wasm_u32_or4(a: SimdU32x4, b: SimdU32x4) -> SimdU32x4 {
        store_u32x4(v128_or(load_u32x4(a), load_u32x4(b)))
    }

    #[inline]
    pub(super) fn wasm_u32_xor4(a: SimdU32x4, b: SimdU32x4) -> SimdU32x4 {
        store_u32x4(v128_xor(load_u32x4(a), load_u32x4(b)))
    }

    #[inline]
    pub(super) fn wasm_u32_shl4(a: SimdU32x4, shift: u32) -> SimdU32x4 {
        store_u32x4(i32x4_shl(load_u32x4(a), shift))
    }

    #[inline]
    pub(super) fn wasm_u32_shr4(a: SimdU32x4, shift: u32) -> SimdU32x4 {
        store_u32x4(u32x4_shr(load_u32x4(a), shift))
    }

    #[inline]
    pub(super) fn wasm_u32_min4(a: SimdU32x4, b: SimdU32x4) -> SimdU32x4 {
        store_u32x4(u32x4_min(load_u32x4(a), load_u32x4(b)))
    }

    #[inline]
    pub(super) fn wasm_u32_max4(a: SimdU32x4, b: SimdU32x4) -> SimdU32x4 {
        store_u32x4(u32x4_max(load_u32x4(a), load_u32x4(b)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx4(a: [f32; 4], b: [f32; 4], eps: f32) {
        for i in 0..4 {
            assert!(
                (a[i] - b[i]).abs() <= eps,
                "lane {i}: {} != {} (eps={eps})",
                a[i],
                b[i]
            );
        }
    }

    fn approx3(a: [f32; 3], b: [f32; 3], eps: f32) {
        for i in 0..3 {
            assert!(
                (a[i] - b[i]).abs() <= eps,
                "axis {i}: {} != {} (eps={eps})",
                a[i],
                b[i]
            );
        }
    }

    #[test]
    fn alignment_and_layout() {
        assert_eq!(core::mem::size_of::<SimdF32x4>(), 16);
        assert_eq!(core::mem::align_of::<SimdF32x4>(), 16);
        assert_eq!(core::mem::size_of::<SimdU32x4>(), 16);
        assert_eq!(core::mem::align_of::<SimdU32x4>(), 16);
    }

    #[test]
    fn simd_f32x4_ops_match_scalar() {
        let a = SimdF32x4::new(-1.5, 2.25, -3.75, 4.5);
        let b = SimdF32x4::new(0.5, -4.0, 2.0, -1.25);
        let c = SimdF32x4::new(10.0, -2.0, 0.25, 3.5);

        assert_eq!(a.add(b).0, scalar_add4(a, b).0);
        assert_eq!(a.sub(b).0, scalar_sub4(a, b).0);
        assert_eq!(a.mul(b).0, scalar_mul4(a, b).0);
        approx4(a.mul_add(b, c).0, scalar_mul_add4(a, b, c).0, 1e-6);
        assert_eq!(a.abs().0, scalar_abs4(a).0);
        assert_eq!(simd_min4(a, b).0, scalar_min4(a, b).0);
        assert_eq!(simd_max4(a, b).0, scalar_max4(a, b).0);
        assert!((simd_dot4(a, b) - scalar_dot4(a, b)).abs() <= 1e-6);
    }

    #[test]
    fn simd_u32x4_ops_match_scalar() {
        let a = SimdU32x4::new(10, 200, 0xFFFF_FFF0, 42);
        let b = SimdU32x4::new(3, 150, 32, 99);
        assert_eq!(a.add(b).0, [13, 350, 16, 141]);
        assert_eq!(a.bitand(b).0, [10 & 3, 200 & 150, 0xFFFF_FFF0 & 32, 42 & 99]);
        assert_eq!(a.bitor(b).0, [10 | 3, 200 | 150, 0xFFFF_FFF0 | 32, 42 | 99]);
        assert_eq!(a.bitxor(b).0, [10 ^ 3, 200 ^ 150, 0xFFFF_FFF0 ^ 32, 42 ^ 99]);
        assert_eq!(a.shl(4).0, [160, 3200, 0xFFFF_FF00, 672]);
        assert_eq!(a.shr(2).0, [2, 50, 0x3FFF_FFFC, 10]);
        assert_eq!(a.shl(32).0, [0; 4]);
        assert_eq!(a.shr(32).0, [0; 4]);
        assert_eq!(a.min(b).0, [3, 150, 32, 42]);
        assert_eq!(a.max(b).0, [10, 200, 0xFFFF_FFF0, 99]);
    }

    #[test]
    fn simd_mat4_mul_and_transform_vec4_match_scalar() {
        let a = [
            [1.25, -0.5, 0.75, 0.0],
            [0.25, 1.5, -0.25, 0.0],
            [-0.5, 0.125, 2.0, 0.0],
            [3.5, -2.25, 7.0, 1.0],
        ];
        let b = [
            [0.5, 0.75, -0.25, 0.1],
            [-1.0, 0.25, 1.5, -0.2],
            [0.25, -0.5, 0.875, 0.3],
            [-4.0, 6.25, 1.5, 1.0],
        ];
        let v = [2.5, -1.25, 0.75, 1.0];

        let simd_mv = simd_mat4_transform_vec4(a, v);
        let scalar_mv = scalar_mat4_transform_vec4(a, v);
        approx4(simd_mv, scalar_mv, 1e-5);

        let simd_mm = simd_mat4_mul(a, b);
        let scalar_mm = scalar_mat4_mul(a, b);
        for col in 0..4 {
            approx4(simd_mm[col], scalar_mm[col], 1e-5);
        }

        #[cfg(target_arch = "x86_64")]
        unsafe {
            let sse_mm = x86::sse2_mat4_mul(a, b);
            assert_eq!(sse_mm, scalar_mm);
            let sse_mv = x86::sse2_mat4_transform_vec4(a, v);
            assert_eq!(sse_mv, scalar_mv);
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let avx_mm = x86::avx2_fma_mat4_mul(a, b);
                for col in 0..4 {
                    approx4(avx_mm[col], scalar_mm[col], 1e-5);
                }
            }
        }
    }

    #[test]
    fn simd_cross3_matches_scalar_and_basis() {
        assert_eq!(simd_cross3([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), [0.0, 0.0, 1.0]);
        assert_eq!(simd_cross3([0.0, 1.0, 0.0], [1.0, 0.0, 0.0]), [0.0, 0.0, -1.0]);

        let a = [1.5, -2.25, 3.75];
        let b = [-0.5, 4.125, -1.25];
        let c = simd_cross3(a, b);
        let s = scalar_cross3(a, b);
        approx3(c, s, 1e-6);

        let va = SimdF32x4::from_vec3(a, 0.0);
        let vb = SimdF32x4::from_vec3(b, 0.0);
        let vc = SimdF32x4::from_vec3(c, 0.0);
        assert!(vc.dot3(va).abs() <= 1e-5);
        assert!(vc.dot3(vb).abs() <= 1e-5);
    }

    #[test]
    fn simd_quat_mul_matches_scalar_and_hamilton_rules() {
        let qi = [0.0, 1.0, 0.0, 0.0];
        let qj = [0.0, 0.0, 1.0, 0.0];
        let qk = [0.0, 0.0, 0.0, 1.0];
        assert_eq!(simd_quat_mul(qi, qj), qk);
        assert_eq!(simd_quat_mul(qj, qi), [0.0, 0.0, 0.0, -1.0]);
        assert_eq!(simd_quat_mul(qi, qi), [-1.0, 0.0, 0.0, 0.0]);

        let a = [0.6, -0.48, 0.4, 0.489_897_95];
        let b = [0.85, 0.25, -0.35, 0.304_138_12];
        let simd_q = simd_quat_mul(a, b);
        let scalar_q = scalar_quat_mul(a, b);
        approx4(simd_q, scalar_q, 1e-6);
    }

    #[test]
    fn simd_horner_matches_scalar() {
        let coeffs = [1.5_f32, -2.25, 0.75, -0.125, 0.0625];
        let x = SimdF32x4::new(-2.0, -0.5, 0.0, 1.75);
        approx4(
            simd_eval_4lane_horner(x, &coeffs).0,
            scalar_eval_4lane_horner(x, &coeffs).0,
            1e-5,
        );

        let xs = [
            -2.0_f32, -1.5, -1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 2.0,
        ];
        let mut out = [0.0_f32; 11];
        simd_eval_horner_slice(&xs, &coeffs, &mut out);
        for (i, &xv) in xs.iter().enumerate() {
            let expected = scalar_eval_4lane_horner(SimdF32x4::splat(xv), &coeffs).0[0];
            assert!((out[i] - expected).abs() <= 1e-5, "idx {i}");
        }
    }

    #[test]
    fn simd_rgba_pack_u8x4_matches_scalar() {
        let cases = [
            SimdF32x4::new(0.0, 0.5, 1.0, 0.25),
            SimdF32x4::new(-0.5, 1.5, f32::NAN, f32::INFINITY),
            SimdF32x4::new(f32::NEG_INFINITY, 0.001, 0.999, 0.123_45),
        ];
        for c in cases {
            assert_eq!(simd_rgba_pack_u8x4(c), scalar_rgba_pack_u8x4(c));
        }

        let r = SimdF32x4::new(0.0, 0.5, 1.0, -0.2);
        let g = SimdF32x4::new(1.0, 0.25, 0.0, 1.8);
        let b = SimdF32x4::new(0.2, 0.8, f32::NAN, 0.5);
        let a = SimdF32x4::new(1.0, 0.0, 0.5, f32::INFINITY);
        assert_eq!(
            simd_rgba_pack_u8x4_soa(r, g, b, a),
            scalar_rgba_pack_u8x4_soa(r, g, b, a)
        );
    }
}
