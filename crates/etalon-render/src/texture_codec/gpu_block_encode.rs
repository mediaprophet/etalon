//! Original native Prism-validated WGSL compute block encoders (`BC3`, `BC5`, `ETC2 RGBA8`, `EAC RG11`).
//!
//! Copyright (c) 2026 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use bytemuck::{Pod, Zeroable};

/// Uniform parameters consumed by `@compute @workgroup_size(8, 8, 1)` block-compression shaders.
///
/// Layout matches `struct EncodeParams` (16 bytes, group 0 binding 2).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuBlockEncodeParams {
    pub width: u32,
    pub height: u32,
    pub blocks_x: u32,
    pub blocks_y: u32,
}

const _: () = {
    assert!(core::mem::size_of::<GpuBlockEncodeParams>() == 16);
    assert!(core::mem::align_of::<GpuBlockEncodeParams>() == 4);
};

impl GpuBlockEncodeParams {
    /// Builds block-grid dispatch parameters for a 2D image of size `width x height`.
    #[inline]
    pub const fn from_dimensions(width: u32, height: u32) -> Option<Self> {
        if width == 0 || height == 0 {
            return None;
        }
        let Some(wx) = width.checked_add(3) else {
            return None;
        };
        let Some(hy) = height.checked_add(3) else {
            return None;
        };
        Some(Self {
            width,
            height,
            blocks_x: wx / 4,
            blocks_y: hy / 4,
        })
    }

    /// Required output storage buffer length in bytes (`blocks_x * blocks_y * 16`).
    #[inline]
    pub const fn output_byte_len(&self) -> Option<usize> {
        let Some(blocks) = (self.blocks_x as usize).checked_mul(self.blocks_y as usize) else {
            return None;
        };
        blocks.checked_mul(16)
    }

    /// Recommended 2D compute workgroup dispatch counts `(x, y, 1)` for `@workgroup_size(8, 8, 1)`.
    #[inline]
    pub const fn workgroup_dispatch(&self) -> [u32; 3] {
        [
            self.blocks_x.saturating_add(7) / 8,
            self.blocks_y.saturating_add(7) / 8,
            1,
        ]
    }
}

/// GPU compute block compression target supported by this module's WGSL kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuBlockEncodeFormat {
    Bc3RgbaUnorm,
    Bc5RgUnorm,
    Etc2Rgba8Unorm,
    EacRg11Unorm,
}

impl GpuBlockEncodeFormat {
    /// Returns the `@compute @workgroup_size(8, 8, 1)` WGSL kernel source for this format.
    #[inline]
    pub const fn wgsl_source(&self) -> &'static str {
        match self {
            Self::Bc3RgbaUnorm => BC3_ENCODE_WGSL,
            Self::Bc5RgUnorm => BC5_ENCODE_WGSL,
            Self::Etc2Rgba8Unorm => ETC2_RGBA8_ENCODE_WGSL,
            Self::EacRg11Unorm => EAC_RG11_ENCODE_WGSL,
        }
    }

    /// Returns the compute entry point function name for this format.
    #[inline]
    pub const fn entry_point(&self) -> &'static str {
        match self {
            Self::Bc3RgbaUnorm => "cs_encode_bc3",
            Self::Bc5RgUnorm => "cs_encode_bc5",
            Self::Etc2Rgba8Unorm => "cs_encode_etc2_rgba8",
            Self::EacRg11Unorm => "cs_encode_eac_rg11",
        }
    }
}

/// `@compute @workgroup_size(8, 8, 1)` WGSL encoder for `Bc5RgUnorm` (`16 B / 4x4 block`).
pub const BC5_ENCODE_WGSL: &str = r#"
struct EncodeParams {
    width: u32,
    height: u32,
    blocks_x: u32,
    blocks_y: u32,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> out_blocks: array<vec4<u32>>;
@group(0) @binding(2) var<uniform> params: EncodeParams;

var<private> tile_r: array<u32, 16>;
var<private> tile_g: array<u32, 16>;

fn load_chan(use_g: bool, idx: u32) -> u32 {
    if (use_g) {
        return tile_g[idx];
    }
    return tile_r[idx];
}

fn eval_bc4_palette(e0: u32, e1: u32, use_g: bool, out_idx: ptr<function, array<u32, 16>>) -> f32 {
    var pal: array<u32, 8> = array<u32, 8>(e0, e1, 0u, 0u, 0u, 0u, 0u, 255u);
    if (e0 > e1) {
        for (var j: u32 = 1u; j <= 6u; j = j + 1u) {
            pal[1u + j] = ((7u - j) * e0 + j * e1) / 7u;
        }
    } else {
        for (var j: u32 = 1u; j <= 4u; j = j + 1u) {
            pal[1u + j] = ((5u - j) * e0 + j * e1) / 5u;
        }
    }
    var sse: f32 = 0.0;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let x: f32 = f32(load_chan(use_g, i));
        var best_e: f32 = 1.0e30;
        var best_k: u32 = 0u;
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let d: f32 = x - f32(pal[k]);
            let e: f32 = d * d;
            if (e < best_e) {
                best_e = e;
                best_k = k;
            }
        }
        sse = sse + best_e;
        (*out_idx)[i] = best_k;
    }
    return sse;
}

fn pack_bc4_le(e0: u32, e1: u32, idxs: ptr<function, array<u32, 16>>) -> vec2<u32> {
    var lo24: u32 = 0u;
    var hi24: u32 = 0u;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        lo24 = lo24 | (((*idxs)[i] & 7u) << ((i * 3u) & 31u));
        hi24 = hi24 | (((*idxs)[8u + i] & 7u) << ((i * 3u) & 31u));
    }
    let w0: u32 = (e0 & 0xFFu) | ((e1 & 0xFFu) << 8u) | ((lo24 & 0xFFFFu) << 16u);
    let w1: u32 = ((lo24 >> 16u) & 0xFFu) | ((hi24 & 0xFFFFFFu) << 8u);
    return vec2<u32>(w0, w1);
}

fn encode_bc4_chan(use_g: bool) -> vec2<u32> {
    var min_v: u32 = 255u;
    var max_v: u32 = 0u;
    var ilo: u32 = 255u;
    var ihi: u32 = 0u;
    var has_interior: bool = false;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let v: u32 = load_chan(use_g, i);
        min_v = min(min_v, v);
        max_v = max(max_v, v);
        if (v > 0u && v < 255u) {
            ilo = min(ilo, v);
            ihi = max(ihi, v);
            has_interior = true;
        }
    }
    if (min_v == max_v) {
        return vec2<u32>((min_v & 0xFFu) | ((min_v & 0xFFu) << 8u), 0u);
    }

    var best_idx: array<u32, 16> = array<u32, 16>(
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u
    );
    var cand_idx: array<u32, 16> = best_idx;
    var best_e0: u32 = max_v;
    var best_e1: u32 = min_v;
    var best_sse: f32 = eval_bc4_palette(max_v, min_v, use_g, &best_idx);

    var w_lut: array<f32, 8> = array<f32, 8>(
        0.0, 1.0,
        1.0 / 7.0, 2.0 / 7.0, 3.0 / 7.0, 4.0 / 7.0, 5.0 / 7.0, 6.0 / 7.0
    );
    var cur_e0: u32 = best_e0;
    var cur_e1: u32 = best_e1;
    for (var iter: u32 = 0u; iter < 2u; iter = iter + 1u) {
        var saa: f32 = 0.0;
        var sab: f32 = 0.0;
        var sbb: f32 = 0.0;
        var sax: f32 = 0.0;
        var sbx: f32 = 0.0;
        _ = eval_bc4_palette(cur_e0, cur_e1, use_g, &cand_idx);
        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            let w: f32 = w_lut[cand_idx[i] & 7u];
            let a: f32 = 1.0 - w;
            let x: f32 = f32(load_chan(use_g, i));
            saa = saa + a * a;
            sab = sab + a * w;
            sbb = sbb + w * w;
            sax = sax + a * x;
            sbx = sbx + w * x;
        }
        let det: f32 = saa * sbb - sab * sab;
        if (det <= 1.0e-5) {
            break;
        }
        var ne0: u32 = u32(clamp(round((sbb * sax - sab * sbx) / det), 0.0, 255.0));
        var ne1: u32 = u32(clamp(round((saa * sbx - sab * sax) / det), 0.0, 255.0));
        if (ne0 < ne1) {
            let tmp: u32 = ne0;
            ne0 = ne1;
            ne1 = tmp;
        }
        if (ne0 > ne1) {
            let sse: f32 = eval_bc4_palette(ne0, ne1, use_g, &cand_idx);
            if (sse < best_sse) {
                best_sse = sse;
                best_e0 = ne0;
                best_e1 = ne1;
                best_idx = cand_idx;
            }
            cur_e0 = ne0;
            cur_e1 = ne1;
        }
    }

    if (has_interior && ilo <= ihi) {
        let sse4: f32 = eval_bc4_palette(ilo, ihi, use_g, &cand_idx);
        if (sse4 < best_sse) {
            best_sse = sse4;
            best_e0 = ilo;
            best_e1 = ihi;
            best_idx = cand_idx;
        }
    }

    return pack_bc4_le(best_e0, best_e1, &best_idx);
}

@compute @workgroup_size(8, 8, 1)
fn cs_encode_bc5(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bx: u32 = gid.x;
    let by: u32 = gid.y;
    if (bx >= params.blocks_x || by >= params.blocks_y) {
        return;
    }
    let max_x: i32 = i32(params.width) - 1;
    let max_y: i32 = i32(params.height) - 1;
    for (var py: u32 = 0u; py < 4u; py = py + 1u) {
        let sy: i32 = min(i32(by * 4u + py), max_y);
        for (var px: u32 = 0u; px < 4u; px = px + 1u) {
            let sx: i32 = min(i32(bx * 4u + px), max_x);
            let sample: vec4<f32> = textureLoad(src_tex, vec2<i32>(sx, sy), 0);
            let tidx: u32 = py * 4u + px;
            tile_r[tidx] = u32(clamp(round(sample.r * 255.0), 0.0, 255.0));
            tile_g[tidx] = u32(clamp(round(sample.g * 255.0), 0.0, 255.0));
        }
    }
    let rb: vec2<u32> = encode_bc4_chan(false);
    let gb: vec2<u32> = encode_bc4_chan(true);
    out_blocks[by * params.blocks_x + bx] = vec4<u32>(rb.x, rb.y, gb.x, gb.y);
}
"#;

/// `@compute @workgroup_size(8, 8, 1)` WGSL encoder for `Bc3RgbaUnorm` (`16 B / 4x4 block`).
pub const BC3_ENCODE_WGSL: &str = r#"
struct EncodeParams {
    width: u32,
    height: u32,
    blocks_x: u32,
    blocks_y: u32,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> out_blocks: array<vec4<u32>>;
@group(0) @binding(2) var<uniform> params: EncodeParams;

var<private> tile_r: array<f32, 16>;
var<private> tile_g: array<f32, 16>;
var<private> tile_b: array<f32, 16>;
var<private> tile_a: array<u32, 16>;

fn eval_bc4_alpha(e0: u32, e1: u32, out_idx: ptr<function, array<u32, 16>>) -> f32 {
    var pal: array<u32, 8> = array<u32, 8>(e0, e1, 0u, 0u, 0u, 0u, 0u, 255u);
    if (e0 > e1) {
        for (var j: u32 = 1u; j <= 6u; j = j + 1u) {
            pal[1u + j] = ((7u - j) * e0 + j * e1) / 7u;
        }
    } else {
        for (var j: u32 = 1u; j <= 4u; j = j + 1u) {
            pal[1u + j] = ((5u - j) * e0 + j * e1) / 5u;
        }
    }
    var sse: f32 = 0.0;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let x: f32 = f32(tile_a[i]);
        var best_e: f32 = 1.0e30;
        var best_k: u32 = 0u;
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let d: f32 = x - f32(pal[k]);
            let e: f32 = d * d;
            if (e < best_e) {
                best_e = e;
                best_k = k;
            }
        }
        sse = sse + best_e;
        (*out_idx)[i] = best_k;
    }
    return sse;
}

fn encode_bc4_alpha() -> vec2<u32> {
    var min_v: u32 = 255u;
    var max_v: u32 = 0u;
    var ilo: u32 = 255u;
    var ihi: u32 = 0u;
    var has_interior: bool = false;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let v: u32 = tile_a[i];
        min_v = min(min_v, v);
        max_v = max(max_v, v);
        if (v > 0u && v < 255u) {
            ilo = min(ilo, v);
            ihi = max(ihi, v);
            has_interior = true;
        }
    }
    if (min_v == max_v) {
        return vec2<u32>((min_v & 0xFFu) | ((min_v & 0xFFu) << 8u), 0u);
    }

    var best_idx: array<u32, 16> = array<u32, 16>(
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u
    );
    var cand_idx: array<u32, 16> = best_idx;
    var best_e0: u32 = max_v;
    var best_e1: u32 = min_v;
    var best_sse: f32 = eval_bc4_alpha(max_v, min_v, &best_idx);

    var w_lut: array<f32, 8> = array<f32, 8>(
        0.0, 1.0,
        1.0 / 7.0, 2.0 / 7.0, 3.0 / 7.0, 4.0 / 7.0, 5.0 / 7.0, 6.0 / 7.0
    );
    var cur_e0: u32 = best_e0;
    var cur_e1: u32 = best_e1;
    for (var iter: u32 = 0u; iter < 2u; iter = iter + 1u) {
        var saa: f32 = 0.0;
        var sab: f32 = 0.0;
        var sbb: f32 = 0.0;
        var sax: f32 = 0.0;
        var sbx: f32 = 0.0;
        _ = eval_bc4_alpha(cur_e0, cur_e1, &cand_idx);
        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            let w: f32 = w_lut[cand_idx[i] & 7u];
            let a: f32 = 1.0 - w;
            let x: f32 = f32(tile_a[i]);
            saa = saa + a * a;
            sab = sab + a * w;
            sbb = sbb + w * w;
            sax = sax + a * x;
            sbx = sbx + w * x;
        }
        let det: f32 = saa * sbb - sab * sab;
        if (det <= 1.0e-5) {
            break;
        }
        var ne0: u32 = u32(clamp(round((sbb * sax - sab * sbx) / det), 0.0, 255.0));
        var ne1: u32 = u32(clamp(round((saa * sbx - sab * sax) / det), 0.0, 255.0));
        if (ne0 < ne1) {
            let tmp: u32 = ne0;
            ne0 = ne1;
            ne1 = tmp;
        }
        if (ne0 > ne1) {
            let sse: f32 = eval_bc4_alpha(ne0, ne1, &cand_idx);
            if (sse < best_sse) {
                best_sse = sse;
                best_e0 = ne0;
                best_e1 = ne1;
                best_idx = cand_idx;
            }
            cur_e0 = ne0;
            cur_e1 = ne1;
        }
    }

    if (has_interior && ilo <= ihi) {
        let sse4: f32 = eval_bc4_alpha(ilo, ihi, &cand_idx);
        if (sse4 < best_sse) {
            best_sse = sse4;
            best_e0 = ilo;
            best_e1 = ihi;
            best_idx = cand_idx;
        }
    }

    var lo24: u32 = 0u;
    var hi24: u32 = 0u;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        lo24 = lo24 | ((best_idx[i] & 7u) << ((i * 3u) & 31u));
        hi24 = hi24 | ((best_idx[8u + i] & 7u) << ((i * 3u) & 31u));
    }
    let w0: u32 = (best_e0 & 0xFFu) | ((best_e1 & 0xFFu) << 8u) | ((lo24 & 0xFFFFu) << 16u);
    let w1: u32 = ((lo24 >> 16u) & 0xFFu) | ((hi24 & 0xFFFFFFu) << 8u);
    return vec2<u32>(w0, w1);
}

fn pack_rgb565(rgb: vec3<f32>) -> u32 {
    let r: u32 = u32(clamp(round(rgb.x * (31.0 / 255.0)), 0.0, 31.0));
    let g: u32 = u32(clamp(round(rgb.y * (63.0 / 255.0)), 0.0, 63.0));
    let b: u32 = u32(clamp(round(rgb.z * (31.0 / 255.0)), 0.0, 31.0));
    return (r << 11u) | (g << 5u) | b;
}

fn unpack_rgb565_u(c: u32) -> vec3<u32> {
    let r: u32 = (c >> 11u) & 0x1Fu;
    let g: u32 = (c >> 5u) & 0x3Fu;
    let b: u32 = c & 0x1Fu;
    return vec3<u32>((r << 3u) | (r >> 2u), (g << 2u) | (g >> 4u), (b << 3u) | (b >> 2u));
}

fn eval_bc1_color(
    c0_in: u32,
    c1_in: u32,
    out_c0: ptr<function, u32>,
    out_c1: ptr<function, u32>,
    out_sel: ptr<function, u32>,
) -> f32 {
    var c0: u32 = c0_in;
    var c1: u32 = c1_in;
    if (c0 < c1) {
        let t: u32 = c0;
        c0 = c1;
        c1 = t;
    }
    *out_c0 = c0;
    *out_c1 = c1;
    let p0: vec3<u32> = unpack_rgb565_u(c0);
    let p1: vec3<u32> = unpack_rgb565_u(c1);
    if (c0 == c1) {
        let f0: vec3<f32> = vec3<f32>(p0);
        var sse0: f32 = 0.0;
        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            let d: vec3<f32> = vec3<f32>(tile_r[i], tile_g[i], tile_b[i]) - f0;
            sse0 = sse0 + dot(d, d);
        }
        *out_sel = 0u;
        return sse0;
    }
    var pal: array<vec3<f32>, 4> = array<vec3<f32>, 4>(
        vec3<f32>(p0),
        vec3<f32>(p1),
        vec3<f32>((2u * p0 + p1) / vec3<u32>(3u)),
        vec3<f32>((p0 + 2u * p1) / vec3<u32>(3u))
    );
    var total_sse: f32 = 0.0;
    var sel: u32 = 0u;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let px: vec3<f32> = vec3<f32>(tile_r[i], tile_g[i], tile_b[i]);
        var best_e: f32 = 1.0e30;
        var best_k: u32 = 0u;
        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
            let d: vec3<f32> = px - pal[k];
            let e: f32 = dot(d, d);
            if (e < best_e) {
                best_e = e;
                best_k = k;
            }
        }
        total_sse = total_sse + best_e;
        sel = sel | ((best_k & 3u) << ((i * 2u) & 31u));
    }
    *out_sel = sel;
    return total_sse;
}

fn encode_bc1_color() -> vec2<u32> {
    var min_rgb: vec3<f32> = vec3<f32>(255.0);
    var max_rgb: vec3<f32> = vec3<f32>(0.0);
    var sum_rgb: vec3<f32> = vec3<f32>(0.0);
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let px: vec3<f32> = vec3<f32>(tile_r[i], tile_g[i], tile_b[i]);
        min_rgb = min(min_rgb, px);
        max_rgb = max(max_rgb, px);
        sum_rgb = sum_rgb + px;
    }
    let mean_rgb: vec3<f32> = sum_rgb * (1.0 / 16.0);
    let diag: vec3<f32> = max_rgb - min_rgb;
    if (dot(diag, diag) == 0.0) {
        let c: u32 = pack_rgb565(max_rgb);
        return vec2<u32>(c | (c << 16u), 0u);
    }

    var best_c0: u32 = 0u;
    var best_c1: u32 = 0u;
    var best_sel: u32 = 0u;
    var cand_c0: u32 = 0u;
    var cand_c1: u32 = 0u;
    var cand_sel: u32 = 0u;
    var best_sse: f32 = eval_bc1_color(
        pack_rgb565(max_rgb),
        pack_rgb565(min_rgb),
        &best_c0,
        &best_c1,
        &best_sel
    );

    let inset: vec3<f32> = diag * (1.0 / 16.0);
    let inset_sse: f32 = eval_bc1_color(
        pack_rgb565(max_rgb - inset),
        pack_rgb565(min_rgb + inset),
        &cand_c0,
        &cand_c1,
        &cand_sel
    );
    if (inset_sse < best_sse) {
        best_sse = inset_sse;
        best_c0 = cand_c0;
        best_c1 = cand_c1;
        best_sel = cand_sel;
    }

    var crr: f32 = 0.0;
    var crg: f32 = 0.0;
    var crb: f32 = 0.0;
    var cgg: f32 = 0.0;
    var cgb: f32 = 0.0;
    var cbb: f32 = 0.0;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let d: vec3<f32> = vec3<f32>(tile_r[i], tile_g[i], tile_b[i]) - mean_rgb;
        crr = crr + d.x * d.x;
        crg = crg + d.x * d.y;
        crb = crb + d.x * d.z;
        cgg = cgg + d.y * d.y;
        cgb = cgb + d.y * d.z;
        cbb = cbb + d.z * d.z;
    }
    var axis: vec3<f32> = diag;
    let dlen: f32 = length(axis);
    if (dlen > 1.0e-5) {
        axis = axis / dlen;
    } else {
        axis = vec3<f32>(1.0, 0.0, 0.0);
    }
    for (var it: u32 = 0u; it < 6u; it = it + 1u) {
        let nxt: vec3<f32> = vec3<f32>(
            crr * axis.x + crg * axis.y + crb * axis.z,
            crg * axis.x + cgg * axis.y + cgb * axis.z,
            crb * axis.x + cgb * axis.y + cbb * axis.z
        );
        let nlen: f32 = length(nxt);
        if (nlen > 1.0e-6) {
            axis = nxt / nlen;
        }
    }
    var t_min: f32 = 1.0e30;
    var t_max: f32 = -1.0e30;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let d: vec3<f32> = vec3<f32>(tile_r[i], tile_g[i], tile_b[i]) - mean_rgb;
        let t: f32 = dot(d, axis);
        t_min = min(t_min, t);
        t_max = max(t_max, t);
    }
    let psse: f32 = eval_bc1_color(
        pack_rgb565(clamp(mean_rgb + axis * t_max, vec3<f32>(0.0), vec3<f32>(255.0))),
        pack_rgb565(clamp(mean_rgb + axis * t_min, vec3<f32>(0.0), vec3<f32>(255.0))),
        &cand_c0,
        &cand_c1,
        &cand_sel
    );
    if (psse < best_sse) {
        best_sse = psse;
        best_c0 = cand_c0;
        best_c1 = cand_c1;
        best_sel = cand_sel;
    }

    var w4: array<f32, 4> = array<f32, 4>(0.0, 1.0, 1.0 / 3.0, 2.0 / 3.0);
    for (var it: u32 = 0u; it < 2u; it = it + 1u) {
        if (best_c0 == best_c1) {
            break;
        }
        var saa: f32 = 0.0;
        var sab: f32 = 0.0;
        var sbb: f32 = 0.0;
        var sa: vec3<f32> = vec3<f32>(0.0);
        var sb: vec3<f32> = vec3<f32>(0.0);
        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            let k: u32 = (best_sel >> ((i * 2u) & 31u)) & 3u;
            let w: f32 = w4[k];
            let a: f32 = 1.0 - w;
            let px: vec3<f32> = vec3<f32>(tile_r[i], tile_g[i], tile_b[i]);
            saa = saa + a * a;
            sab = sab + a * w;
            sbb = sbb + w * w;
            sa = sa + px * a;
            sb = sb + px * w;
        }
        let det: f32 = saa * sbb - sab * sab;
        if (det <= 1.0e-5) {
            break;
        }
        let inv_det: f32 = 1.0 / det;
        let ne0: vec3<f32> = clamp((sa * sbb - sb * sab) * inv_det, vec3<f32>(0.0), vec3<f32>(255.0));
        let ne1: vec3<f32> = clamp((sb * saa - sa * sab) * inv_det, vec3<f32>(0.0), vec3<f32>(255.0));
        let lsse: f32 = eval_bc1_color(
            pack_rgb565(ne0),
            pack_rgb565(ne1),
            &cand_c0,
            &cand_c1,
            &cand_sel
        );
        if (lsse < best_sse) {
            best_sse = lsse;
            best_c0 = cand_c0;
            best_c1 = cand_c1;
            best_sel = cand_sel;
        } else {
            break;
        }
    }

    return vec2<u32>((best_c0 & 0xFFFFu) | ((best_c1 & 0xFFFFu) << 16u), best_sel);
}

@compute @workgroup_size(8, 8, 1)
fn cs_encode_bc3(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bx: u32 = gid.x;
    let by: u32 = gid.y;
    if (bx >= params.blocks_x || by >= params.blocks_y) {
        return;
    }
    let max_x: i32 = i32(params.width) - 1;
    let max_y: i32 = i32(params.height) - 1;
    for (var py: u32 = 0u; py < 4u; py = py + 1u) {
        let sy: i32 = min(i32(by * 4u + py), max_y);
        for (var px: u32 = 0u; px < 4u; px = px + 1u) {
            let sx: i32 = min(i32(bx * 4u + px), max_x);
            let sample: vec4<f32> = textureLoad(src_tex, vec2<i32>(sx, sy), 0);
            let tidx: u32 = py * 4u + px;
            tile_r[tidx] = clamp(round(sample.r * 255.0), 0.0, 255.0);
            tile_g[tidx] = clamp(round(sample.g * 255.0), 0.0, 255.0);
            tile_b[tidx] = clamp(round(sample.b * 255.0), 0.0, 255.0);
            tile_a[tidx] = u32(clamp(round(sample.a * 255.0), 0.0, 255.0));
        }
    }
    let ab: vec2<u32> = encode_bc4_alpha();
    let cb: vec2<u32> = encode_bc1_color();
    out_blocks[by * params.blocks_x + bx] = vec4<u32>(ab.x, ab.y, cb.x, cb.y);
}
"#;

/// `@compute @workgroup_size(8, 8, 1)` WGSL encoder for `EacRg11Unorm` (`16 B / 4x4 block`).
pub const EAC_RG11_ENCODE_WGSL: &str = r#"
struct EncodeParams {
    width: u32,
    height: u32,
    blocks_x: u32,
    blocks_y: u32,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> out_blocks: array<vec4<u32>>;
@group(0) @binding(2) var<uniform> params: EncodeParams;

var<private> EAC_MODS: array<i32, 128> = array<i32, 128>(
    -3, -6, -9, -15, 2, 5, 8, 14,
    -3, -7, -10, -13, 2, 6, 9, 12,
    -2, -5, -8, -13, 1, 4, 7, 12,
    -2, -4, -6, -13, 1, 3, 5, 12,
    -3, -6, -8, -12, 2, 5, 7, 11,
    -3, -7, -9, -11, 2, 6, 8, 10,
    -4, -7, -8, -11, 3, 6, 7, 10,
    -3, -5, -8, -11, 2, 4, 7, 10,
    -2, -6, -8, -10, 1, 5, 7, 9,
    -2, -5, -8, -10, 1, 4, 7, 9,
    -2, -4, -8, -10, 1, 3, 7, 9,
    -2, -5, -7, -10, 1, 4, 6, 9,
    -3, -4, -7, -10, 2, 3, 6, 9,
    -1, -2, -3, -10, 0, 1, 2, 9,
    -4, -6, -8, -9, 3, 5, 7, 8,
    -3, -5, -7, -9, 2, 4, 6, 8
);

var<private> tile_r11: array<u32, 16>;
var<private> tile_g11: array<u32, 16>;

fn load_r11(use_g: bool, idx: u32) -> u32 {
    if (use_g) {
        return tile_g11[idx];
    }
    return tile_r11[idx];
}

fn eval_eac11(
    base: i32,
    mult: u32,
    tbl: u32,
    use_g: bool,
    out_idx: ptr<function, array<u32, 16>>,
) -> f32 {
    let step_i: i32 = select(i32(mult) * 8, 1, mult == 0u);
    let b11: i32 = clamp(base, 0, 255) * 8 + 4;
    var pal: array<f32, 8> = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        let v: i32 = clamp(b11 + EAC_MODS[tbl * 8u + k] * step_i, 0, 2047);
        pal[k] = f32(v);
    }
    var sse: f32 = 0.0;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let x: f32 = f32(load_r11(use_g, i));
        var best_e: f32 = 1.0e30;
        var best_k: u32 = 0u;
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let d: f32 = x - pal[k];
            let e: f32 = d * d;
            if (e < best_e) {
                best_e = e;
                best_k = k;
            }
        }
        sse = sse + best_e;
        (*out_idx)[i] = best_k;
    }
    return sse;
}

fn pack_eac_be_words(base_u: u32, mult: u32, tbl: u32, row_idx: ptr<function, array<u32, 16>>) -> vec2<u32> {
    var hi24: u32 = 0u;
    var lo24: u32 = 0u;
    for (var x: u32 = 0u; x < 2u; x = x + 1u) {
        for (var y: u32 = 0u; y < 4u; y = y + 1u) {
            let col_i: u32 = x * 4u + y;
            let rm_i: u32 = y * 4u + x;
            let shift: u32 = ((7u - col_i) * 3u) & 31u;
            hi24 = hi24 | (((*row_idx)[rm_i] & 7u) << shift);
        }
    }
    for (var x: u32 = 2u; x < 4u; x = x + 1u) {
        for (var y: u32 = 0u; y < 4u; y = y + 1u) {
            let col_i: u32 = x * 4u + y;
            let rm_i: u32 = y * 4u + x;
            let shift: u32 = ((15u - col_i) * 3u) & 31u;
            lo24 = lo24 | (((*row_idx)[rm_i] & 7u) << shift);
        }
    }
    let b0: u32 = base_u & 0xFFu;
    let b1: u32 = ((mult & 0x0Fu) << 4u) | (tbl & 0x0Fu);
    let b2: u32 = (hi24 >> 16u) & 0xFFu;
    let b3: u32 = (hi24 >> 8u) & 0xFFu;
    let b4: u32 = hi24 & 0xFFu;
    let b5: u32 = (lo24 >> 16u) & 0xFFu;
    let b6: u32 = (lo24 >> 8u) & 0xFFu;
    let b7: u32 = lo24 & 0xFFu;
    let w0: u32 = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    let w1: u32 = b4 | (b5 << 8u) | (b6 << 16u) | (b7 << 24u);
    return vec2<u32>(w0, w1);
}

fn encode_eac_r11_chan(use_g: bool) -> vec2<u32> {
    var lo: u32 = 2047u;
    var hi: u32 = 0u;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let v: u32 = load_r11(use_g, i);
        lo = min(lo, v);
        hi = max(hi, v);
    }

    var best_idx: array<u32, 16> = array<u32, 16>(
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u
    );
    var cand_idx: array<u32, 16> = best_idx;

    if (lo == hi) {
        let base_c: i32 = clamp(i32(lo) / 8, 0, 255);
        let residual: i32 = i32(lo) - (base_c * 8 + 4);
        for (var tbl: u32 = 0u; tbl < 16u; tbl = tbl + 1u) {
            for (var k: u32 = 0u; k < 8u; k = k + 1u) {
                if (EAC_MODS[tbl * 8u + k] == residual) {
                    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
                        best_idx[i] = k;
                    }
                    return pack_eac_be_words(u32(base_c), 0u, tbl, &best_idx);
                }
            }
        }
    }

    let span: u32 = hi - lo;
    var best_sse: f32 = 1.0e30;
    var best_base: u32 = 0u;
    var best_mult: u32 = 1u;
    var best_tbl: u32 = 0u;

    for (var tbl: u32 = 0u; tbl < 16u; tbl = tbl + 1u) {
        let m_min: i32 = EAC_MODS[tbl * 8u + 3u];
        let m_max: i32 = EAC_MODS[tbl * 8u + 7u];
        let w: i32 = max(m_max - m_min, 1);
        let m0: u32 = u32(clamp(i32(round(f32(span) / (8.0 * f32(w)))), 1, 15));
        var mults: array<u32, 4> = array<u32, 4>(
            0u,
            max(m0, 2u) - 1u,
            m0,
            min(m0 + 1u, 15u)
        );
        let start_mi: u32 = select(1u, 0u, span <= 40u);
        for (var mi: u32 = start_mi; mi < 4u; mi = mi + 1u) {
            let mult: u32 = mults[mi];
            let step_i: i32 = select(i32(mult) * 8, 1, mult == 0u);
            let b_mid: i32 = clamp(
                i32(round((f32(lo + hi) * 0.5 - 4.0 - f32(m_min + m_max) * 0.5 * f32(step_i)) / 8.0)),
                0,
                255
            );
            let sse_mid: f32 = eval_eac11(b_mid, mult, tbl, use_g, &cand_idx);
            if (sse_mid < best_sse) {
                best_sse = sse_mid;
                best_base = u32(b_mid);
                best_mult = mult;
                best_tbl = tbl;
                best_idx = cand_idx;
            }
            if (lo == 0u) {
                let b_lo: i32 = clamp(i32(round((-4.0 - f32(m_min * step_i)) / 8.0)), 0, 255);
                let sse_lo: f32 = eval_eac11(b_lo, mult, tbl, use_g, &cand_idx);
                if (sse_lo < best_sse) {
                    best_sse = sse_lo;
                    best_base = u32(b_lo);
                    best_mult = mult;
                    best_tbl = tbl;
                    best_idx = cand_idx;
                }
            }
            if (hi == 2047u) {
                let b_hi: i32 = clamp(i32(round((2047.0 - 4.0 - f32(m_max * step_i)) / 8.0)), 0, 255);
                let sse_hi: f32 = eval_eac11(b_hi, mult, tbl, use_g, &cand_idx);
                if (sse_hi < best_sse) {
                    best_sse = sse_hi;
                    best_base = u32(b_hi);
                    best_mult = mult;
                    best_tbl = tbl;
                    best_idx = cand_idx;
                }
            }
        }
    }

    let b0: i32 = i32(best_base);
    let m0_w: u32 = best_mult;
    let t0_w: u32 = best_tbl;
    var db_list: array<i32, 4> = array<i32, 4>(-2, -1, 1, 2);
    for (var di: u32 = 0u; di < 4u; di = di + 1u) {
        let cb: i32 = clamp(b0 + db_list[di], 0, 255);
        let sse_d: f32 = eval_eac11(cb, m0_w, t0_w, use_g, &cand_idx);
        if (sse_d < best_sse) {
            best_sse = sse_d;
            best_base = u32(cb);
            best_idx = cand_idx;
        }
    }

    return pack_eac_be_words(best_base, best_mult, best_tbl, &best_idx);
}

@compute @workgroup_size(8, 8, 1)
fn cs_encode_eac_rg11(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bx: u32 = gid.x;
    let by: u32 = gid.y;
    if (bx >= params.blocks_x || by >= params.blocks_y) {
        return;
    }
    let max_x: i32 = i32(params.width) - 1;
    let max_y: i32 = i32(params.height) - 1;
    for (var py: u32 = 0u; py < 4u; py = py + 1u) {
        let sy: i32 = min(i32(by * 4u + py), max_y);
        for (var px: u32 = 0u; px < 4u; px = px + 1u) {
            let sx: i32 = min(i32(bx * 4u + px), max_x);
            let sample: vec4<f32> = textureLoad(src_tex, vec2<i32>(sx, sy), 0);
            let tidx: u32 = py * 4u + px;
            tile_r11[tidx] = u32(clamp(round(sample.r * 2047.0), 0.0, 2047.0));
            tile_g11[tidx] = u32(clamp(round(sample.g * 2047.0), 0.0, 2047.0));
        }
    }
    let rb: vec2<u32> = encode_eac_r11_chan(false);
    let gb: vec2<u32> = encode_eac_r11_chan(true);
    out_blocks[by * params.blocks_x + bx] = vec4<u32>(rb.x, rb.y, gb.x, gb.y);
}
"#;

/// `@compute @workgroup_size(8, 8, 1)` WGSL encoder for `Etc2Rgba8Unorm` (`16 B / 4x4 block`).
pub const ETC2_RGBA8_ENCODE_WGSL: &str = r#"
struct EncodeParams {
    width: u32,
    height: u32,
    blocks_x: u32,
    blocks_y: u32,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> out_blocks: array<vec4<u32>>;
@group(0) @binding(2) var<uniform> params: EncodeParams;

var<private> EAC_MODS: array<i32, 128> = array<i32, 128>(
    -3, -6, -9, -15, 2, 5, 8, 14,
    -3, -7, -10, -13, 2, 6, 9, 12,
    -2, -5, -8, -13, 1, 4, 7, 12,
    -2, -4, -6, -13, 1, 3, 5, 12,
    -3, -6, -8, -12, 2, 5, 7, 11,
    -3, -7, -9, -11, 2, 6, 8, 10,
    -4, -7, -8, -11, 3, 6, 7, 10,
    -3, -5, -8, -11, 2, 4, 7, 10,
    -2, -6, -8, -10, 1, 5, 7, 9,
    -2, -5, -8, -10, 1, 4, 7, 9,
    -2, -4, -8, -10, 1, 3, 7, 9,
    -2, -5, -7, -10, 1, 4, 6, 9,
    -3, -4, -7, -10, 2, 3, 6, 9,
    -1, -2, -3, -10, 0, 1, 2, 9,
    -4, -6, -8, -9, 3, 5, 7, 8,
    -3, -5, -7, -9, 2, 4, 6, 8
);

var<private> ETC1_MODS: array<i32, 16> = array<i32, 16>(
    2, 8, 5, 17, 9, 29, 13, 42,
    18, 60, 24, 80, 33, 106, 47, 183
);

var<private> tile_rgba: array<vec4<u32>, 16>;

fn eval_eac_alpha(base: i32, mult: u32, tbl: u32, out_idx: ptr<function, array<u32, 16>>) -> f32 {
    let m: i32 = i32(mult);
    let b: i32 = clamp(base, 0, 255);
    var pal: array<f32, 8> = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        pal[k] = f32(clamp(b + EAC_MODS[tbl * 8u + k] * m, 0, 255));
    }
    var sse: f32 = 0.0;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let x: f32 = f32(tile_rgba[i].w);
        var best_e: f32 = 1.0e30;
        var best_k: u32 = 0u;
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let d: f32 = x - pal[k];
            let e: f32 = d * d;
            if (e < best_e) {
                best_e = e;
                best_k = k;
            }
        }
        sse = sse + best_e;
        (*out_idx)[i] = best_k;
    }
    return sse;
}

fn pack_eac_alpha_be(base_u: u32, mult: u32, tbl: u32, row_idx: ptr<function, array<u32, 16>>) -> vec2<u32> {
    var hi24: u32 = 0u;
    var lo24: u32 = 0u;
    for (var x: u32 = 0u; x < 2u; x = x + 1u) {
        for (var y: u32 = 0u; y < 4u; y = y + 1u) {
            let col_i: u32 = x * 4u + y;
            let rm_i: u32 = y * 4u + x;
            let shift: u32 = ((7u - col_i) * 3u) & 31u;
            hi24 = hi24 | (((*row_idx)[rm_i] & 7u) << shift);
        }
    }
    for (var x: u32 = 2u; x < 4u; x = x + 1u) {
        for (var y: u32 = 0u; y < 4u; y = y + 1u) {
            let col_i: u32 = x * 4u + y;
            let rm_i: u32 = y * 4u + x;
            let shift: u32 = ((15u - col_i) * 3u) & 31u;
            lo24 = lo24 | (((*row_idx)[rm_i] & 7u) << shift);
        }
    }
    let b0: u32 = base_u & 0xFFu;
    let b1: u32 = ((mult & 0x0Fu) << 4u) | (tbl & 0x0Fu);
    let b2: u32 = (hi24 >> 16u) & 0xFFu;
    let b3: u32 = (hi24 >> 8u) & 0xFFu;
    let b4: u32 = hi24 & 0xFFu;
    let b5: u32 = (lo24 >> 16u) & 0xFFu;
    let b6: u32 = (lo24 >> 8u) & 0xFFu;
    let b7: u32 = lo24 & 0xFFu;
    return vec2<u32>(
        b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u),
        b4 | (b5 << 8u) | (b6 << 16u) | (b7 << 24u)
    );
}

fn encode_eac_alpha() -> vec2<u32> {
    var lo: u32 = 255u;
    var hi: u32 = 0u;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let a: u32 = tile_rgba[i].w;
        lo = min(lo, a);
        hi = max(hi, a);
    }
    var best_idx: array<u32, 16> = array<u32, 16>(
        4u, 4u, 4u, 4u, 4u, 4u, 4u, 4u, 4u, 4u, 4u, 4u, 4u, 4u, 4u, 4u
    );
    if (lo == hi) {
        return pack_eac_alpha_be(lo, 1u, 13u, &best_idx);
    }

    var cand_idx: array<u32, 16> = best_idx;
    let span: u32 = hi - lo;
    var best_sse: f32 = 1.0e30;
    var best_base: u32 = lo;
    var best_mult: u32 = 1u;
    var best_tbl: u32 = 0u;

    for (var tbl: u32 = 0u; tbl < 16u; tbl = tbl + 1u) {
        let m_min: i32 = EAC_MODS[tbl * 8u + 3u];
        let m_max: i32 = EAC_MODS[tbl * 8u + 7u];
        let w: i32 = max(m_max - m_min, 1);
        let m0: u32 = u32(clamp(i32(round(f32(span) / f32(w))), 1, 15));
        var mults: array<u32, 3> = array<u32, 3>(max(m0, 2u) - 1u, m0, min(m0 + 1u, 15u));
        for (var mi: u32 = 0u; mi < 3u; mi = mi + 1u) {
            let mult: u32 = mults[mi];
            let b_mid: i32 = clamp(
                i32(round(f32(lo + hi) * 0.5 - f32(m_min + m_max) * 0.5 * f32(mult))),
                0,
                255
            );
            let sse_mid: f32 = eval_eac_alpha(b_mid, mult, tbl, &cand_idx);
            if (sse_mid < best_sse) {
                best_sse = sse_mid;
                best_base = u32(b_mid);
                best_mult = mult;
                best_tbl = tbl;
                best_idx = cand_idx;
            }
            if (lo == 0u) {
                let b_lo: i32 = clamp(-(m_min * i32(mult)), 0, 255);
                let sse_lo: f32 = eval_eac_alpha(b_lo, mult, tbl, &cand_idx);
                if (sse_lo < best_sse) {
                    best_sse = sse_lo;
                    best_base = u32(b_lo);
                    best_mult = mult;
                    best_tbl = tbl;
                    best_idx = cand_idx;
                }
            }
            if (hi == 255u) {
                let b_hi: i32 = clamp(255 - m_max * i32(mult), 0, 255);
                let sse_hi: f32 = eval_eac_alpha(b_hi, mult, tbl, &cand_idx);
                if (sse_hi < best_sse) {
                    best_sse = sse_hi;
                    best_base = u32(b_hi);
                    best_mult = mult;
                    best_tbl = tbl;
                    best_idx = cand_idx;
                }
            }
        }
    }

    let b0: i32 = i32(best_base);
    let m0_w: u32 = best_mult;
    let t0_w: u32 = best_tbl;
    var db_list: array<i32, 4> = array<i32, 4>(-2, -1, 1, 2);
    for (var di: u32 = 0u; di < 4u; di = di + 1u) {
        let cb: i32 = clamp(b0 + db_list[di], 0, 255);
        let sse_d: f32 = eval_eac_alpha(cb, m0_w, t0_w, &cand_idx);
        if (sse_d < best_sse) {
            best_sse = sse_d;
            best_base = u32(cb);
            best_idx = cand_idx;
        }
    }

    return pack_eac_alpha_be(best_base, best_mult, best_tbl, &best_idx);
}

fn eval_etc2_subblock(
    base_rgb: vec3<i32>,
    sub_cols: ptr<function, array<u32, 8>>,
    out_cw: ptr<function, u32>,
    out_msb: ptr<function, array<u32, 8>>,
    out_lsb: ptr<function, array<u32, 8>>,
) -> f32 {
    var best_sse: f32 = 1.0e30;
    for (var cw: u32 = 0u; cw < 8u; cw = cw + 1u) {
        let m0: i32 = ETC1_MODS[cw * 2u];
        let m1: i32 = ETC1_MODS[cw * 2u + 1u];
        var deltas: array<i32, 4> = array<i32, 4>(-m1, -m0, m0, m1);
        var mbits: array<u32, 4> = array<u32, 4>(1u, 1u, 0u, 0u);
        var lbits: array<u32, 4> = array<u32, 4>(1u, 0u, 0u, 1u);
        var sse: f32 = 0.0;
        var cur_msb: array<u32, 8> = array<u32, 8>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        var cur_lsb: array<u32, 8> = array<u32, 8>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        for (var k: u32 = 0u; k < 8u; k = k + 1u) {
            let col_i: u32 = (*sub_cols)[k];
            let x: u32 = col_i / 4u;
            let y: u32 = col_i % 4u;
            let px: vec3<f32> = vec3<f32>(tile_rgba[y * 4u + x].xyz);
            var best_e: f32 = 1.0e30;
            var best_t: u32 = 0u;
            for (var t: u32 = 0u; t < 4u; t = t + 1u) {
                let d: i32 = deltas[t];
                let c_rgb: vec3<f32> = vec3<f32>(
                    f32(clamp(base_rgb.x + d, 0, 255)),
                    f32(clamp(base_rgb.y + d, 0, 255)),
                    f32(clamp(base_rgb.z + d, 0, 255))
                );
                let diff: vec3<f32> = px - c_rgb;
                let e: f32 = dot(diff, diff);
                if (e < best_e) {
                    best_e = e;
                    best_t = t;
                }
            }
            sse = sse + best_e;
            cur_msb[k] = mbits[best_t];
            cur_lsb[k] = lbits[best_t];
        }
        if (sse < best_sse) {
            best_sse = sse;
            *out_cw = cw;
            *out_msb = cur_msb;
            *out_lsb = cur_lsb;
        }
    }
    return best_sse;
}

fn encode_etc2_rgb() -> vec2<u32> {
    var best_sse: f32 = 1.0e30;
    var best_h0: u32 = 0u;
    var best_h1: u32 = 0u;
    var best_h2: u32 = 0u;
    var best_h3: u32 = 0u;
    var best_mp: u32 = 0u;
    var best_lp: u32 = 0u;

    for (var flip_i: u32 = 0u; flip_i < 2u; flip_i = flip_i + 1u) {
        let flip: bool = flip_i == 1u;
        var s0_cols: array<u32, 8> = array<u32, 8>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        var s1_cols: array<u32, 8> = array<u32, 8>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        var len0: u32 = 0u;
        var len1: u32 = 0u;
        var sum0: vec3<f32> = vec3<f32>(0.0);
        var sum1: vec3<f32> = vec3<f32>(0.0);

        for (var col_i: u32 = 0u; col_i < 16u; col_i = col_i + 1u) {
            let x: u32 = col_i / 4u;
            let y: u32 = col_i % 4u;
            let px: vec3<f32> = vec3<f32>(tile_rgba[y * 4u + x].xyz);
            let is_s1: bool = select(x >= 2u, y >= 2u, flip);
            if (!is_s1) {
                s0_cols[len0] = col_i;
                len0 = len0 + 1u;
                sum0 = sum0 + px;
            } else {
                s1_cols[len1] = col_i;
                len1 = len1 + 1u;
                sum1 = sum1 + px;
            }
        }
        let mean0: vec3<f32> = sum0 * 0.125;
        let mean1: vec3<f32> = sum1 * 0.125;

        let q0_4: vec3<u32> = vec3<u32>(clamp(round(mean0 / vec3<f32>(17.0)), vec3<f32>(0.0), vec3<f32>(15.0)));
        let q1_4: vec3<u32> = vec3<u32>(clamp(round(mean1 / vec3<f32>(17.0)), vec3<f32>(0.0), vec3<f32>(15.0)));
        let ib0: vec3<i32> = vec3<i32>(q0_4 * vec3<u32>(17u));
        let ib1: vec3<i32> = vec3<i32>(q1_4 * vec3<u32>(17u));

        var cw0_i: u32 = 0u;
        var cw1_i: u32 = 0u;
        var msb0_i: array<u32, 8> = array<u32, 8>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        var lsb0_i: array<u32, 8> = msb0_i;
        var msb1_i: array<u32, 8> = msb0_i;
        var lsb1_i: array<u32, 8> = msb0_i;
        let sse_i: f32 = eval_etc2_subblock(ib0, &s0_cols, &cw0_i, &msb0_i, &lsb0_i)
            + eval_etc2_subblock(ib1, &s1_cols, &cw1_i, &msb1_i, &lsb1_i);
        if (sse_i < best_sse) {
            best_sse = sse_i;
            best_h0 = (q0_4.x << 4u) | q1_4.x;
            best_h1 = (q0_4.y << 4u) | q1_4.y;
            best_h2 = (q0_4.z << 4u) | q1_4.z;
            best_h3 = (cw0_i << 5u) | (cw1_i << 2u) | flip_i;
            var mp: u32 = 0u;
            var lp: u32 = 0u;
            for (var k: u32 = 0u; k < 8u; k = k + 1u) {
                mp = mp | (msb0_i[k] << (s0_cols[k] & 31u)) | (msb1_i[k] << (s1_cols[k] & 31u));
                lp = lp | (lsb0_i[k] << (s0_cols[k] & 31u)) | (lsb1_i[k] << (s1_cols[k] & 31u));
            }
            best_mp = mp;
            best_lp = lp;
        }

        let p0_5: vec3<i32> = vec3<i32>(clamp(round(mean0 * (31.0 / 255.0)), vec3<f32>(0.0), vec3<f32>(31.0)));
        let p1_5: vec3<i32> = vec3<i32>(clamp(round(mean1 * (31.0 / 255.0)), vec3<f32>(0.0), vec3<f32>(31.0)));
        let d_raw: vec3<i32> = clamp(p1_5 - p0_5, vec3<i32>(-4), vec3<i32>(3));
        let d_3: vec3<i32> = clamp(d_raw, -p0_5, vec3<i32>(31) - p0_5);
        let q1_5: vec3<i32> = p0_5 + d_3;
        let db0: vec3<i32> = p0_5 * vec3<i32>(8) + p0_5 / vec3<i32>(4);
        let db1: vec3<i32> = q1_5 * vec3<i32>(8) + q1_5 / vec3<i32>(4);

        var cw0_d: u32 = 0u;
        var cw1_d: u32 = 0u;
        var msb0_d: array<u32, 8> = array<u32, 8>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
        var lsb0_d: array<u32, 8> = msb0_d;
        var msb1_d: array<u32, 8> = msb0_d;
        var lsb1_d: array<u32, 8> = msb0_d;
        let sse_d: f32 = eval_etc2_subblock(db0, &s0_cols, &cw0_d, &msb0_d, &lsb0_d)
            + eval_etc2_subblock(db1, &s1_cols, &cw1_d, &msb1_d, &lsb1_d);
        if (sse_d < best_sse) {
            best_sse = sse_d;
            let dx_u: u32 = u32(select(d_3.x, d_3.x + 8, d_3.x < 0)) & 7u;
            let dy_u: u32 = u32(select(d_3.y, d_3.y + 8, d_3.y < 0)) & 7u;
            let dz_u: u32 = u32(select(d_3.z, d_3.z + 8, d_3.z < 0)) & 7u;
            best_h0 = (u32(p0_5.x) << 3u) | dx_u;
            best_h1 = (u32(p0_5.y) << 3u) | dy_u;
            best_h2 = (u32(p0_5.z) << 3u) | dz_u;
            best_h3 = (cw0_d << 5u) | (cw1_d << 2u) | 2u | flip_i;
            var mp: u32 = 0u;
            var lp: u32 = 0u;
            for (var k: u32 = 0u; k < 8u; k = k + 1u) {
                mp = mp | (msb0_d[k] << (s0_cols[k] & 31u)) | (msb1_d[k] << (s1_cols[k] & 31u));
                lp = lp | (lsb0_d[k] << (s0_cols[k] & 31u)) | (lsb1_d[k] << (s1_cols[k] & 31u));
            }
            best_mp = mp;
            best_lp = lp;
        }
    }

    let w2: u32 = (best_h0 & 0xFFu)
        | ((best_h1 & 0xFFu) << 8u)
        | ((best_h2 & 0xFFu) << 16u)
        | ((best_h3 & 0xFFu) << 24u);
    let r4: u32 = (best_mp >> 8u) & 0xFFu;
    let r5: u32 = best_mp & 0xFFu;
    let r6: u32 = (best_lp >> 8u) & 0xFFu;
    let r7: u32 = best_lp & 0xFFu;
    let w3: u32 = r4 | (r5 << 8u) | (r6 << 16u) | (r7 << 24u);
    return vec2<u32>(w2, w3);
}

@compute @workgroup_size(8, 8, 1)
fn cs_encode_etc2_rgba8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bx: u32 = gid.x;
    let by: u32 = gid.y;
    if (bx >= params.blocks_x || by >= params.blocks_y) {
        return;
    }
    let max_x: i32 = i32(params.width) - 1;
    let max_y: i32 = i32(params.height) - 1;
    for (var py: u32 = 0u; py < 4u; py = py + 1u) {
        let sy: i32 = min(i32(by * 4u + py), max_y);
        for (var px: u32 = 0u; px < 4u; px = px + 1u) {
            let sx: i32 = min(i32(bx * 4u + px), max_x);
            let sample: vec4<f32> = textureLoad(src_tex, vec2<i32>(sx, sy), 0);
            tile_rgba[py * 4u + px] = vec4<u32>(
                clamp(round(sample * 255.0), vec4<f32>(0.0), vec4<f32>(255.0))
            );
        }
    }
    let ab: vec2<u32> = encode_eac_alpha();
    let cb: vec2<u32> = encode_etc2_rgb();
    out_blocks[by * params.blocks_x + bx] = vec4<u32>(ab.x, ab.y, cb.x, cb.y);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn validate_wgsl_compute(format: GpuBlockEncodeFormat) {
        let src = format.wgsl_source();
        let module = prism::front::wgsl::parse_str(src).unwrap_or_else(|err| {
            panic!(
                "{:?} WGSL failed to parse:\n{}",
                format,
                err.emit_to_string(src)
            )
        });
        let mut validator = prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::default(),
        );
        let _info = validator
            .validate(&module)
            .unwrap_or_else(|err| panic!("{:?} WGSL failed Prism validation: {err:?}", format));

        assert_eq!(module.entry_points.len(), 1);
        let ep = &module.entry_points[0];
        assert_eq!(ep.name, format.entry_point());
        assert_eq!(ep.stage, prism::ShaderStage::Compute);
        assert_eq!(ep.workgroup_size, [8, 8, 1]);
    }

    #[test]
    fn all_four_compute_block_encoders_parse_and_validate_with_prism() {
        validate_wgsl_compute(GpuBlockEncodeFormat::Bc3RgbaUnorm);
        validate_wgsl_compute(GpuBlockEncodeFormat::Bc5RgUnorm);
        validate_wgsl_compute(GpuBlockEncodeFormat::Etc2Rgba8Unorm);
        validate_wgsl_compute(GpuBlockEncodeFormat::EacRg11Unorm);
    }

    #[test]
    fn gpu_block_encode_params_abi_and_dispatch() {
        assert_eq!(GpuBlockEncodeParams::from_dimensions(0, 16), None);
        let p = GpuBlockEncodeParams::from_dimensions(1920, 1080).unwrap();
        assert_eq!(p.blocks_x, 480);
        assert_eq!(p.blocks_y, 270);
        assert_eq!(p.output_byte_len(), Some(480 * 270 * 16));
        assert_eq!(p.workgroup_dispatch(), [60, 34, 1]);
    }
}
