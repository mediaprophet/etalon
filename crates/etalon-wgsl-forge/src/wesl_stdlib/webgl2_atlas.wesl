// OUT-06 (`etalon::out::webgl2_single_tu_compat_atlas`)
// Single-Texture-Unit (`1-TU`) Morton Z-order compat atlas for ultra-constrained H0 mobile WebGL2 clients.
// Packs 2x2 sub-tiles inside one RGBA8/RGBA16F texture unit:
//   Sub-tile (0,0) [Morton 0]: Jakob-Hanika .emf visible basis (c0, c1, c2) + roughness
//   Sub-tile (1,0) [Morton 1]: Octahedral normal (nx, ny) + NIR 850nm + SWIR 1610nm
//   Sub-tile (0,1) [Morton 2]: Cauchy IOR (A-1.0, B_um2*10) + LWIR emissivity + Schema 134 mask_norm
//   Sub-tile (1,1) [Morton 3]: Ambient occlusion + subsurface thickness + Stokes DoLP + confidence

import etalon::std::math::{oct_decode_normal};

struct WebGl2MortonAtlasSample {
    emf_basis_c012: vec3<f32>,
    roughness: f32,
    normal: vec3<f32>,
    nir_850: f32,
    swir_1610: f32,
    ior_a: f32,
    ior_b_um2: f32,
    lwir_emissivity: f32,
    schema134_mask: u32,
    ao: f32,
    sss_thickness: f32,
    stokes_dolp: f32,
    confidence: f32,
}

fn morton_encode_2d_u16(xy: vec2<u32>) -> u32 {
    var x = xy.x & 0x0000FFFFu;
    var y = xy.y & 0x0000FFFFu;
    x = (x | (x << 8u)) & 0x00FF00FFu;
    x = (x | (x << 4u)) & 0x0F0F0F0Fu;
    x = (x | (x << 2u)) & 0x33333333u;
    x = (x | (x << 1u)) & 0x55555555u;
    y = (y | (y << 8u)) & 0x00FF00FFu;
    y = (y | (y << 4u)) & 0x0F0F0F0Fu;
    y = (y | (y << 2u)) & 0x33333333u;
    y = (y | (y << 1u)) & 0x55555555u;
    return x | (y << 1u);
}

fn morton_tile_origin_uv(tile_id: u32, tiles_per_side_log2: u32) -> vec2<f32> {
    let side = f32(1u << min(tiles_per_side_log2, 8u));
    var x = tile_id & 0x55555555u;
    var y = (tile_id >> 1u) & 0x55555555u;
    x = (x | (x >> 1u)) & 0x33333333u;
    x = (x | (x >> 2u)) & 0x0F0F0F0Fu;
    x = (x | (x >> 4u)) & 0x00FF00FFu;
    x = (x | (x >> 8u)) & 0x0000FFFFu;
    y = (y | (y >> 1u)) & 0x33333333u;
    y = (y | (y >> 2u)) & 0x0F0F0F0Fu;
    y = (y | (y >> 4u)) & 0x00FF00FFu;
    y = (y | (y >> 8u)) & 0x0000FFFFu;
    return vec2<f32>(f32(x), f32(y)) / max(side, 1.0);
}

fn sample_webgl2_single_tu_atlas(
    atlas_tex: texture_2d<f32>,
    atlas_samp: sampler,
    local_uv: vec2<f32>,
    tile_id: u32,
    tiles_per_side_log2: u32
) -> WebGl2MortonAtlasSample {
    let side = f32(1u << min(tiles_per_side_log2, 8u));
    let tile_span = 1.0 / max(side, 1.0);
    let sub_span = tile_span * 0.5;
    // Half-texel inset inside each 2x2 sub-quadrant prevents bilinear cross-channel bleed.
    let uv_clamped = clamp(fract(local_uv), vec2<f32>(0.02), vec2<f32>(0.98)) * sub_span;
    let base_uv = morton_tile_origin_uv(tile_id, tiles_per_side_log2);

    let q0 = textureSampleLevel(atlas_tex, atlas_samp, base_uv + uv_clamped, 0.0);
    let q1 = textureSampleLevel(atlas_tex, atlas_samp, base_uv + vec2<f32>(sub_span, 0.0) + uv_clamped, 0.0);
    let q2 = textureSampleLevel(atlas_tex, atlas_samp, base_uv + vec2<f32>(0.0, sub_span) + uv_clamped, 0.0);
    let q3 = textureSampleLevel(atlas_tex, atlas_samp, base_uv + vec2<f32>(sub_span, sub_span) + uv_clamped, 0.0);

    var s: WebGl2MortonAtlasSample;
    s.emf_basis_c012 = fma(q0.xyz, vec3<f32>(16.0), vec3<f32>(-8.0));
    s.roughness = clamp(q0.w, 0.04, 1.0);
    s.normal = oct_decode_normal(fma(q1.xy, vec2<f32>(2.0), vec2<f32>(-1.0)));
    s.nir_850 = clamp(q1.z, 0.0, 1.0);
    s.swir_1610 = clamp(q1.w, 0.0, 1.0);
    s.ior_a = 1.0 + q2.x * 1.6;
    s.ior_b_um2 = q2.y * 0.05;
    s.lwir_emissivity = clamp(q2.z, 0.0, 1.0);
    s.schema134_mask = u32(round(clamp(q2.w, 0.0, 1.0) * 127.0));
    s.ao = clamp(q3.x, 0.0, 1.0);
    s.sss_thickness = clamp(q3.y, 0.0, 1.0);
    s.stokes_dolp = clamp(q3.z, 0.0, 1.0);
    s.confidence = clamp(q3.w, 0.0, 1.0);
    return s;
}
