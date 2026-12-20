// WP-SOTA-15 Hierarchical-Z Min-Depth Mip Pyramid Builder (R32Float).
// Level 0 copies Depth32Float scene depth; Levels 1..M compute 2x2 conservative min depth.

@group(0) @binding(0) var src_depth_2d: texture_depth_2d;
@group(0) @binding(1) var dst_hzb_mip: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_hzb_copy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dims = textureDimensions(dst_hzb_mip);
    if (gid.x >= dst_dims.x || gid.y >= dst_dims.y) { return; }
    let src_dims = textureDimensions(src_depth_2d, 0);
    let sx = min(gid.x, src_dims.x - 1u);
    let sy = min(gid.y, src_dims.y - 1u);
    let d = textureLoad(src_depth_2d, vec2<i32>(i32(sx), i32(sy)), 0);
    textureStore(dst_hzb_mip, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(d, 0.0, 0.0, 1.0));
}

@group(0) @binding(2) var src_hzb_prev: texture_2d<f32>;

@compute @workgroup_size(8, 8, 1)
fn cs_hzb_downsample(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dims = textureDimensions(dst_hzb_mip);
    if (gid.x >= dst_dims.x || gid.y >= dst_dims.y) { return; }
    let src_dims = textureDimensions(src_hzb_prev, 0);
    let x0 = min(gid.x * 2u, src_dims.x - 1u);
    let y0 = min(gid.y * 2u, src_dims.y - 1u);
    let x1 = min(x0 + 1u, src_dims.x - 1u);
    let y1 = min(y0 + 1u, src_dims.y - 1u);
    let d00 = textureLoad(src_hzb_prev, vec2<i32>(i32(x0), i32(y0)), 0).r;
    let d10 = textureLoad(src_hzb_prev, vec2<i32>(i32(x1), i32(y0)), 0).r;
    let d01 = textureLoad(src_hzb_prev, vec2<i32>(i32(x0), i32(y1)), 0).r;
    let d11 = textureLoad(src_hzb_prev, vec2<i32>(i32(x1), i32(y1)), 0).r;
    let dmin = min(min(d00, d10), min(d01, d11));
    textureStore(dst_hzb_mip, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(dmin, 0.0, 0.0, 1.0));
}
