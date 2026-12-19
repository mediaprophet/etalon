// ============================================================================
// QUALIA-CORE-DB — GPU-Driven Slab Indirect Culling, 2-Phase HZB Occlusion &
// Compacted `SlabInstanceVertex` + `DrawIndexedIndirectCommand` Stream Emitter
// (`slab_cull_indirect.wgsl`, WP-SOTA-10).
//
// Evaluates 100% on GPU:
//   1. PGA Motor world bounding sphere transform
//   2. 6-Plane Frustum Culling
//   3. Screen-Space Projected Radius Sub-Pixel Culling
//   4. 2-Phase HZB Depth-Pyramid Occlusion Culling (viewport-to-HZB texel scaled)
//   5. 4-Tier LOD Selection with Hysteresis & RepresentationPolicy overrides
//   6. Compacts visible `SlabInstanceVertexGpu` into STORAGE|VERTEX buffer and
//      emits `DrawIndexedIndirectCommandGpu` into separate opaque & alpha-mask
//      STORAGE|INDIRECT buffers for direct `pass.draw_indexed_indirect(...)`.
// ============================================================================

struct CullUniforms {
    view_proj: mat4x4<f32>,
    view_matrix: mat4x4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
    camera_pos_and_focal_px: vec4<f32>,
    viewport_and_hzb_dims: vec4<f32>,
    lod_thresholds_px: vec4<f32>,
    counts_and_flags: vec4<u32>,
};

struct SlabInstanceVertexGpu {
    m0: vec4<f32>,
    m1: vec4<f32>,
    m2: vec4<f32>,
    tint_lod: vec4<f32>,
    pbr_flags: vec4<f32>,
    extra: vec4<f32>,
};

// 176-byte combined cull descriptor + source instance vertex.
struct SlabCullInputGpu {
    // 80-byte InstanceCullDescriptorGpu
    r: vec4<f32>,
    d: vec4<f32>,
    scale_radius: vec4<f32>,
    // x = asset_slot, y = (alpha_tested_bit | (rep_policy << 16)), z = reserved, w = reserved
    packed_ids: vec4<u32>,
    epistemic_and_lod: vec4<f32>,
    // 96-byte SlabInstanceVertexGpu
    vertex: SlabInstanceVertexGpu,
};

struct SubmeshSliceGpu {
    first_index: u32,
    index_count: u32,
    base_vertex: i32,
    rep_kind: u32,
    aabb_min: vec4<f32>,
    aabb_max: vec4<f32>,
};

struct ResidentAssetEntryGpu {
    lods: array<SubmeshSliceGpu, 4>,
    impostor_atlas_uv: vec4<f32>,
    bounding_sphere: vec4<f32>,
    surfel_slice_offset: u32,
    surfel_count: u32,
    sdf_brick_offset: u32,
    asset_id: u32,
    packed_header_indices: u32,
    packed_impostor_and_flags: u32,
    total_vertex_offset: u32,
    total_vertex_count: u32,
};

struct DrawIndexedIndirectCommandGpu {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

// 48-byte GPU telemetry counters read back for verification.
struct SlabCullCountersGpu {
    opaque_cmd_count: atomic<u32>,
    alpha_cmd_count: atomic<u32>,
    visible_instances: atomic<u32>,
    frustum_culled: atomic<u32>,
    hzb_occluded: atomic<u32>,
    subpixel_culled: atomic<u32>,
    lod0_count: atomic<u32>,
    lod1_count: atomic<u32>,
    lod2_count: atomic<u32>,
    lod3_count: atomic<u32>,
    _pad0: u32,
    _pad1: u32,
};

const REP_POLICY_SURFEL: u32 = 3u;
const REP_POLICY_IMPOSTOR: u32 = 4u;
const REP_KIND_SGGX: u32 = 3u;
const REP_KIND_IMPOSTOR: u32 = 4u;

@group(0) @binding(0) var<uniform> u_cull: CullUniforms;
@group(0) @binding(1) var<storage, read> src_instances: array<SlabCullInputGpu>;
@group(0) @binding(2) var<storage, read> assets: array<ResidentAssetEntryGpu>;
@group(0) @binding(3) var<storage, read_write> opaque_draw_cmds: array<DrawIndexedIndirectCommandGpu>;
@group(0) @binding(4) var<storage, read_write> alpha_draw_cmds: array<DrawIndexedIndirectCommandGpu>;
@group(0) @binding(5) var<storage, read_write> out_instances: array<SlabInstanceVertexGpu>;
@group(0) @binding(6) var<storage, read_write> counters: SlabCullCountersGpu;
@group(0) @binding(7) var hzb_pyramid: texture_2d<f32>;

fn pga_origin(r: vec4<f32>, d: vec4<f32>) -> vec3<f32> {
    return 2.0 * (r.w * d.xyz - d.w * r.xyz + cross(d.xyz, r.xyz));
}

fn passes_frustum(center: vec3<f32>, radius: f32) -> bool {
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        let p = u_cull.frustum_planes[i];
        if (dot(p.xyz, center) + p.w < -radius) {
            return false;
        }
    }
    return true;
}

fn sample_hzb_lod(uv: vec2<f32>, mip: i32) -> f32 {
    let m = clamp(mip, 0, 6);
    var dims = vec2<f32>(textureDimensions(hzb_pyramid, 0));
    if (m == 0) {
        let t = clamp(vec2<i32>(uv * dims), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
        return textureLoad(hzb_pyramid, t, 0).r;
    } else if (m == 1) {
        dims = vec2<f32>(textureDimensions(hzb_pyramid, 1));
        let t = clamp(vec2<i32>(uv * dims), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
        return textureLoad(hzb_pyramid, t, 1).r;
    } else if (m == 2) {
        dims = vec2<f32>(textureDimensions(hzb_pyramid, 2));
        let t = clamp(vec2<i32>(uv * dims), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
        return textureLoad(hzb_pyramid, t, 2).r;
    } else if (m == 3) {
        dims = vec2<f32>(textureDimensions(hzb_pyramid, 3));
        let t = clamp(vec2<i32>(uv * dims), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
        return textureLoad(hzb_pyramid, t, 3).r;
    } else if (m == 4) {
        dims = vec2<f32>(textureDimensions(hzb_pyramid, 4));
        let t = clamp(vec2<i32>(uv * dims), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
        return textureLoad(hzb_pyramid, t, 4).r;
    } else if (m == 5) {
        dims = vec2<f32>(textureDimensions(hzb_pyramid, 5));
        let t = clamp(vec2<i32>(uv * dims), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
        return textureLoad(hzb_pyramid, t, 5).r;
    }
    dims = vec2<f32>(textureDimensions(hzb_pyramid, 6));
    let t = clamp(vec2<i32>(uv * dims), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
    return textureLoad(hzb_pyramid, t, 6).r;
}

fn passes_hzb(world_center: vec3<f32>, radius: f32) -> bool {
    if (u_cull.counts_and_flags.z == 0u) {
        return true;
    }
    let dist_z = length(world_center - u_cull.camera_pos_and_focal_px.xyz);
    if (dist_z <= radius + 0.25) {
        return true;
    }
    let clip = u_cull.view_proj * vec4<f32>(world_center, 1.0);
    if (clip.w <= 1e-4) {
        return true;
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
        return true;
    }
    let proj_radius_px = (radius * u_cull.camera_pos_and_focal_px.w) / max(dist_z, 0.1);
    let hzb_scale = u_cull.viewport_and_hzb_dims.w / max(u_cull.viewport_and_hzb_dims.y, 1.0);
    let footprint_hzb = max(proj_radius_px * 2.0 * hzb_scale, 1.0);
    let max_mip = f32(max(u_cull.counts_and_flags.y, 1u) - 1u);
    let mip_i32 = i32(clamp(ceil(log2(footprint_hzb)), 0.0, max_mip));
    let hzb_farthest = sample_hzb_lod(uv, mip_i32);

    let cam_dir = normalize(u_cull.camera_pos_and_focal_px.xyz - world_center);
    let nearest_clip = u_cull.view_proj * vec4<f32>(world_center + cam_dir * radius, 1.0);
    let nearest_depth = clamp(nearest_clip.z / max(nearest_clip.w, 1e-5), 0.0, 1.0);
    return nearest_depth <= (hzb_farthest + 1e-4);
}

fn pick_lod(proj_px: f32, prev_lod: u32) -> u32 {
    let t0 = u_cull.lod_thresholds_px.x;
    let t1 = u_cull.lod_thresholds_px.y;
    let t2 = u_cull.lod_thresholds_px.z;
    let h = 0.10;
    var tier: u32 = 3u;
    if (proj_px >= t0) { tier = 0u; }
    else if (proj_px >= t1) { tier = 1u; }
    else if (proj_px >= t2) { tier = 2u; }
    if (prev_lod == 0u && tier == 1u && proj_px >= t0 * (1.0 - h)) { return 0u; }
    if (prev_lod == 1u && tier == 0u && proj_px < t0 * (1.0 + h)) { return 1u; }
    if (prev_lod == 1u && tier == 2u && proj_px >= t1 * (1.0 - h)) { return 1u; }
    if (prev_lod == 2u && tier == 1u && proj_px < t1 * (1.0 + h)) { return 2u; }
    if (prev_lod == 2u && tier == 3u && proj_px >= t2 * (1.0 - h)) { return 2u; }
    if (prev_lod == 3u && tier == 2u && proj_px < t2 * (1.0 + h)) { return 3u; }
    return tier;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let instance_count = u_cull.counts_and_flags.x;
    if (idx >= instance_count) {
        return;
    }

    let inp = src_instances[idx];
    let max_scale = max(inp.scale_radius.x, max(inp.scale_radius.y, inp.scale_radius.z));
    let world_radius = max(inp.scale_radius.w * max_scale, 0.001);
    let world_center = pga_origin(inp.r, inp.d);

    if (!passes_frustum(world_center, world_radius)) {
        atomicAdd(&counters.frustum_culled, 1u);
        return;
    }

    let dist = max(length(world_center - u_cull.camera_pos_and_focal_px.xyz), 0.1);
    let raw_proj_px = (world_radius * u_cull.camera_pos_and_focal_px.w) / dist;
    let alpha_salience = clamp(inp.epistemic_and_lod.x, 0.05, 4.0);
    let sigma_spectral = max(inp.epistemic_and_lod.y, 0.0);
    let effective_proj_px = raw_proj_px * (sqrt(alpha_salience) / max(1.0 + 0.35 * sigma_spectral, 0.5));
    if (effective_proj_px < u_cull.lod_thresholds_px.w) {
        atomicAdd(&counters.subpixel_culled, 1u);
        return;
    }

    if (!passes_hzb(world_center, world_radius)) {
        atomicAdd(&counters.hzb_occluded, 1u);
        return;
    }

    let asset_slot = inp.packed_ids.x;
    let alpha_tested_in = (inp.packed_ids.y & 1u) != 0u;
    let rep_policy = (inp.packed_ids.y >> 16u) & 0xFFFFu;
    let prev_lod = min(u32(max(inp.epistemic_and_lod.z, 0.0)), 3u);
    var lod = pick_lod(effective_proj_px, prev_lod);
    if (rep_policy == REP_POLICY_IMPOSTOR) {
        lod = 2u;
    } else if (rep_policy == REP_POLICY_SURFEL) {
        lod = 3u;
    }

    let asset = assets[asset_slot];
    var slice = asset.lods[lod];
    if (slice.index_count == 0u) {
        lod = 0u;
        slice = asset.lods[0u];
    }
    if (slice.index_count == 0u) {
        return;
    }

    let out_slot = atomicAdd(&counters.visible_instances, 1u);
    if (out_slot >= arrayLength(&out_instances)) {
        return;
    }
    if (lod == 0u) { atomicAdd(&counters.lod0_count, 1u); }
    else if (lod == 1u) { atomicAdd(&counters.lod1_count, 1u); }
    else if (lod == 2u) { atomicAdd(&counters.lod2_count, 1u); }
    else { atomicAdd(&counters.lod3_count, 1u); }

    var vert = inp.vertex;
    vert.tint_lod.w = f32(lod);
    var is_alpha = alpha_tested_in;
    if (slice.rep_kind == REP_KIND_IMPOSTOR) {
        vert.extra.y = 2.0;
        is_alpha = true;
    } else if (slice.rep_kind == REP_KIND_SGGX) {
        vert.extra.y = 3.0;
        is_alpha = false;
    }

    let use_first_instance = u_cull.counts_and_flags.w != 0u;
    let vert_slot = select(idx, out_slot, use_first_instance);
    if (vert_slot < arrayLength(&out_instances)) {
        out_instances[vert_slot] = vert;
    }

    let cmd = DrawIndexedIndirectCommandGpu(
        slice.index_count,
        1u,
        slice.first_index,
        slice.base_vertex,
        select(0u, out_slot, use_first_instance),
    );
    if (is_alpha) {
        let cmd_slot = select(idx, atomicAdd(&counters.alpha_cmd_count, 1u), use_first_instance);
        if (cmd_slot < arrayLength(&alpha_draw_cmds)) {
            alpha_draw_cmds[cmd_slot] = cmd;
        }
    } else {
        let cmd_slot = select(idx, atomicAdd(&counters.opaque_cmd_count, 1u), use_first_instance);
        if (cmd_slot < arrayLength(&opaque_draw_cmds)) {
            opaque_draw_cmds[cmd_slot] = cmd;
        }
    }
}
