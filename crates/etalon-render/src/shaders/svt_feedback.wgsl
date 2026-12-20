// WP-SOTA-13 Quarter-Resolution GPU Mip-Feedback Pre-Pass (0 texture units).
// Preserves UDIM sheet coordinates (no fract collapse), supports instanced MeshInstance transforms,
// uses exact NPOT tile indexing, and emits packed (virtual_tex_id, tile_x, tile_y, mip) into Rgba16Uint.

struct CameraUniform {
    view_proj: mat4x4<f32>,
    camera_position: vec4<f32>,
    sun_direction: vec4<f32>,
    sun_and_ambient: vec4<f32>,
    viewport_and_time: vec4<f32>,
};

struct ModelUniform {
    model: mat4x4<f32>,
};

struct MeshInstance {
    world_from_local: mat4x4<f32>,
    normal_from_local: mat3x3<f32>,
    semantic_id: vec2<u32>,
    orientation_sign: f32,
    _padding: u32,
};

struct SvtFeedbackUniform {
    // [virtual_width, virtual_height, tile_size, inv_downsample_scale]
    virtual_dims_and_scale: vec4<f32>,
    // [virtual_tex_id, max_mip, udim_cols, udim_rows]
    ids_and_limits: vec4<u32>,
    // [uv_offset_x, uv_offset_y, uv_scale_x, uv_scale_y]
    uv_offset_scale: vec4<f32>,
    // [cos_rot, sin_rot, 0, 0]
    uv_rotation: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(1) @binding(0) var<uniform> model_u: ModelUniform;
@group(2) @binding(0) var<uniform> svt: SvtFeedbackUniform;
@group(3) @binding(0) var<storage, read> mesh_instances: array<MeshInstance>;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv0: vec2<f32>,
};

@vertex
fn vertex_main(
    @location(0) position: vec3<f32>,
    @location(1) uv0: vec2<f32>,
    @builtin(instance_index) instance_idx: u32,
) -> VertexOutput {
    var out: VertexOutput;
    let instance_count = arrayLength(&mesh_instances);
    let inst = mesh_instances[min(instance_idx, max(instance_count, 1u) - 1u)];
    let world = inst.world_from_local * (model_u.model * vec4<f32>(position, 1.0));
    out.clip_position = camera.view_proj * world;
    let scaled = uv0 * svt.uv_offset_scale.zw;
    let rotated = vec2<f32>(
        svt.uv_rotation.x * scaled.x - svt.uv_rotation.y * scaled.y,
        svt.uv_rotation.y * scaled.x + svt.uv_rotation.x * scaled.y
    );
    out.uv0 = rotated + svt.uv_offset_scale.xy;
    return out;
}

@fragment
fn fragment_main(input: VertexOutput) -> @location(0) vec4<u32> {
    let vtex_id = svt.ids_and_limits.x;
    if (vtex_id == 0u) {
        return vec4<u32>(0u, 0u, 0u, 0u);
    }
    let virt_dims = max(svt.virtual_dims_and_scale.xy, vec2<f32>(1.0));
    let tile_size = max(u32(round(svt.virtual_dims_and_scale.z)), 1u);
    let inv_scale = max(svt.virtual_dims_and_scale.w, 1e-4);
    let udim_grid = vec2<f32>(
        f32(max(svt.ids_and_limits.z, 1u)),
        f32(max(svt.ids_and_limits.w, 1u))
    );
    let is_udim = (svt.ids_and_limits.z > 1u) || (svt.ids_and_limits.w > 1u);

    // Map UDIM [0..udim_cols, 0..udim_rows] cleanly into [0..1] sheet space without fract collapse.
    let sheet_uv = select(
        input.uv0 - floor(input.uv0),
        clamp(input.uv0, vec2<f32>(0.0), udim_grid - vec2<f32>(1e-5)) / udim_grid,
        is_udim
    );
    let deriv_scale = (virt_dims / udim_grid) * inv_scale;
    let duv_dx = dpdx(input.uv0) * deriv_scale;
    let duv_dy = dpdy(input.uv0) * deriv_scale;
    let rho_sq = max(dot(duv_dx, duv_dx), dot(duv_dy, duv_dy));
    let max_mip_f = f32(svt.ids_and_limits.y);
    let mip_f = clamp(0.5 * log2(max(rho_sq, 1.0)), 0.0, max_mip_f);
    let mip = min(u32(floor(mip_f)), svt.ids_and_limits.y);

    // NPOT-safe texel-space tile indexing.
    let mip_w = max(u32(round(virt_dims.x)) >> mip, 1u);
    let mip_h = max(u32(round(virt_dims.y)) >> mip, 1u);
    let tiles_x = max((mip_w + tile_size - 1u) / tile_size, 1u);
    let tiles_y = max((mip_h + tile_size - 1u) / tile_size, 1u);

    let px_x = min(u32(floor(sheet_uv.x * f32(mip_w))), mip_w - 1u);
    let px_y = min(u32(floor(sheet_uv.y * f32(mip_h))), mip_h - 1u);
    let tile_x = min(px_x / tile_size, tiles_x - 1u);
    let tile_y = min(px_y / tile_size, tiles_y - 1u);

    return vec4<u32>(vtex_id, tile_x, tile_y, mip);
}
