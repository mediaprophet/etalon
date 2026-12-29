// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//
// WP-SOTA-14 GPU Hierarchical Meshlet Cluster DAG Screen-Space Error Cut.
// Evaluates watertight parent-group screen-space error bounds (`err_self <= threshold < err_parent`),
// optional normal-cone backface culling and sub-pixel projected diameter culling,
// and emits live DrawIndexedIndirectCommand records + atomic cut telemetry.

const MESHLET_FLAG_CONE_CULL: u32 = 1u;
const MESHLET_FLAG_SUBPIXEL_CULL: u32 = 2u;

struct MeshletClusterGpu {
    group_error_sphere: vec4<f32>,
    parent_error_sphere: vec4<f32>,
    error_params: vec4<f32>, // x = lod_error_self_m, y = lod_error_parent_m, z = cone_cutoff (sin half-angle in (0, 1); <= 0 or >= 1 disables), w = packed SNORM8x3 cone axis
    draw_meta: vec4<u32>,    // x = first_index, y = index_count, z = lod_level, w = cohort_id
    dag_meta: vec4<u32>,     // x = group_id, y = parent_group_id, z = cluster_id, w = material_slot
};

struct MeshletCutUniform {
    camera_pos_and_proj_scale: vec4<f32>, // xyz = camera eye, w = 0.5 * viewport_h / tan(0.5 * fov_y)
    error_params: vec4<f32>,              // x = error_threshold_px, y = min_subpixel_px
    counts: vec4<u32>,                    // x = cluster_count, y = uses_first_instance
    reserved: vec4<u32>,                  // x = cull flags (MESHLET_FLAG_*)
};

struct DrawIndexedIndirectCommand {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

struct MeshletCutCounters {
    selected_clusters: atomic<u32>,
    selected_triangles: atomic<u32>,
    max_error_px_milli: atomic<u32>,
    total_clusters: atomic<u32>,
    lod0_count: atomic<u32>,
    lod1_count: atomic<u32>,
    lod2_count: atomic<u32>,
    lod3_count: atomic<u32>,
};

@group(0) @binding(0) var<uniform> cut_u: MeshletCutUniform;
@group(0) @binding(1) var<storage, read> clusters: array<MeshletClusterGpu>;
@group(0) @binding(2) var<storage, read_write> draw_cmds: array<DrawIndexedIndirectCommand>;
@group(0) @binding(3) var<storage, read_write> counters: MeshletCutCounters;

fn project_error_px(sphere: vec4<f32>, error_m: f32, cam_pos: vec3<f32>, proj_scale: f32) -> f32 {
    if (!(error_m >= 0.0)) {
        return 1.0e30;
    }
    if (error_m <= 0.0) {
        return 0.0;
    }
    if (error_m >= 1.0e20) {
        return 1.0e30;
    }
    // Fail-safe positive projection scale so invalid proj_scale <= 0 never blanks the cut.
    let safe_proj = select(1.0, proj_scale, proj_scale > 0.0);
    let dist = max(length(sphere.xyz - cam_pos) - max(sphere.w, 0.0), 1.0e-3);
    return (error_m / dist) * safe_proj;
}

fn decode_packed_cone_axis(packed_bits: u32) -> vec3<f32> {
    let ix = bitcast<i32>(packed_bits << 24u) >> 24u;
    let iy = bitcast<i32>(packed_bits << 16u) >> 24u;
    let iz = bitcast<i32>(packed_bits << 8u) >> 24u;
    return vec3<f32>(f32(ix), f32(iy), f32(iz)) * (1.0 / 127.0);
}

fn is_meshlet_cone_backface(cone_axis: vec3<f32>, cone_cutoff: f32, view_dir: vec3<f32>) -> bool {
    if (!(cone_cutoff > 0.0 && cone_cutoff < 1.0)) {
        return false;
    }
    let axis_len_sq = dot(cone_axis, cone_axis);
    let view_len_sq = dot(view_dir, view_dir);
    if (!(axis_len_sq > 1.0e-6 && view_len_sq > 1.0e-6)) {
        return false;
    }
    let axis_n = cone_axis * inverseSqrt(axis_len_sq);
    let view_n = view_dir * inverseSqrt(view_len_sq);
    return dot(axis_n, view_n) > cone_cutoff;
}

fn is_meshlet_subpixel(sphere: vec4<f32>, cam_pos: vec3<f32>, proj_scale: f32, min_px: f32) -> bool {
    if (!(min_px > 0.0 && proj_scale > 0.0)) {
        return false;
    }
    let radius = max(sphere.w, 0.0);
    let dist = length(sphere.xyz - cam_pos);
    if (dist <= radius + 1.0e-3) {
        return false;
    }
    let projected_diameter_px = (2.0 * radius / (dist - radius)) * proj_scale;
    return projected_diameter_px < min_px;
}

@compute @workgroup_size(64, 1, 1)
fn cs_meshlet_dag_cut(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let max_clusters = min(cut_u.counts.x, min(arrayLength(&clusters), arrayLength(&draw_cmds)));
    if (idx >= max_clusters) {
        return;
    }

    if (idx == 0u) {
        atomicStore(&counters.total_clusters, max_clusters);
    }

    let c = clusters[idx];
    let cam = cut_u.camera_pos_and_proj_scale.xyz;
    let proj_scale = cut_u.camera_pos_and_proj_scale.w;
    let threshold = max(cut_u.error_params.x, 0.0);
    let cull_flags = cut_u.reserved.x;

    let err_self = project_error_px(c.group_error_sphere, c.error_params.x, cam, proj_scale);
    let err_parent = project_error_px(c.parent_error_sphere, c.error_params.y, cam, proj_scale);

    var culled = false;
    if ((cull_flags & MESHLET_FLAG_SUBPIXEL_CULL) != 0u) {
        if (is_meshlet_subpixel(c.group_error_sphere, cam, proj_scale, cut_u.error_params.y)) {
            culled = true;
        }
    }
    if (!culled && (cull_flags & MESHLET_FLAG_CONE_CULL) != 0u) {
        let cutoff = c.error_params.z;
        if (cutoff > 0.0 && cutoff < 1.0) {
            let axis_bits = bitcast<u32>(c.error_params.w);
            let cone_axis = decode_packed_cone_axis(axis_bits);
            let to_cluster = c.group_error_sphere.xyz - cam;
            let dist = length(to_cluster);
            let radius = max(c.group_error_sphere.w, 0.0);
            if (dist > radius + 1.0e-3) {
                let effective_cutoff = cutoff + (radius / dist);
                if (effective_cutoff < 1.0 && is_meshlet_cone_backface(cone_axis, effective_cutoff, to_cluster / dist)) {
                    culled = true;
                }
            }
        }
    }

    if (!culled && err_self <= threshold && err_parent > threshold && c.draw_meta.y > 0u) {
        let first_inst = select(0u, idx, cut_u.counts.y != 0u);
        draw_cmds[idx] = DrawIndexedIndirectCommand(
            c.draw_meta.y,
            1u,
            c.draw_meta.x,
            0,
            first_inst
        );
        atomicAdd(&counters.selected_clusters, 1u);
        atomicAdd(&counters.selected_triangles, c.draw_meta.y / 3u);
        let err_milli = u32(round(clamp(err_self, 0.0, 1.0e6) * 1000.0));
        atomicMax(&counters.max_error_px_milli, err_milli);

        let lod = c.draw_meta.z;
        if (lod == 0u) {
            atomicAdd(&counters.lod0_count, 1u);
        } else if (lod == 1u) {
            atomicAdd(&counters.lod1_count, 1u);
        } else if (lod == 2u) {
            atomicAdd(&counters.lod2_count, 1u);
        } else {
            atomicAdd(&counters.lod3_count, 1u);
        }
    } else {
        draw_cmds[idx] = DrawIndexedIndirectCommand(0u, 0u, 0u, 0, 0u);
    }
}
