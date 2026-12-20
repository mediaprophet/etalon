// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//
// WP-SOTA-14 GPU Hierarchical Meshlet Cluster DAG Screen-Space Error Cut.
// Evaluates watertight parent-group screen-space error bounds (`err_self <= threshold < err_parent`)
// and emits live DrawIndexedIndirectCommand records + atomic cut telemetry.

struct MeshletClusterGpu {
    group_error_sphere: vec4<f32>,
    parent_error_sphere: vec4<f32>,
    error_params: vec4<f32>, // x = lod_error_self_m, y = lod_error_parent_m, z = cone_cutoff, w = 0
    draw_meta: vec4<u32>,    // x = first_index, y = index_count, z = lod_level, w = cohort_id
    dag_meta: vec4<u32>,     // x = group_id, y = parent_group_id, z = cluster_id, w = material_slot
};

struct MeshletCutUniform {
    camera_pos_and_proj_scale: vec4<f32>, // xyz = camera eye, w = 0.5 * viewport_h / tan(0.5 * fov_y)
    error_params: vec4<f32>,              // x = error_threshold_px
    counts: vec4<u32>,                    // x = cluster_count, y = uses_first_instance
    reserved: vec4<u32>,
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

    let err_self = project_error_px(c.group_error_sphere, c.error_params.x, cam, proj_scale);
    let err_parent = project_error_px(c.parent_error_sphere, c.error_params.y, cam, proj_scale);

    if (err_self <= threshold && err_parent > threshold && c.draw_meta.y > 0u) {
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
