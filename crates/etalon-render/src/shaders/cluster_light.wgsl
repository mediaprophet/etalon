// Clustered Forward Light Culling (`cluster_light.wgsl`)
//
// Subdivides the right-handed view frustum (`-Z` forward) into an 8 x 8 x 16 = 1,024 3D cluster grid:
// - Pass 1 (`cluster_build_aabbs`): Computes exact view-space AABBs for every frustum cluster.
// - Pass 2 (`cluster_cull_lights`): Culls up to 128 scene lights (Directional, Point, Spot,
//   AreaRect, AreaDisk, AreaSphere) against each cluster AABB and emits a 128-bit `vec4<u32>`
//   visibility bitmask per cluster (`1024 * 16 = 16,384` bytes, uniform-compatible on WebGL2).

struct ClusterAabb {
    min_point: vec4<f32>,
    max_point: vec4<f32>,
};

struct SceneLight {
    position_radius: vec4<f32>,
    color_intensity: vec4<f32>,
    direction_type: vec4<f32>,
    shape_or_cone: vec4<f32>,
    area_bitangent_height: vec4<f32>,
};

struct SceneLightsUniform {
    view_bounds: vec4<f32>,
    view_matrix: mat4x4<f32>,
    grid_and_count: vec4<u32>,
    lights: array<SceneLight, 128>,
};

struct ClusterGridParams {
    grid_dim: vec4<u32>,
    view_size: vec4<f32>,
    fov_aspect: vec4<f32>,
    view_matrix: mat4x4<f32>,
    light_count: u32,
    max_lights_per_cluster: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: ClusterGridParams;
@group(0) @binding(1) var<storage, read_write> cluster_aabbs: array<ClusterAabb>;
@group(0) @binding(2) var<uniform> scene_lights: SceneLightsUniform;
@group(0) @binding(3) var<storage, read_write> cluster_masks: array<vec4<u32>>;

// ── Pass 1: Build Frustum Cluster AABBs (Right-Handed View Space, -Z Forward) ──

@compute @workgroup_size(8, 8, 1)
fn cluster_build_aabbs(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let tile_x = global_id.x;
    let tile_y = global_id.y;
    let tile_z = global_id.z;

    if (tile_x >= params.grid_dim.x || tile_y >= params.grid_dim.y || tile_z >= params.grid_dim.z) {
        return;
    }

    let cluster_idx = tile_x + tile_y * params.grid_dim.x + tile_z * (params.grid_dim.x * params.grid_dim.y);

    let near = max(params.view_size.z, 1e-4);
    let far = max(params.view_size.w, near + 1.0);
    let tan_y = max(params.fov_aspect.x, 1e-4);
    let tan_x = tan_y * max(params.fov_aspect.y, 0.05);

    let u0 = f32(tile_x) / f32(params.grid_dim.x);
    let u1 = f32(tile_x + 1u) / f32(params.grid_dim.x);
    let v0 = f32(tile_y) / f32(params.grid_dim.y);
    let v1 = f32(tile_y + 1u) / f32(params.grid_dim.y);

    // Screen UV (top-left = 0,0) -> NDC [-1, 1] (Y up)
    let nx0 = u0 * 2.0 - 1.0;
    let nx1 = u1 * 2.0 - 1.0;
    let ny_bottom = (1.0 - v1) * 2.0 - 1.0;
    let ny_top = (1.0 - v0) * 2.0 - 1.0;

    let ratio = far / near;
    let z_near = near * pow(ratio, f32(tile_z) / f32(params.grid_dim.z));
    let z_far = near * pow(ratio, f32(tile_z + 1u) / f32(params.grid_dim.z));

    let x_min = min(nx0 * tan_x * z_near, nx0 * tan_x * z_far);
    let x_max = max(nx1 * tan_x * z_near, nx1 * tan_x * z_far);
    let y_min = min(ny_bottom * tan_y * z_near, ny_bottom * tan_y * z_far);
    let y_max = max(ny_top * tan_y * z_near, ny_top * tan_y * z_far);

    cluster_aabbs[cluster_idx].min_point = vec4<f32>(x_min, y_min, -z_far, 0.0);
    cluster_aabbs[cluster_idx].max_point = vec4<f32>(x_max, y_max, -z_near, 0.0);
}

// ── Pass 2: Cull Scene Lights into 128-Bit Cluster Bitmasks ───────────────────

fn sphere_intersects_aabb(center: vec3<f32>, radius: f32, aabb_min: vec3<f32>, aabb_max: vec3<f32>) -> bool {
    let closest = clamp(center, aabb_min, aabb_max);
    let delta = center - closest;
    return dot(delta, delta) <= (radius * radius);
}

@compute @workgroup_size(64, 1, 1)
fn cluster_cull_lights(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let cluster_idx = global_id.x;
    if (cluster_idx >= params.grid_dim.w) {
        return;
    }

    let aabb = cluster_aabbs[cluster_idx];
    let aabb_min = aabb.min_point.xyz;
    let aabb_max = aabb.max_point.xyz;
    let aabb_center = 0.5 * (aabb_min + aabb_max);
    let aabb_r = length(0.5 * (aabb_max - aabb_min));

    var mask = vec4<u32>(0u, 0u, 0u, 0u);
    let count = min(params.light_count, 128u);

    for (var i = 0u; i < count; i = i + 1u) {
        let light = scene_lights.lights[i];
        let ltype = u32(round(light.direction_type.w));
        var visible = false;

        if (ltype == 0u) {
            visible = true;
        } else {
            let pos_view = (params.view_matrix * vec4<f32>(light.position_radius.xyz, 1.0)).xyz;
            var radius = max(light.position_radius.w, 0.0);
            if (ltype >= 3u) {
                radius = radius + length(vec2<f32>(light.shape_or_cone.w, light.area_bitangent_height.w));
            }
            visible = sphere_intersects_aabb(pos_view, radius, aabb_min, aabb_max);
            if (visible && ltype == 2u) {
                let dir_view = normalize((params.view_matrix * vec4<f32>(light.direction_type.xyz, 0.0)).xyz);
                if (dot(aabb_center - pos_view, dir_view) < -aabb_r) {
                    visible = false;
                }
            }
        }

        if (visible) {
            let word = i >> 5u;
            let bit = 1u << (i & 31u);
            if (word == 0u) {
                mask.x = mask.x | bit;
            } else if (word == 1u) {
                mask.y = mask.y | bit;
            } else if (word == 2u) {
                mask.z = mask.z | bit;
            } else {
                mask.w = mask.w | bit;
            }
        }
    }

    cluster_masks[cluster_idx] = mask;
}
