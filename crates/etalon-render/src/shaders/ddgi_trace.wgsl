// WP-SOTA-15 Real 3D DDGI Probe Ray-Trace Compute Pass (GPU SAH Scene Triangle BVH).
// Traces 64 spherical-Fibonacci rays per 3D probe, evaluates direct sun + BVH shadow ray +
// clustered scene lights + previous-frame multi-bounce DDGI irradiance + sky/IBL miss.

struct SceneBvhNode {
    aabb_min: vec3<f32>,
    left_or_first: u32,
    aabb_max: vec3<f32>,
    tri_count: u32,
};

struct SceneBvhTri {
    v0_metallic: vec4<f32>,
    e1_roughness: vec4<f32>,
    e2_ior: vec4<f32>,
    normal_flags: vec4<f32>,
    albedo_alpha: vec4<f32>,
    emissive_pad: vec4<f32>,
};

struct DdgiVolumeUniform {
    origin_enabled: vec4<f32>,
    spacing_bias: vec4<f32>,
    grid_counts: vec4<u32>,
    atlas_dims: vec4<f32>,
    probe_texels: vec4<f32>,
    params: vec4<f32>,
};

struct DdgiTraceParams {
    sun_dir_intensity: vec4<f32>,
    sky_color_enabled: vec4<f32>,
    counts: vec4<u32>,
    lighting: vec4<f32>,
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

@group(0) @binding(0) var<uniform> ddgi_vol: DdgiVolumeUniform;
@group(0) @binding(1) var<uniform> trace_params: DdgiTraceParams;
@group(0) @binding(2) var<storage, read> bvh_nodes: array<SceneBvhNode>;
@group(0) @binding(3) var<storage, read> bvh_tris: array<SceneBvhTri>;
@group(0) @binding(4) var ddgi_atlas_prev: texture_2d<f32>;
@group(0) @binding(5) var ibl_irradiance_cube: texture_cube<f32>;
@group(0) @binding(6) var linear_sampler: sampler;
@group(0) @binding(7) var<uniform> scene_lights: SceneLightsUniform;
@group(0) @binding(8) var<storage, read_write> ray_results: array<vec4<f32>>;

const PI: f32 = 3.14159265359;
const GOLDEN_ANGLE: f32 = 2.39996322973;

fn spherical_fibonacci_dir(ray_idx: u32, ray_count: u32, frame_seed: u32) -> vec3<f32> {
    let n = f32(max(ray_count, 1u));
    let i = f32(ray_idx) + 0.5;
    let z = 1.0 - 2.0 * (i / n);
    let r = sqrt(max(1.0 - z * z, 0.0));
    let phi = GOLDEN_ANGLE * i + f32(frame_seed % 64u) * 1.6180339;
    let d0 = vec3<f32>(r * cos(phi), z, r * sin(phi));
    // Deterministic per-frame Rodrigues rotation so probes integrate uniformly over frames.
    let angle = f32(frame_seed) * 0.75487766;
    let c = cos(angle);
    let s = sin(angle);
    let axis = normalize(vec3<f32>(0.57735, 0.57735, 0.57735));
    return normalize(d0 * c + cross(axis, d0) * s + axis * dot(axis, d0) * (1.0 - c));
}

fn ddgi_oct_encode(n_in: vec3<f32>) -> vec2<f32> {
    let len_sq = dot(n_in, n_in);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), n_in * inverseSqrt(max(len_sq, 1e-10)), len_sq > 1e-10);
    let inv_l1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var p = n.xy * inv_l1;
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sy = select(-1.0, 1.0, p.y >= 0.0);
        p = (vec2<f32>(1.0) - abs(p.yx)) * vec2<f32>(sx, sy);
    }
    return p;
}

fn sample_prev_ddgi_irradiance(world_pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    if (ddgi_vol.grid_counts.w == 0u) {
        return vec3<f32>(0.0);
    }
    let gx = ddgi_vol.grid_counts.x;
    let gy = ddgi_vol.grid_counts.y;
    let gz = ddgi_vol.grid_counts.z;
    if (gx < 2u || gy < 2u || gz < 2u) {
        return vec3<f32>(0.0);
    }
    let origin = ddgi_vol.origin_enabled.xyz;
    let spacing = max(ddgi_vol.spacing_bias.xyz, vec3<f32>(1e-3));
    let p_bias = world_pos + n * ddgi_vol.spacing_bias.w;
    let grid_f = (p_bias - origin) / spacing;
    let max_c = vec3<f32>(f32(gx - 1u), f32(gy - 1u), f32(gz - 1u));
    let clamped = clamp(grid_f, vec3<f32>(0.0), max_c - vec3<f32>(1e-4));
    let base = vec3<u32>(floor(clamped));
    let alpha = clamp(grid_f - vec3<f32>(base), vec3<f32>(0.0), vec3<f32>(1.0));
    let oct_uv = ddgi_oct_encode(n) * 0.5 + vec2<f32>(0.5);
    let irr_int = ddgi_vol.probe_texels.x;
    let irr_stride = ddgi_vol.probe_texels.y;
    let atlas_dims = ddgi_vol.atlas_dims.xy;
    let gamma = max(ddgi_vol.params.y, 1.0);

    var sum_irr = vec3<f32>(0.0);
    var sum_w = 0.0;
    for (var i = 0u; i < 8u; i += 1u) {
        let off = vec3<u32>(i & 1u, (i >> 1u) & 1u, (i >> 2u) & 1u);
        let pc = min(base + off, vec3<u32>(gx - 1u, gy - 1u, gz - 1u));
        let col = f32(pc.z * gx + pc.x);
        let row = f32(pc.y);
        let px = vec2<f32>(
            col * irr_stride + 1.0 + oct_uv.x * irr_int,
            row * irr_stride + 1.0 + oct_uv.y * irr_int
        );
        let enc = textureSampleLevel(ddgi_atlas_prev, linear_sampler, px / atlas_dims, 0.0);
        if (enc.a < 0.25) {
            continue;
        }
        let trilin_v = mix(vec3<f32>(1.0) - alpha, alpha, vec3<f32>(off));
        let trilin = max(trilin_v.x * trilin_v.y * trilin_v.z, 1e-4);
        let probe_pos = origin + vec3<f32>(pc) * spacing;
        let to_probe = probe_pos - world_pos;
        let dir_to_probe = to_probe / max(length(to_probe), 1e-4);
        let bf_base = clamp(dot(dir_to_probe, n) * 0.5 + 0.5, 0.0, 1.0);
        let w = trilin * (bf_base * bf_base + 0.2);
        sum_irr += max(enc.rgb, vec3<f32>(0.0)) * w;
        sum_w += w;
    }
    if (sum_w <= 1e-5) {
        return vec3<f32>(0.0);
    }
    return pow(max(sum_irr / sum_w, vec3<f32>(1e-6)), vec3<f32>(gamma));
}

fn ray_aabb_hit(origin: vec3<f32>, inv_dir: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, t_max: f32) -> f32 {
    let t0 = (bmin - origin) * inv_dir;
    let t1 = (bmax - origin) * inv_dir;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    let near_t = max(max(tmin.x, tmin.y), max(tmin.z, 1e-4));
    let far_t = min(min(tmax.x, tmax.y), min(tmax.z, t_max));
    return select(-1.0, near_t, far_t >= near_t);
}

struct BvhHit {
    t: f32,
    tri_idx: u32,
    front_face: bool,
};

fn trace_bvh_closest(origin: vec3<f32>, dir: vec3<f32>, t_max_in: f32) -> BvhHit {
    var best = BvhHit(t_max_in, 0xFFFFFFFFu, true);
    let node_count = trace_params.counts.x;
    if (node_count == 0u || trace_params.counts.y == 0u) {
        return best;
    }
    let inv_dir = vec3<f32>(
        select(1.0 / dir.x, select(-1e8, 1e8, dir.x >= 0.0), abs(dir.x) < 1e-8),
        select(1.0 / dir.y, select(-1e8, 1e8, dir.y >= 0.0), abs(dir.y) < 1e-8),
        select(1.0 / dir.z, select(-1e8, 1e8, dir.z >= 0.0), abs(dir.z) < 1e-8)
    );
    var stack: array<u32, 32>;
    var sp = 0u;
    if (ray_aabb_hit(origin, inv_dir, bvh_nodes[0].aabb_min, bvh_nodes[0].aabb_max, best.t) >= 0.0) {
        stack[0] = 0u;
        sp = 1u;
    }
    while (sp > 0u) {
        sp -= 1u;
        let node = bvh_nodes[stack[sp]];
        if (node.tri_count > 0u) {
            let start = node.left_or_first;
            let end = start + node.tri_count;
            for (var ti = start; ti < end; ti += 1u) {
                let tri = bvh_tris[ti];
                let e1 = tri.e1_roughness.xyz;
                let e2 = tri.e2_ior.xyz;
                let p = cross(dir, e2);
                let det = dot(e1, p);
                if (abs(det) < 1e-7) { continue; }
                let inv_det = 1.0 / det;
                let tvec = origin - tri.v0_metallic.xyz;
                let u = dot(tvec, p) * inv_det;
                if (u < 0.0 || u > 1.0) { continue; }
                let q = cross(tvec, e1);
                let v = dot(dir, q) * inv_det;
                if (v < 0.0 || u + v > 1.0) { continue; }
                let t = dot(e2, q) * inv_det;
                if (t > 1e-4 && t < best.t) {
                    best.t = t;
                    best.tri_idx = ti;
                    best.front_face = dot(dir, tri.normal_flags.xyz) < 0.0;
                }
            }
        } else {
            let lc = node.left_or_first;
            let rc = lc + 1u;
            let tl = ray_aabb_hit(origin, inv_dir, bvh_nodes[lc].aabb_min, bvh_nodes[lc].aabb_max, best.t);
            let tr = ray_aabb_hit(origin, inv_dir, bvh_nodes[rc].aabb_min, bvh_nodes[rc].aabb_max, best.t);
            if (tl >= 0.0 && tr >= 0.0) {
                if (tl < tr) {
                    if (sp < 31u) { stack[sp] = rc; sp += 1u; }
                    if (sp < 31u) { stack[sp] = lc; sp += 1u; }
                } else {
                    if (sp < 31u) { stack[sp] = lc; sp += 1u; }
                    if (sp < 31u) { stack[sp] = rc; sp += 1u; }
                }
            } else if (tl >= 0.0) {
                if (sp < 31u) { stack[sp] = lc; sp += 1u; }
            } else if (tr >= 0.0) {
                if (sp < 31u) { stack[sp] = rc; sp += 1u; }
            }
        }
    }
    return best;
}

fn trace_bvh_occluded(origin: vec3<f32>, dir: vec3<f32>, t_max: f32) -> bool {
    let hit = trace_bvh_closest(origin, dir, t_max);
    return hit.tri_idx != 0xFFFFFFFFu;
}

@compute @workgroup_size(128, 1, 1)
fn cs_ddgi_trace(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let gx = ddgi_vol.grid_counts.x;
    let gy = ddgi_vol.grid_counts.y;
    let gz = ddgi_vol.grid_counts.z;
    let probe_idx = wg_id.x;
    let total_probes = gx * gy * gz;
    let ray_idx = lid.x;
    let ray_count = trace_params.counts.z;
    if (probe_idx >= total_probes || ray_idx >= ray_count) {
        return;
    }

    let px = probe_idx % gx;
    let pz = (probe_idx / gx) % gz;
    let py = probe_idx / (gx * gz);
    let probe_pos = ddgi_vol.origin_enabled.xyz
        + vec3<f32>(f32(px), f32(py), f32(pz)) * ddgi_vol.spacing_bias.xyz;

    let ray_dir = spherical_fibonacci_dir(ray_idx, ray_count, trace_params.counts.w);
    let max_dist = ddgi_vol.params.z;
    let hit = trace_bvh_closest(probe_pos, ray_dir, max_dist);
    let out_idx = probe_idx * ray_count + ray_idx;

    if (hit.tri_idx == 0xFFFFFFFFu) {
        var sky = trace_params.sky_color_enabled.rgb;
        if (trace_params.sky_color_enabled.w > 0.5) {
            sky = textureSampleLevel(ibl_irradiance_cube, linear_sampler, ray_dir, 0.0).rgb
                * max(trace_params.lighting.y * 1.1, 0.15);
        }
        ray_results[out_idx] = vec4<f32>(sky, max_dist);
        return;
    }

    let tri = bvh_tris[hit.tri_idx];
    let double_sided = tri.normal_flags.w > 0.5;
    if (!hit.front_face && !double_sided) {
        // Negative distance marks a backface hit so ddgi_blend rejects probes inside walls.
        ray_results[out_idx] = vec4<f32>(0.0, 0.0, 0.0, -0.2 * hit.t);
        return;
    }

    let n = select(-tri.normal_flags.xyz, tri.normal_flags.xyz, hit.front_face);
    let hit_pos = probe_pos + ray_dir * hit.t;
    let albedo = tri.albedo_alpha.rgb * (1.0 - tri.v0_metallic.w);
    let shadow_origin = hit_pos + n * 0.004;

    var radiance = tri.emissive_pad.rgb;

    // 1. Direct sun radiance with exact BVH shadow ray.
    let sun_dir = normalize(trace_params.sun_dir_intensity.xyz);
    let sun_int = trace_params.sun_dir_intensity.w;
    let ndotl = max(dot(n, sun_dir), 0.0);
    if (ndotl > 1e-4 && sun_int > 1e-4) {
        if (!trace_bvh_occluded(shadow_origin, sun_dir, max_dist)) {
            radiance += albedo * (ndotl * sun_int / PI);
        }
    }

    // 2. Scene local lights (point / spot / area) with BVH shadow rays.
    let light_count = min(u32(trace_params.lighting.z), min(scene_lights.grid_and_count.w, 16u));
    for (var li = 0u; li < light_count; li += 1u) {
        let l = scene_lights.lights[li];
        let to_l = l.position_radius.xyz - hit_pos;
        let d2 = dot(to_l, to_l);
        let radius = max(l.position_radius.w, 0.01);
        if (d2 >= radius * radius) { continue; }
        let dist = sqrt(max(d2, 1e-6));
        let ldir = to_l / dist;
        let l_ndotl = max(dot(n, ldir), 0.0);
        if (l_ndotl <= 1e-4) { continue; }
        let ratio = dist / radius;
        let win = clamp(1.0 - ratio * ratio * ratio * ratio, 0.0, 1.0);
        let atten = (win * win) / (d2 + 1.0);
        if (atten * l.color_intensity.w <= 1e-4) { continue; }
        if (!trace_bvh_occluded(shadow_origin, ldir, max(dist - 0.01, 0.005))) {
            radiance += albedo * (l.color_intensity.rgb * (l.color_intensity.w * atten * l_ndotl / PI));
        }
    }

    // 3. Recursive multi-bounce indirect diffuse from previous-frame DDGI atlas (energy-conserving).
    let prev_bounce = sample_prev_ddgi_irradiance(hit_pos, n);
    radiance += albedo * prev_bounce * clamp(trace_params.lighting.x, 0.0, 0.92);

    ray_results[out_idx] = vec4<f32>(min(radiance, vec3<f32>(32.0)), hit.t);
}
