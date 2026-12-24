// WP-SOTA-15 H4/H5 GPU BVH Compute RT Reflections, RT Soft Shadows & World-Space RT Surfel GI.
// Runs deterministically on all Vulkan/WebGPU compute adapters (including Mesa llvmpipe) with
// mathematical parity to rt_ray_query_gi.wgsl (hardware EXPERIMENTAL_RAY_QUERY).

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

struct RtGiUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    eye_and_frame: vec4<f32>,
    sun_dir_intensity: vec4<f32>,
    viewport_and_surfel: vec4<f32>,
    counts: vec4<u32>,
    weights: vec4<f32>,
    sky_and_ambient: vec4<f32>,
};

struct RtSurfelBucket {
    r_fp: atomic<u32>,
    g_fp: atomic<u32>,
    b_fp: atomic<u32>,
    sample_count: atomic<u32>,
    tag: atomic<u32>,
    last_frame: atomic<u32>,
    pad0: u32,
    pad1: u32,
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

@group(0) @binding(0) var<uniform> rt: RtGiUniform;
@group(0) @binding(1) var scene_color: texture_2d<f32>;
@group(0) @binding(2) var gi_gbuf: texture_2d<f32>;
@group(0) @binding(3) var hzb_mip0: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> bvh_nodes: array<SceneBvhNode>;
@group(0) @binding(5) var<storage, read> bvh_tris: array<SceneBvhTri>;
@group(0) @binding(6) var ibl_specular_cube: texture_cube<f32>;
@group(0) @binding(7) var linear_sampler: sampler;
@group(0) @binding(8) var<uniform> scene_lights: SceneLightsUniform;
@group(0) @binding(9) var<storage, read_write> surfel_cache: array<RtSurfelBucket>;
@group(0) @binding(10) var hdr_out: texture_storage_2d<rgba16float, write>;

const PI: f32 = 3.14159265359;
const SURFEL_FP_SCALE: f32 = 1024.0;

fn pow5(x: f32) -> f32 {
    let x2 = x * x;
    return x2 * x2 * x;
}

fn oct_decode_snorm(p: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(p.x, p.y, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, n.x >= 0.0);
        let sy = select(-1.0, 1.0, n.y >= 0.0);
        let nx = (1.0 - abs(n.y)) * sx;
        let ny = (1.0 - abs(n.x)) * sy;
        n.x = nx;
        n.y = ny;
    }
    return normalize(n);
}

fn ign(px: vec2<f32>, seed: f32) -> f32 {
    return fract(52.9829189 * fract(dot(px + vec2<f32>(seed * 5.588238), vec2<f32>(0.06711056, 0.00583715))));
}

fn reconstruct_world(uv: vec2<f32>, depth_ndc: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth_ndc, 1.0);
    let w = rt.inv_view_proj * ndc;
    return w.xyz / max(abs(w.w), 1e-6) * select(-1.0, 1.0, w.w >= 0.0);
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

fn trace_bvh(origin: vec3<f32>, dir: vec3<f32>, t_max_in: f32) -> BvhHit {
    var best = BvhHit(t_max_in, 0xFFFFFFFFu, true);
    if (rt.counts.x == 0u || rt.counts.y == 0u) { return best; }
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

fn shade_hit_surface(
    hit_pos: vec3<f32>,
    ray_dir: vec3<f32>,
    tri: SceneBvhTri,
    front_face: bool,
) -> vec3<f32> {
    let n = select(-tri.normal_flags.xyz, tri.normal_flags.xyz, front_face);
    let metal = clamp(tri.v0_metallic.w, 0.0, 1.0);
    let albedo = tri.albedo_alpha.rgb * (1.0 - metal);
    let sun_dir = normalize(rt.sun_dir_intensity.xyz);
    let sun_int = rt.sun_dir_intensity.w;
    let shadow_origin = hit_pos + n * 0.005;
    let amb = select(0.0, max(rt.sky_and_ambient.w, 0.0), rt.weights.w > 0.5);
    var rad = tri.emissive_pad.rgb + albedo * max(amb, 0.04) * 0.45;
    let ndotl = max(dot(n, sun_dir), 0.0);
    if (ndotl > 1e-4 && sun_int > 1e-4) {
        let sh = trace_bvh(shadow_origin, sun_dir, 40.0);
        if (sh.tri_idx == 0xFFFFFFFFu) {
            rad += albedo * (ndotl * sun_int / PI);
        }
    }
    let lcount = min(rt.counts.w, min(scene_lights.grid_and_count.w, 12u));
    for (var li = 0u; li < lcount; li += 1u) {
        let l = scene_lights.lights[li];
        let to_l = l.position_radius.xyz - hit_pos;
        let d2 = dot(to_l, to_l);
        let radius = max(l.position_radius.w, 0.01);
        if (d2 >= radius * radius) { continue; }
        let dist = sqrt(max(d2, 1e-6));
        let ldir = to_l / dist;
        let lnd = max(dot(n, ldir), 0.0);
        if (lnd <= 1e-4) { continue; }
        let ratio = dist / radius;
        let win = clamp(1.0 - ratio * ratio * ratio * ratio, 0.0, 1.0);
        let atten = (win * win) / (d2 + 1.0);
        if (atten * l.color_intensity.w <= 1e-4) { continue; }
        let lsh = trace_bvh(shadow_origin, ldir, max(dist - 0.01, 0.005));
        if (lsh.tri_idx == 0xFFFFFFFFu) {
            rad += albedo * (l.color_intensity.rgb * (l.color_intensity.w * atten * lnd / PI));
        }
    }
    if (metal > 1e-3) {
        let hit_rough = clamp(tri.e1_roughness.w, 0.04, 1.0);
        let hit_refl = reflect(ray_dir, n);
        let hit_ibl = textureSampleLevel(ibl_specular_cube, linear_sampler, hit_refl, hit_rough * 4.0).rgb;
        let hit_spec_gain = clamp(max(rt.sky_and_ambient.w, 0.0) * 2.5 + max(rt.sun_dir_intensity.w, 0.0) * 0.25, 0.0, 1.0);
        rad += tri.albedo_alpha.rgb * hit_ibl * (metal * hit_spec_gain);
    }
    return rad;
}

fn build_tangent_basis(n: vec3<f32>) -> mat3x3<f32> {
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.92);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return mat3x3<f32>(t, b, n);
}

fn surfel_hash_index(world_pos: vec3<f32>, n: vec3<f32>) -> vec2<u32> {
    let cell = max(rt.viewport_and_surfel.w, 0.05);
    let q = vec3<i32>(floor(world_pos / cell));
    let nq = vec3<i32>(round(n * 3.0));
    var h = (bitcast<u32>(q.x) * 73856093u)
        ^ (bitcast<u32>(q.y) * 19349663u)
        ^ (bitcast<u32>(q.z) * 83492791u)
        ^ (bitcast<u32>(nq.x + 4) * 2654435761u)
        ^ (bitcast<u32>(nq.y + 4) * 2246822519u)
        ^ (bitcast<u32>(nq.z + 4) * 3266489917u);
    h = (h ^ (h >> 16u)) * 0x7FEB352Du;
    let bucket = h % max(rt.counts.z, 1u);
    return vec2<u32>(bucket, h | 1u);
}

fn accumulate_surfel_atomic(world_pos: vec3<f32>, n: vec3<f32>, bounce_rad: vec3<f32>, cur_frame: u32) -> vec3<f32> {
    let h_info = surfel_hash_index(world_pos, n);
    let b_idx = h_info.x;
    let b_tag = h_info.y;
    let prev_tag = atomicLoad(&surfel_cache[b_idx].tag);
    var claimed = (prev_tag == b_tag);
    if (!claimed && prev_tag == 0u) {
        let cas = atomicCompareExchangeWeak(&surfel_cache[b_idx].tag, 0u, b_tag);
        claimed = cas.exchanged || (cas.old_value == b_tag);
    }
    if (!claimed) {
        return bounce_rad;
    }
    let q = vec3<u32>(clamp(bounce_rad, vec3<f32>(0.0), vec3<f32>(16.0)) * SURFEL_FP_SCALE);
    let cur_cnt = atomicLoad(&surfel_cache[b_idx].sample_count);
    if (cur_cnt < 4096u) {
        atomicAdd(&surfel_cache[b_idx].r_fp, q.x);
        atomicAdd(&surfel_cache[b_idx].g_fp, q.y);
        atomicAdd(&surfel_cache[b_idx].b_fp, q.z);
        atomicAdd(&surfel_cache[b_idx].sample_count, 1u);
        atomicStore(&surfel_cache[b_idx].last_frame, cur_frame);
    }
    let tot_cnt = max(atomicLoad(&surfel_cache[b_idx].sample_count), 1u);
    return vec3<f32>(
        f32(atomicLoad(&surfel_cache[b_idx].r_fp)),
        f32(atomicLoad(&surfel_cache[b_idx].g_fp)),
        f32(atomicLoad(&surfel_cache[b_idx].b_fp))
    ) / (f32(tot_cnt) * SURFEL_FP_SCALE);
}

@compute @workgroup_size(8, 8, 1)
fn cs_rt_bvh_gi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(rt.viewport_and_surfel.x);
    let h = u32(rt.viewport_and_surfel.y);
    if (gid.x >= w || gid.y >= h) { return; }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let base_hdr = textureLoad(scene_color, coord, 0);
    let gbuf = textureLoad(gi_gbuf, coord, 0);
    if (gbuf.a < 1.5) {
        textureStore(hdr_out, coord, base_hdr);
        return;
    }

    let depth0 = textureLoad(hzb_mip0, coord, 0).r;
    if (depth0 >= 0.9999) {
        textureStore(hdr_out, coord, base_hdr);
        return;
    }

    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(w), f32(h));
    let world_pos = reconstruct_world(uv, depth0);
    let n = oct_decode_snorm(gbuf.rg);
    let roughness = clamp(gbuf.b, 0.04, 1.0);
    let metallic = clamp(gbuf.a - 2.0, 0.0, 1.0);
    let view_dir = normalize(rt.eye_and_frame.xyz - world_pos);
    let ndotv = clamp(dot(n, view_dir), 1e-4, 1.0);
    let origin = world_pos + n * 0.025;
    let px_f = vec2<f32>(f32(gid.x), f32(gid.y));
    let frame_f = rt.eye_and_frame.w;
    let seam_safe = frame_f < 0.0;
    let cur_frame = u32(max(frame_f, 0.0)) + 1u;

    var out_rgb = base_hdr.rgb;

    // 1. Isolated RT Soft Shadows (only soften penumbra on sun-lit pixels; never dim GI or emissive).
    let sun_dir = normalize(rt.sun_dir_intensity.xyz);
    let sun_cone = rt.weights.y;
    let sun_ndotl = dot(n, sun_dir);
    if (sun_cone > 1e-4 && rt.sun_dir_intensity.w > 1e-4 && sun_ndotl > 0.02) {
        let center_hit = trace_bvh(origin, sun_dir, 40.0);
        if (center_hit.tri_idx == 0xFFFFFFFFu) {
            let sun_basis = build_tangent_basis(sun_dir);
            var lit_hits = 0.0;
            let base_ang = select(ign(px_f, frame_f) * 6.2831853, 0.0, seam_safe);
            for (var si = 0u; si < 8u; si += 1u) {
                let r_rad = sqrt((f32(si) + 0.5) * 0.125) * sun_cone;
                let phi = base_ang + f32(si) * 2.3999632;
                let jdir = normalize(sun_basis * vec3<f32>(cos(phi) * r_rad, sin(phi) * r_rad, 1.0));
                let sh = trace_bvh(origin, jdir, 40.0);
                if (sh.tri_idx == 0xFFFFFFFFu) {
                    lit_hits += 0.125;
                }
            }
            let penumbra_occ = 1.0 - lit_hits;
            if (penumbra_occ > 1e-3) {
                let direct_sun_est = min(
                    base_hdr.rgb * 0.55,
                    vec3<f32>(sun_ndotl * rt.sun_dir_intensity.w * (1.0 / PI))
                );
                out_rgb = max(out_rgb - direct_sun_est * (penumbra_occ * 0.55), vec3<f32>(0.0));
            }
        }
    }

    // 2. RT World-Space Spatial-Hash Surfel GI (atomic race-free bucket accumulation).
    let surfel_strength = rt.weights.z;
    if (surfel_strength > 1e-4) {
        let basis = build_tangent_basis(n);
        let j_phi = select(ign(px_f, frame_f + 3.0) * 6.2831853, 0.0, seam_safe);
        var bounce_sum = vec3<f32>(0.0);
        for (var bi = 0u; bi < 4u; bi += 1u) {
            let u1 = (f32(bi) + 0.5) * 0.25;
            let r_cos = sqrt(u1);
            let phi = j_phi + f32(bi) * 2.3999632;
            let bdir = normalize(basis * vec3<f32>(r_cos * cos(phi), r_cos * sin(phi), sqrt(max(1.0 - u1, 0.0))));
            let bhit = trace_bvh(origin, bdir, 14.0);
            if (bhit.tri_idx != 0xFFFFFFFFu) {
                let bpos = origin + bdir * bhit.t;
                let sample_rad = shade_hit_surface(bpos, bdir, bvh_tris[bhit.tri_idx], bhit.front_face);
                bounce_sum += min(sample_rad, vec3<f32>(1.6));
            }
        }
        let bounce_rad = bounce_sum * 0.25;
        let cached_rad = select(accumulate_surfel_atomic(world_pos, n, bounce_rad, cur_frame), bounce_rad, seam_safe);
        out_rgb += cached_rad * ((1.0 - metallic) * surfel_strength * 0.14);
    }

    // 3. Energy-Conserving RT Specular Reflections (off-screen & behind-camera geometry).
    let max_rough = rt.viewport_and_surfel.z;
    let refl_strength = rt.weights.x;
    if (roughness < max_rough && refl_strength > 1e-4) {
        let refl_dir = normalize(reflect(-view_dir, n));
        let rhit = trace_bvh(origin, refl_dir, 40.0);
        if (rhit.tri_idx != 0xFFFFFFFFu) {
            let rpos = origin + refl_dir * rhit.t;
            let hit_rad = shade_hit_surface(rpos, refl_dir, bvh_tris[rhit.tri_idx], rhit.front_face);
            let ibl_spec = textureSampleLevel(ibl_specular_cube, linear_sampler, refl_dir, roughness * 4.0).rgb;
            let ibl_spec_gain = clamp(max(rt.sky_and_ambient.w, 0.0) * 2.5 + max(rt.sun_dir_intensity.w, 0.0) * 0.25, 0.0, 1.0);
            let f0 = mix(0.04, 0.92, metallic);
            let fresnel = f0 + (1.0 - f0) * pow5(1.0 - ndotv);
            let rough_fade = 1.0 - smoothstep(0.08, max_rough, roughness);
            let hit_w = clamp(rough_fade * refl_strength, 0.0, 1.0);
            let ibl_spec_est = ibl_spec * (fresnel * ibl_spec_gain);
            let max_sub = out_rgb * mix(0.65, 0.92, metallic);
            let sub_spec = min(ibl_spec_est * hit_w, max_sub);
            out_rgb = max(
                out_rgb - sub_spec + hit_rad * (fresnel * hit_w),
                vec3<f32>(0.0)
            );
        }
    }

    textureStore(hdr_out, coord, vec4<f32>(out_rgb, base_hdr.a));
}
