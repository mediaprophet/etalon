// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

const HOLO_TWO_PI: f32 = 6.283185307;
const HOLO_MAX_STEPS: u32 = 31u;
const HOLO_XXH_PRIME32_1: u32 = 0x9E3779B1u;
const HOLO_XXH_PRIME32_2: u32 = 0x85EBCA77u;
const HOLO_XXH_PRIME32_3: u32 = 0xC2B2AE3Du;
const HOLO_INV_2_24: f32 = 0.000000059604644775390625;

struct Camera {
    view_projection: mat4x4<f32>,
    yaw: f32,
    pitch: f32,
    zoom: f32,
    tensor_mode: u32,
    _padding0: vec4<f32>,
    _padding1: vec4<f32>,
    _padding2: vec4<f32>,
};

struct ObserverStandpoint {
    standpoint_hash: vec2<u32>,
    session_nonce: vec2<u32>,
    epistemic_q: f32,
    t_slice: f32,
    t_window: f32,
    deontic_lane: u32,
    standpoint_class: u32,
    fabric_gate: u32,
    _padding0: vec2<f32>,
    _padding1: vec4<f32>,
    _padding2: vec4<f32>,
    _padding3: vec4<f32>,
    _padding4: vec4<f32>,
    _padding5: vec4<f32>,
};

struct HolographicNodeGpu {
    position_scale: vec4<f32>,
    half_extents_primitive: vec4<f32>,
    frequency_amplitude: vec4<f32>,
    manifold_tensor: vec4<f32>,
    connection_endpoint: vec4<f32>,
    emissive_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<uniform> observer: ObserverStandpoint;
@group(1) @binding(0) var<storage, read> nodes: array<HolographicNodeGpu>;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) @interpolate(flat) node_index: u32,
    @location(2) @interpolate(flat) prim_type: u32,
    @location(3) @interpolate(flat) prim_radius: f32,
};

struct HoloFragmentOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

struct HoloRayState {
    pos: vec3<f32>,
    dir: vec3<f32>,
};

const HOLO_CUBE_VERTICES: array<vec3<f32>, 8> = array<vec3<f32>, 8>(
    vec3<f32>(-1.0, -1.0, -1.0),
    vec3<f32>( 1.0, -1.0, -1.0),
    vec3<f32>( 1.0,  1.0, -1.0),
    vec3<f32>(-1.0,  1.0, -1.0),
    vec3<f32>(-1.0, -1.0,  1.0),
    vec3<f32>( 1.0, -1.0,  1.0),
    vec3<f32>( 1.0,  1.0,  1.0),
    vec3<f32>(-1.0,  1.0,  1.0)
);

const HOLO_CUBE_INDICES: array<u32, 36> = array<u32, 36>(
    0u, 1u, 2u,  0u, 2u, 3u,
    4u, 6u, 5u,  4u, 7u, 6u,
    4u, 0u, 3u,  4u, 3u, 7u,
    1u, 5u, 6u,  1u, 6u, 2u,
    3u, 2u, 6u,  3u, 6u, 7u,
    4u, 5u, 1u,  4u, 1u, 0u
);

fn holo_sigma_to_cie_xyz(sigma: f32) -> vec3<f32> {
    let s = fract(sigma);
    let lambda = 380.0 + (s * 370.0);
    let dx1 = (lambda - 599.8) * (1.0 / 43.2);
    let dx2 = (lambda - 442.0) * (1.0 / 32.0);
    let dx3 = (lambda - 501.1) * (1.0 / 20.4);
    let x_val = 1.056 * exp(-0.5 * dx1 * dx1) + 0.362 * exp(-0.5 * dx2 * dx2) - 0.065 * exp(-0.5 * dx3 * dx3);
    let dy1 = (lambda - 568.8) * (1.0 / 46.9);
    let dy2 = (lambda - 530.9) * (1.0 / 16.3);
    let y_val = 0.821 * exp(-0.5 * dy1 * dy1) + 0.286 * exp(-0.5 * dy2 * dy2);
    let dz1 = (lambda - 437.0) * (1.0 / 11.8);
    let dz2 = (lambda - 459.0) * (1.0 / 26.0);
    let z_val = 1.217 * exp(-0.5 * dz1 * dz1) + 0.681 * exp(-0.5 * dz2 * dz2);
    return vec3<f32>(x_val, y_val, z_val);
}

fn holo_xyz_to_linear_srgb(xyz: vec3<f32>) -> vec3<f32> {
    let r = 3.2404542 * xyz.x - 1.5371385 * xyz.y - 0.4985314 * xyz.z;
    let g = -0.9692660 * xyz.x + 1.8760108 * xyz.y + 0.0415560 * xyz.z;
    let b = 0.0556434 * xyz.x - 0.2040259 * xyz.y + 1.0572252 * xyz.z;
    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

fn holo_sigma_to_linear_rgb(sigma: f32) -> vec3<f32> {
    return holo_xyz_to_linear_srgb(holo_sigma_to_cie_xyz(sigma));
}

@if(HOLO_LOG_DEPTH || HOLO_STANDALONE)
fn holo_compute_log_depth(z_view: f32, z_far: f32, c_scale: f32) -> f32 {
    let c = max(c_scale, 1e-6);
    let numer = log2(max(1e-6, 1.0 + c * z_view));
    let denom = max(log2(1.0 + c * max(z_far, 1e-6)), 1e-6);
    return clamp(numer / denom, 0.0, 1.0);
}

@if(HOLO_ADM_GEODESIC || HOLO_STANDALONE)
fn holo_adm_geodesic_deflect_ray(
    ray_pos: vec3<f32>,
    ray_dir: vec3<f32>,
    mass_center: vec3<f32>,
    schwarzschild_radius: f32,
    step_ds: f32
) -> HoloRayState {
    let unit_dir = normalize(ray_dir);
    if (schwarzschild_radius <= 0.0 || step_ds <= 0.0) {
        return HoloRayState(ray_pos + unit_dir * max(step_ds, 0.0), unit_dir);
    }
    let rel = ray_pos - mass_center;
    let r = max(length(rel), max(schwarzschild_radius * 1.5, 1e-4));
    let r3 = r * r * r;
    let rel_perp = rel - unit_dir * dot(rel, unit_dir);
    let accel = (-2.0 * schwarzschild_radius / r3) * rel_perp;
    let next_dir = normalize(unit_dir + accel * step_ds);
    return HoloRayState(ray_pos + next_dir * step_ds, next_dir);
}

@if(HOLO_EPISTEMIC_LENS || HOLO_STANDALONE)
fn holo_apply_epistemic_honesty_lens(
    base_color: vec3<f32>,
    base_alpha: f32,
    epistemic_q: f32,
    topological_spin: f32,
    local_p: vec3<f32>,
    time: f32,
    latitude_ring: f32
) -> vec4<f32> {
    if (epistemic_q <= 0.0) {
        return vec4<f32>(base_color, 1.0);
    } else if (abs(epistemic_q - 999.0) < 0.5) {
        let grid = max(
            smoothstep(0.06, 0.0, abs(fract(local_p.x * 6.0) - 0.5)),
            smoothstep(0.06, 0.0, abs(fract(local_p.z * 6.0) - 0.5))
        );
        let amber = vec3<f32>(1.0, 0.72, 0.12);
        let color = mix(base_color * 0.65, amber * 1.35, clamp(grid * 0.75 + 0.25, 0.0, 1.0));
        return vec4<f32>(color, clamp(base_alpha * 0.85 + grid * 0.15, 0.25, 0.95));
    } else if (epistemic_q >= 1000.0) {
        let fringe_phase = dot(local_p, vec3<f32>(4.5, 6.0, 4.5)) + topological_spin * 3.14159265 + time * 2.0;
        let iridescence = holo_sigma_to_linear_rgb(fract(fringe_phase / HOLO_TWO_PI));
        let fringe = 0.5 + 0.5 * sin(fringe_phase);
        let color = mix(base_color, iridescence * 1.4, 0.6 * fringe);
        return vec4<f32>(color, clamp(base_alpha * (0.45 + 0.45 * fringe), 0.15, 0.9));
    } else {
        let confidence = clamp(1.0 / (1.0 + epistemic_q * 0.1), 0.0, 1.0);
        let uncertainty = 1.0 - confidence;
        let shimmer = 0.5 + 0.5 * sin(local_p.y * 24.0 - time * 4.0 + epistemic_q);
        let wire = clamp(latitude_ring + uncertainty * shimmer * 0.5, 0.0, 1.0);
        let color = base_color * mix(1.0, 0.75 + 0.5 * wire, uncertainty);
        let alpha = mix(1.0, clamp(base_alpha, 0.2, 0.9), uncertainty);
        return vec4<f32>(color, alpha);
    }
}

@vertex
fn vertex_main(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32
) -> VertexOutput {
    let node = nodes[instance_index];
    let corner = HOLO_CUBE_VERTICES[HOLO_CUBE_INDICES[vertex_index]];
    let half_dim = node.half_extents_primitive.xyz;
    let proxy_extents = half_dim * 1.35 + vec3<f32>(0.08);
    let world_pos = node.position_scale.xyz + corner * proxy_extents;

    var output: VertexOutput;
    output.clip_position = camera.view_projection * vec4<f32>(world_pos, 1.0);
    output.world_pos = world_pos;
    output.node_index = instance_index;
    output.prim_type = u32(round(node.half_extents_primitive.w));
    output.prim_radius = min(half_dim.x, min(half_dim.y, half_dim.z)) * 0.75;
    return output;
}

fn holo_ray_box_intersect(ro: vec3<f32>, rd: vec3<f32>, half_size: vec3<f32>) -> vec2<f32> {
    let inv_d = 1.0 / rd;
    let t0 = (-half_size - ro) * inv_d;
    let t1 = (half_size - ro) * inv_d;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    return vec2<f32>(max(max(tmin.x, tmin.y), tmin.z), min(min(tmax.x, tmax.y), tmax.z));
}

fn holo_sdf_sphere(p: vec3<f32>, r: f32) -> f32 {
    return length(p) - r;
}

fn holo_sdf_rounded_box(p: vec3<f32>, half_extents: vec3<f32>, r: f32) -> f32 {
    let q = abs(p) - (half_extents - vec3<f32>(r));
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}

fn holo_sdf_capsule(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, r: f32) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h) - r;
}

fn holo_sdf_smooth_union(d1: f32, d2: f32, k: f32) -> f32 {
    if (k <= 0.0) {
        return min(d1, d2);
    }
    let h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0);
    return mix(d2, d1, h) - k * h * (1.0 - h);
}

fn holo_evaluate_node_sdf(
    local_p: vec3<f32>,
    node: HolographicNodeGpu,
    prim_type: u32,
    r: f32,
    time: f32
) -> f32 {
    let half_dim = node.half_extents_primitive.xyz;
    switch (prim_type) {
        case 0u: {
            let pulse = 0.04 * sin(node.frequency_amplitude.x * time + node.frequency_amplitude.z);
            return holo_sdf_sphere(local_p, r + pulse);
        }
        case 1u: {
            return holo_sdf_rounded_box(local_p, half_dim, r * 0.4);
        }
        case 2u: {
            let half_h = half_dim.y;
            return holo_sdf_capsule(local_p, vec3<f32>(0.0, -half_h, 0.0), vec3<f32>(0.0, half_h, 0.0), r * 0.5);
        }
        case 3u: {
            let spin = node.manifold_tensor.y * time * 0.8;
            let c0 = vec3<f32>(sin(spin) * r * 0.35, 0.0, cos(spin) * r * 0.35);
            let c1 = vec3<f32>(-c0.x, r * 0.25, -c0.z);
            let c2 = vec3<f32>(0.0, -r * 0.2, 0.0);
            let d0 = holo_sdf_sphere(local_p - c0, r * 0.65);
            let d1 = holo_sdf_sphere(local_p - c1, r * 0.55);
            let d2 = holo_sdf_sphere(local_p - c2, r * 0.70);
            let blend_k = r * 0.6;
            return holo_sdf_smooth_union(holo_sdf_smooth_union(d0, d1, blend_k), d2, blend_k);
        }
        default: {
            let local_target = node.connection_endpoint.xyz - node.position_scale.xyz;
            let bridge = holo_sdf_capsule(local_p, vec3<f32>(0.0), local_target, r * 0.35);
            let core = holo_sdf_sphere(local_p, r * 0.5);
            return holo_sdf_smooth_union(core, bridge, r * 0.4);
        }
    }
}

fn holo_evaluate_normal(
    local_p: vec3<f32>,
    node: HolographicNodeGpu,
    prim_type: u32,
    r: f32,
    time: f32
) -> vec3<f32> {
    let eps = 0.0035;
    let k = vec2<f32>(1.0, -1.0);
    let n = k.xyy * holo_evaluate_node_sdf(local_p + k.xyy * eps, node, prim_type, r, time)
          + k.yyx * holo_evaluate_node_sdf(local_p + k.yyx * eps, node, prim_type, r, time)
          + k.yxy * holo_evaluate_node_sdf(local_p + k.yxy * eps, node, prim_type, r, time)
          + k.xxx * holo_evaluate_node_sdf(local_p + k.xxx * eps, node, prim_type, r, time);
    return normalize(n);
}

fn holo_evaluate_interference(local_p: vec3<f32>, node: HolographicNodeGpu, time: f32) -> f32 {
    let freq = node.frequency_amplitude.x;
    let phase = node.frequency_amplitude.z;
    let wave1 = cos(dot(vec3<f32>(freq * 1.8, freq * 2.4, freq * 1.5), local_p) - freq * time * 2.0 + phase);
    let q = clamp(node.manifold_tensor.x, 0.0, 1.0);
    let wave2 = cos(dot(vec3<f32>(-freq * 1.5, freq * 2.1, -freq * 1.9), local_p) - freq * time * 3.14 + phase * 1.618);
    return (wave1 + q * wave2) / (1.0 + q);
}

fn holo_pcg32_hash(input: u32) -> u32 {
    let state = input * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn holo_xxh_rotl32(value: u32, shift: u32) -> u32 {
    return (value << shift) | (value >> (32u - shift));
}

fn holo_xxh_round32(acc: u32, lane: u32) -> u32 {
    let a = acc + lane * HOLO_XXH_PRIME32_2;
    return holo_xxh_rotl32(a, 13u) * HOLO_XXH_PRIME32_1;
}

fn holo_xxhash32_u4(k0: u32, k1: u32, k2: u32, k3: u32) -> u32 {
    let v1 = holo_xxh_round32(HOLO_XXH_PRIME32_1 + HOLO_XXH_PRIME32_2, k0);
    let v2 = holo_xxh_round32(HOLO_XXH_PRIME32_2, k1);
    let v3 = holo_xxh_round32(0u, k2);
    let v4 = holo_xxh_round32(0u - HOLO_XXH_PRIME32_1, k3);
    var h = holo_xxh_rotl32(v1, 1u) + holo_xxh_rotl32(v2, 7u) + holo_xxh_rotl32(v3, 12u) + holo_xxh_rotl32(v4, 18u) + 16u;
    h = h ^ (h >> 15u);
    h = h * HOLO_XXH_PRIME32_2;
    h = h ^ (h >> 13u);
    h = h * HOLO_XXH_PRIME32_3;
    h = h ^ (h >> 16u);
    return h;
}

fn holo_hash33_voronoi(p: vec3<f32>) -> vec3<f32> {
    let cell = vec3<i32>(floor(p));
    let hx = holo_pcg32_hash(holo_xxhash32_u4(bitcast<u32>(cell.x), bitcast<u32>(cell.y), bitcast<u32>(cell.z), 0x51F7A2E3u));
    let hy = holo_pcg32_hash(hx ^ 0xA24BAED4u);
    let hz = holo_pcg32_hash(hy ^ 0x9FB21C65u);
    return vec3<f32>(f32(hx >> 8u) * HOLO_INV_2_24, f32(hy >> 8u) * HOLO_INV_2_24, f32(hz >> 8u) * HOLO_INV_2_24);
}

fn proc_voronoi_f1_3d(p: vec3<f32>, cell_density: f32, jitter: f32) -> f32 {
    let sp = p * max(cell_density, 0.001);
    let ip = floor(sp);
    let fp = fract(sp);
    let clamped_jitter = clamp(jitter, 0.0, 1.0);
    var min_dist_sq = 100.0;
    for (var dz = -1; dz <= 1; dz = dz + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
            for (var dx = -1; dx <= 1; dx = dx + 1) {
                let neighbor = vec3<f32>(f32(dx), f32(dy), f32(dz));
                let offset = mix(vec3<f32>(0.5), holo_hash33_voronoi(ip + neighbor), clamped_jitter);
                let diff = neighbor + offset - fp;
                min_dist_sq = min(min_dist_sq, dot(diff, diff));
            }
        }
    }
    return clamp(sqrt(min_dist_sq), 0.0, 1.0);
}

@fragment
fn fragment_main(input: VertexOutput) -> HoloFragmentOut {
    let node = nodes[input.node_index];
    let time = camera._padding0.x;
    let ro_world = camera._padding0.yzw;
    let rd_initial = normalize(input.world_pos - ro_world);
    var local_rd = rd_initial;
    @if(HOLO_ADM_GEODESIC || HOLO_STANDALONE)
    {
        let deflected = holo_adm_geodesic_deflect_ray(
            ro_world,
            rd_initial,
            camera._padding2.xyz,
            camera._padding1.z,
            camera._padding1.w
        );
        local_rd = deflected.dir;
    }
    let local_ro = ro_world - node.position_scale.xyz;

    let proxy_extents = node.half_extents_primitive.xyz * 1.35 + vec3<f32>(0.08);
    let hit_bounds = holo_ray_box_intersect(local_ro, local_rd, proxy_extents);
    let t_near = max(hit_bounds.x, 0.0);
    let t_far = hit_bounds.y;
    if (t_far <= t_near) {
        discard;
    }

    var t = t_near;
    var hit_p = vec3<f32>(0.0);
    var hit = false;
    let max_steps = min(HOLO_MAX_STEPS, 31u);
    let threshold = 0.003;

    for (var i = 0u; i < max_steps; i = i + 1u) {
        let p = local_ro + local_rd * t;
        let d = holo_evaluate_node_sdf(p, node, input.prim_type, input.prim_radius, time);
        if (d < threshold) {
            hit = true;
            hit_p = p;
            break;
        }
        t = t + max(d * 0.85, 0.008);
        if (t > t_far) {
            break;
        }
    }

    if (!hit) {
        discard;
    }

    let hit_pos = node.position_scale.xyz + hit_p;
    let clip_pos = camera.view_projection * vec4<f32>(hit_pos, 1.0);
    var exact_depth = clamp(clip_pos.z / max(clip_pos.w, 1e-6), 0.0, 1.0);
    @if(HOLO_LOG_DEPTH || HOLO_STANDALONE)
    {
        let z_far = select(1.0e9, camera._padding1.x, camera._padding1.x > 0.0);
        let c_scale = select(1.0, camera._padding1.y, camera._padding1.y > 0.0);
        exact_depth = select(
            exact_depth,
            holo_compute_log_depth(max(clip_pos.w, 0.0), z_far, c_scale),
            camera._padding1.x > 0.0
        );
    }

    let normal = holo_evaluate_normal(hit_p, node, input.prim_type, input.prim_radius, time);
    let ndotv = abs(dot(normal, -local_rd));
    let curvature = clamp(node.frequency_amplitude.w, 0.1, 4.0);
    let fresnel = pow(1.0 - ndotv, 2.2) * curvature;

    let constructive = max(0.0, holo_evaluate_interference(hit_p, node, time));
    let cw = clamp(node.manifold_tensor.w, 0.0, 1.0);
    var cellular_relief = 1.0;
    if (cw > 0.001) {
        let voronoi_f1 = proc_voronoi_f1_3d(hit_p, max(node.frequency_amplitude.x * 2.0, 1.0), 0.85);
        cellular_relief = mix(1.0, 0.85 + 0.30 * (1.0 - voronoi_f1), cw);
    }

    let scanline = 0.85 + 0.15 * sin(hit_p.y * 55.0 - time * 6.0);
    let latitude_ring = smoothstep(0.04, 0.0, abs(fract(hit_p.y * 4.0) - 0.5));
    let sigma_val = fract((node.frequency_amplitude.z + constructive * 0.25 + time * 0.05) / HOLO_TWO_PI);
    let spectral_rgb = holo_sigma_to_linear_rgb(sigma_val);

    let epistemic_q = node.manifold_tensor.x;
    let q_conf = clamp(select(1.0 / (1.0 + max(epistemic_q, 0.0) * 0.1), 1.0, epistemic_q <= 0.0), 0.0, 1.0);
    let certainty_gain = mix(0.45, 1.35, q_conf);
    let base_rgb = mix(node.emissive_color.rgb, spectral_rgb, 0.65);
    let emission_hdr = base_rgb * node.frequency_amplitude.y * (0.6 + fresnel * 1.5 + latitude_ring * 0.8)
                     * (1.0 + constructive * 0.7) * scanline * certainty_gain * cellular_relief;
    let base_alpha = clamp(0.35 + fresnel * 0.65 + latitude_ring * 0.35 + constructive * 0.25, 0.15, 1.0);

    var out: HoloFragmentOut;
    out.color = vec4<f32>(emission_hdr, base_alpha * node.emissive_color.a);
    @if(HOLO_EPISTEMIC_LENS || HOLO_STANDALONE)
    {
        let lens_rgba = holo_apply_epistemic_honesty_lens(
            emission_hdr,
            base_alpha,
            epistemic_q,
            node.manifold_tensor.y,
            hit_p,
            time,
            latitude_ring
        );
        out.color = vec4<f32>(lens_rgba.rgb, lens_rgba.a * node.emissive_color.a);
    }
    out.depth = exact_depth;
    return out;
}
