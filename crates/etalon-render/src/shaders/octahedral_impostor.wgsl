// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0

// Octahedral impostor and surfel runtime shading shader.
// Zero non-ASCII. Zero sin()/fract() hashing (integer PCG32 + 4x4 blue-noise table).

const IMPOSTOR_FLAG_HEMI_OCT: u32 = 1u;
const IMPOSTOR_FLAG_ALPHA_CUTOUT: u32 = 2u;
const IMPOSTOR_FLAG_PREV_IMPOSTOR: u32 = 4u;
const IMPOSTOR_FLAG_TWOSIDED_NORMAL: u32 = 8u;
const IMPOSTOR_HYSTERESIS_FRAC: f32 = 0.08;

// Mirrors `OctahedralImpostorUniformGpu` (80 bytes, 5 x 16-byte rows).
struct OctahedralImpostorUniform {
    // xyz: world-space pivot center (m), w: bounding radius (m)
    impostor_center_radius: vec4<f32>,
    // xyz: camera world pos (m), w: camera distance (m)
    camera_pos_dist: vec4<f32>,
    // xyz: unit sun direction toward light, w: sun radiance scale
    sun_dir_intensity: vec4<f32>,
    // x: switch_dist_m, y: hysteresis_half_band_m, z: parallax_depth_scale, w: crossfade_alpha
    lod_and_parallax: vec4<f32>,
    // x: grid_dim, y: flags, z: frame_index, w: instance_seed
    atlas_params: vec4<u32>,
};

struct OctTriFrames {
    cell0: vec2<u32>,
    cell1: vec2<u32>,
    cell2: vec2<u32>,
    weights: vec3<f32>,
};

struct OctImpostorSample {
    albedo_alpha: vec4<f32>,
    world_normal: vec3<f32>,
    depth_norm: f32,
};

struct OctImpostorVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
    @location(1) view_dir_world: vec3<f32>,
    @location(2) tangent_world: vec3<f32>,
    @location(3) bitangent_world: vec3<f32>,
    @location(4) billboard_normal: vec3<f32>,
};

@group(0) @binding(0) var<uniform> impostor: OctahedralImpostorUniform;
@group(0) @binding(1) var atlas_albedo: texture_2d<f32>;
@group(0) @binding(2) var atlas_normal_depth: texture_2d<f32>;
@group(0) @binding(3) var atlas_sampler: sampler;
@group(0) @binding(4) var<uniform> camera_view_proj: mat4x4<f32>;

fn oct_is_finite_f32(x: f32) -> bool {
    return (x == x) && (abs(x) < 3.4e38);
}

fn oct_sanitize_f32(x: f32, fallback: f32) -> f32 {
    return select(fallback, x, oct_is_finite_f32(x));
}

fn oct_safe_normalize3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len_sq = dot(v, v);
    if (!oct_is_finite_f32(len_sq) || len_sq <= 1.0e-12) {
        return fallback;
    }
    return v * inverseSqrt(len_sq);
}

fn oct_sign_not_zero(v: f32) -> f32 {
    return select(-1.0, 1.0, v >= 0.0);
}

fn oct_pcg32(input: u32) -> u32 {
    let state = input * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Register-packed 4x4 blue-noise / Bayer rank matrix (0..15 bijective per 4x4 tile).
fn blue_noise_4x4_threshold(pixel: vec2<u32>, frame_index: u32, instance_seed: u32) -> f32 {
    let px = (pixel.x + (oct_pcg32(instance_seed) & 3u)) & 3u;
    let py = (pixel.y + (oct_pcg32(instance_seed ^ 0x9E3779B1u) & 3u)) & 3u;
    let idx = py * 4u + px;
    let lo_lut = 0x6E4CA280u;
    let hi_lut = 0x5D7F91B3u;
    let packed = select(lo_lut, hi_lut, idx >= 8u);
    let shift = (idx & 7u) * 4u;
    let base_rank = (packed >> shift) & 15u;
    let scramble = oct_pcg32(frame_index ^ (instance_seed * 0x85EBCA77u)) & 15u;
    let rank = base_rank ^ scramble;
    return (f32(rank) + 0.5) * 0.0625;
}

// Hemi-octahedral encoding (Y-up upper hemisphere -> [0, 1]^2), matches CPU encoder.
fn oct_encode_hemi(dir_in: vec3<f32>) -> vec2<f32> {
    let d0 = oct_safe_normalize3(dir_in, vec3<f32>(0.0, 1.0, 0.0));
    let dh = oct_safe_normalize3(vec3<f32>(d0.x, max(d0.y, 0.0), d0.z), vec3<f32>(0.0, 1.0, 0.0));
    let l1 = max(abs(dh.x) + dh.y + abs(dh.z), 1.0e-6);
    let px = dh.x / l1;
    let pz = dh.z / l1;
    let sx = px + pz;
    let sy = px - pz;
    return clamp(vec2<f32>(sx, sy) * 0.5 + vec2<f32>(0.5, 0.5), vec2<f32>(0.0), vec2<f32>(1.0));
}

// Hemi-octahedral decoding ([0, 1]^2 -> Y-up unit vector), matches CPU decoder.
fn oct_decode_hemi(uv_in: vec2<f32>) -> vec3<f32> {
    let uv = clamp(vec2<f32>(oct_sanitize_f32(uv_in.x, 0.5), oct_sanitize_f32(uv_in.y, 0.5)), vec2<f32>(0.0), vec2<f32>(1.0));
    let sx = uv.x * 2.0 - 1.0;
    let sy = uv.y * 2.0 - 1.0;
    let px = (sx + sy) * 0.5;
    let pz = (sx - sy) * 0.5;
    let py = max(1.0 - abs(px) - abs(pz), 0.0);
    return oct_safe_normalize3(vec3<f32>(px, py, pz), vec3<f32>(0.0, 1.0, 0.0));
}

// Full-octahedral encoding (unit sphere -> [0, 1]^2, Y-up).
fn oct_encode_full(dir_in: vec3<f32>) -> vec2<f32> {
    let d = oct_safe_normalize3(dir_in, vec3<f32>(0.0, 1.0, 0.0));
    let l1 = max(abs(d.x) + abs(d.y) + abs(d.z), 1.0e-6);
    var px = d.x / l1;
    var pz = d.z / l1;
    if (d.y < 0.0) {
        let ox = (1.0 - abs(pz)) * oct_sign_not_zero(px);
        let oz = (1.0 - abs(px)) * oct_sign_not_zero(pz);
        px = ox;
        pz = oz;
    }
    return clamp(vec2<f32>(px, pz) * 0.5 + vec2<f32>(0.5, 0.5), vec2<f32>(0.0), vec2<f32>(1.0));
}

// Full-octahedral decoding ([0, 1]^2 -> unit sphere, Y-up).
fn oct_decode_full(uv_in: vec2<f32>) -> vec3<f32> {
    let uv = clamp(vec2<f32>(oct_sanitize_f32(uv_in.x, 0.5), oct_sanitize_f32(uv_in.y, 0.5)), vec2<f32>(0.0), vec2<f32>(1.0));
    var px = uv.x * 2.0 - 1.0;
    var pz = uv.y * 2.0 - 1.0;
    let py = 1.0 - abs(px) - abs(pz);
    if (py < 0.0) {
        let ox = (1.0 - abs(pz)) * oct_sign_not_zero(px);
        let oz = (1.0 - abs(px)) * oct_sign_not_zero(pz);
        px = ox;
        pz = oz;
    }
    return oct_safe_normalize3(vec3<f32>(px, py, pz), vec3<f32>(0.0, 1.0, 0.0));
}

fn oct_encode_dir(dir: vec3<f32>, use_hemi: bool) -> vec2<f32> {
    return select(oct_encode_full(dir), oct_encode_hemi(dir), use_hemi);
}

fn oct_decode_cell_dir(cell: vec2<u32>, grid_dim: u32, use_hemi: bool) -> vec3<f32> {
    let denom = f32(max(grid_dim, 2u) - 1u);
    let uv = vec2<f32>(f32(cell.x) / denom, f32(cell.y) / denom);
    return select(oct_decode_full(uv), oct_decode_hemi(uv), use_hemi);
}

// Selects 3 atlas frames + barycentric weights summing to 1.0 (matches CPU selector).
fn oct_select_tri_frames(dir: vec3<f32>, grid_dim_in: u32, use_hemi: bool) -> OctTriFrames {
    var out: OctTriFrames;
    if (grid_dim_in <= 1u) {
        out.cell0 = vec2<u32>(0u, 0u);
        out.cell1 = vec2<u32>(0u, 0u);
        out.cell2 = vec2<u32>(0u, 0u);
        out.weights = vec3<f32>(1.0, 0.0, 0.0);
        return out;
    }
    let g_max = grid_dim_in - 1u;
    let uv = oct_encode_dir(dir, use_hemi);
    let gx = clamp(uv.x * f32(g_max), 0.0, f32(g_max));
    let gy = clamp(uv.y * f32(g_max), 0.0, f32(g_max));
    let x0 = min(u32(floor(gx)), g_max - 1u);
    let y0 = min(u32(floor(gy)), g_max - 1u);
    let fx = clamp(gx - f32(x0), 0.0, 1.0);
    let fy = clamp(gy - f32(y0), 0.0, 1.0);

    out.cell0 = vec2<u32>(x0, y0);
    out.cell2 = vec2<u32>(x0 + 1u, y0 + 1u);
    if (fx >= fy) {
        out.cell1 = vec2<u32>(x0 + 1u, y0);
        out.weights = vec3<f32>(1.0 - fx, fx - fy, fy);
    } else {
        out.cell1 = vec2<u32>(x0, y0 + 1u);
        out.weights = vec3<f32>(1.0 - fy, fy - fx, fx);
    }
    return out;
}

// Explicit cell padding [0.004, 0.996] prevents mip-0 bilinear bleed across atlas cells.
fn oct_cell_atlas_uv(cell: vec2<u32>, local_uv: vec2<f32>, grid_dim: u32) -> vec2<f32> {
    let g = f32(max(grid_dim, 1u));
    let clamped = clamp(local_uv, vec2<f32>(0.004), vec2<f32>(0.996));
    return (vec2<f32>(f32(cell.x), f32(cell.y)) + clamped) / g;
}

// Parallax UV offset projecting camera view ray onto the captured frame basis.
fn oct_parallax_frame_uv(
    local_uv: vec2<f32>,
    view_dir: vec3<f32>,
    frame_dir: vec3<f32>,
    depth_norm: f32,
    parallax_scale: f32,
) -> vec2<f32> {
    let f_dir = oct_safe_normalize3(frame_dir, vec3<f32>(0.0, 0.0, 1.0));
    let ref_up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(f_dir.y) > 0.96);
    let f_right = oct_safe_normalize3(cross(ref_up, f_dir), vec3<f32>(1.0, 0.0, 0.0));
    let f_up = oct_safe_normalize3(cross(f_dir, f_right), vec3<f32>(0.0, 1.0, 0.0));

    let v = oct_safe_normalize3(view_dir, f_dir);
    let v_z = max(dot(v, f_dir), 0.2);
    let d_off = (oct_sanitize_f32(depth_norm, 0.5) - 0.5) * oct_sanitize_f32(parallax_scale, 0.0);
    let offset = vec2<f32>(dot(v, f_right), dot(v, f_up)) * (d_off / v_z);
    return clamp(local_uv + offset, vec2<f32>(0.0), vec2<f32>(1.0));
}

fn oct_reconstruct_world_normal(encoded_rgb: vec3<f32>, fallback_normal: vec3<f32>, two_sided: bool) -> vec3<f32> {
    let safe_rgb = vec3<f32>(
        oct_sanitize_f32(encoded_rgb.x, 0.5),
        oct_sanitize_f32(encoded_rgb.y, 0.5),
        oct_sanitize_f32(encoded_rgb.z, 1.0),
    );
    let n = oct_safe_normalize3(safe_rgb * 2.0 - vec3<f32>(1.0), fallback_normal);
    if (two_sided && dot(n, fallback_normal) < 0.0) {
        return -n;
    }
    return n;
}

// Hysteresis deadband latch + cross-fade factor in [0, 1] (0 = mesh, 1 = impostor).
// Matches Rust `impostor_hysteresis_lod_blend_with_band` via IMPOSTOR_FLAG_PREV_IMPOSTOR.
fn impostor_hysteresis_lod_blend(
    dist_m: f32,
    switch_dist_m: f32,
    half_band_m: f32,
    prev_is_impostor: bool,
) -> f32 {
    let d = oct_sanitize_f32(dist_m, 0.0);
    let sw = oct_sanitize_f32(switch_dist_m, 0.0);
    if (sw <= 0.0 || d <= 0.0) {
        return 0.0;
    }
    let hb = max(oct_sanitize_f32(half_band_m, sw * IMPOSTOR_HYSTERESIS_FRAC), 0.5);
    let exit_dist = max(sw - hb, 0.0);
    let enter_dist = sw + hb;
    if (prev_is_impostor) {
        if (d <= exit_dist) {
            return 0.0;
        }
    } else if (d < enter_dist) {
        return 0.0;
    }
    let t = clamp((d - exit_dist) / max(enter_dist - exit_dist, 1.0e-4), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// Integer 4x4 blue-noise threshold cross-fade test (zero sin/fract hashing).
fn oct_impostor_dither_keep(frag_xy: vec2<f32>, coverage: f32, frame_index: u32, instance_seed: u32) -> bool {
    let c = clamp(oct_sanitize_f32(coverage, 0.0), 0.0, 1.0);
    if (c <= 0.0) {
        return false;
    }
    if (c >= 1.0) {
        return true;
    }
    let pixel = vec2<u32>(u32(max(frag_xy.x, 0.0)), u32(max(frag_xy.y, 0.0)));
    return c > blue_noise_4x4_threshold(pixel, frame_index, instance_seed);
}

// Samples 3 barycentric atlas frames with parallax depth offset and normal reconstruction.
fn oct_sample_impostor_blended(
    local_uv: vec2<f32>,
    view_dir: vec3<f32>,
    fallback_normal: vec3<f32>,
) -> OctImpostorSample {
    let grid_dim = max(impostor.atlas_params.x, 1u);
    let flags = impostor.atlas_params.y;
    let use_hemi = (flags & IMPOSTOR_FLAG_HEMI_OCT) != 0u;
    let two_sided = (flags & IMPOSTOR_FLAG_TWOSIDED_NORMAL) != 0u;
    let p_scale = impostor.lod_and_parallax.z;

    let tri = oct_select_tri_frames(view_dir, grid_dim, use_hemi);
    let d0 = oct_decode_cell_dir(tri.cell0, grid_dim, use_hemi);
    let d1 = oct_decode_cell_dir(tri.cell1, grid_dim, use_hemi);
    let d2 = oct_decode_cell_dir(tri.cell2, grid_dim, use_hemi);

    // Coarse depth fetch for parallax refinement, followed by parallax-shifted taps.
    let uv0_raw = oct_cell_atlas_uv(tri.cell0, local_uv, grid_dim);
    let uv1_raw = oct_cell_atlas_uv(tri.cell1, local_uv, grid_dim);
    let uv2_raw = oct_cell_atlas_uv(tri.cell2, local_uv, grid_dim);

    // Explicit mip 0 avoids cross-cell bleed across adjacent octahedral atlas tiles.
    let nd0_raw = textureSampleLevel(atlas_normal_depth, atlas_sampler, uv0_raw, 0.0);
    let nd1_raw = textureSampleLevel(atlas_normal_depth, atlas_sampler, uv1_raw, 0.0);
    let nd2_raw = textureSampleLevel(atlas_normal_depth, atlas_sampler, uv2_raw, 0.0);

    let puv0 = oct_parallax_frame_uv(local_uv, view_dir, d0, nd0_raw.a, p_scale);
    let puv1 = oct_parallax_frame_uv(local_uv, view_dir, d1, nd1_raw.a, p_scale);
    let puv2 = oct_parallax_frame_uv(local_uv, view_dir, d2, nd2_raw.a, p_scale);

    let uv0 = oct_cell_atlas_uv(tri.cell0, puv0, grid_dim);
    let uv1 = oct_cell_atlas_uv(tri.cell1, puv1, grid_dim);
    let uv2 = oct_cell_atlas_uv(tri.cell2, puv2, grid_dim);

    let c0 = textureSampleLevel(atlas_albedo, atlas_sampler, uv0, 0.0);
    let c1 = textureSampleLevel(atlas_albedo, atlas_sampler, uv1, 0.0);
    let c2 = textureSampleLevel(atlas_albedo, atlas_sampler, uv2, 0.0);
    let nd0 = textureSampleLevel(atlas_normal_depth, atlas_sampler, uv0, 0.0);
    let nd1 = textureSampleLevel(atlas_normal_depth, atlas_sampler, uv1, 0.0);
    let nd2 = textureSampleLevel(atlas_normal_depth, atlas_sampler, uv2, 0.0);

    let w = tri.weights;
    let albedo_alpha = c0 * w.x + c1 * w.y + c2 * w.z;
    let n_enc = nd0.rgb * w.x + nd1.rgb * w.y + nd2.rgb * w.z;
    let depth_norm = oct_sanitize_f32(nd0.a * w.x + nd1.a * w.y + nd2.a * w.z, 0.5);

    var out: OctImpostorSample;
    out.albedo_alpha = vec4<f32>(
        max(oct_sanitize_f32(albedo_alpha.r, 0.0), 0.0),
        max(oct_sanitize_f32(albedo_alpha.g, 0.0), 0.0),
        max(oct_sanitize_f32(albedo_alpha.b, 0.0), 0.0),
        clamp(oct_sanitize_f32(albedo_alpha.a, 0.0), 0.0, 1.0),
    );
    out.world_normal = oct_reconstruct_world_normal(n_enc, fallback_normal, two_sided);
    out.depth_norm = clamp(depth_norm, 0.0, 1.0);
    return out;
}

@vertex
fn vs_octahedral_impostor(@builtin(vertex_index) vi: u32) -> OctImpostorVsOut {
    let corner = vec2<f32>(
        f32(vi & 1u) * 2.0 - 1.0,
        f32((vi >> 1u) & 1u) * 2.0 - 1.0,
    );
    let center = impostor.impostor_center_radius.xyz;
    let radius = max(oct_sanitize_f32(impostor.impostor_center_radius.w, 1.0), 1.0e-3);
    let view_dir = oct_safe_normalize3(impostor.camera_pos_dist.xyz - center, vec3<f32>(0.0, 0.0, 1.0));
    let ref_up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(view_dir.y) > 0.96);
    let right = oct_safe_normalize3(cross(ref_up, view_dir), vec3<f32>(1.0, 0.0, 0.0));
    let up = oct_safe_normalize3(cross(view_dir, right), vec3<f32>(0.0, 1.0, 0.0));
    let world_pos = center + (right * corner.x + up * corner.y) * radius;

    var out: OctImpostorVsOut;
    out.clip_pos = camera_view_proj * vec4<f32>(world_pos, 1.0);
    out.local_uv = corner * 0.5 + vec2<f32>(0.5, 0.5);
    out.view_dir_world = view_dir;
    out.tangent_world = right;
    out.bitangent_world = up;
    out.billboard_normal = view_dir;
    return out;
}

@fragment
fn fs_octahedral_impostor(in: OctImpostorVsOut) -> @location(0) vec4<f32> {
    let n_fallback = oct_safe_normalize3(in.billboard_normal, vec3<f32>(0.0, 1.0, 0.0));
    let imp_sample = oct_sample_impostor_blended(in.local_uv, in.view_dir_world, n_fallback);

    let flags = impostor.atlas_params.y;
    let prev_impostor = (flags & IMPOSTOR_FLAG_PREV_IMPOSTOR) != 0u;
    let fade_w = impostor_hysteresis_lod_blend(
        impostor.camera_pos_dist.w,
        impostor.lod_and_parallax.x,
        impostor.lod_and_parallax.y,
        prev_impostor,
    ) * clamp(oct_sanitize_f32(impostor.lod_and_parallax.w, 1.0), 0.0, 1.0);

    let dither_keep = oct_impostor_dither_keep(
        in.clip_pos.xy,
        fade_w,
        impostor.atlas_params.z,
        impostor.atlas_params.w,
    );
    let alpha_cutout = (flags & IMPOSTOR_FLAG_ALPHA_CUTOUT) != 0u;
    if (!dither_keep || (alpha_cutout && imp_sample.albedo_alpha.a < 0.45)) {
        discard;
    }

    let sun_dir = oct_safe_normalize3(impostor.sun_dir_intensity.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let sun_scale = max(oct_sanitize_f32(impostor.sun_dir_intensity.w, 1.0), 0.0);
    let n_dot_l = max(dot(imp_sample.world_normal, sun_dir), 0.0);
    let ambient = 0.22 + 0.12 * max(imp_sample.world_normal.y, 0.0);
    let lit = imp_sample.albedo_alpha.rgb * (ambient + n_dot_l * sun_scale);
    return vec4<f32>(lit, imp_sample.albedo_alpha.a);
}
