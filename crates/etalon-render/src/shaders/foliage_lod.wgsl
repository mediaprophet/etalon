// Continuous Multi-Scale Foliage LOD & Bézier Blade Generator (`foliage_lod.wgsl`)
//
// Computes GPU-driven procedural foliage realization:
// - Classifies distance LOD (LOD 0 Bézier, LOD 1 Clump Ribbons, LOD 2 Shells, LOD 3 SGGX)
// - Megapixel Governor: Clamps blade spawn count so total vertices <= 1.5x viewport pixel count
// - Generates cubic Bézier curve control points [p0, p1, p2, p3] under wind load and turgor droop
// - Bounded zero-heap output buffer

struct BladeVertex {
    position: vec4<f32>,       // xyz: world position, w: width
    normal_curve: vec4<f32>,   // xyz: blade surface normal, w: normalized curve parameter t in [0, 1]
};

struct FoliageLodUniform {
    camera_pos: vec4<f32>,     // xyz: camera world pos, w: max view distance (80m)
    viewport_dim: vec4<f32>,   // width_px, height_px, 1/width, 1/height
    wind_vector: vec4<f32>,    // xyz: wind velocity m/s, w: gust phase
    clipmap_center: vec4<f32>, // x, z: clipmap world center, y: cell_size_m, w: max_blade_budget
    view_proj: mat4x4<f32>,
};

struct EcotopeGpuPatch {
    species_mix: vec4<f32>,    // ryegrass, clover, tussock, herbs
    params: vec4<f32>,         // x: culm_height_m, y: LAI, z: turgor_mpa, w: moisture
    trample: vec4<f32>,        // x, z: dir, y: matted_ratio, w: pad
};

@group(0) @binding(0) var<uniform> uniforms: FoliageLodUniform;
@group(0) @binding(1) var<storage, read> patches: array<EcotopeGpuPatch>;
@group(0) @binding(2) var<storage, read_write> blade_vertices: array<BladeVertex>;
@group(0) @binding(3) var<storage, read_write> draw_indirect_args: array<atomic<u32>>;

// Integer PCG32 / XXHash32 spatial hash (bit-identical to `etalon-render::seeded_noise`;
// zero floating-point trig in hash primitives).
fn foliage_pcg32(input: u32) -> u32 {
    let state = input * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn foliage_xxh_rotl32(value: u32, shift: u32) -> u32 {
    return (value << shift) | (value >> (32u - shift));
}

fn foliage_xxh_round32(acc: u32, lane: u32) -> u32 {
    let a = acc + lane * 0x85EBCA77u;
    return foliage_xxh_rotl32(a, 13u) * 0x9E3779B1u;
}

fn foliage_xxhash32_u4(k0: u32, k1: u32, k2: u32, k3: u32) -> u32 {
    let v1 = foliage_xxh_round32(0x9E3779B1u + 0x85EBCA77u, k0);
    let v2 = foliage_xxh_round32(0x85EBCA77u, k1);
    let v3 = foliage_xxh_round32(0u, k2);
    let v4 = foliage_xxh_round32(0u - 0x9E3779B1u, k3);
    var h = foliage_xxh_rotl32(v1, 1u)
        + foliage_xxh_rotl32(v2, 7u)
        + foliage_xxh_rotl32(v3, 12u)
        + foliage_xxh_rotl32(v4, 18u)
        + 16u;
    h = h ^ (h >> 15u);
    h = h * 0x85EBCA77u;
    h = h ^ (h >> 13u);
    h = h * 0xC2B2AE3Du;
    h = h ^ (h >> 16u);
    return h;
}

fn hash_u32_unit_f32(h: u32) -> f32 {
    return f32(h >> 8u) * 0.000000059604644775390625;
}

fn hash21_u32(qx: i32, qz: i32, salt: u32) -> f32 {
    return hash_u32_unit_f32(foliage_pcg32(foliage_xxhash32_u4(
        bitcast<u32>(qx),
        bitcast<u32>(qz),
        salt,
        0x51F7A2E3u,
    )));
}

fn hash22_u32(qx: i32, qz: i32, blade_idx: u32, salt: u32) -> vec2<f32> {
    let hx = foliage_pcg32(foliage_xxhash32_u4(
        bitcast<u32>(qx),
        bitcast<u32>(qz),
        blade_idx,
        salt,
    ));
    let hy = foliage_pcg32(hx ^ 0xA24BAED4u);
    return vec2<f32>(hash_u32_unit_f32(hx), hash_u32_unit_f32(hy));
}

fn hash21(p: vec2<f32>) -> f32 {
    let qx = i32(floor(p.x * 1024.0));
    let qz = i32(floor(p.y * 1024.0));
    return hash21_u32(qx, qz, 0x243F6A88u);
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
    let qx = i32(floor(p.x * 1024.0));
    let qz = i32(floor(p.y * 1024.0));
    return hash22_u32(qx, qz, 0u, 0x85A308D3u);
}

@compute @workgroup_size(64, 1, 1)
fn foliage_cull_and_generate(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let patch_idx = global_id.x;
    let total_patches = u32(uniforms.clipmap_center.w);
    if (patch_idx >= total_patches || patch_idx >= arrayLength(&patches)) {
        return;
    }

    let has_indirect = arrayLength(&draw_indirect_args) >= 4u;
    if (patch_idx == 0u && has_indirect) {
        atomicStore(&draw_indirect_args[0], 4u);
        atomicStore(&draw_indirect_args[2], 0u);
        atomicStore(&draw_indirect_args[3], 0u);
    }

    let cell = patches[patch_idx];
    let cell_size = uniforms.clipmap_center.y;
    let grid_dim = 32u;

    let gx = f32(patch_idx % grid_dim);
    let gz = f32(patch_idx / grid_dim);
    let patch_pos = vec3<f32>(
        uniforms.clipmap_center.x + (gx - 16.0) * cell_size,
        0.0,
        uniforms.clipmap_center.z + (gz - 16.0) * cell_size
    );

    let delta_cam = patch_pos - uniforms.camera_pos.xyz;
    let dist = length(delta_cam);

    // Distance LOD classification
    if (dist >= uniforms.camera_pos.w) {
        return; // Beyond 80m horizon: handled by SGGX terrain shader
    }

    // Megapixel Governor: screen-space solid-angle density clamping bounded to the fixed
    // 16-blade per-patch output stride (`blade_vertices_buf` = `max_patches * 16 * 4`).
    let max_blades_per_patch = 16u;
    let total_pixels = uniforms.viewport_dim.x * uniforms.viewport_dim.y;
    let max_budget_per_m2 = (total_pixels * 1.5) / (3.14159 * 80.0 * 80.0);
    let distance_clamped = max(dist, 1.0);
    let screen_density_factor = 1.0 / (distance_clamped * distance_clamped);
    let target_blades = min(
        u32(clamp(300.0 * screen_density_factor * 16.0, 2.0, max(max_budget_per_m2, 10.0))),
        max_blades_per_patch,
    );

    let turgor = cell.params.z;
    let height_base = cell.params.x;
    let matted = cell.trample.y;

    // Quantized integer cell coordinates (canonical, cross-GPU deterministic).
    let qx = i32(floor(patch_pos.x / max(cell_size, 1.0e-4)));
    let qz = i32(floor(patch_pos.z / max(cell_size, 1.0e-4)));

    // Generate Cosserat Bézier blades in caller output buffer
    var emitted_blades = 0u;
    for (var b = 0u; b < target_blades; b = b + 1u) {
        let rnd = hash22_u32(qx, qz, b, 0x85A308D3u);
        let blade_root = patch_pos + vec3<f32>(
            (rnd.x - 0.5) * cell_size,
            0.0,
            (rnd.y - 0.5) * cell_size
        );

        // Wind deflection & turgor droop
        let wind_force = uniforms.wind_vector.xyz * (0.6 + 0.4 * sin(uniforms.wind_vector.w + rnd.x * 6.28));
        let droop_factor = (1.5 - min(turgor, 1.5)) * 0.45; // Low turgor increases droop

        let h = height_base * (0.8 + 0.4 * rnd.y);
        let p0 = blade_root;
        let p1 = blade_root + vec3<f32>(0.0, h * 0.35, 0.0);
        let p2 = blade_root + vec3<f32>(wind_force.x * 0.15, h * 0.70 - droop_factor * 0.1, wind_force.z * 0.15);
        let p3 = blade_root + vec3<f32>(
            wind_force.x * 0.35 + (rnd.x - 0.5) * droop_factor,
            h - droop_factor * 0.3,
            wind_force.z * 0.35 + (rnd.y - 0.5) * droop_factor
        );

        // Trample flattening
        var final_tip = p3;
        if (matted > 0.2) {
            final_tip = mix(p3, blade_root + vec3<f32>(cell.trample.x, 0.02, cell.trample.z) * h, matted);
        }

        // Emit 4 vertices along the blade for triangle strip
        let out_base = (patch_idx * max_blades_per_patch + b) * 4u;
        if (out_base + 3u < arrayLength(&blade_vertices)) {
            let width = 0.008 * (1.0 - matted * 0.5);

            blade_vertices[out_base + 0u] = BladeVertex(
                vec4<f32>(p0, width),
                vec4<f32>(0.0, 1.0, 0.0, 0.0)
            );
            blade_vertices[out_base + 1u] = BladeVertex(
                vec4<f32>(p1, width * 0.85),
                vec4<f32>(0.0, 1.0, 0.0, 0.33)
            );
            blade_vertices[out_base + 2u] = BladeVertex(
                vec4<f32>(p2, width * 0.65),
                vec4<f32>(0.0, 1.0, 0.0, 0.66)
            );
            blade_vertices[out_base + 3u] = BladeVertex(
                vec4<f32>(final_tip, width * 0.2),
                vec4<f32>(0.0, 1.0, 0.0, 1.0)
            );
            emitted_blades = b + 1u;
        }
    }

    if (emitted_blades > 0u && has_indirect) {
        let emitted_end = patch_idx * max_blades_per_patch + emitted_blades;
        atomicMax(&draw_indirect_args[1], emitted_end);
    }
}

// Band 1 (25-150 m) @location(4) cover silhouette-preserving alpha compensation.
fn compensate_band1_cover_alpha(alpha: f32, cover: f32) -> f32 {
    return clamp(max(alpha, 0.0) * max(cover, 0.0), 0.0, 1.0);
}

// Band 1 solid-angle inflation factor derived from @location(4) cover over [band_start_m, band_end_m].
fn band1_solid_angle_inflation(
    cover: f32,
    dist_m: f32,
    band_start_m: f32,
    band_end_m: f32,
) -> f32 {
    let span = max(band_end_m - band_start_m, 1e-4);
    let t = clamp((dist_m - band_start_m) / span, 0.0, 1.0);
    let smooth_w = t * t * (3.0 - 2.0 * t);
    let inflated = sqrt(clamp(cover, 1.0, 4.0));
    return mix(1.0, inflated, smooth_w);
}

// Analytical tip velocity (m/s) under harmonic gust oscillation and turgor-coupled compliance.
fn estimate_foliage_wind_tip_velocity(
    wind_velocity: vec3<f32>,
    gust_phase: f32,
    gust_omega_rad_s: f32,
    seed_x: f32,
    culm_height_m: f32,
    turgor_mpa: f32,
) -> vec3<f32> {
    let turgor_compliance = clamp(1.15 - 0.35 * clamp(turgor_mpa, 0.0, 1.5), 0.5, 1.25);
    let height_scale = clamp(culm_height_m / 0.12, 0.25, 4.0);
    let d_gust_dt = 0.4 * gust_omega_rad_s * cos(gust_phase + seed_x * 6.2831853);
    let scale = 0.35 * d_gust_dt * height_scale * turgor_compliance;
    return vec3<f32>(wind_velocity.x * scale, 0.0, wind_velocity.z * scale);
}

// Deterministic Interleaved Gradient Noise with temporal frame offset.
fn foliage_ign_noise_2d(pixel_xy: vec2<f32>, frame_index: u32) -> f32 {
    let shift = f32(frame_index & 63u) * 5.588238;
    let p = pixel_xy + vec2<f32>(shift, shift);
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// Complementary Band 1 retention predicate for Band 1 <-> Band 2 stochastic cross-fade.
fn foliage_band1_crossfade_keep(
    dist_m: f32,
    fade_start_m: f32,
    fade_end_m: f32,
    pixel_xy: vec2<f32>,
    frame_index: u32,
) -> bool {
    if (fade_end_m <= fade_start_m) {
        return dist_m < fade_start_m;
    }
    let t = clamp((dist_m - fade_start_m) / (fade_end_m - fade_start_m), 0.0, 1.0);
    let w_band2 = t * t * (3.0 - 2.0 * t);
    let w_band1 = 1.0 - w_band2;
    let noise = foliage_ign_noise_2d(pixel_xy, frame_index);
    return noise < w_band1;
}

// Unpack 8-byte physiological IOVR [chl_u8, ewt_u8, car_u8, ant_u8, temp_i8, char_u8, wind_phase_u8, flags_u8]
// and modulate foliage RGB albedo + PAR transmittance without mutating shared textures.
fn foliage_unpack_physiological_iovr_rgb_trans(
    lo: u32,
    hi: u32,
    base_rgb: vec3<f32>,
    base_transmittance: f32,
) -> vec4<f32> {
    let chl = f32(lo & 0xFFu) / 255.0;
    let ewt = f32((lo >> 8u) & 0xFFu) / 255.0;
    let car = f32((lo >> 16u) & 0xFFu) / 255.0;
    let ant = f32((lo >> 24u) & 0xFFu) / 255.0;
    let char_f = f32((hi >> 8u) & 0xFFu) / 255.0;

    let chl_loss = clamp(1.0 - chl, 0.0, 1.0);
    let drought = clamp(1.0 - ewt, 0.0, 1.0);
    let yellow_w = clamp(car * 0.65 + drought * 0.35 * (0.4 + 0.6 * chl_loss), 0.0, 1.0);
    let autumn_w = clamp(ant * (1.0 - 0.5 * char_f), 0.0, 1.0);

    let safe_rgb = max(base_rgb, vec3<f32>(0.0));
    let luma = dot(safe_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let drought_target = vec3<f32>(luma * 1.45 + 0.04, luma * 1.05 + 0.02, luma * 0.28);
    let antho_target = vec3<f32>(luma * 1.55 + 0.03, luma * 0.38, luma * 0.26);
    let char_target = vec3<f32>(0.02, 0.018, 0.017);

    let c1 = mix(safe_rgb, drought_target, yellow_w);
    let c2 = mix(c1, antho_target, autumn_w);
    let c_final = mix(c2, char_target, char_f);

    let trans_final = clamp(
        clamp(base_transmittance, 0.0, 1.0)
            * (1.0 + 0.20 * drought)
            * (1.0 - 0.30 * autumn_w)
            * (1.0 - 0.96 * char_f),
        0.0,
        0.95,
    );
    return vec4<f32>(c_final, trans_final);
}

// ============================================================================
// WP-SOTA-10: GPU-Driven Terrain-Grounded Grass Scatter + Indirect Draw Emitter
// ============================================================================

struct GrassScatterUniform {
    bounds_and_cell: vec4<f32>,    // min_x, min_z, max_x, max_z
    grid_and_water: vec4<f32>,     // grid_w, grid_h, water_level_y, water_margin_y
    slope_and_blade: vec4<f32>,    // min_normal_y, cell_size_m, min_height_m, max_height_m
    counts_and_seed: vec4<u32>,    // cells_x, cells_z, max_blades, index_count
    density_and_width: vec4<f32>,  // density_threshold, max_blades_per_cell, min_half_w, max_half_w
    wind_and_lean: vec4<f32>,      // min_lean, max_lean, root_sink_m, cell_origin_offset
};

struct GrassBladeInstanceGpu {
    root_height: vec4<f32>,
    dir_width: vec4<f32>,
    tint_phase: vec4<f32>,
};

struct GrassDrawIndirectCmdGpu {
    index_count: u32,
    instance_count: atomic<u32>,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

@group(1) @binding(0) var<uniform> grass_scatter: GrassScatterUniform;
@group(1) @binding(1) var<storage, read> terrain_samples: array<vec4<f32>>;
@group(1) @binding(2) var<storage, read_write> out_grass_blades: array<GrassBladeInstanceGpu>;
@group(1) @binding(3) var<storage, read_write> grass_indirect_cmd: GrassDrawIndirectCmdGpu;

fn cell_hash_u32(cx: i32, cz: i32, salt: u32) -> f32 {
    var h = bitcast<u32>(cx) * 0x9E3779B1u;
    h = h ^ (bitcast<u32>(cz) * 0x85EBCA77u);
    h = h ^ (salt * 0xC2B2AE3Du);
    h = h ^ (h >> 15u);
    h = h * 0x2C1B3C6Du;
    h = h ^ (h >> 12u);
    h = h * 0x297A2D39u;
    h = h ^ (h >> 15u);
    return f32(h & 0x00FFFFFFu) / 16777216.0;
}

fn sample_terrain_height_normal(wx: f32, wz: f32) -> vec4<f32> {
    let min_x = grass_scatter.bounds_and_cell.x;
    let min_z = grass_scatter.bounds_and_cell.y;
    let max_x = grass_scatter.bounds_and_cell.z;
    let max_z = grass_scatter.bounds_and_cell.w;
    let gw = max(u32(grass_scatter.grid_and_water.x), 2u);
    let gh = max(u32(grass_scatter.grid_and_water.y), 2u);
    let u = clamp((wx - min_x) / max(max_x - min_x, 1e-4), 0.0, 1.0) * f32(gw - 1u);
    let v = clamp((wz - min_z) / max(max_z - min_z, 1e-4), 0.0, 1.0) * f32(gh - 1u);
    let x0 = min(u32(floor(u)), gw - 1u);
    let z0 = min(u32(floor(v)), gh - 1u);
    let x1 = min(x0 + 1u, gw - 1u);
    let z1 = min(z0 + 1u, gh - 1u);
    let fx = fract(u);
    let fz = fract(v);
    let s00 = terrain_samples[z0 * gw + x0];
    let s10 = terrain_samples[z0 * gw + x1];
    let s01 = terrain_samples[z1 * gw + x0];
    let s11 = terrain_samples[z1 * gw + x1];
    let s0 = mix(s00, s10, fx);
    let s1 = mix(s01, s11, fx);
    let res = mix(s0, s1, fz);
    let n = normalize(res.yzw + vec3<f32>(0.0, 1e-5, 0.0));
    return vec4<f32>(res.x, n.x, n.y, n.z);
}

@compute @workgroup_size(64, 1, 1)
fn biome_grass_scatter_indirect(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cell_idx = gid.x;
    let cells_x = grass_scatter.counts_and_seed.x;
    let cells_z = grass_scatter.counts_and_seed.y;
    let total_cells = cells_x * cells_z;
    if (cell_idx >= total_cells) {
        return;
    }

    let ix = i32(cell_idx % cells_x) - i32(cells_x / 2u);
    let iz = i32(cell_idx / cells_x) - i32(cells_z / 2u);
    let cell_size = grass_scatter.slope_and_blade.y;
    let center_x = 0.5 * (grass_scatter.bounds_and_cell.x + grass_scatter.bounds_and_cell.z);
    let center_z = 0.5 * (grass_scatter.bounds_and_cell.y + grass_scatter.bounds_and_cell.w);
    let base_x = center_x + (f32(ix) + 0.5) * cell_size;
    let base_z = center_z + (f32(iz) + 0.5) * cell_size;
    let ix_world = i32(floor(base_x / cell_size));
    let iz_world = i32(floor(base_z / cell_size));

    let clump_density = cell_hash_u32(ix_world, iz_world, 5u);
    if (clump_density < grass_scatter.density_and_width.x) {
        return;
    }

    let min_x = grass_scatter.bounds_and_cell.x + 0.30;
    let min_z = grass_scatter.bounds_and_cell.y + 0.30;
    let max_x = grass_scatter.bounds_and_cell.z - 0.30;
    let max_z = grass_scatter.bounds_and_cell.w - 0.30;
    let water_cutoff = grass_scatter.grid_and_water.z + grass_scatter.grid_and_water.w;
    let min_ny = grass_scatter.slope_and_blade.x;
    let max_blades_cap = min(grass_scatter.counts_and_seed.z, arrayLength(&out_grass_blades));

    let blades_in_cell = 8u + u32(clump_density * grass_scatter.density_and_width.y);
    for (var b: u32 = 0u; b < blades_in_cell; b = b + 1u) {
        let rx = cell_hash_u32(ix_world, iz_world, 100u + b * 3u);
        let rz = cell_hash_u32(ix_world, iz_world, 101u + b * 3u);
        let rv = cell_hash_u32(ix_world, iz_world, 102u + b * 3u);
        let wx = base_x + (rx - 0.5) * cell_size * 1.15;
        let wz = base_z + (rz - 0.5) * cell_size * 1.15;
        if (wx < min_x || wx > max_x || wz < min_z || wz > max_z) {
            continue;
        }
        let sample = sample_terrain_height_normal(wx, wz);
        let wy = sample.x;
        let ny = sample.z;
        // GPU rejection gates: zero grass underwater/wet-mud and zero grass on steep cliffs.
        if (wy <= water_cutoff || ny < min_ny) {
            continue;
        }

        let slot = atomicAdd(&grass_indirect_cmd.instance_count, 1u);
        if (slot >= max_blades_cap) {
            atomicMin(&grass_indirect_cmd.instance_count, max_blades_cap);
            return;
        }

        let yaw = rx * 6.2831853;
        let h = mix(grass_scatter.slope_and_blade.z, grass_scatter.slope_and_blade.w, rv);
        let half_w = mix(grass_scatter.density_and_width.z, grass_scatter.density_and_width.w, 1.0 - rv);
        let lean = mix(grass_scatter.wind_and_lean.x, grass_scatter.wind_and_lean.y, rz);
        let warm = rv * 0.45 + clump_density * 0.25;
        let tint = vec3<f32>(
            0.15 + 0.14 * warm,
            0.27 + 0.13 * (1.0 - warm * 0.4),
            0.08 + 0.04 * (1.0 - warm),
        );
        out_grass_blades[slot] = GrassBladeInstanceGpu(
            vec4<f32>(wx, wy - grass_scatter.wind_and_lean.z, wz, h),
            vec4<f32>(cos(yaw), sin(yaw), half_w, lean),
            vec4<f32>(tint, (rx + rz) * 6.2831853),
        );
    }
}
