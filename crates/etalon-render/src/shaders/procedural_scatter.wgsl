// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0
//
// Generalized 2-stage GPU procedural instancing & indirect compaction.
// Pure integer XXHash32 + PCG32 (RXS-M-XS-32) over quantized canonical tile
// coordinates so CPU physics and GPU scatter match bit-for-bit before rebase.
// Pure integer hash + PRNG only. Zero non-ASCII characters.

const MAX_SCATTER_LAYERS: u32 = 32u;
const MAX_RECURSION_DEPTH: u32 = 2u;

const XXH_PRIME32_1: u32 = 0x9E3779B1u;
const XXH_PRIME32_2: u32 = 0x85EBCA77u;
const XXH_PRIME32_3: u32 = 0xC2B2AE3Du;
const XXH_PRIME32_4: u32 = 0x27D4EB2Fu;
const XXH_PRIME32_5: u32 = 0x165667B1u;
const SCATTER_CANONICAL_SEED: u32 = 0x6A09E667u;
const PCG32_MULT: u32 = 747796405u;
const PCG32_OUT_MULT: u32 = 277803737u;
const INV_2_POW_24: f32 = 0.000000059604644775390625;
const TWO_PI: f32 = 6.283185307179586;

const INSTANCE_FLAG_SHADOW_CASTER: u32 = 1u << 0u;
const INSTANCE_FLAG_GI_PARTICIPATION: u32 = 1u << 1u;
const INSTANCE_FLAG_COLLIDABLE: u32 = 1u << 2u;
const INSTANCE_FLAG_PERSISTENT_LANDMARK: u32 = 1u << 3u;
const INSTANCE_FLAG_STREAM_HOLO: u32 = 1u << 4u;
const INSTANCE_FLAG_STREAM_IMPOSTOR: u32 = 1u << 5u;
const INSTANCE_FLAG_DEPTH_SHIFT: u32 = 8u;

const TOMBSTONE_EMPTY: u32 = 0xFFFFFFFFu;
const TOMBSTONE_MAX_PROBE: u32 = 16u;
const MASK_FLAG_VALID: u32 = 1u << 0u;
const CULL_FLAG_FRUSTUM_ENABLED: u32 = 1u << 0u;
const CULL_FLAG_DIST_ENABLED: u32 = 1u << 1u;
const CULL_FLAG_TOMBSTONE_ENABLED: u32 = 1u << 2u;

// 176 bytes (11 x 16B).
struct ScatterUniformsGpu {
    frustum_planes: array<vec4<f32>, 6>,
    // xyz = camera pos (origin-relative), w = max draw distance (m)
    camera_pos_and_max_dist: vec4<f32>,
    // xyz = tile-local origin rebase offset subtracted on emit, w = time (s)
    origin_rebase_offset: vec4<f32>,
    // x = tile_q_x, y = tile_q_z, z = active_layer_count, w = max_recursion_depth
    tile_and_caps: vec4<i32>,
    // x = max_instances_cap, y = candidates_per_layer, z = tombstone_bitset_words, w = tombstone_table_mask
    counts: vec4<u32>,
    // x = mask_sample_count, y = tombstone_entry_count, z = cull_flags, w = reserved
    mask_and_flags: vec4<u32>,
};

// 48 bytes (3 x 16B).
struct ScatterMaskSampleGpu {
    // x = elevation_m, y = slope_deg, z = solar_aspect_rad, w = curvature
    topo: vec4<f32>,
    // x = water_distance_m, y = exclusion_sdf_m, z = burn_scar, w = canopy_shade
    context: vec4<f32>,
    // x = soil_class_slga (0..31), y = wet_u16 | (snow_u16 << 16), z = cell_id, w = flags
    soil_and_env: vec4<u32>,
};

// 160 bytes (10 x 16B).
struct ScatterLayerRuleGpu {
    // xyz = min bound in tile-local space (y = elevation_m), w = cell_size_m
    level6_aabb_min: vec4<f32>,
    // xyz = max bound in tile-local space (y = elevation_m), w = min_spacing_m
    level6_aabb_max: vec4<f32>,
    // x = min_elev_m, y = max_elev_m, z = min_slope_deg, w = max_slope_deg
    elev_slope_range: vec4<f32>,
    // x = preferred_aspect_rad, y = min_aspect_cos, z = min_curvature, w = max_curvature
    aspect_curv_range: vec4<f32>,
    // x = min_water_dist_m, y = max_water_dist_m, z = min_exclusion_sdf_m, w = max_burn_scar
    water_excl_burn: vec4<f32>,
    // x = min_canopy_shade, y = max_canopy_shade, z = scale_min, w = scale_max
    canopy_scale: vec4<f32>,
    // x = age_min, y = age_max, z = wind_stiffness, w = spawn_probability
    age_wind_prob: vec4<f32>,
    // xyz = base linear tint, w = base chlorophyll
    base_tint_chloro: vec4<f32>,
    // x = layer_id, y = archetype_id, z = archetype_hash, w = soil_mask_bits
    ids: vec4<u32>,
    // x = flags, y = recursion_depth, z = cells_per_axis, w = mask_offset
    dispatch: vec4<u32>,
};

// Exact 64-byte aligned GPU instance record (4 x 16B).
struct ProceduralInstanceGpu {
    // xyz = origin-relative position (m), w = yaw (rad)
    pos_yaw: vec4<f32>,
    // x = archetype_id
    // y = packed_pick_id = (layer_id << 24u) | (instance_seed_id & 0x00FFFFFFu)
    // z = age_unorm16 | (stiffness_unorm16 << 16u)
    // w = flags_u16 | (wind_phase_unorm16 << 16u)
    ids_and_packed: vec4<u32>,
    // xyz = linear RGB tint, w = chlorophyll [0, 1]
    tint_chlorophyll: vec4<f32>,
    // x = wetness [0, 1], y = char [0, 1], z = snow [0, 1], w = uniform scale
    env_and_scale: vec4<f32>,
};

struct DrawIndexedIndirectCommandGpu {
    index_count: u32,
    instance_count: atomic<u32>,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

struct ScatterCountersGpu {
    candidate_count: atomic<u32>,
    culled_count: atomic<u32>,
    tombstoned_count: atomic<u32>,
    rejected_rule_count: atomic<u32>,
    stream0_count: atomic<u32>,
    stream1_count: atomic<u32>,
    stream2_count: atomic<u32>,
    overflow_count: atomic<u32>,
};

@group(0) @binding(0) var<uniform> uniforms: ScatterUniformsGpu;
@group(0) @binding(1) var<storage, read> rules: array<ScatterLayerRuleGpu>;
@group(0) @binding(2) var<storage, read> mask_samples: array<ScatterMaskSampleGpu>;
@group(0) @binding(3) var<storage, read_write> candidates: array<ProceduralInstanceGpu>;
@group(0) @binding(4) var<storage, read_write> counters: ScatterCountersGpu;
// Words [0 .. tombstone_bitset_words) hold bloom/exact bitset; trailing words
// hold open-addressed packed pick IDs (0xFFFFFFFFu = empty slot).
@group(0) @binding(5) var<storage, read> tombstone_data: array<u32>;
@group(0) @binding(6) var<storage, read_write> stream0_instances: array<ProceduralInstanceGpu>;
@group(0) @binding(7) var<storage, read_write> stream1_instances: array<ProceduralInstanceGpu>;
@group(0) @binding(8) var<storage, read_write> stream2_instances: array<ProceduralInstanceGpu>;
@group(0) @binding(9) var<storage, read_write> indirect_cmds: array<DrawIndexedIndirectCommandGpu>;

fn xxh32_rotl(x: u32, r: u32) -> u32 {
    return (x << r) | (x >> (32u - r));
}

fn xxh32_round(acc: u32, lane: u32) -> u32 {
    return xxh32_rotl(acc + lane * XXH_PRIME32_2, 13u) * XXH_PRIME32_1;
}

fn xxhash32_seed5_with_seed(
    tile_q_x: i32,
    tile_q_z: i32,
    cell_id: u32,
    layer_id: u32,
    archetype_hash: u32,
    seed: u32,
) -> u32 {
    let w0 = bitcast<u32>(tile_q_x);
    let w1 = bitcast<u32>(tile_q_z);
    let w2 = cell_id;
    let w3 = layer_id;
    let w4 = archetype_hash;

    var v1 = seed + XXH_PRIME32_1 + XXH_PRIME32_2;
    var v2 = seed + XXH_PRIME32_2;
    var v3 = seed;
    var v4 = seed - XXH_PRIME32_1;

    v1 = xxh32_round(v1, w0);
    v2 = xxh32_round(v2, w1);
    v3 = xxh32_round(v3, w2);
    v4 = xxh32_round(v4, w3);

    var h = xxh32_rotl(v1, 1u)
        + xxh32_rotl(v2, 7u)
        + xxh32_rotl(v3, 12u)
        + xxh32_rotl(v4, 18u);
    h = h + 20u;
    h = h + w4 * XXH_PRIME32_3;
    h = xxh32_rotl(h, 17u) * XXH_PRIME32_4;
    h = h ^ (h >> 15u);
    h = h * XXH_PRIME32_2;
    h = h ^ (h >> 13u);
    h = h * XXH_PRIME32_3;
    h = h ^ (h >> 16u);
    return h;
}

fn xxhash32_seed5(
    tile_q_x: i32,
    tile_q_z: i32,
    cell_id: u32,
    layer_id: u32,
    archetype_hash: u32,
) -> u32 {
    return xxhash32_seed5_with_seed(
        tile_q_x,
        tile_q_z,
        cell_id,
        layer_id,
        archetype_hash,
        SCATTER_CANONICAL_SEED,
    );
}

fn pcg32_next(state: ptr<function, u32>, inc: u32) -> u32 {
    let old = *state;
    *state = old * PCG32_MULT + (inc | 1u);
    let shift = (old >> 28u) + 4u;
    let word = ((old >> shift) ^ old) * PCG32_OUT_MULT;
    return (word >> 22u) ^ word;
}

fn pcg32_unit_f32(state: ptr<function, u32>, inc: u32) -> f32 {
    return f32(pcg32_next(state, inc) >> 8u) * INV_2_POW_24;
}

fn pack_pick_id(layer_id: u32, instance_seed_id: u32) -> u32 {
    return ((layer_id & 0xFFu) << 24u) | (instance_seed_id & 0x00FFFFFFu);
}

fn pack_unorm16_pair(lo: f32, hi: f32) -> u32 {
    let a = u32(clamp(lo, 0.0, 1.0) * 65535.0 + 0.5);
    let b = u32(clamp(hi, 0.0, 1.0) * 65535.0 + 0.5);
    return (a & 0xFFFFu) | ((b & 0xFFFFu) << 16u);
}

fn inside_aabb(p: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>) -> bool {
    return p.x >= lo.x && p.x <= hi.x
        && p.y >= lo.y && p.y <= hi.y
        && p.z >= lo.z && p.z <= hi.z;
}

fn sphere_in_frustum(center: vec3<f32>, radius: f32) -> bool {
    for (var i = 0u; i < 6u; i = i + 1u) {
        let p = uniforms.frustum_planes[i];
        if (dot(p.xyz, center) + p.w < -radius) {
            return false;
        }
    }
    return true;
}

fn tombstone_hash(packed_pick: u32) -> u32 {
    return xxhash32_seed5_with_seed(
        i32(packed_pick >> 24u),
        0,
        packed_pick & 0x00FFFFFFu,
        packed_pick >> 24u,
        XXH_PRIME32_1,
        SCATTER_CANONICAL_SEED,
    );
}

fn is_tombstoned(packed_pick: u32) -> bool {
    let bitset_words = uniforms.counts.z;
    let table_mask = uniforms.counts.w;
    let entry_count = uniforms.mask_and_flags.y;
    if (entry_count == 0u) {
        return false;
    }
    let total_words = arrayLength(&tombstone_data);
    // Guard bitset_words * 32u and table_mask + 1u against u32 overflow; fail closed.
    if (bitset_words == 0u || bitset_words > 0x07FFFFFFu || table_mask == 0xFFFFFFFFu) {
        return true;
    }
    let cap = table_mask + 1u;
    if ((cap & table_mask) != 0u || bitset_words >= total_words || cap > (total_words - bitset_words)) {
        return true;
    }
    let mix = tombstone_hash(packed_pick);
    let bit_idx = mix % (bitset_words * 32u);
    let word_idx = bit_idx >> 5u;
    if (word_idx >= bitset_words) {
        return true;
    }
    if ((tombstone_data[word_idx] & (1u << (bit_idx & 31u))) == 0u) {
        return false;
    }
    let table_base = bitset_words;
    for (var probe = 0u; probe < TOMBSTONE_MAX_PROBE; probe = probe + 1u) {
        let slot = (mix + probe) & table_mask;
        let idx = table_base + slot;
        if (idx >= total_words || slot >= cap) {
            return true;
        }
        let entry = tombstone_data[idx];
        if (entry == TOMBSTONE_EMPTY) {
            return false;
        }
        if (entry == packed_pick) {
            return true;
        }
    }
    // Fail closed if table is saturated so tombstoned collidables never resurrect.
    return true;
}

@compute @workgroup_size(64, 1, 1)
fn cs_scatter_candidates(@builtin(global_invocation_id) gid: vec3<u32>) {
    let layer_count = min(u32(max(uniforms.tile_and_caps.z, 0)), MAX_SCATTER_LAYERS);
    let max_depth = min(u32(max(uniforms.tile_and_caps.w, 0)), MAX_RECURSION_DEPTH);
    let cpl = uniforms.counts.y;
    if (layer_count == 0u || cpl == 0u) {
        return;
    }
    let total_work = layer_count * cpl;
    if (gid.x >= total_work) {
        return;
    }

    let layer_slot = gid.x / cpl;
    let cell_id = gid.x - layer_slot * cpl;
    if (layer_slot >= arrayLength(&rules)) {
        return;
    }

    let rule = rules[layer_slot];
    if (rule.dispatch.y > max_depth) {
        atomicAdd(&counters.rejected_rule_count, 1u);
        return;
    }
    let cells_per_axis = max(rule.dispatch.z, 1u);
    let cell_x = cell_id % cells_per_axis;
    let cell_z = cell_id / cells_per_axis;
    if (cell_z >= cells_per_axis) {
        return;
    }

    let mask_idx = rule.dispatch.w + cell_id;
    if (mask_idx >= uniforms.mask_and_flags.x || mask_idx >= arrayLength(&mask_samples)) {
        atomicAdd(&counters.rejected_rule_count, 1u);
        return;
    }
    let sample = mask_samples[mask_idx];
    if ((sample.soil_and_env.w & MASK_FLAG_VALID) == 0u) {
        atomicAdd(&counters.rejected_rule_count, 1u);
        return;
    }

    let elev = sample.topo.x;
    let slope_deg = sample.topo.y;
    let aspect = sample.topo.z;
    let curv = sample.topo.w;
    let water_dist = sample.context.x;
    let excl_sdf = sample.context.y;
    let burn_scar = sample.context.z;
    let canopy_shade = sample.context.w;
    let soil_class = sample.soil_and_env.x & 31u;

    let aspect_cos = cos(aspect - rule.aspect_curv_range.x);
    let soil_ok = (rule.ids.w & (1u << soil_class)) != 0u;
    let env_ok = elev >= rule.elev_slope_range.x && elev <= rule.elev_slope_range.y
        && slope_deg >= rule.elev_slope_range.z && slope_deg <= rule.elev_slope_range.w
        && aspect_cos >= rule.aspect_curv_range.y
        && curv >= rule.aspect_curv_range.z && curv <= rule.aspect_curv_range.w
        && water_dist >= rule.water_excl_burn.x && water_dist <= rule.water_excl_burn.y
        && excl_sdf >= rule.water_excl_burn.z
        && burn_scar <= rule.water_excl_burn.w
        && canopy_shade >= rule.canopy_scale.x && canopy_shade <= rule.canopy_scale.y
        && soil_ok;
    if (!env_ok) {
        atomicAdd(&counters.rejected_rule_count, 1u);
        return;
    }

    let seed_id = xxhash32_seed5(
        uniforms.tile_and_caps.x,
        uniforms.tile_and_caps.y,
        cell_id,
        rule.ids.x,
        rule.ids.z,
    );
    var rng = seed_id;
    let inc = (rule.ids.x << 1u) | 1u;

    let spawn_roll = pcg32_unit_f32(&rng, inc);
    if (spawn_roll > rule.age_wind_prob.w) {
        atomicAdd(&counters.rejected_rule_count, 1u);
        return;
    }

    let cell_size = max(rule.level6_aabb_min.w, 0.01);
    let min_spacing = max(rule.level6_aabb_max.w, 0.0);
    let margin = min(0.5 * min_spacing, 0.49 * cell_size);
    let span = max(0.0, cell_size - 2.0 * margin);
    let jx = margin + pcg32_unit_f32(&rng, inc) * span;
    let jz = margin + pcg32_unit_f32(&rng, inc) * span;
    let canon_pos = vec3<f32>(
        f32(cell_x) * cell_size + jx,
        elev,
        f32(cell_z) * cell_size + jz,
    );

    if (!inside_aabb(canon_pos, rule.level6_aabb_min.xyz, rule.level6_aabb_max.xyz)) {
        atomicAdd(&counters.rejected_rule_count, 1u);
        return;
    }

    let yaw = pcg32_unit_f32(&rng, inc) * TWO_PI;
    let age_t = pcg32_unit_f32(&rng, inc);
    let age = mix(rule.age_wind_prob.x, rule.age_wind_prob.y, age_t);
    let scale_t = pcg32_unit_f32(&rng, inc);
    let scale = mix(rule.canopy_scale.z, rule.canopy_scale.w, scale_t)
        * (0.65 + 0.35 * clamp(age, 0.0, 1.0));
    let wind_phase = pcg32_unit_f32(&rng, inc);
    let tint_jitter = 0.88 + 0.24 * pcg32_unit_f32(&rng, inc);

    let env_wet_hint = f32(sample.soil_and_env.y & 0xFFFFu) / 65535.0;
    let env_snow_hint = f32((sample.soil_and_env.y >> 16u) & 0xFFFFu) / 65535.0;
    let wetness = clamp(max(env_wet_hint, 1.0 - water_dist / 8.0), 0.0, 1.0);
    let char_mask = clamp(burn_scar, 0.0, 1.0);
    let snow_mask = clamp(env_snow_hint, 0.0, 1.0);

    let shade_atten = 1.0 - 0.25 * clamp(canopy_shade, 0.0, 1.0);
    let chloro = clamp(rule.base_tint_chloro.w * (1.0 - 0.75 * char_mask) * shade_atten, 0.0, 1.0);
    let tint_rgb = rule.base_tint_chloro.xyz * tint_jitter * (1.0 - 0.65 * char_mask);

    let rel_pos = canon_pos - uniforms.origin_rebase_offset.xyz;
    let picked = pack_pick_id(rule.ids.x, seed_id);
    let out_flags = (rule.dispatch.x & 0x00FFu)
        | ((rule.dispatch.y & 0x3u) << INSTANCE_FLAG_DEPTH_SHIFT);

    var inst: ProceduralInstanceGpu;
    inst.pos_yaw = vec4<f32>(rel_pos, yaw);
    inst.ids_and_packed = vec4<u32>(
        rule.ids.y,
        picked,
        pack_unorm16_pair(age, rule.age_wind_prob.z),
        (out_flags & 0xFFFFu) | (pack_unorm16_pair(wind_phase, 0.0) << 16u),
    );
    inst.tint_chlorophyll = vec4<f32>(tint_rgb, chloro);
    inst.env_and_scale = vec4<f32>(wetness, char_mask, snow_mask, scale);

    let dst = atomicAdd(&counters.candidate_count, 1u);
    let hard_cap = min(uniforms.counts.x, arrayLength(&candidates));
    if (dst >= hard_cap) {
        atomicAdd(&counters.overflow_count, 1u);
        return;
    }
    candidates[dst] = inst;
}

@compute @workgroup_size(64, 1, 1)
fn cs_scatter_compact(@builtin(global_invocation_id) gid: vec3<u32>) {
    let raw_count = atomicLoad(&counters.candidate_count);
    let hard_cap = min(uniforms.counts.x, arrayLength(&candidates));
    let count = min(raw_count, hard_cap);
    if (gid.x >= count) {
        return;
    }

    let inst = candidates[gid.x];
    let cull_flags = uniforms.mask_and_flags.z;
    if ((cull_flags & CULL_FLAG_TOMBSTONE_ENABLED) != 0u) {
        if (is_tombstoned(inst.ids_and_packed.y)) {
            atomicAdd(&counters.tombstoned_count, 1u);
            return;
        }
    }

    let center = inst.pos_yaw.xyz;
    let radius = max(inst.env_and_scale.w, 0.1) * 1.7320508;
    if ((cull_flags & CULL_FLAG_DIST_ENABLED) != 0u) {
        let d = distance(center, uniforms.camera_pos_and_max_dist.xyz);
        if (d - radius > uniforms.camera_pos_and_max_dist.w) {
            atomicAdd(&counters.culled_count, 1u);
            return;
        }
    }
    if ((cull_flags & CULL_FLAG_FRUSTUM_ENABLED) != 0u) {
        if (!sphere_in_frustum(center, radius)) {
            atomicAdd(&counters.culled_count, 1u);
            return;
        }
    }

    let flags = inst.ids_and_packed.w & 0xFFFFu;
    if ((flags & INSTANCE_FLAG_STREAM_IMPOSTOR) != 0u) {
        let dst = atomicAdd(&counters.stream2_count, 1u);
        if (dst < arrayLength(&stream2_instances)) {
            stream2_instances[dst] = inst;
            atomicAdd(&indirect_cmds[2].instance_count, 1u);
        } else {
            atomicAdd(&counters.overflow_count, 1u);
        }
    } else if ((flags & INSTANCE_FLAG_STREAM_HOLO) != 0u) {
        let dst = atomicAdd(&counters.stream1_count, 1u);
        if (dst < arrayLength(&stream1_instances)) {
            stream1_instances[dst] = inst;
            atomicAdd(&indirect_cmds[1].instance_count, 1u);
        } else {
            atomicAdd(&counters.overflow_count, 1u);
        }
    } else {
        let dst = atomicAdd(&counters.stream0_count, 1u);
        if (dst < arrayLength(&stream0_instances)) {
            stream0_instances[dst] = inst;
            atomicAdd(&indirect_cmds[0].instance_count, 1u);
        } else {
            atomicAdd(&counters.overflow_count, 1u);
        }
    }
}
