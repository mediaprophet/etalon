// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

const GLASS_TILE_DIM: u32 = 16u;
const GLASS_MAX_RADIUS: u32 = 16u;
const GLASS_APRON_SPAN: u32 = 48u;

struct GlassBlurParams {
    width: u32,
    height: u32,
    blur_radius: f32,
    dispersion: f32,
    refraction_index: f32,
    opacity: f32,
    _pad0: u32,
    _pad1: u32,
    weights: array<vec4<f32>, 5>,
};

@group(0) @binding(0) var<uniform> params: GlassBlurParams;
@group(0) @binding(1) var input_texture: texture_2d<f32>;
@group(0) @binding(2) var output_texture: texture_storage_2d<rgba8unorm, write>;

var<workgroup> wg_tile_h: array<vec4<f32>, 768>;
var<workgroup> wg_tile_v: array<vec4<f32>, 768>;

fn glass_gaussian_weight(abs_tap: u32) -> f32 {
    let idx = min(abs_tap, GLASS_MAX_RADIUS);
    let slot = params.weights[idx >> 2u];
    let lane = idx & 3u;
    return select(select(slot.x, slot.y, lane == 1u), select(slot.z, slot.w, lane == 3u), lane >= 2u);
}

@compute @workgroup_size(16, 16, 1)
fn hud_glass_blur_horiz(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>
) {
    let max_x = max(i32(params.width) - 1, 0);
    let max_y = max(i32(params.height) - 1, 0);
    let origin_x = i32(wg_id.x * GLASS_TILE_DIM);
    let sy = clamp(i32(wg_id.y * GLASS_TILE_DIM + lid.y), 0, max_y);
    let row_base = lid.y * GLASS_APRON_SPAN;

    for (var chunk = 0u; chunk < 3u; chunk = chunk + 1u) {
        let col = lid.x + chunk * GLASS_TILE_DIM;
        let sx = clamp(origin_x + i32(col) - i32(GLASS_MAX_RADIUS), 0, max_x);
        wg_tile_h[row_base + col] = textureLoad(input_texture, vec2<i32>(sx, sy), 0);
    }
    workgroupBarrier();

    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let radius = clamp(i32(params.blur_radius), 0, i32(GLASS_MAX_RADIUS));
    let disp = i32(params.dispersion);
    let center_x = i32(lid.x) + i32(GLASS_MAX_RADIUS);
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));

    if (radius == 0 && disp == 0) {
        textureStore(output_texture, coord, vec4<f32>(wg_tile_h[row_base + u32(center_x)].rgb, 1.0));
        return;
    }

    var rgb_sum = vec3<f32>(0.0);
    var weight_sum = 0.0;

    if (disp == 0) {
        for (var dx = -radius; dx <= radius; dx = dx + 1) {
            let w = glass_gaussian_weight(u32(abs(dx)));
            weight_sum = weight_sum + w;
            rgb_sum = rgb_sum + wg_tile_h[row_base + u32(center_x + dx)].rgb * w;
        }
    } else {
        for (var dx = -radius; dx <= radius; dx = dx + 1) {
            let w = glass_gaussian_weight(u32(abs(dx)));
            weight_sum = weight_sum + w;

            let tx_r = center_x + dx - disp;
            let tx_g = center_x + dx;
            let tx_b = center_x + dx + disp;

            var r_val = 0.0;
            if (tx_r >= 0 && tx_r < i32(GLASS_APRON_SPAN)) {
                r_val = wg_tile_h[row_base + u32(tx_r)].r;
            } else {
                r_val = textureLoad(input_texture, vec2<i32>(clamp(coord.x + dx - disp, 0, max_x), coord.y), 0).r;
            }

            let g_val = wg_tile_h[row_base + u32(tx_g)].g;

            var b_val = 0.0;
            if (tx_b >= 0 && tx_b < i32(GLASS_APRON_SPAN)) {
                b_val = wg_tile_h[row_base + u32(tx_b)].b;
            } else {
                b_val = textureLoad(input_texture, vec2<i32>(clamp(coord.x + dx + disp, 0, max_x), coord.y), 0).b;
            }

            rgb_sum.r = rgb_sum.r + r_val * w;
            rgb_sum.g = rgb_sum.g + g_val * w;
            rgb_sum.b = rgb_sum.b + b_val * w;
        }
    }

    let inv_w = 1.0 / max(weight_sum, 1e-4);
    textureStore(output_texture, coord, vec4<f32>(rgb_sum * inv_w, 1.0));
}

@compute @workgroup_size(16, 16, 1)
fn hud_glass_blur_vert(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>
) {
    let max_x = max(i32(params.width) - 1, 0);
    let max_y = max(i32(params.height) - 1, 0);
    let sx = clamp(i32(wg_id.x * GLASS_TILE_DIM + lid.x), 0, max_x);
    let origin_y = i32(wg_id.y * GLASS_TILE_DIM);

    for (var chunk = 0u; chunk < 3u; chunk = chunk + 1u) {
        let row = lid.y + chunk * GLASS_TILE_DIM;
        let sy = clamp(origin_y + i32(row) - i32(GLASS_MAX_RADIUS), 0, max_y);
        wg_tile_v[row * GLASS_TILE_DIM + lid.x] = textureLoad(input_texture, vec2<i32>(sx, sy), 0);
    }
    workgroupBarrier();

    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let radius = clamp(i32(params.blur_radius), 0, i32(GLASS_MAX_RADIUS));
    let center_y = i32(lid.y) + i32(GLASS_MAX_RADIUS);
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));

    if (radius == 0) {
        textureStore(output_texture, coord, vec4<f32>(wg_tile_v[u32(center_y) * GLASS_TILE_DIM + lid.x].rgb, params.opacity));
        return;
    }

    var rgb_sum = vec3<f32>(0.0);
    var weight_sum = 0.0;
    for (var dy = -radius; dy <= radius; dy = dy + 1) {
        let w = glass_gaussian_weight(u32(abs(dy)));
        weight_sum = weight_sum + w;
        rgb_sum = rgb_sum + wg_tile_v[u32(center_y + dy) * GLASS_TILE_DIM + lid.x].rgb * w;
    }

    let inv_w = 1.0 / max(weight_sum, 1e-4);
    textureStore(output_texture, coord, vec4<f32>(rgb_sum * inv_w, params.opacity));
}
