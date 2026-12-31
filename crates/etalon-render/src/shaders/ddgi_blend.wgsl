// WP-SOTA-15 DDGI Octahedral Irradiance (8x8 + 1px border) & Chebyshev Visibility (16x16 + 1px border)
// Integration Compute Passes packing both bands into a single Rgba16Float 2D atlas.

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

@group(0) @binding(0) var<uniform> ddgi_vol: DdgiVolumeUniform;
@group(0) @binding(1) var<uniform> trace_params: DdgiTraceParams;
@group(0) @binding(2) var<storage, read> ray_results: array<vec4<f32>>;
@group(0) @binding(3) var ddgi_atlas_prev: texture_2d<f32>;
@group(0) @binding(4) var ddgi_atlas_out: texture_storage_2d<rgba16float, write>;

const GOLDEN_ANGLE: f32 = 2.39996322973;

fn spherical_fibonacci_dir(ray_idx: u32, ray_count: u32, frame_seed: u32) -> vec3<f32> {
    let n = f32(max(ray_count, 1u));
    let i = f32(ray_idx) + 0.5;
    let z = 1.0 - 2.0 * (i / n);
    let r = sqrt(max(1.0 - z * z, 0.0));
    let phi = GOLDEN_ANGLE * i + f32(frame_seed % 64u) * 1.6180339;
    let d0 = vec3<f32>(r * cos(phi), z, r * sin(phi));
    let angle = f32(frame_seed) * 0.75487766;
    let c = cos(angle);
    let s = sin(angle);
    let axis = normalize(vec3<f32>(0.57735, 0.57735, 0.57735));
    return normalize(d0 * c + cross(axis, d0) * s + axis * dot(axis, d0) * (1.0 - c));
}

fn ddgi_oct_decode(p: vec2<f32>) -> vec3<f32> {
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

// Map padded octahedral coordinates [0..N+1]^2 -> canonical interior [0..N-1]^2 with exact
// octahedral edge/corner mirroring so bilinear filtering across seams has zero discontinuities.
fn oct_padded_to_interior(lx: u32, ly: u32, interior: u32) -> vec2<u32> {
    let last = interior + 1u;
    let x_border = (lx == 0u) || (lx == last);
    let y_border = (ly == 0u) || (ly == last);
    if (x_border && y_border) {
        return vec2<u32>(
            select(0u, interior - 1u, lx == 0u),
            select(0u, interior - 1u, ly == 0u)
        );
    }
    if (x_border) {
        return vec2<u32>(
            select(interior - 1u, 0u, lx == 0u),
            interior - ly
        );
    }
    if (y_border) {
        return vec2<u32>(
            interior - lx,
            select(interior - 1u, 0u, ly == 0u)
        );
    }
    return vec2<u32>(lx - 1u, ly - 1u);
}

var<workgroup> wg_rays: array<vec4<f32>, 64>;
var<workgroup> wg_dirs: array<vec3<f32>, 64>;
var<workgroup> wg_irr_tile: array<vec4<f32>, 64>;
var<workgroup> wg_vis_tile: array<vec4<f32>, 256>;

@compute @workgroup_size(8, 8, 1)
fn cs_blend_irradiance(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let gx = ddgi_vol.grid_counts.x;
    let gy = ddgi_vol.grid_counts.y;
    let gz = ddgi_vol.grid_counts.z;
    let probe_idx = wg_id.x;
    if (probe_idx >= gx * gy * gz) { return; }

    let interior = 8u;
    let stride = 10u;
    let px_grid = probe_idx % gx;
    let pz_grid = (probe_idx / gx) % gz;
    let py_grid = probe_idx / (gx * gz);
    let atlas_col = pz_grid * gx + px_grid;
    let block_x0 = atlas_col * stride;
    let block_y0 = py_grid * stride;
    let local_idx = lid.y * 8u + lid.x;

    let oct_uv = ((vec2<f32>(f32(lid.x), f32(lid.y)) + vec2<f32>(0.5)) / f32(interior)) * 2.0 - vec2<f32>(1.0);
    let texel_dir = ddgi_oct_decode(oct_uv);

    let ray_count = trace_params.counts.z;
    let ray_base = probe_idx * ray_count;
    let seed = trace_params.counts.w;
    var acc_rgb = vec3<f32>(0.0);
    var acc_w = 0.0;
    var backface_hits = 0u;
    for (var batch_start = 0u; batch_start < ray_count; batch_start += 64u) {
        let load_r = batch_start + local_idx;
        if (load_r < ray_count) {
            wg_rays[local_idx] = ray_results[ray_base + load_r];
            wg_dirs[local_idx] = spherical_fibonacci_dir(load_r, ray_count, seed);
        }
        workgroupBarrier();
        let batch_len = min(64u, ray_count - batch_start);
        for (var k = 0u; k < batch_len; k += 1u) {
            let res = wg_rays[k];
            if (res.w < 0.0) {
                backface_hits += 1u;
                continue;
            }
            let rdir = wg_dirs[k];
            let w = max(dot(texel_dir, rdir), 0.0);
            if (w > 1e-4) {
                acc_rgb += res.rgb * w;
                acc_w += w;
            }
        }
        workgroupBarrier();
    }
    let inside_solid = (backface_hits * 4u) > ray_count;
    let valid_alpha = select(1.0, 0.0, inside_solid);
    var new_irr = select(vec3<f32>(0.0), acc_rgb / max(acc_w, 1e-4), acc_w > 1e-4);
    if (inside_solid) {
        new_irr = vec3<f32>(0.0);
    }

    let gamma = ddgi_vol.params.y;
    let inv_gamma = 1.0 / max(gamma, 1.0);
    let encoded_new = select(
        pow(max(new_irr, vec3<f32>(1e-6)), vec3<f32>(inv_gamma)),
        vec3<f32>(0.0),
        inside_solid
    );
    let hyst = clamp(ddgi_vol.params.x, 0.0, 0.96);
    var final_enc = encoded_new;
    let out_coord = vec2<i32>(i32(block_x0 + lid.x + 1u), i32(block_y0 + lid.y + 1u));
    if (!inside_solid && hyst > 0.001) {
        let prev = textureLoad(ddgi_atlas_prev, out_coord, 0);
        if (prev.a > 0.5) {
            final_enc = mix(encoded_new, prev.rgb, hyst);
        }
    }
    let packed = vec4<f32>(final_enc, valid_alpha);
    wg_irr_tile[local_idx] = packed;
    textureStore(ddgi_atlas_out, out_coord, packed);
    workgroupBarrier();

    if (local_idx < 36u) {
        var bx = 0u;
        var by = 0u;
        if (local_idx < 10u) {
            bx = local_idx;
            by = 0u;
        } else if (local_idx < 20u) {
            bx = local_idx - 10u;
            by = 9u;
        } else if (local_idx < 28u) {
            bx = 0u;
            by = local_idx - 19u;
        } else {
            bx = 9u;
            by = local_idx - 27u;
        }
        let ic = oct_padded_to_interior(bx, by, interior);
        textureStore(
            ddgi_atlas_out,
            vec2<i32>(i32(block_x0 + bx), i32(block_y0 + by)),
            wg_irr_tile[ic.y * interior + ic.x]
        );
    }
}

@compute @workgroup_size(8, 8, 1)
fn cs_blend_visibility(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let gx = ddgi_vol.grid_counts.x;
    let gy = ddgi_vol.grid_counts.y;
    let gz = ddgi_vol.grid_counts.z;
    let probe_idx = wg_id.x;
    if (probe_idx >= gx * gy * gz) { return; }

    let interior = 16u;
    let stride = 18u;
    let irr_band_h = u32(ddgi_vol.atlas_dims.z);
    let px_grid = probe_idx % gx;
    let pz_grid = (probe_idx / gx) % gz;
    let py_grid = probe_idx / (gx * gz);
    let atlas_col = pz_grid * gx + px_grid;
    let block_x0 = atlas_col * stride;
    let block_y0 = irr_band_h + py_grid * stride;
    let local_idx = lid.y * 8u + lid.x;

    let ray_count = trace_params.counts.z;
    let ray_base = probe_idx * ray_count;
    let seed = trace_params.counts.w;
    let max_step = max(max(ddgi_vol.spacing_bias.x, ddgi_vol.spacing_bias.y), ddgi_vol.spacing_bias.z);
    let max_d = min(ddgi_vol.params.z, max(max_step * 1.5, 0.5));
    let hyst = clamp(ddgi_vol.params.x, 0.0, 0.96);

    let ix0 = lid.x * 2u;
    let iy0 = lid.y * 2u;
    let dir00 = ddgi_oct_decode(((vec2<f32>(f32(ix0), f32(iy0)) + vec2<f32>(0.5)) / f32(interior)) * 2.0 - vec2<f32>(1.0));
    let dir10 = ddgi_oct_decode(((vec2<f32>(f32(ix0 + 1u), f32(iy0)) + vec2<f32>(0.5)) / f32(interior)) * 2.0 - vec2<f32>(1.0));
    let dir01 = ddgi_oct_decode(((vec2<f32>(f32(ix0), f32(iy0 + 1u)) + vec2<f32>(0.5)) / f32(interior)) * 2.0 - vec2<f32>(1.0));
    let dir11 = ddgi_oct_decode(((vec2<f32>(f32(ix0 + 1u), f32(iy0 + 1u)) + vec2<f32>(0.5)) / f32(interior)) * 2.0 - vec2<f32>(1.0));

    var acc00 = vec3<f32>(0.0);
    var acc10 = vec3<f32>(0.0);
    var acc01 = vec3<f32>(0.0);
    var acc11 = vec3<f32>(0.0);
    var backface_hits = 0u;

    for (var batch_start = 0u; batch_start < ray_count; batch_start += 64u) {
        let load_r = batch_start + local_idx;
        if (load_r < ray_count) {
            wg_rays[local_idx] = ray_results[ray_base + load_r];
            wg_dirs[local_idx] = spherical_fibonacci_dir(load_r, ray_count, seed);
        }
        workgroupBarrier();
        let batch_len = min(64u, ray_count - batch_start);
        for (var k = 0u; k < batch_len; k += 1u) {
            let res = wg_rays[k];
            if (res.w < 0.0) {
                backface_hits += 1u;
            }
            let d = clamp(abs(res.w), 0.0, max_d);
            let d2 = d * d;
            let rdir = wg_dirs[k];

            let c00 = max(dot(dir00, rdir), 0.0);
            let c00_2 = c00 * c00;
            let w00 = c00_2 * c00_2 * c00_2;
            if (w00 > 1e-5) { acc00 += vec3<f32>(d * w00, d2 * w00, w00); }

            let c10 = max(dot(dir10, rdir), 0.0);
            let c10_2 = c10 * c10;
            let w10 = c10_2 * c10_2 * c10_2;
            if (w10 > 1e-5) { acc10 += vec3<f32>(d * w10, d2 * w10, w10); }

            let c01 = max(dot(dir01, rdir), 0.0);
            let c01_2 = c01 * c01;
            let w01 = c01_2 * c01_2 * c01_2;
            if (w01 > 1e-5) { acc01 += vec3<f32>(d * w01, d2 * w01, w01); }

            let c11 = max(dot(dir11, rdir), 0.0);
            let c11_2 = c11 * c11;
            let w11 = c11_2 * c11_2 * c11_2;
            if (w11 > 1e-5) { acc11 += vec3<f32>(d * w11, d2 * w11, w11); }
        }
        workgroupBarrier();
    }

    let inside_solid = (backface_hits * 4u) > ray_count;
    let valid_alpha = select(1.0, 0.0, inside_solid);
    let fallback = vec2<f32>(max_d, max_d * max_d);

    var accs = array<vec3<f32>, 4>(acc00, acc10, acc01, acc11);
    for (var dy = 0u; dy < 2u; dy += 1u) {
        for (var dx = 0u; dx < 2u; dx += 1u) {
            let ix = ix0 + dx;
            let iy = iy0 + dy;
            let out_coord = vec2<i32>(i32(block_x0 + ix + 1u), i32(block_y0 + iy + 1u));
            var moments = vec2<f32>(0.0, 0.0);
            if (!inside_solid) {
                let a = accs[dy * 2u + dx];
                moments = select(fallback, a.xy / a.z, a.z > 1e-5);
            }
            var final_m = moments;
            if (!inside_solid && hyst > 0.001) {
                let prev = textureLoad(ddgi_atlas_prev, out_coord, 0);
                if (prev.a > 0.5) {
                    final_m = mix(moments, prev.rg, hyst);
                }
            }
            let packed = vec4<f32>(final_m, 0.0, valid_alpha);
            wg_vis_tile[iy * interior + ix] = packed;
            textureStore(ddgi_atlas_out, out_coord, packed);
        }
    }
    workgroupBarrier();

    for (var bi = local_idx; bi < 68u; bi += 64u) {
        var bx = 0u;
        var by = 0u;
        if (bi < 18u) {
            bx = bi;
            by = 0u;
        } else if (bi < 36u) {
            bx = bi - 18u;
            by = 17u;
        } else if (bi < 52u) {
            bx = 0u;
            by = bi - 35u;
        } else {
            bx = 17u;
            by = bi - 51u;
        }
        let ic = oct_padded_to_interior(bx, by, interior);
        textureStore(
            ddgi_atlas_out,
            vec2<i32>(i32(block_x0 + bx), i32(block_y0 + by)),
            wg_vis_tile[ic.y * interior + ic.x]
        );
    }
}
