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

@compute @workgroup_size(10, 10, 1)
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
    let out_coord = vec2<i32>(i32(atlas_col * stride + lid.x), i32(py_grid * stride + lid.y));

    let ic = oct_padded_to_interior(lid.x, lid.y, interior);
    let oct_uv = ((vec2<f32>(f32(ic.x), f32(ic.y)) + vec2<f32>(0.5)) / f32(interior)) * 2.0 - vec2<f32>(1.0);
    let texel_dir = ddgi_oct_decode(oct_uv);

    let ray_count = trace_params.counts.z;
    let ray_base = probe_idx * ray_count;
    let seed = trace_params.counts.w;
    var acc_rgb = vec3<f32>(0.0);
    var acc_w = 0.0;
    var backface_hits = 0u;
    for (var r = 0u; r < ray_count; r += 1u) {
        let res = ray_results[ray_base + r];
        if (res.w < 0.0) {
            backface_hits += 1u;
            continue;
        }
        let rdir = spherical_fibonacci_dir(r, ray_count, seed);
        let w = max(dot(texel_dir, rdir), 0.0);
        if (w > 1e-4) {
            acc_rgb += res.rgb * w;
            acc_w += w;
        }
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
    if (!inside_solid && hyst > 0.001) {
        let prev = textureLoad(ddgi_atlas_prev, out_coord, 0);
        if (prev.a > 0.5) {
            final_enc = mix(encoded_new, prev.rgb, hyst);
        }
    }
    textureStore(ddgi_atlas_out, out_coord, vec4<f32>(final_enc, valid_alpha));
}

@compute @workgroup_size(9, 9, 1)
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

    let ray_count = trace_params.counts.z;
    let ray_base = probe_idx * ray_count;
    let seed = trace_params.counts.w;
    let max_step = max(max(ddgi_vol.spacing_bias.x, ddgi_vol.spacing_bias.y), ddgi_vol.spacing_bias.z);
    let max_d = min(ddgi_vol.params.z, max(max_step * 1.5, 0.5));
    let hyst = clamp(ddgi_vol.params.x, 0.0, 0.96);

    var backface_hits = 0u;
    for (var rb = 0u; rb < ray_count; rb += 1u) {
        if (ray_results[ray_base + rb].w < 0.0) {
            backface_hits += 1u;
        }
    }
    let inside_solid = (backface_hits * 4u) > ray_count;
    let valid_alpha = select(1.0, 0.0, inside_solid);

    // Each thread handles a 2x2 tile of the 18x18 padded visibility block (9x9 = 81 threads).
    for (var dy = 0u; dy < 2u; dy += 1u) {
        for (var dx = 0u; dx < 2u; dx += 1u) {
            let lx = lid.x * 2u + dx;
            let ly = lid.y * 2u + dy;
            let out_coord = vec2<i32>(
                i32(atlas_col * stride + lx),
                i32(irr_band_h + py_grid * stride + ly)
            );
            var moments = vec2<f32>(0.0, 0.0);
            if (!inside_solid) {
                let ic = oct_padded_to_interior(lx, ly, interior);
                let oct_uv = ((vec2<f32>(f32(ic.x), f32(ic.y)) + vec2<f32>(0.5)) / f32(interior)) * 2.0 - vec2<f32>(1.0);
                let texel_dir = ddgi_oct_decode(oct_uv);

                var acc_d = 0.0;
                var acc_d2 = 0.0;
                var acc_w = 0.0;
                for (var r = 0u; r < ray_count; r += 1u) {
                    let res = ray_results[ray_base + r];
                    let d = clamp(abs(res.w), 0.0, max_d);
                    let rdir = spherical_fibonacci_dir(r, ray_count, seed);
                    let c = max(dot(texel_dir, rdir), 0.0);
                    let c2 = c * c;
                    let w = c2 * c2 * c2;
                    if (w > 1e-5) {
                        acc_d += d * w;
                        acc_d2 += d * d * w;
                        acc_w += w;
                    }
                }
                moments = select(vec2<f32>(max_d, max_d * max_d), vec2<f32>(acc_d, acc_d2) / acc_w, acc_w > 1e-5);
            }
            var final_m = moments;
            if (!inside_solid && hyst > 0.001) {
                let prev = textureLoad(ddgi_atlas_prev, out_coord, 0);
                if (prev.a > 0.5) {
                    final_m = mix(moments, prev.rg, hyst);
                }
            }
            textureStore(ddgi_atlas_out, out_coord, vec4<f32>(final_m, 0.0, valid_alpha));
        }
    }
}
