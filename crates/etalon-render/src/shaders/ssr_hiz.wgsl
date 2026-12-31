// WP-SOTA-15 Hierarchical-Z Screen-Space Reflections (Hi-Z SSR) Compute Pass (H2-H3).
// Uses compile-time constant LOD dispatch for HZB textureLoad (zero divergent-LOD OpImageFetch
// hazards on llvmpipe/Vulkan), thickness validation, screen-edge fade, and smooth IBL fallback.

struct SsrUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    eye_and_mip: vec4<f32>,
    viewport_and_params: vec4<f32>,
    march_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> ssr: SsrUniform;
@group(0) @binding(1) var scene_color: texture_2d<f32>;
@group(0) @binding(2) var gi_gbuf: texture_2d<f32>;
@group(0) @binding(3) var hzb_pyramid: texture_2d<f32>;
@group(0) @binding(4) var ibl_specular_cube: texture_cube<f32>;
@group(0) @binding(5) var ibl_brdf_lut: texture_2d<f32>;
@group(0) @binding(6) var linear_sampler: sampler;
@group(0) @binding(7) var hdr_out: texture_storage_2d<rgba16float, write>;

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

// Compile-time constant LOD dispatch so SIMD lanes at different Hi-Z mip levels never cross-bleed.
fn hzb_load_const_lod(coord: vec2<i32>, lod: u32) -> f32 {
    if (lod == 0u) { return textureLoad(hzb_pyramid, coord, 0).r; }
    if (lod == 1u) { return textureLoad(hzb_pyramid, coord, 1).r; }
    if (lod == 2u) { return textureLoad(hzb_pyramid, coord, 2).r; }
    if (lod == 3u) { return textureLoad(hzb_pyramid, coord, 3).r; }
    if (lod == 4u) { return textureLoad(hzb_pyramid, coord, 4).r; }
    if (lod == 5u) { return textureLoad(hzb_pyramid, coord, 5).r; }
    if (lod == 6u) { return textureLoad(hzb_pyramid, coord, 6).r; }
    return textureLoad(hzb_pyramid, coord, 7).r;
}

fn reconstruct_world(uv: vec2<f32>, depth_ndc: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth_ndc, 1.0);
    let w = ssr.inv_view_proj * ndc;
    return w.xyz / max(abs(w.w), 1e-6) * select(-1.0, 1.0, w.w >= 0.0);
}

fn project_to_screen(world_pos: vec3<f32>) -> vec4<f32> {
    let clip = ssr.view_proj * vec4<f32>(world_pos, 1.0);
    let inv_w = 1.0 / max(clip.w, 1e-5);
    let ndc = clip.xyz * inv_w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    return vec4<f32>(uv.x, uv.y, ndc.z, clip.w);
}

@compute @workgroup_size(8, 8, 1)
fn cs_ssr_hiz(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(ssr.viewport_and_params.x);
    let h = u32(ssr.viewport_and_params.y);
    if (gid.x >= w || gid.y >= h) { return; }

    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let base_hdr = textureLoad(scene_color, coord, 0);
    if (ssr.march_params.w < 0.5) {
        textureStore(hdr_out, coord, base_hdr);
        return;
    }

    let gbuf = textureLoad(gi_gbuf, coord, 0);
    if (gbuf.a < 1.5) {
        textureStore(hdr_out, coord, base_hdr);
        return;
    }

    let roughness = clamp(gbuf.b, 0.04, 1.0);
    let metallic = clamp(gbuf.a - 2.0, 0.0, 1.0);
    let max_rough = ssr.viewport_and_params.z;
    if (roughness >= max_rough) {
        textureStore(hdr_out, coord, base_hdr);
        return;
    }

    let depth0 = hzb_load_const_lod(coord, 0u);
    if (depth0 >= 0.9999 || depth0 <= 1.0e-5) {
        textureStore(hdr_out, coord, base_hdr);
        return;
    }

    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(w), f32(h));
    let world_pos = reconstruct_world(uv, depth0);
    let n = oct_decode_snorm(gbuf.rg);
    let view_dir = normalize(ssr.eye_and_mip.xyz - world_pos);
    let ndotv = clamp(dot(n, view_dir), 1e-4, 1.0);
    let refl_dir = normalize(reflect(-view_dir, n));

    // Raymarch in world-space projected through the conservative HZB min-depth mip pyramid.
    let start_world = world_pos + n * 0.025;
    let max_steps = u32(clamp(ssr.march_params.x, 8.0, 96.0));
    let max_mip = min(u32(ssr.eye_and_mip.w), 2u);
    let base_hzb_dims = textureDimensions(hzb_pyramid, 0);
    let thickness = max(ssr.viewport_and_params.w, 0.004);

    var mip = 0u;
    var descend_lock = 0u;
    var ray_t = 0.05;
    var hit_found = false;
    var hit_uv = vec2<f32>(0.0);
    var prev_t = 0.0;

    for (var s = 0u; s < max_steps; s += 1u) {
        let p = start_world + refl_dir * ray_t;
        let proj = project_to_screen(p);
        if (proj.w <= 0.05 || proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0 || proj.z < 0.0 || proj.z > 1.0) {
            break;
        }
        let mip_dims = max(base_hzb_dims >> vec2<u32>(mip), vec2<u32>(1u));
        let hzb_xy = clamp(
            vec2<i32>(i32(floor(proj.x * f32(mip_dims.x))), i32(floor(proj.y * f32(mip_dims.y)))),
            vec2<i32>(0),
            vec2<i32>(i32(mip_dims.x) - 1, i32(mip_dims.y) - 1)
        );
        let hzb_z = hzb_load_const_lod(hzb_xy, mip);
        let local_step = clamp(0.04 + ray_t * 0.028, 0.035, 0.18);
        if (proj.z >= hzb_z) {
            if (mip == 0u) {
                let delta_z = proj.z - hzb_z;
                if (delta_z < thickness && hzb_z < 0.9999) {
                    // 6-step binary refinement along [prev_t, ray_t] for smooth reflection silhouettes.
                    var lo = prev_t;
                    var hi = ray_t;
                    var best_uv = proj.xy;
                    var best_xy = hzb_xy;
                    for (var b = 0u; b < 6u; b += 1u) {
                        let mid = 0.5 * (lo + hi);
                        let mp = project_to_screen(start_world + refl_dir * mid);
                        let mxy = clamp(
                            vec2<i32>(i32(floor(mp.x * f32(w))), i32(floor(mp.y * f32(h)))),
                            vec2<i32>(0),
                            vec2<i32>(i32(w) - 1, i32(h) - 1)
                        );
                        let mz = hzb_load_const_lod(mxy, 0u);
                        if (mp.z >= mz && (mp.z - mz) < thickness) {
                            hi = mid;
                            best_uv = mp.xy;
                            best_xy = mxy;
                        } else {
                            lo = mid;
                        }
                    }
                    let hit_gbuf = textureLoad(gi_gbuf, best_xy, 0);
                    if (hit_gbuf.a >= 1.5) {
                        hit_uv = best_uv;
                        hit_found = true;
                        break;
                    }
                }
                // Too thick (ray passed behind a thin foreground silhouette): advance cleanly at mip 0.
                prev_t = ray_t;
                ray_t += local_step;
            } else {
                // Descend HZB hierarchy back to prev_t and lock out re-ascent to prevent mip oscillation.
                mip -= 1u;
                descend_lock = 4u;
                let fine_step = clamp(0.04 + prev_t * 0.028, 0.035, 0.18);
                ray_t = prev_t + fine_step * f32(1u << mip);
            }
        } else {
            prev_t = ray_t;
            ray_t += local_step * f32(1u << mip);
            if (descend_lock > 0u) {
                descend_lock -= 1u;
            } else if (mip < max_mip) {
                mip += 1u;
            }
        }
    }

    if (!hit_found) {
        textureStore(hdr_out, coord, base_hdr);
        return;
    }

    let edge_dist = min(min(hit_uv.x, 1.0 - hit_uv.x), min(hit_uv.y, 1.0 - hit_uv.y));
    let edge_fade = smoothstep(0.0, 0.12, edge_dist);
    let rough_fade = 1.0 - smoothstep(0.08, max_rough, roughness);
    let f0 = mix(0.04, 0.92, metallic);
    let brdf = textureSampleLevel(ibl_brdf_lut, linear_sampler, vec2<f32>(ndotv, roughness), 0.0).rg;
    let spec_fresnel = clamp(f0 * brdf.x + brdf.y, 0.0, 1.0);
    let refl_hdr = textureSampleLevel(scene_color, linear_sampler, hit_uv, 0.0).rgb;
    let ibl_fallback = textureSampleLevel(ibl_specular_cube, linear_sampler, refl_dir, roughness * 4.0).rgb;
    let ibl_spec_gain = clamp(ssr.march_params.y, 0.0, 1.0);

    let hit_w = clamp(edge_fade * rough_fade * ssr.march_params.z, 0.0, 1.0);
    let ibl_spec_est = ibl_fallback * (spec_fresnel * ibl_spec_gain);
    let max_sub = base_hdr.rgb * mix(0.65, 0.92, metallic);
    let sub_spec = min(ibl_spec_est * hit_w, max_sub);
    let out_rgb = max(
        base_hdr.rgb - sub_spec + refl_hdr * (spec_fresnel * hit_w),
        vec3<f32>(0.0)
    );
    textureStore(hdr_out, coord, vec4<f32>(out_rgb, base_hdr.a));
}
