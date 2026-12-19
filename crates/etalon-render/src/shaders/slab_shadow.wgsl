// 4-cascade CSM & local shadow atlas depth shader for `MeshSlabArenaGpu` assets (WP-SOTA-10).
// Supports matching hierarchical wind sway and alpha-tested leaf-card shadow cutouts so
// tree canopies cast dappled mottled shadows onto grass and terrain.

override SHADOW_CASCADE: u32 = 0u;

struct Csm4ShadowUniform {
    light_view_projection: array<mat4x4<f32>, 4>,
    cascade_splits: vec4<f32>,
    params: vec4<f32>,
};

struct BiomeWindUniform {
    wind_dir_speed: vec4<f32>,
    time_and_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> shadow: Csm4ShadowUniform;
@group(1) @binding(0) var<uniform> wind: BiomeWindUniform;
@group(1) @binding(1) var slab_albedo_array: texture_2d_array<f32>;
@group(1) @binding(2) var slab_normal_array: texture_2d_array<f32>;
@group(1) @binding(3) var slab_sampler: sampler;

struct ShadowOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) alpha_layer: vec2<f32>,
};

@vertex
fn shadow_vertex_main(
    @location(0) pos_uvx: vec4<f32>,
    @location(1) norm_uvy: vec4<f32>,
    @location(2) _tangent: vec4<f32>,
    @location(3) _color: vec4<f32>,
    @location(4) inst_m0: vec4<f32>,
    @location(5) inst_m1: vec4<f32>,
    @location(6) inst_m2: vec4<f32>,
    @location(7) _inst_tint_lod: vec4<f32>,
    @location(8) inst_pbr_flags: vec4<f32>,
    @location(9) inst_extra: vec4<f32>,
) -> ShadowOut {
    let local_pos = pos_uvx.xyz;
    var world_pos = vec3<f32>(
        dot(inst_m0.xyz, local_pos) + inst_m0.w,
        dot(inst_m1.xyz, local_pos) + inst_m1.w,
        dot(inst_m2.xyz, local_pos) + inst_m2.w,
    );
    let wind_strength = inst_pbr_flags.w;
    if (wind_strength > 0.001) {
        let t = wind.time_and_params.x;
        let gust_freq = max(wind.wind_dir_speed.w, 0.25);
        let phase = inst_extra.z + world_pos.x * 0.28 + world_pos.z * 0.21;
        let height_w = clamp(max(local_pos.y, 0.0) * 0.35, 0.0, 1.6);
        let macro_sway = sin(t * gust_freq + phase) * 0.65 + sin(t * gust_freq * 2.13 + phase * 1.7) * 0.35;
        world_pos += wind.wind_dir_speed.xyz * (macro_sway * height_w * wind_strength * 0.18);
    }
    var out: ShadowOut;
    out.clip_position = shadow.light_view_projection[SHADOW_CASCADE] * vec4<f32>(world_pos, 1.0);
    out.uv = vec2<f32>(pos_uvx.w, norm_uvy.w);
    out.alpha_layer = vec2<f32>(inst_pbr_flags.z, inst_extra.x);
    return out;
}

@fragment
fn shadow_fragment_main(input: ShadowOut) {
    let cutoff = input.alpha_layer.x;
    if (cutoff > 0.01) {
        let layer = i32(round(max(input.alpha_layer.y, 0.0)));
        let alpha = textureSampleLevel(slab_albedo_array, slab_sampler, input.uv, layer, 0.0).a;
        if (alpha < cutoff) {
            discard;
        }
    }
}
