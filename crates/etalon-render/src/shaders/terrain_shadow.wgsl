// Auxiliary depth-only shadow (4-cascade CSM + local shadow atlas) and half-resolution
// GTAO depth/normal prepass entry points for terrain heightfield geometry (WP-SOTA-09).

override SHADOW_CASCADE: u32 = 0u;

struct Csm4ShadowUniform {
    light_view_projection: array<mat4x4<f32>, 4>,
    cascade_splits: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> shadow: Csm4ShadowUniform;
@group(1) @binding(0) var<uniform> model: mat4x4<f32>;

@vertex
fn shadow_vertex_main(
    @location(0) position: vec3<f32>,
    @location(1) _normal: vec3<f32>,
    @location(2) _uv: vec2<f32>,
) -> @builtin(position) vec4<f32> {
    let world = model * vec4<f32>(position, 1.0);
    return shadow.light_view_projection[SHADOW_CASCADE] * world;
}
