// Renderer-owned linear-depth producer for temporal resolve.
//
// The authoritative scene depth attachment is a depth texture, not a colour
// producer. This pass samples that attachment and writes a portable float
// target in view-space units. It therefore supplies genuine depth while
// leaving motion vectors and reactive coverage as explicit host contracts.
// A nearest sampler is used instead of textureLoad because lavapipe's
// WGSL-to-GLSL path does not support textureLoad on depth textures.

struct DepthProducerParams {
    near_plane: f32,
    far_plane: f32,
    inv_width: f32,
    inv_height: f32,
};

@group(0) @binding(0) var scene_depth: texture_2d<f32>;
@group(0) @binding(1) var<uniform> depth_params: DepthProducerParams;
@group(0) @binding(2) var depth_sampler: sampler;

fn fullscreen_position(vertex_index: u32) -> vec4<f32> {
    let positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    return vec4<f32>(positions[vertex_index], 0.0, 1.0);
}

@vertex
fn temporal_depth_vs(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    return fullscreen_position(vertex_index);
}

// Mode encoding preserves the 16-byte DepthProducerParams ABI:
//   inv_width >= 0, inv_height >= 0 => Standard-Z
//   inv_width <  0, inv_height >= 0 => Reverse-Z finite
//   inv_width >= 0, inv_height <  0 => Reverse-Z infinite
@fragment
fn temporal_depth_fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let rev_z_finite = depth_params.inv_width < 0.0 && depth_params.inv_height >= 0.0;
    let rev_z_inf = depth_params.inv_width >= 0.0 && depth_params.inv_height < 0.0;
    let inv_size = vec2<f32>(abs(depth_params.inv_width), abs(depth_params.inv_height));
    let uv = (floor(position.xy) + vec2<f32>(0.5, 0.5)) * inv_size;
    let depth = textureSampleLevel(scene_depth, depth_sampler, uv, 0.0).r;
    let near_p = max(depth_params.near_plane, 0.0001);
    let far_p = max(depth_params.far_plane, near_p + 0.0001);
    var linear_depth: f32;
    if (rev_z_inf) {
        if (depth <= 0.000001) {
            linear_depth = far_p;
        } else {
            linear_depth = clamp(near_p / clamp(depth, 0.000001, 1.0), near_p, far_p);
        }
    } else if (rev_z_finite) {
        let z = clamp(depth, 0.0, 1.0);
        let range = max(near_p + z * (far_p - near_p), 0.000001);
        linear_depth = clamp(near_p * far_p / range, near_p, far_p);
    } else {
        let z = clamp(depth, 0.0, 1.0);
        let range = max(far_p - z * (far_p - near_p), 0.000001);
        linear_depth = clamp(near_p * far_p / range, near_p, far_p);
    }
    return vec4<f32>(linear_depth, 0.0, 0.0, 1.0);
}
