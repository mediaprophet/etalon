// Half-resolution depth/normal GTAO prepass for `MeshSlabArenaGpu` assets (WP-SOTA-10).

struct Camera {
    view_projection: mat4x4<f32>,
    yaw: f32,
    pitch: f32,
    zoom: f32,
    tensor_mode: u32,
    _padding0: vec4<f32>,
    _padding1: vec4<f32>,
    _padding2: vec4<f32>,
};

struct AoUniform {
    viewport: vec4<f32>,
    eye: vec4<f32>,
    camera_forward: vec4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    params: vec4<f32>,
    depth: vec4<f32>,
    sun_and_contact: vec4<f32>,
    prev_view_projection: mat4x4<f32>,
};

struct BiomeWindUniform {
    wind_dir_speed: vec4<f32>,
    time_and_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(2) var<uniform> ao: AoUniform;
@group(1) @binding(0) var<uniform> wind: BiomeWindUniform;
@group(1) @binding(1) var slab_albedo_array: texture_2d_array<f32>;
@group(1) @binding(2) var slab_normal_array: texture_2d_array<f32>;
@group(1) @binding(3) var slab_sampler: sampler;

struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) world_position: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) alpha_layer: vec2<f32>,
};

fn oct_encode_normal(normal: vec3<f32>) -> vec2<f32> {
    let n = normalize(normal);
    let sum = max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var p = n.xy / sum;
    if (n.z < 0.0) {
        let sign_x = select(-1.0, 1.0, p.x >= 0.0);
        let sign_y = select(-1.0, 1.0, p.y >= 0.0);
        p = (vec2<f32>(1.0) - abs(p.yx)) * vec2<f32>(sign_x, sign_y);
    }
    return clamp(p * 0.5 + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
}

fn encode_view_depth_ba16(view_depth: f32) -> vec2<f32> {
    let clamped = clamp(view_depth, 0.0, max(ao.depth.x, 1.0));
    let step = max(ao.depth.y, 1e-6);
    let raw_code = u32(round(log2(clamped + 1.0) / step)) + 1u;
    let code = clamp(raw_code, 1u, 65535u);
    let high = f32((code >> 8u) & 255u) / 255.0;
    let low = f32(code & 255u) / 255.0;
    return vec2<f32>(high, low);
}

@vertex
fn vertex_main(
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
) -> VertexOut {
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
    let raw_n = vec3<f32>(
        dot(inst_m0.xyz, norm_uvy.xyz),
        dot(inst_m1.xyz, norm_uvy.xyz),
        dot(inst_m2.xyz, norm_uvy.xyz),
    );
    let world_n = normalize(select(vec3<f32>(0.0, 1.0, 0.0), raw_n, dot(raw_n, raw_n) > 1e-8));
    var out: VertexOut;
    out.clip_position = camera.view_projection * vec4<f32>(world_pos, 1.0);
    out.world_normal = world_n;
    out.world_position = world_pos;
    out.uv = vec2<f32>(pos_uvx.w, norm_uvy.w);
    out.alpha_layer = vec2<f32>(inst_pbr_flags.z, inst_extra.x);
    return out;
}

@fragment
fn fragment_main(input: VertexOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let cutoff = input.alpha_layer.x;
    if (cutoff > 0.01) {
        let layer = i32(round(max(input.alpha_layer.y, 0.0)));
        let alpha = textureSampleLevel(slab_albedo_array, slab_sampler, input.uv, layer, 0.0).a;
        if (alpha < cutoff) {
            discard;
        }
    }
    let n = select(-input.world_normal, input.world_normal, front_facing);
    let view_depth = max(dot(input.world_position - ao.eye.xyz, ao.camera_forward.xyz), 0.0);
    let oct = oct_encode_normal(n);
    let depth_ba = encode_view_depth_ba16(view_depth);
    return vec4<f32>(oct.x, oct.y, depth_ba.x, depth_ba.y);
}
