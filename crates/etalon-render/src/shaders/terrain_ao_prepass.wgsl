// Half-resolution depth/normal prepass for terrain geometry feeding GTAO, bent normals,
// and screen-space sun contact shadows (WP-SOTA-09).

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

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(2) var<uniform> ao: AoUniform;
@group(1) @binding(0) var<uniform> model: mat4x4<f32>;

struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) world_position: vec3<f32>,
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
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) _uv: vec2<f32>,
) -> VertexOut {
    let world = (model * vec4<f32>(position, 1.0)).xyz;
    let n_mat = mat3x3<f32>(model[0].xyz, model[1].xyz, model[2].xyz);
    let world_n = normalize(n_mat * normal);
    var out: VertexOut;
    out.clip_position = camera.view_projection * vec4<f32>(world, 1.0);
    out.world_normal = world_n;
    out.world_position = world;
    return out;
}

@fragment
fn fragment_main(input: VertexOut) -> @location(0) vec4<f32> {
    let view_depth = max(dot(input.world_position - ao.eye.xyz, ao.camera_forward.xyz), 0.0);
    let oct = oct_encode_normal(input.world_normal);
    let depth_ba = encode_view_depth_ba16(view_depth);
    return vec4<f32>(oct.x, oct.y, depth_ba.x, depth_ba.y);
}
