const ETALON_PI: f32 = 3.14159265359;
const ETALON_TAU: f32 = 6.28318530718;
const ETALON_INV_PI: f32 = 0.31830988618;

fn safe_normalize3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let m2 = dot(v, v);
    let valid = (m2 > 1.0e-10) && (m2 < 1.0e20);
    return select(fallback, v * inverseSqrt(max(m2, 1.0e-10)), valid);
}

fn saturate_f32(x: f32) -> f32 {
    return clamp(x, 0.0, 1.0);
}

fn saturate_v3(v: vec3<f32>) -> vec3<f32> {
    return clamp(v, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn smootherstep5(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = clamp((x - edge0) / max(edge1 - edge0, 1.0e-6), 0.0, 1.0);
    return t * t * t * fma(t, fma(t, 6.0, -15.0), 10.0);
}

fn exp_decay_lerp(current: f32, goal: f32, decay_rate: f32, dt: f32) -> f32 {
    return mix(goal, current, exp(-max(decay_rate, 0.0) * max(dt, 0.0)));
}

fn critically_damped_spring(x0: f32, v0: f32, goal: f32, omega: f32, t: f32) -> vec2<f32> {
    let w = max(omega, 1.0e-3);
    let dx = x0 - goal;
    let c2 = v0 + w * dx;
    let e = exp(-w * max(t, 0.0));
    let pos = goal + (dx + c2 * t) * e;
    let vel = (v0 - c2 * w * t) * e;
    return vec2<f32>(pos, vel);
}

fn oct_encode_normal(n: vec3<f32>) -> vec2<f32> {
    let inv_l1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1.0e-6);
    let p = n.xy * inv_l1;
    let sign_xy = select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0));
    return select((vec2<f32>(1.0) - abs(p.yx)) * sign_xy, p, n.z >= 0.0);
}

fn oct_decode_normal(e: vec2<f32>) -> vec3<f32> {
    var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-v.z, 0.0);
    let adjust = select(vec2<f32>(t), vec2<f32>(-t), v.xy >= vec2<f32>(0.0));
    v = vec3<f32>(v.xy + adjust, v.z);
    return normalize(v);
}

fn branchless_camera_right(forward: vec3<f32>) -> vec3<f32> {
    let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(forward.y) > 0.999);
    return safe_normalize3(cross(forward, up_ref), vec3<f32>(1.0, 0.0, 0.0));
}

fn fullscreen_triangle_ndc(vertex_index: u32) -> vec2<f32> {
    let x = f32((vertex_index << 1u) & 2u);
    let y = f32(vertex_index & 2u);
    return vec2<f32>(fma(x, 2.0, -1.0), fma(-y, 2.0, 1.0));
}

fn fullscreen_triangle_uv(vertex_index: u32) -> vec2<f32> {
    let x = f32((vertex_index << 1u) & 2u);
    let y = f32(vertex_index & 2u);
    return vec2<f32>(x, y);
}

fn pga_apply_rotor_translation(rotor: vec4<f32>, translation: vec3<f32>, p: vec3<f32>) -> vec3<f32> {
    let q_xyz = rotor.yzw;
    let t = 2.0 * cross(q_xyz, p);
    let rotated = p + rotor.x * t + cross(q_xyz, t);
    return rotated + translation;
}

@if(ENABLE_SHADER_F16)
enable f16;

@if(ENABLE_SHADER_F16)
fn saturate_f16x4(v: vec4<f16>) -> vec4<f16> {
    return clamp(v, vec4<f16>(f16(0.0)), vec4<f16>(f16(1.0)));
}

@if(ENABLE_SHADER_F16)
fn fma_f16x4(a: vec4<f16>, b: vec4<f16>, c: vec4<f16>) -> vec4<f16> {
    return fma(a, b, c);
}

