struct Csm4ShadowUniform {
    light_view_projection: array<mat4x4<f32>, 4>,
    cascade_splits: vec4<f32>,
    params: vec4<f32>, // enabled, inverse size, receiver bias, blend band fraction
};

@group(0) @binding(0) var<uniform> shadow: Csm4ShadowUniform;
@group(1) @binding(0) var<uniform> model: mat4x4<f32>;
struct GpuSkinMotor {
    r: vec4<f32>,
    d: vec4<f32>,
};
struct SkinningPaletteUniform {
    counts_and_flags: vec4<u32>,
    morph_weights: array<vec4<f32>, 4>,
    motors: array<GpuSkinMotor, 128>,
};
@group(1) @binding(1) var<uniform> skinning: SkinningPaletteUniform;
struct MeshInstance {
    world_from_local: mat4x4<f32>,
    normal_from_local: mat3x3<f32>,
    semantic_id: vec2<u32>,
    orientation_sign: f32,
    _padding: u32,
};
@group(3) @binding(0) var<storage, read> mesh_instances: array<MeshInstance>;
struct Material {
    base_color: vec4<f32>,
    emissive: vec4<f32>,
    factors: vec4<f32>,
    flags: vec4<u32>,
    texture_flags: vec4<u32>,
    texture_flags_extra: vec4<u32>,
    coverage: vec4<u32>,
    sampler_modes: vec4<u32>,
    uv_transform: array<vec4<f32>, 12>,
};
@group(2) @binding(0) var<uniform> material: Material;
@group(2) @binding(1) var base_color_map: texture_2d<f32>;
@group(2) @binding(7) var base_color_sampler: sampler;
@group(2) @binding(8) var normal_sampler: sampler;
@group(2) @binding(9) var metallic_roughness_sampler: sampler;
@group(2) @binding(10) var occlusion_sampler: sampler;
@group(2) @binding(11) var emissive_sampler: sampler;
@group(2) @binding(12) var stylized_ramp_sampler: sampler;

fn material_uv(uv: vec2<f32>, role: u32) -> vec2<f32> {
    let offset_scale = material.uv_transform[role * 2u];
    let rotation = material.uv_transform[role * 2u + 1u];
    let scaled = uv * offset_scale.zw;
    return vec2<f32>(
        rotation.x * scaled.x - rotation.y * scaled.y,
        rotation.y * scaled.x + rotation.x * scaled.y
    ) + offset_scale.xy;
}

fn sample_base_color(uv: vec2<f32>) -> vec4<f32> {
    let record = material.sampler_modes[0] & 127u;
    let dims = textureDimensions(base_color_map, 0);
    let dx = dpdx(uv) * vec2<f32>(dims);
    let dy = dpdy(uv) * vec2<f32>(dims);
    let rho = max(length(dx), length(dy));
    let min_filter = record & 7u;
    let min_nearest = min_filter == 0u || min_filter == 2u;
    let mag_nearest = (material.coverage.w & 1u) != 0u;
    let sampled = textureSample(base_color_map, base_color_sampler, uv);
    if ((material.coverage.y & 1u) != 0u && ((mag_nearest && rho <= 1.0) || (min_nearest && rho > 1.0))) {
        let wrap_s = (record >> 3u) & 3u;
        let wrap_t = (record >> 5u) & 3u;
        var wrapped = uv;
        if (wrap_s == 0u) { wrapped.x = clamp(wrapped.x, 0.0, 1.0); }
        if (wrap_s == 1u) {
            let phase = wrapped.x - 2.0 * floor(wrapped.x / 2.0);
            wrapped.x = select(phase, 2.0 - phase, phase > 1.0);
        }
        if (wrap_s == 2u) { wrapped.x = wrapped.x - floor(wrapped.x); }
        if (wrap_t == 0u) { wrapped.y = clamp(wrapped.y, 0.0, 1.0); }
        if (wrap_t == 1u) {
            let phase = wrapped.y - 2.0 * floor(wrapped.y / 2.0);
            wrapped.y = select(phase, 2.0 - phase, phase > 1.0);
        }
        if (wrap_t == 2u) { wrapped.y = wrapped.y - floor(wrapped.y); }
        let level = 0u;
        let level_dims = max(dims >> vec2<u32>(level), vec2<u32>(1u));
        let pixel = min(vec2<u32>(floor(wrapped * vec2<f32>(level_dims))), level_dims - vec2<u32>(1u));
        return textureLoad(base_color_map, vec2<i32>(pixel), i32(level));
    }
    return sampled;
}

struct ShadowVertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uv0: vec2<f32>,
    @interpolate(flat) @location(2) semantic_id: vec2<u32>,
};

struct PgaSkinMotor {
    r: vec4<f32>,
    d: vec4<f32>,
};

fn pga_blade4_to_quat(b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(b.x, -b.w, -b.z, -b.y);
}

fn pga_quat_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w,
        a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z,
        a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y,
        a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x
    );
}

fn pga_motor_blend_4(
    m0_r: vec4<f32>, m0_d: vec4<f32>,
    m1_r: vec4<f32>, m1_d: vec4<f32>,
    m2_r: vec4<f32>, m2_d: vec4<f32>,
    m3_r: vec4<f32>, m3_d: vec4<f32>,
    weights: vec4<f32>
) -> PgaSkinMotor {
    let s1 = select(1.0, -1.0, dot(m0_r, m1_r) < 0.0);
    let s2 = select(1.0, -1.0, dot(m0_r, m2_r) < 0.0);
    let s3 = select(1.0, -1.0, dot(m0_r, m3_r) < 0.0);
    let r_sum = m0_r * weights.x + m1_r * (weights.y * s1) + m2_r * (weights.z * s2) + m3_r * (weights.w * s3);
    let d_sum = m0_d * weights.x + m1_d * (weights.y * s1) + m2_d * (weights.z * s2) + m3_d * (weights.w * s3);
    let inv_norm = inverseSqrt(max(dot(r_sum, r_sum), 1e-12));
    let r_unit = r_sum * inv_norm;
    let d_scaled = d_sum * inv_norm;
    let d_ortho = d_scaled - r_unit * dot(r_unit, d_scaled);
    return PgaSkinMotor(r_unit, d_ortho);
}

fn pga_motor_transform_vector(m_r: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qr = pga_blade4_to_quat(m_r);
    let qr_conj = vec4<f32>(qr.x, -qr.y, -qr.z, -qr.w);
    let v_q = vec4<f32>(0.0, v.x, v.y, v.z);
    let v_rot = pga_quat_mul(pga_quat_mul(qr, v_q), qr_conj);
    return vec3<f32>(v_rot.y, v_rot.z, v_rot.w);
}

fn pga_eval_proc_motor_oscillation(
    pos: vec3<f32>,
    axis: vec3<f32>,
    amp_rad: f32,
    freq_hz: f32,
    damping: f32,
    time_s: f32,
    phase_rad: f32
) -> vec3<f32> {
    let omega = 6.283185307 * freq_hz;
    let decay = exp(-damping * max(time_s, 0.0));
    let theta = amp_rad * sin(omega * time_s + phase_rad) * decay;
    let half_theta = theta * 0.5;
    let ax = normalize(select(vec3<f32>(0.0, 0.0, 1.0), axis, dot(axis, axis) > 1e-8));
    let s = sin(half_theta);
    let r = vec4<f32>(cos(half_theta), s * (-ax.z), s * ax.y, s * (-ax.x));
    return pga_motor_transform_vector(r, pos);
}

fn pga_dq_rotate_vector(r: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qv = r.yzw;
    let t = 2.0 * cross(qv, v);
    return v + r.x * t + cross(qv, t);
}

fn pga_dq_transform_point(m: GpuSkinMotor, p: vec3<f32>) -> vec3<f32> {
    let rot_p = pga_dq_rotate_vector(m.r, p);
    let tx = 2.0 * (m.d.y * m.r.x - m.d.x * m.r.y + m.d.w * m.r.z - m.d.z * m.r.w);
    let ty = 2.0 * (m.d.z * m.r.x - m.d.w * m.r.y - m.d.x * m.r.z + m.d.y * m.r.w);
    let tz = 2.0 * (m.d.w * m.r.x + m.d.z * m.r.y - m.d.y * m.r.z - m.d.x * m.r.w);
    return rot_p + vec3<f32>(tx, ty, tz);
}

fn blend_skin_motor(joints: vec4<u32>, weights: vec4<f32>) -> GpuSkinMotor {
    let max_j = max(skinning.counts_and_flags.y, 1u) - 1u;
    let m0 = skinning.motors[min(joints.x, max_j)];
    let m1 = skinning.motors[min(joints.y, max_j)];
    let m2 = skinning.motors[min(joints.z, max_j)];
    let m3 = skinning.motors[min(joints.w, max_j)];
    var ref_r = m0.r;
    if (weights.x <= 0.0) {
        if (weights.y > 0.0) { ref_r = m1.r; }
        else if (weights.z > 0.0) { ref_r = m2.r; }
        else if (weights.w > 0.0) { ref_r = m3.r; }
    }
    let s0 = select(1.0, -1.0, dot(ref_r, m0.r) < 0.0);
    let s1 = select(1.0, -1.0, dot(ref_r, m1.r) < 0.0);
    let s2 = select(1.0, -1.0, dot(ref_r, m2.r) < 0.0);
    let s3 = select(1.0, -1.0, dot(ref_r, m3.r) < 0.0);
    let r_sum = m0.r * (weights.x * s0) + m1.r * (weights.y * s1) + m2.r * (weights.z * s2) + m3.r * (weights.w * s3);
    let d_sum = m0.d * (weights.x * s0) + m1.d * (weights.y * s1) + m2.d * (weights.z * s2) + m3.d * (weights.w * s3);
    let norm_sq = dot(r_sum, r_sum);
    if (norm_sq < 1e-12) {
        return GpuSkinMotor(vec4<f32>(1.0, 0.0, 0.0, 0.0), vec4<f32>(0.0));
    }
    let inv_norm = inverseSqrt(norm_sq);
    let r_unit = r_sum * inv_norm;
    let d_scaled = d_sum * inv_norm;
    return GpuSkinMotor(r_unit, d_scaled - r_unit * dot(r_unit, d_scaled));
}

fn deform_shadow_position(
    position: vec3<f32>,
    joints: vec4<u32>,
    weights: vec4<f32>,
    morph0_pos: vec3<f32>,
    morph1_pos: vec3<f32>
) -> vec3<f32> {
    var pos = position;
    if (skinning.counts_and_flags.z > 0u) {
        pos = pos + morph0_pos * skinning.morph_weights[0].x + morph1_pos * skinning.morph_weights[0].y;
    }
    if (skinning.counts_and_flags.x != 0u && skinning.counts_and_flags.y > 0u) {
        let w_sum = weights.x + weights.y + weights.z + weights.w;
        if (w_sum > 1e-6) {
            pos = pga_dq_transform_point(blend_skin_motor(joints, weights), pos);
        }
    }
    return pos;
}

@vertex
fn shadow_vertex_near(
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) uv0: vec2<f32>,
    @location(5) joints: vec4<u32>,
    @location(6) weights: vec4<f32>,
    @location(7) morph0_pos: vec3<f32>,
    @location(9) morph1_pos: vec3<f32>,
    @builtin(instance_index) instance_index: u32
) -> ShadowVertexOutput {
    var output: ShadowVertexOutput;
    let instance = mesh_instances[instance_index];
    let local_pos = deform_shadow_position(position, joints, weights, morph0_pos, morph1_pos);
    output.clip_position = shadow.light_view_projection[0] * model * instance.world_from_local * vec4<f32>(local_pos, 1.0);
    output.color = color;
    output.uv0 = uv0;
    output.semantic_id = instance.semantic_id;
    return output;
}

@vertex
fn shadow_vertex_far(
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) uv0: vec2<f32>,
    @location(5) joints: vec4<u32>,
    @location(6) weights: vec4<f32>,
    @location(7) morph0_pos: vec3<f32>,
    @location(9) morph1_pos: vec3<f32>,
    @builtin(instance_index) instance_index: u32
) -> ShadowVertexOutput {
    var output: ShadowVertexOutput;
    let instance = mesh_instances[instance_index];
    let local_pos = deform_shadow_position(position, joints, weights, morph0_pos, morph1_pos);
    output.clip_position = shadow.light_view_projection[1] * model * instance.world_from_local * vec4<f32>(local_pos, 1.0);
    output.color = color;
    output.uv0 = uv0;
    output.semantic_id = instance.semantic_id;
    return output;
}

@vertex
fn shadow_vertex_cascade_2(
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) uv0: vec2<f32>,
    @location(5) joints: vec4<u32>,
    @location(6) weights: vec4<f32>,
    @location(7) morph0_pos: vec3<f32>,
    @location(9) morph1_pos: vec3<f32>,
    @builtin(instance_index) instance_index: u32
) -> ShadowVertexOutput {
    var output: ShadowVertexOutput;
    let instance = mesh_instances[instance_index];
    let local_pos = deform_shadow_position(position, joints, weights, morph0_pos, morph1_pos);
    output.clip_position = shadow.light_view_projection[2] * model * instance.world_from_local * vec4<f32>(local_pos, 1.0);
    output.color = color;
    output.uv0 = uv0;
    output.semantic_id = instance.semantic_id;
    return output;
}

@vertex
fn shadow_vertex_cascade_3(
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) uv0: vec2<f32>,
    @location(5) joints: vec4<u32>,
    @location(6) weights: vec4<f32>,
    @location(7) morph0_pos: vec3<f32>,
    @location(9) morph1_pos: vec3<f32>,
    @builtin(instance_index) instance_index: u32
) -> ShadowVertexOutput {
    var output: ShadowVertexOutput;
    let instance = mesh_instances[instance_index];
    let local_pos = deform_shadow_position(position, joints, weights, morph0_pos, morph1_pos);
    output.clip_position = shadow.light_view_projection[3] * model * instance.world_from_local * vec4<f32>(local_pos, 1.0);
    output.color = color;
    output.uv0 = uv0;
    output.semantic_id = instance.semantic_id;
    return output;
}

@fragment
fn shadow_mask_fragment(input: ShadowVertexOutput) {
    if (material.coverage.x != 1u) {
        return;
    }
    let vertex_alpha = select(1.0, input.color.a, material.flags.y != 0u);
    let base_sample = select(
        1.0,
        sample_base_color(material_uv(input.uv0, 0u)).a,
        material.texture_flags.x != 0u
    );
    let alpha = material.base_color.a * vertex_alpha * base_sample;
    if (alpha < material.factors.w) {
        discard;
    }
}

fn eval_canopy_optical_transmittance(
    path_lai: f32,
    clumping_omega: f32,
    cos_zenith: f32
) -> f32 {
    let lai = max(path_lai, 0.0);
    let omega = clamp(clumping_omega, 0.05, 1.5);
    let mu = max(cos_zenith, 0.05);
    let g_ross = 0.5;
    let optical_depth = (g_ross * omega * lai) / mu;
    return clamp(exp(-optical_depth), 0.0, 1.0);
}

fn march_heightfield_canopy_shadow_4step(
    heights_above_ray: vec4<f32>,
    step_len_m: f32,
    extinction_k: f32
) -> f32 {
    let step_m = max(step_len_m, 0.0);
    let k = max(extinction_k, 0.0);
    let penumbra_m = max(step_m * 0.25, 0.5);
    let occ = clamp(
        heights_above_ray / vec4<f32>(penumbra_m),
        vec4<f32>(0.0),
        vec4<f32>(1.0)
    );
    let optical_depth = dot(occ, vec4<f32>(1.0)) * k * step_m;
    return clamp(exp(-optical_depth), 0.0, 1.0);
}
