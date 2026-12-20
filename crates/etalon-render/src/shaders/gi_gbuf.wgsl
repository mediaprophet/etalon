// WP-SOTA-15 Lightweight Opaque G-Buffer Pre-Pass for Hi-Z SSR & RT Reflections/Surfel GI.
// Packs octahedral world normal (RG), effective roughness (B), and metallic + 2.0 valid sentinel (A)
// into a single Rgba16Float target with zero extra texture units on mesh.wgsl.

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
@group(0) @binding(0) var<uniform> camera: Camera;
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
@group(2) @binding(3) var metallic_roughness_map: texture_2d<f32>;
@group(2) @binding(7) var base_color_sampler: sampler;
@group(2) @binding(9) var metallic_roughness_sampler: sampler;

struct Output {
    @builtin(position) position: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) uv0: vec2<f32>,
};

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
    let ref_r = m0.r;
    let s1 = select(1.0, -1.0, dot(ref_r, m1.r) < 0.0);
    let s2 = select(1.0, -1.0, dot(ref_r, m2.r) < 0.0);
    let s3 = select(1.0, -1.0, dot(ref_r, m3.r) < 0.0);
    let r_sum = m0.r * weights.x + m1.r * (weights.y * s1) + m2.r * (weights.z * s2) + m3.r * (weights.w * s3);
    let d_sum = m0.d * weights.x + m1.d * (weights.y * s1) + m2.d * (weights.z * s2) + m3.d * (weights.w * s3);
    let norm_sq = dot(r_sum, r_sum);
    if (norm_sq < 1e-12) {
        return GpuSkinMotor(vec4<f32>(1.0, 0.0, 0.0, 0.0), vec4<f32>(0.0));
    }
    let inv_norm = inverseSqrt(norm_sq);
    let r_unit = r_sum * inv_norm;
    let d_scaled = d_sum * inv_norm;
    return GpuSkinMotor(r_unit, d_scaled - r_unit * dot(r_unit, d_scaled));
}

fn oct_encode_snorm(n_in: vec3<f32>) -> vec2<f32> {
    let n = normalize(n_in);
    let inv_l1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var p = n.xy * inv_l1;
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sy = select(-1.0, 1.0, p.y >= 0.0);
        p = (vec2<f32>(1.0) - abs(p.yx)) * vec2<f32>(sx, sy);
    }
    return p;
}

@vertex
fn vertex_main(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv0: vec2<f32>,
    @location(5) joints: vec4<u32>,
    @location(6) weights: vec4<f32>,
    @location(7) morph0_pos: vec3<f32>,
    @location(8) morph0_norm: vec3<f32>,
    @location(9) morph1_pos: vec3<f32>,
    @location(10) morph1_norm: vec3<f32>,
    @builtin(instance_index) instance_index: u32
) -> Output {
    var out: Output;
    let inst = mesh_instances[instance_index];
    var lp = position;
    var ln = normal;
    if (skinning.counts_and_flags.z > 0u) {
        let mw0 = skinning.morph_weights[0].x;
        let mw1 = skinning.morph_weights[0].y;
        lp = lp + morph0_pos * mw0 + morph1_pos * mw1;
        let mn = ln + morph0_norm * mw0 + morph1_norm * mw1;
        let nlen = length(mn);
        if (nlen > 1e-6) { ln = mn / nlen; }
    }
    if (skinning.counts_and_flags.x != 0u && skinning.counts_and_flags.y > 0u) {
        if (weights.x + weights.y + weights.z + weights.w > 1e-6) {
            let m = blend_skin_motor(joints, weights);
            lp = pga_dq_transform_point(m, lp);
            ln = normalize(pga_dq_rotate_vector(m.r, ln));
        }
    }
    let world_p = (model * (inst.world_from_local * vec4<f32>(lp, 1.0))).xyz;
    out.position = camera.view_projection * vec4<f32>(world_p, 1.0);
    out.normal = normalize((model * vec4<f32>(inst.normal_from_local * ln, 0.0)).xyz);
    out.uv0 = uv0;
    return out;
}

@fragment
fn fragment_main(input: Output) -> @location(0) vec4<f32> {
    let base_alpha = textureSample(base_color_map, base_color_sampler, input.uv0).a;
    let mr = textureSample(metallic_roughness_map, metallic_roughness_sampler, input.uv0);
    if (material.coverage.x == 1u) {
        let alpha = material.base_color.a * select(1.0, base_alpha, material.texture_flags.x != 0u);
        if (alpha < material.factors.w) {
            discard;
        }
    }
    var rough = clamp(material.factors.y, 0.04, 1.0);
    var metal = clamp(material.factors.x, 0.0, 1.0);
    if (material.texture_flags.z != 0u) {
        rough = clamp(rough * mr.g, 0.04, 1.0);
        metal = clamp(metal * mr.b, 0.0, 1.0);
    }
    let oct_n = oct_encode_snorm(input.normal);
    // Pack metallic + 2.0 in alpha so valid foreground pixels always have A >= 2.0 vs clear 0.0.
    return vec4<f32>(oct_n.x, oct_n.y, rough, metal + 2.0);
}
