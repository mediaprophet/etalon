// GPU PGA Dual-Quaternion Skinning & Morph Target Compute Parity Kernel (WP-SOTA-11).
// Executes the exact same morph + 4-joint PGA motor dual-quaternion blending math as
// `mesh.wgsl`, `sun_shadow.wgsl`, and `ao_prepass.wgsl` so automated optical probes verify
// GPU-executed vertex skinning + morph output against an independent CPU f64 reference.

struct GpuSkinMotor {
    r: vec4<f32>,
    d: vec4<f32>,
};

struct SkinningPaletteUniform {
    counts_and_flags: vec4<u32>,
    morph_weights: array<vec4<f32>, 4>,
    motors: array<GpuSkinMotor, 128>,
};

struct SkinMorphPackedVertex {
    joints_01: u32,
    joints_23: u32,
    w0: f32,
    w1: f32,
    w2: f32,
    w3: f32,
    m0_px: f32,
    m0_py: f32,
    m0_pz: f32,
    m0_nx: f32,
    m0_ny: f32,
    m0_nz: f32,
    m1_px: f32,
    m1_py: f32,
    m1_pz: f32,
    m1_nx: f32,
    m1_ny: f32,
    m1_nz: f32,
};

struct ParityOutVertex {
    position: vec4<f32>,
    normal: vec4<f32>,
};

@group(0) @binding(0) var<uniform> skinning: SkinningPaletteUniform;
@group(0) @binding(1) var<storage, read> in_positions: array<f32>;
@group(0) @binding(2) var<storage, read> in_normals: array<f32>;
@group(0) @binding(3) var<storage, read> in_skin_morph: array<SkinMorphPackedVertex>;
@group(0) @binding(4) var<storage, read_write> out_vertices: array<ParityOutVertex>;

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
    let j0 = min(joints.x, max_j);
    let j1 = min(joints.y, max_j);
    let j2 = min(joints.z, max_j);
    let j3 = min(joints.w, max_j);
    let m0 = skinning.motors[j0];
    let m1 = skinning.motors[j1];
    let m2 = skinning.motors[j2];
    let m3 = skinning.motors[j3];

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

    let r_sum = m0.r * (weights.x * s0)
        + m1.r * (weights.y * s1)
        + m2.r * (weights.z * s2)
        + m3.r * (weights.w * s3);
    let d_sum = m0.d * (weights.x * s0)
        + m1.d * (weights.y * s1)
        + m2.d * (weights.z * s2)
        + m3.d * (weights.w * s3);
    let norm_sq = dot(r_sum, r_sum);
    if (norm_sq < 1e-12) {
        return GpuSkinMotor(vec4<f32>(1.0, 0.0, 0.0, 0.0), vec4<f32>(0.0));
    }
    let inv_norm = inverseSqrt(norm_sq);
    let r_unit = r_sum * inv_norm;
    let d_scaled = d_sum * inv_norm;
    let d_ortho = d_scaled - r_unit * dot(r_unit, d_scaled);
    return GpuSkinMotor(r_unit, d_ortho);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let count = skinning.counts_and_flags.w;
    if (idx >= count) {
        return;
    }
    let base = idx * 3u;
    var pos = vec3<f32>(in_positions[base], in_positions[base + 1u], in_positions[base + 2u]);
    var norm = vec3<f32>(in_normals[base], in_normals[base + 1u], in_normals[base + 2u]);
    let sm = in_skin_morph[idx];

    if (skinning.counts_and_flags.z > 0u) {
        let mw0 = skinning.morph_weights[0].x;
        let mw1 = skinning.morph_weights[0].y;
        pos = pos + vec3<f32>(sm.m0_px, sm.m0_py, sm.m0_pz) * mw0
            + vec3<f32>(sm.m1_px, sm.m1_py, sm.m1_pz) * mw1;
        norm = norm + vec3<f32>(sm.m0_nx, sm.m0_ny, sm.m0_nz) * mw0
            + vec3<f32>(sm.m1_nx, sm.m1_ny, sm.m1_nz) * mw1;
        let n_len = length(norm);
        if (n_len > 1e-6) {
            norm = norm / n_len;
        }
    }

    if (skinning.counts_and_flags.x != 0u && skinning.counts_and_flags.y > 0u) {
        let weights = vec4<f32>(sm.w0, sm.w1, sm.w2, sm.w3);
        let w_sum = weights.x + weights.y + weights.z + weights.w;
        if (w_sum > 1e-6) {
            let joints = vec4<u32>(
                sm.joints_01 & 0xFFFFu,
                (sm.joints_01 >> 16u) & 0xFFFFu,
                sm.joints_23 & 0xFFFFu,
                (sm.joints_23 >> 16u) & 0xFFFFu
            );
            let m = blend_skin_motor(joints, weights);
            pos = pga_dq_transform_point(m, pos);
            norm = normalize(pga_dq_rotate_vector(m.r, norm));
        }
    }

    out_vertices[idx] = ParityOutVertex(vec4<f32>(pos, 1.0), vec4<f32>(norm, 0.0));
}
