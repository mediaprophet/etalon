// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//
// WP-SOTA-14 + WP-SOTA-16 GPU Euler-Bernoulli Structural Cohort Deformation & Foliar Flutter
// Kinetic Energy Reduction Compute Pass.
// Consumes the frozen 32-byte CohortDescriptor storage buffer and immutable rest-pose vertex
// records, applies synchronized Euler-Bernoulli cantilever bending with optional CorrelatedWindField
// downstream phase lag `tau_c = dot(root, u_hat) / (|u| + 0.25)` + Rodrigues cross-section rotation,
// and reduces per-cohort flutter kinetic energy `E_k = 0.5 * m_eff * |delta_disp / dt|^2` into the
// compact 64-byte `FlutterEnergyBuffer` (`array<atomic<u32>, 16>`, microjoules) with zero CPU re-uploads.

const COHORT_FLAG_WIND_COUPLED: u32 = 1u;
const COHORT_DEFORM_FLAG_WIND_PHASE_LAG: u32 = 1u;

struct CohortDescriptor {
    instance_offset: u32,
    instance_count: u32,
    diameter_min_m: f32,
    diameter_max_m: f32,
    matter_id: u32,
    flexural_rigidity_ei: f32,
    structural_damping: f32,
    flags: u32,
};

struct CohortDeformUniform {
    wind_load_and_length: vec4<f32>, // xyz = uniform distributed load w (N/m), w = default L (m)
    tip_load_and_time: vec4<f32>,    // xyz = tip point load P (N), w = time_s
    dynamics: vec4<f32>,             // x = gust_amp, y = gust_omega, z = max_tip_slope, w = dt_s (0 => 1/60)
    counts: vec4<u32>,               // x = vertex_count, y = cohort_count, z = flags (bit 0: phase lag), w = 0
};

struct CohortRestVertexGpu {
    pos_s: vec4<f32>,           // xyz = rest position (m), w = normalized beam s in [0, 1]
    normal_len: vec4<f32>,      // xyz = rest unit normal, w = local beam length L (m)
    root_and_radius: vec4<f32>, // xyz = root anchor (m), w = radial offset from centerline (m)
    ids: vec4<u32>,             // x = cohort_id, y = meshlet_id, z = vertex_flags, w = 0
};

@group(0) @binding(0) var<uniform> deform: CohortDeformUniform;
@group(0) @binding(1) var<storage, read> cohorts: array<CohortDescriptor>;
@group(0) @binding(2) var<storage, read> rest_vertices: array<CohortRestVertexGpu>;
@group(0) @binding(3) var<storage, read_write> out_positions: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_normals: array<f32>;
@group(0) @binding(5) var<storage, read_write> flutter_energy_uj: array<atomic<u32>, 16>;

var<workgroup> wg_flutter_uj: array<atomic<u32>, 16>;

fn safe_normalize3(v: vec3<f32>) -> vec3<f32> {
    let len = length(v);
    if (len <= 1.0e-6) {
        return vec3<f32>(0.0, 1.0, 0.0);
    }
    return v / len;
}

fn rodrigues_rotate_by_slope(v: vec3<f32>, slope_xz: vec2<f32>) -> vec3<f32> {
    let slope_mag = length(slope_xz);
    if (slope_mag <= 1.0e-6) {
        return v;
    }
    let dir = slope_xz / slope_mag;
    let angle = atan(slope_mag);
    let c = cos(angle);
    let s = sin(angle);
    // Rotation axis in XZ plane perpendicular to deflection direction: k = (+Y) x (dir.x, 0, dir.y).
    let axis = vec3<f32>(dir.y, 0.0, -dir.x);
    return v * c + cross(axis, v) * s + axis * (dot(axis, v) * (1.0 - c));
}

@compute @workgroup_size(64, 1, 1)
fn cs_cohort_euler_bernoulli(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    // Workgroup-local reduction slot initialization (uniform control flow).
    if (lid < 16u) {
        atomicStore(&wg_flutter_uj[lid], 0u);
    }
    workgroupBarrier();

    let vid = gid.x;
    let max_verts = min(
        deform.counts.x,
        min(
            arrayLength(&rest_vertices),
            min(arrayLength(&out_positions), arrayLength(&out_normals)) / 3u
        )
    );

    if (vid < max_verts) {
        let rv = rest_vertices[vid];
        var pos = rv.pos_s.xyz;
        var norm = safe_normalize3(rv.normal_len.xyz);
        let cohort_id = rv.ids.x;
        let max_cohorts = min(deform.counts.y, arrayLength(&cohorts));

        if (cohort_id < max_cohorts) {
            let cohort = cohorts[cohort_id];
            let wind_coupled = (cohort.flags & COHORT_FLAG_WIND_COUPLED) != 0u;
            let beam_len = select(deform.wind_load_and_length.w, rv.normal_len.w, rv.normal_len.w > 1.0e-5);
            if (wind_coupled && cohort.flexural_rigidity_ei > 1.0e-6 && beam_len > 1.0e-5) {
                let s = clamp(rv.pos_s.w, 0.0, 1.0);
                let s2 = s * s;
                let base_time = max(deform.tip_load_and_time.w, 0.0);
                var phase_lag = 0.0;
                if ((deform.counts.z & COHORT_DEFORM_FLAG_WIND_PHASE_LAG) != 0u) {
                    let w_vec = deform.wind_load_and_length.xyz;
                    let w_mag = length(w_vec);
                    if (w_mag > 1.0e-5) {
                        let u_hat = w_vec / w_mag;
                        // Explicit wind speed (mm/s in counts.w), falling back to drag-scaled estimate if 0.
                        let explicit_speed = f32(deform.counts.w) * 0.001;
                        let drag_denom = max(0.5 * 1.225 * 1.15 * max(cohort.diameter_max_m, 0.02), 1.0e-4);
                        let wind_speed = select(sqrt(max(w_mag / drag_denom, 0.0)), explicit_speed, explicit_speed > 1.0e-4);
                        phase_lag = dot(rv.root_and_radius.xyz, u_hat) / (wind_speed + 0.25);
                    }
                }
                let eff_t = base_time - phase_lag;
                let damp = exp(-max(cohort.structural_damping, 0.0) * max(base_time, 0.0));
                let load_scale = 1.0 + deform.dynamics.x * damp * sin(deform.dynamics.y * eff_t);

                let l2 = beam_len * beam_len;
                let l3 = l2 * beam_len;
                let l4 = l3 * beam_len;
                let inv_ei = 1.0 / cohort.flexural_rigidity_ei;

                // Synchronize displacement and slope saturation using tip lateral slope (s = 1).
                let tip_ks_u = (l3 * inv_ei / 6.0) * load_scale;
                let tip_ks_p = (l2 * inv_ei / 2.0) * load_scale;
                let tip_slope_xz = deform.wind_load_and_length.xz * tip_ks_u
                    + deform.tip_load_and_time.xz * tip_ks_p;
                let tip_slope_mag = length(tip_slope_xz);
                let slope_cap = max(deform.dynamics.z, 0.05);
                let sat = select(1.0, slope_cap / max(tip_slope_mag, 1.0e-6), tip_slope_mag > slope_cap);
                let eff_scale = load_scale * sat;

                let k_uniform = (l4 * inv_ei / 24.0) * s2 * (6.0 - 4.0 * s + s2) * eff_scale;
                let k_tip = (l3 * inv_ei / 6.0) * s2 * (3.0 - s) * eff_scale;
                let delta = deform.wind_load_and_length.xyz * k_uniform
                    + deform.tip_load_and_time.xyz * k_tip;

                let ks_uniform = (l3 * inv_ei / 6.0) * s * (3.0 - 3.0 * s + s2) * eff_scale;
                let ks_tip = (l2 * inv_ei / 2.0) * s * (2.0 - s) * eff_scale;
                let slope_xz = deform.wind_load_and_length.xz * ks_uniform
                    + deform.tip_load_and_time.xz * ks_tip;

                let center_rest = rv.root_and_radius.xyz + vec3<f32>(0.0, s * beam_len, 0.0);
                let radial = rv.pos_s.xyz - center_rest;
                pos = center_rest + delta + rodrigues_rotate_by_slope(radial, slope_xz);
                norm = safe_normalize3(rodrigues_rotate_by_slope(norm, slope_xz));

                // Coupling 5: Foliar flutter kinetic energy E_k = 0.5 * m_eff * |d(delta)/dt|^2 (uJ).
                let dt_s = select(1.0 / 60.0, deform.dynamics.w, deform.dynamics.w > 1.0e-5);
                let prev_base = max(base_time - dt_s, 0.0);
                let prev_damp = exp(-max(cohort.structural_damping, 0.0) * prev_base);
                let prev_scale = (1.0 + deform.dynamics.x * prev_damp * sin(deform.dynamics.y * (prev_base - phase_lag))) * sat;
                let prev_ku = (l4 * inv_ei / 24.0) * s2 * (6.0 - 4.0 * s + s2) * prev_scale;
                let prev_kp = (l3 * inv_ei / 6.0) * s2 * (3.0 - s) * prev_scale;
                let prev_delta = deform.wind_load_and_length.xyz * prev_ku
                    + deform.tip_load_and_time.xyz * prev_kp;
                let flutter_vel = (delta - prev_delta) / dt_s;
                let vel2 = dot(flutter_vel, flutter_vel);
                let m_eff = 0.0025 * max(cohort.diameter_max_m, 0.02);
                let ek_uj = u32(clamp(0.5 * m_eff * vel2 * 1.0e6, 0.0, 100000.0));
                if (ek_uj > 0u && cohort_id < 16u) {
                    atomicAdd(&wg_flutter_uj[cohort_id], ek_uj);
                }
            }
        }

        let base = vid * 3u;
        out_positions[base + 0u] = pos.x;
        out_positions[base + 1u] = pos.y;
        out_positions[base + 2u] = pos.z;

        out_normals[base + 0u] = norm.x;
        out_normals[base + 1u] = norm.y;
        out_normals[base + 2u] = norm.z;
    }

    workgroupBarrier();
    if (lid < 16u) {
        let local_sum = atomicLoad(&wg_flutter_uj[lid]);
        if (local_sum > 0u) {
            atomicAdd(&flutter_energy_uj[lid], local_sum);
        }
    }
}
