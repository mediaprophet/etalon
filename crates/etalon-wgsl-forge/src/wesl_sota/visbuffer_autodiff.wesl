// Etalon WESL SOTA Extension B: Meshlet/Cluster-DAG Indirect Culling, 64-Bit VisBuffer,
// Hybrid .10d v2 / 3DGS Splat-Raymarch & Reverse-Mode Adjoint Differentiable BRDF
// Standard: STD-ETALON-WESL-SOTA-2026-12-12
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

import etalon::anvil::overrides::{
    ANVIL_HW_PROFILE,
    FIDELITY_TIER,
    ENABLE_SPECTRAL_STOKES_EMF,
    ENABLE_KULISCH_DETERMINISM,
    SANCTUARY_VIS_ONLY_GATE,
    MAX_VOLUMETRIC_STEPS
};
import etalon::std::containers::{
    Emf64WaveAtom,
    GaussianSurfel10D
};
import etalon::std::math::{
    ETALON_PI,
    ETALON_INV_PI,
    safe_normalize3
};
import etalon::std::pbr::{
    d_ggx_isotropic,
    v_smith_ggx_correlated,
    f_schlick_vec3
};
import etalon::std::emf_core::{
    EMF_BAND_ALL_BIOPHYSICAL,
    emf_stratified_hero_wavelengths4,
    emf_enforce_stokes_passivity
};

// 64-byte (4 x vec4) 16-byte-aligned meshlet cluster DAG node descriptor (zero vec3 traps)
struct MeshletClusterDesc {
    bounds_center_radius: vec4<f32>,
    cone_axis_cutoff: vec4<f32>,
    lod_errors_depth: vec4<f32>,
    meshlet_meta: vec4<u32>,
};

// 16-byte WebGPU indirect draw command (DrawIndirectArgs ABI)
struct IndirectDrawCmd {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
};

// 8-byte (vec2<u32>) packed 64-bit visibility buffer payload: (meshlet_id, tri_id)
struct VisBufferPixel64 {
    packed: vec2<u32>,
};

// 64-byte (4 x vec4<f32>) 16-byte-aligned reverse-mode adjoint BRDF gradient output
struct AdjointBrdfParamGrad {
    grad_albedo_loss: vec4<f32>,
    grad_rough_metal_ao_ndl: vec4<f32>,
    pred_rgb_luma: vec4<f32>,
    residual_rgb_grad_norm: vec4<f32>,
};

// 160-byte (10 x vec4) 16-byte-aligned culling and hybrid resolve uniform block
struct VisBufferCullUniforms {
    frustum_planes: array<vec4<f32>, 6>,
    cam_pos_focal_px: vec4<f32>,
    viewport_err_thresh: vec4<f32>,
    counts_flags: vec4<u32>,
    light_dir_intensity: vec4<f32>,
};

// 16-byte atomic indirect dispatch and culling telemetry counters
struct CullDispatchCounters {
    visible_meshlet_count: atomic<u32>,
    culled_frustum_count: atomic<u32>,
    culled_cone_lod_count: atomic<u32>,
    culled_hzb_count: atomic<u32>,
};

// 80-byte (5 x vec4<f32>) 16-byte-aligned differentiable BRDF sample input
struct AdjointBrdfSample {
    normal_roughness: vec4<f32>,
    view_metallic: vec4<f32>,
    light_ao: vec4<f32>,
    albedo_weight: vec4<f32>,
    target_rgb_radiance: vec4<f32>,
};

struct SurfelRayHit {
    rad_alpha: vec4<f32>,
    t_closest: f32,
};

@group(0) @binding(0) var<uniform> u_vis: VisBufferCullUniforms;
@group(0) @binding(1) var<storage, read> meshlet_clusters: array<MeshletClusterDesc>;
@group(0) @binding(2) var<storage, read_write> cull_counters: CullDispatchCounters;
@group(0) @binding(3) var<storage, read_write> visible_meshlet_ids: array<u32>;
@group(0) @binding(4) var<storage, read_write> indirect_draw_cmds: array<IndirectDrawCmd>;

@group(1) @binding(0) var<storage, read> visbuffer_pixels: array<VisBufferPixel64>;
@group(1) @binding(1) var<storage, read> surfels_10d: array<GaussianSurfel10D>;
@group(1) @binding(2) var<storage, read_write> out_emf_wave: array<Emf64WaveAtom>;

@group(2) @binding(0) var<storage, read> brdf_samples: array<AdjointBrdfSample>;
@group(2) @binding(1) var<storage, read_write> brdf_grads_out: array<AdjointBrdfParamGrad>;

// +1-padded workgroup shared-memory tiles eliminating shared bank conflicts
const VIS_TILE_STRIDE: u32 = 9u;
var<workgroup> wg_scan_flags: array<u32, 65>;
var<workgroup> wg_scan_base: u32;

var<workgroup> wg_surfel_pos_r: array<vec4<f32>, 65>;
var<workgroup> wg_surfel_cov: array<vec4<u32>, 65>;
var<workgroup> wg_surfel_spec: array<vec4<u32>, 65>;

var<workgroup> wg_tile_rad4: array<vec4<f32>, 72>;
var<workgroup> wg_tile_depth_pol: array<vec4<f32>, 72>;

var<workgroup> wg_adj_grad_sum: array<vec4<f32>, 65>;

fn vis_pack_pixel64(meshlet_id: u32, tri_id: u32) -> VisBufferPixel64 {
    var px: VisBufferPixel64;
    px.packed = vec2<u32>(meshlet_id, tri_id);
    return px;
}

fn vis_unpack_meshlet_id(px: VisBufferPixel64) -> u32 {
    return px.packed.x;
}

fn vis_unpack_tri_id(px: VisBufferPixel64) -> u32 {
    return px.packed.y;
}

fn vis_effective_lod_error_px(base_tau_px: f32) -> f32 {
    var profile_scale: f32 = 3.5;
    if (ANVIL_HW_PROFILE >= 5u) {
        profile_scale = 0.50;
    } else if (ANVIL_HW_PROFILE == 4u) {
        profile_scale = 0.75;
    } else if (ANVIL_HW_PROFILE == 3u) {
        profile_scale = 1.00;
    } else if (ANVIL_HW_PROFILE == 2u) {
        profile_scale = 1.50;
    } else if (ANVIL_HW_PROFILE == 1u) {
        profile_scale = 2.25;
    }
    let fidelity_scale = select(1.0, 1.35, FIDELITY_TIER <= 1u);
    return max(base_tau_px, 0.25) * profile_scale * fidelity_scale;
}

fn vis_holo_steps_lt32(requested_steps: u32) -> u32 {
    var profile_cap: u32 = 8u;
    if (ANVIL_HW_PROFILE >= 5u) {
        profile_cap = 28u;
    } else if (ANVIL_HW_PROFILE == 4u) {
        profile_cap = 24u;
    } else if (ANVIL_HW_PROFILE == 3u) {
        profile_cap = 20u;
    } else if (ANVIL_HW_PROFILE == 2u) {
        profile_cap = 16u;
    } else if (ANVIL_HW_PROFILE == 1u) {
        profile_cap = 12u;
    }
    let override_cap = min(max(MAX_VOLUMETRIC_STEPS, 1u), 31u);
    let req = select(profile_cap, requested_steps, requested_steps > 0u);
    return clamp(min(req, min(profile_cap, override_cap)), 1u, 31u);
}

fn vis_tile_surfel_budget() -> u32 {
    if (ANVIL_HW_PROFILE >= 5u) {
        return 64u;
    }
    if (ANVIL_HW_PROFILE == 4u) {
        return 48u;
    }
    if (ANVIL_HW_PROFILE == 3u) {
        return 32u;
    }
    if (ANVIL_HW_PROFILE == 2u) {
        return 24u;
    }
    if (ANVIL_HW_PROFILE == 1u) {
        return 16u;
    }
    return 8u;
}

fn vis_holo_harmonics_count() -> u32 {
    if (ANVIL_HW_PROFILE >= 4u) {
        return 4u;
    }
    if (ANVIL_HW_PROFILE >= 2u) {
        return 3u;
    }
    return 2u;
}

fn vis_rotate_inv_quat(q_in: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let q2 = dot(q_in, q_in);
    let q = select(vec4<f32>(1.0, 0.0, 0.0, 0.0), q_in * inverseSqrt(max(q2, 1.0e-10)), q2 > 1.0e-8);
    let qv = q.yzw;
    let t = 2.0 * cross(qv, v);
    return v - q.x * t + cross(qv, t);
}

// Evaluates .10d v2 continuous phase-space wavefield (scale-space harmonics k = 0..K)
fn vis_eval_10d_phase_field(
    p: vec3<f32>,
    lambdas_nm: vec4<f32>,
    time_s: f32,
    harmonics: u32
) -> vec4<f32> {
    let r2 = dot(p, p);
    let mobius_r = sqrt(max(r2, 1.0e-6)) / (1.0 + 0.22 * r2);
    var psi: f32 = 0.0;
    var amp: f32 = 1.0;
    var freq: f32 = 1.65;
    for (var k: u32 = 0u; k < harmonics; k = k + 1u) {
        let phase_k = dot(p, vec3<f32>(1.15, 0.85, -1.05) * freq) + mobius_r * (2.4 + f32(k)) - time_s * (0.7 + 0.35 * f32(k));
        psi += amp * sin(phase_k) * cos(p.y * freq * 0.75 + f32(k));
        freq *= 1.92;
        amp *= 0.52;
    }
    let norm_psi = psi * 0.55;
    let shell_env = exp(-abs(abs(norm_psi) - 0.32) * 5.0) * exp(-r2 * 0.045);
    let wl_norm = clamp((lambdas_nm - vec4<f32>(400.0)) * (1.0 / 320.0), vec4<f32>(0.0), vec4<f32>(1.0));
    let pos_col = vec4<f32>(0.22, 0.68, 1.18, 0.94) + vec4<f32>(0.35, 0.12, -0.18, 0.05) * wl_norm;
    let neg_col = vec4<f32>(1.12, 0.44, 0.24, 0.58) + vec4<f32>(-0.15, 0.22, 0.28, 0.02) * wl_norm;
    let rad4 = select(neg_col, pos_col, norm_psi >= 0.0) * shell_env;
    let density = clamp(shell_env * 0.85, 0.0, 0.42);
    return vec4<f32>(rad4.xyz, density);
}

// Evaluates exact 3DGS anisotropic ray-ellipsoid intersection depth and Gaussian response
fn vis_eval_3dgs_surfel_ray(
    ro: vec3<f32>,
    rd: vec3<f32>,
    pos_r: vec4<f32>,
    cov: vec4<u32>,
    spec: vec4<u32>,
    time_s: f32
) -> SurfelRayHit {
    var miss: SurfelRayHit;
    miss.rad_alpha = vec4<f32>(0.0);
    miss.t_closest = -1.0;

    let q01 = unpack2x16float(cov.x);
    let q23 = unpack2x16float(cov.y);
    let s01 = unpack2x16float(cov.z);
    let s2o = unpack2x16float(cov.w);

    let radius_cap = max(pos_r.w, 1.0e-4);
    let scales = clamp(abs(vec3<f32>(s01.x, s01.y, s2o.x)), vec3<f32>(1.0e-3), vec3<f32>(radius_cap * 4.0 + 1.0));
    let base_opacity = clamp(s2o.y, 0.0, 0.99);
    if (base_opacity <= 1.0e-4) {
        return miss;
    }

    let inv_scales = vec3<f32>(1.0) / scales;
    let q = vec4<f32>(q01.x, q01.y, q23.x, q23.y);
    let o_local = vis_rotate_inv_quat(q, ro - pos_r.xyz) * inv_scales;
    let d_local = vis_rotate_inv_quat(q, rd) * inv_scales;

    let dd = max(dot(d_local, d_local), 1.0e-6);
    let t_closest = -dot(o_local, d_local) / dd;
    if (t_closest <= 0.02) {
        return miss;
    }

    let miss_local = o_local + d_local * t_closest;
    let mahalanobis2 = dot(miss_local, miss_local);
    let alpha = select(0.0, base_opacity * exp(-0.5 * min(mahalanobis2, 24.0)), mahalanobis2 <= 9.0);

    let spec01 = unpack2x16float(spec.x);
    let spec23 = unpack2x16float(spec.y);
    let sh_meta = unpack2x16float(spec.z);
    let view_mod = clamp(1.0 + 0.18 * (sh_meta.x * rd.x + sh_meta.y * rd.y) + 0.04 * sin(time_s + sh_meta.y), 0.35, 1.85);
    let rad_rgb = max(vec3<f32>(spec01.x, spec01.y, spec23.x), vec3<f32>(0.0)) * view_mod;
    let sanctuary_redacted = ((spec.w & 1u) != 0u) && SANCTUARY_VIS_ONLY_GATE;
    let safe_rgb = select(rad_rgb, vec3<f32>(0.045, 0.045, 0.045), sanctuary_redacted);

    var hit: SurfelRayHit;
    hit.rad_alpha = vec4<f32>(safe_rgb * alpha, alpha);
    hit.t_closest = t_closest;
    return hit;
}

// Kernel 1: GPU-Driven Meshlet Cluster-DAG Frustum + Normal-Cone + HZB + Indirect Compaction
@compute @workgroup_size(64, 1, 1)
fn cs_meshlet_hiz_cull_indirect(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let cluster_len = arrayLength(&meshlet_clusters);
    let out_vis_len = arrayLength(&visible_meshlet_ids);
    let out_cmd_len = arrayLength(&indirect_draw_cmds);
    if (cluster_len == 0u || out_vis_len == 0u || out_cmd_len == 0u) {
        return;
    }

    let requested_count = select(cluster_len, u_vis.counts_flags.x, u_vis.counts_flags.x > 0u);
    let cluster_count = min(requested_count, cluster_len);
    let is_valid = gid.x < cluster_count;
    let safe_idx = min(gid.x, cluster_len - 1u);
    let cluster = meshlet_clusters[safe_idx];

    let center = cluster.bounds_center_radius.xyz;
    let radius = max(cluster.bounds_center_radius.w, 1.0e-5);
    let cam_pos = u_vis.cam_pos_focal_px.xyz;
    let focal_px = max(u_vis.cam_pos_focal_px.w, 1.0);

    // 1. 6-Plane Frustum Culling
    var in_frustum = is_valid;
    for (var p: u32 = 0u; p < 6u; p = p + 1u) {
        let plane = u_vis.frustum_planes[p];
        if (dot(plane.xyz, center) + plane.w < -radius) {
            in_frustum = false;
        }
    }

    // 2. Normal-Cone Backface Culling
    let to_eye = cam_pos - center;
    let view_dir = safe_normalize3(to_eye, vec3<f32>(0.0, 0.0, 1.0));
    let cone_axis = safe_normalize3(cluster.cone_axis_cutoff.xyz, view_dir);
    let cone_cutoff = cluster.cone_axis_cutoff.w;
    let cone_front = (cone_cutoff <= -1.0) || (dot(view_dir, cone_axis) >= cone_cutoff);

    // 3. Projected Screen-Error Cluster-DAG Monotonic Cut (eps_parent >= eps_child)
    let min_dist = max(length(to_eye) - radius, 1.0e-3);
    let proj_scale = focal_px / min_dist;
    let err_child_world = max(cluster.lod_errors_depth.x, 0.0);
    let err_parent_world = max(cluster.lod_errors_depth.y, err_child_world);
    let eps_child = err_child_world * proj_scale;
    let eps_parent = err_parent_world * proj_scale;
    let tau_eff = vis_effective_lod_error_px(u_vis.viewport_err_thresh.z);
    let on_lod_cut = (eps_parent >= eps_child) && (eps_child <= tau_eff) && (tau_eff < eps_parent);

    // 4. Two-Phase Hi-Z / HZB Occlusion Check
    let hzb_enabled = ((u_vis.counts_flags.w & 1u) != 0u) && (ANVIL_HW_PROFILE >= 1u);
    let passes_hzb = (!hzb_enabled) || (cluster.lod_errors_depth.z <= cluster.lod_errors_depth.w + 1.0e-4);

    let is_vis = is_valid && in_frustum && cone_front && on_lod_cut && passes_hzb;

    if (is_valid && !in_frustum) {
        atomicAdd(&cull_counters.culled_frustum_count, 1u);
    } else if (is_valid && !(cone_front && on_lod_cut)) {
        atomicAdd(&cull_counters.culled_cone_lod_count, 1u);
    } else if (is_valid && !passes_hzb) {
        atomicAdd(&cull_counters.culled_hzb_count, 1u);
    }

    // 5. Cooperative +1-Padded Workgroup Prefix Compaction & Indirect Draw Emission
    let self_flag = select(0u, 1u, is_vis);
    wg_scan_flags[lid.x] = self_flag;
    if (lid.x == 0u) {
        wg_scan_flags[64u] = 0u;
    }
    workgroupBarrier();

    for (var stride: u32 = 1u; stride < 64u; stride = stride << 1u) {
        var add_val: u32 = 0u;
        if (lid.x >= stride) {
            add_val = wg_scan_flags[lid.x - stride];
        }
        workgroupBarrier();
        wg_scan_flags[lid.x] = wg_scan_flags[lid.x] + add_val;
        workgroupBarrier();
    }

    let local_offset = wg_scan_flags[lid.x] - self_flag;
    if (lid.x == 0u) {
        let wg_total = wg_scan_flags[63u];
        if (wg_total > 0u) {
            wg_scan_base = atomicAdd(&cull_counters.visible_meshlet_count, wg_total);
        } else {
            wg_scan_base = 0u;
        }
    }
    workgroupBarrier();

    if (is_vis) {
        let out_slot = wg_scan_base + local_offset;
        if (out_slot < out_vis_len) {
            visible_meshlet_ids[out_slot] = cluster.meshlet_meta.x;
        }
        if (out_slot < out_cmd_len) {
            var cmd: IndirectDrawCmd;
            cmd.vertex_count = cluster.meshlet_meta.y;
            cmd.instance_count = 1u;
            cmd.first_vertex = cluster.meshlet_meta.z;
            cmd.first_instance = cluster.meshlet_meta.x;
            indirect_draw_cmds[out_slot] = cmd;
        }
    }
}

// Kernel 2: 64-Bit Visibility Buffer + 3DGS Elliptical Splats + <32-Step .10d v2 Hybrid Resolve
@compute @workgroup_size(8, 8, 1)
fn cs_visbuffer_hybrid_10d_3dgs_resolve(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let out_len = arrayLength(&out_emf_wave);
    if (out_len == 0u) {
        return;
    }

    let w = max(u32(round(max(u_vis.viewport_err_thresh.x, 1.0))), 1u);
    let h = max(u32(round(max(u_vis.viewport_err_thresh.y, 1.0))), 1u);
    let px = min(gid.x, w - 1u);
    let py = min(gid.y, h - 1u);
    let pixel_idx = py * w + px;
    let is_pixel_ok = (gid.x < w) && (gid.y < h) && (pixel_idx < out_len);

    let pixel_xy = vec2<f32>(f32(px) + 0.5, f32(py) + 0.5);
    let res = vec2<f32>(f32(w), f32(h));
    let aspect = res.x / res.y;
    let screen_uv = pixel_xy / res;
    let ndc = vec2<f32>((screen_uv.x * 2.0 - 1.0) * aspect, 1.0 - screen_uv.y * 2.0);
    let ro = u_vis.cam_pos_focal_px.xyz;
    let fwd = safe_normalize3(-ro, vec3<f32>(0.0, 0.0, -1.0));
    let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(fwd.y) > 0.999);
    let right = safe_normalize3(cross(fwd, up_ref), vec3<f32>(1.0, 0.0, 0.0));
    let cam_up = cross(right, fwd);
    let focal_norm = max(u_vis.cam_pos_focal_px.w / max(res.y * 0.5, 1.0), 0.75);
    let rd = safe_normalize3(fwd * focal_norm + right * ndc.x + cam_up * ndc.y, fwd);

    let time_s = u_vis.viewport_err_thresh.w;
    let lambdas_nm = emf_stratified_hero_wavelengths4(0u, pixel_xy, time_s * 60.0, 0.0);

    // 1. Unpack 64-bit Visibility Buffer (meshlet_id, tri_id)
    let vis_len = arrayLength(&visbuffer_pixels);
    var vis_px = vis_pack_pixel64(0xFFFFFFFFu, 0u);
    if (vis_len > 0u) {
        vis_px = visbuffer_pixels[min(pixel_idx, vis_len - 1u)];
    }
    let meshlet_id = vis_unpack_meshlet_id(vis_px);
    let tri_id = vis_unpack_tri_id(vis_px);
    let cluster_len = arrayLength(&meshlet_clusters);
    let has_mesh_hit = (meshlet_id != 0xFFFFFFFFu) && (cluster_len > 0u);

    var z_vis: f32 = 48.0;
    var vis_rad4 = vec4<f32>(0.0);
    var vis_quv = vec3<f32>(0.0);

    if (has_mesh_hit) {
        let hit_cluster = meshlet_clusters[min(meshlet_id, cluster_len - 1u)];
        let c_pos = hit_cluster.bounds_center_radius.xyz;
        let c_rad = max(hit_cluster.bounds_center_radius.w, 1.0e-3);
        let z_center = max(dot(c_pos - ro, fwd), 0.15);
        z_vis = clamp(z_center + (f32(tri_id & 31u) * (1.0 / 31.0) - 0.5) * c_rad * 0.35, 0.05, 500.0);

        let n_base = safe_normalize3(hit_cluster.cone_axis_cutoff.xyz, vec3<f32>(0.0, 1.0, 0.0));
        let tri_angle = f32(tri_id & 1023u) * 2.3999632;
        let n_surf = safe_normalize3(n_base + right * (0.14 * cos(tri_angle)) + cam_up * (0.14 * sin(tri_angle)), n_base);
        let l_dir = safe_normalize3(u_vis.light_dir_intensity.xyz, vec3<f32>(0.45, 0.78, 0.42));
        let h_dir = safe_normalize3(l_dir - rd, n_surf);
        let n_dot_l = max(dot(n_surf, l_dir), 0.0);
        let n_dot_v = max(dot(n_surf, -rd), 1.0e-4);
        let n_dot_h = clamp(dot(n_surf, h_dir), 0.0, 1.0);
        let l_dot_h = clamp(dot(l_dir, h_dir), 0.0, 1.0);

        let mat_id = (hit_cluster.meshlet_meta.w >> 1u) & 255u;
        let rough = clamp(0.18 + 0.07 * f32(mat_id & 7u), 0.06, 0.88);
        let alpha = rough * rough;
        let d_term = d_ggx_isotropic(n_dot_h, alpha);
        let v_term = v_smith_ggx_correlated(n_dot_v, max(n_dot_l, 1.0e-4), alpha);
        let f_term = f_schlick_vec3(l_dot_h, vec3<f32>(0.04));

        let phase_m = f32(mat_id) * 0.61803399;
        let albedo4 = clamp(vec4<f32>(0.35) + 0.25 * cos(phase_m + vec4<f32>(0.0, 1.2, 2.4, 3.6)), vec4<f32>(0.06), vec4<f32>(0.92));
        let light_rad = max(u_vis.light_dir_intensity.w, 1.0);
        let spec_s = d_term * v_term * f_term.x;
        let diff4 = (1.0 - f_term.x) * albedo4 * ETALON_INV_PI;
        vis_rad4 = (diff4 + vec4<f32>(spec_s)) * (n_dot_l * light_rad);
        vis_quv = vec3<f32>(cos(2.0 * tri_angle), sin(2.0 * tri_angle), 0.0) * (spec_s * n_dot_l * 0.45);
    }

    // 2. Cooperative +1-Padded Shared-Memory Load of GaussianSurfel10D Surfels
    let flat_lid = lid.y * 8u + lid.x;
    let surfel_len = arrayLength(&surfels_10d);
    let requested_surfels = select(surfel_len, min(u_vis.counts_flags.y, surfel_len), u_vis.counts_flags.y > 0u);
    let tile_surfel_count = min(requested_surfels, vis_tile_surfel_budget());

    if (surfel_len > 0u && flat_lid < tile_surfel_count) {
        let s_rec = surfels_10d[flat_lid];
        wg_surfel_pos_r[flat_lid] = s_rec.pos_radius;
        wg_surfel_cov[flat_lid] = s_rec.cov_rot_scale;
        wg_surfel_spec[flat_lid] = s_rec.spectral_epistemic;
    } else {
        wg_surfel_pos_r[flat_lid] = vec4<f32>(0.0);
        wg_surfel_cov[flat_lid] = vec4<u32>(0u);
        wg_surfel_spec[flat_lid] = vec4<u32>(0u);
    }
    if (flat_lid == 0u) {
        wg_surfel_pos_r[64u] = wg_surfel_pos_r[0u];
        wg_surfel_cov[64u] = wg_surfel_cov[0u];
        wg_surfel_spec[64u] = wg_surfel_spec[0u];
    }
    workgroupBarrier();

    // 3. Depth-Ordered Hybrid <32-Step .10d v2 Holographic March + 3DGS Elliptical Compositing
    let holo_steps = vis_holo_steps_lt32(u_vis.counts_flags.z);
    let harmonics = vis_holo_harmonics_count();
    let t_near: f32 = 0.05;
    let t_max = max(z_vis, t_near + 0.05);
    let dt_slab = (t_max - t_near) / f32(holo_steps);

    var accum_rad4 = vec4<f32>(0.0);
    var accum_quv = vec3<f32>(0.0);
    var transmittance: f32 = 1.0;

    for (var step_s: u32 = 0u; step_s < holo_steps; step_s = step_s + 1u) {
        let t_a = t_near + f32(step_s) * dt_slab;
        let t_b = t_a + dt_slab;
        let t_mid = 0.5 * (t_a + t_b);
        let t_lo = select(0.02, t_a, step_s > 0u);

        var pre_rad4 = vec4<f32>(0.0);
        var pre_trans: f32 = 1.0;
        var post_rad4 = vec4<f32>(0.0);
        var post_trans: f32 = 1.0;

        for (var k: u32 = 0u; k < tile_surfel_count; k = k + 1u) {
            let hit = vis_eval_3dgs_surfel_ray(ro, rd, wg_surfel_pos_r[k], wg_surfel_cov[k], wg_surfel_spec[k], time_s);
            let t_hit = hit.t_closest;
            let eff_a = hit.rad_alpha.w;
            if ((t_hit >= t_lo) && (t_hit < t_b) && (t_hit <= z_vis) && (eff_a > 1.0e-4)) {
                let splat_rad4 = vec4<f32>(hit.rad_alpha.xyz, dot(hit.rad_alpha.xyz, vec3<f32>(0.333333)));
                if (t_hit < t_mid) {
                    pre_rad4 += pre_trans * splat_rad4;
                    pre_trans *= (1.0 - eff_a);
                } else {
                    post_rad4 += post_trans * splat_rad4;
                    post_trans *= (1.0 - eff_a);
                }
            }
        }

        accum_rad4 += transmittance * pre_rad4;
        transmittance *= pre_trans;

        // .10d v2 Holographic phase-space sample at t_mid
        let p_ray = ro + rd * t_mid;
        let holo = vis_eval_10d_phase_field(p_ray, lambdas_nm, time_s, harmonics);
        let holo_alpha = clamp(holo.w * dt_slab * 0.24, 0.0, 0.28);
        let holo_rad4 = vec4<f32>(holo.xyz, dot(holo.xyz, vec3<f32>(0.333333)));
        accum_rad4 += transmittance * holo_alpha * holo_rad4;
        accum_quv += transmittance * holo_alpha * vec3<f32>(0.18 * cos(t_mid), 0.18 * sin(t_mid), 0.08) * dot(holo_rad4, vec4<f32>(0.25));
        transmittance *= (1.0 - holo_alpha);

        accum_rad4 += transmittance * post_rad4;
        transmittance *= post_trans;
    }

    // 4. Composite Opaque Visibility Buffer Surface or Background Radiance
    let sky_grad = clamp(rd.y * 0.5 + 0.5, 0.0, 1.0);
    let sky_rad4 = mix(vec4<f32>(0.015, 0.022, 0.036, 0.02), vec4<f32>(0.09, 0.16, 0.28, 0.12), sky_grad);
    let tail_rad4 = select(sky_rad4, vis_rad4, has_mesh_hit);
    let tail_quv = select(vec3<f32>(0.0), vis_quv, has_mesh_hit);
    accum_rad4 += transmittance * tail_rad4;
    accum_quv += transmittance * tail_quv;

    // 5. +1-Padded 8x8 Workgroup Tile Depth-Aware Resolve (stride = 9u -> 72 entries)
    let tile_idx = lid.y * VIS_TILE_STRIDE + lid.x;
    wg_tile_rad4[tile_idx] = accum_rad4;
    wg_tile_depth_pol[tile_idx] = vec4<f32>(accum_quv, z_vis);
    workgroupBarrier();

    var final_rad4 = accum_rad4;
    var final_quv = accum_quv;
    if (ANVIL_HW_PROFILE >= 3u) {
        let lx0 = select(0u, lid.x - 1u, lid.x > 0u);
        let lx1 = min(lid.x + 1u, 7u);
        let ly0 = select(0u, lid.y - 1u, lid.y > 0u);
        let ly1 = min(lid.y + 1u, 7u);

        let idx_l = lid.y * VIS_TILE_STRIDE + lx0;
        let idx_r = lid.y * VIS_TILE_STRIDE + lx1;
        let idx_d = ly0 * VIS_TILE_STRIDE + lid.x;
        let idx_u = ly1 * VIS_TILE_STRIDE + lid.x;

        let wl = exp(-abs(z_vis - wg_tile_depth_pol[idx_l].w) * 3.5);
        let wr = exp(-abs(z_vis - wg_tile_depth_pol[idx_r].w) * 3.5);
        let wd = exp(-abs(z_vis - wg_tile_depth_pol[idx_d].w) * 3.5);
        let wu = exp(-abs(z_vis - wg_tile_depth_pol[idx_u].w) * 3.5);
        let w_nbr = wl + wr + wd + wu;
        let w_self: f32 = 4.0;
        let inv_w = 1.0 / max(w_self + w_nbr, 1.0e-5);

        final_rad4 = (accum_rad4 * w_self
            + wg_tile_rad4[idx_l] * wl
            + wg_tile_rad4[idx_r] * wr
            + wg_tile_rad4[idx_d] * wd
            + wg_tile_rad4[idx_u] * wu) * inv_w;
        final_quv = (accum_quv * w_self
            + wg_tile_depth_pol[idx_l].xyz * wl
            + wg_tile_depth_pol[idx_r].xyz * wr
            + wg_tile_depth_pol[idx_d].xyz * wd
            + wg_tile_depth_pol[idx_u].xyz * wu) * inv_w;
    }

    let i_mean = max(dot(final_rad4, vec4<f32>(0.25)), 1.0e-6);
    let safe_quv = emf_enforce_stokes_passivity(i_mean, final_quv);
    let emit_stokes = ENABLE_SPECTRAL_STOKES_EMF || (ANVIL_HW_PROFILE >= 4u);
    let stokes_out = select(vec3<f32>(safe_quv.xy, 0.0), safe_quv, emit_stokes);

    if (is_pixel_ok) {
        var atom: Emf64WaveAtom;
        atom.stokes_i = max(final_rad4, vec4<f32>(0.0));
        atom.stokes_q = vec4<f32>(stokes_out.x);
        atom.stokes_u = vec4<f32>(stokes_out.y);
        atom.log_lambda_stokes_v = vec4<f32>(
            log(max(lambdas_nm.x, 1.0)),
            0.145,
            f32(EMF_BAND_ALL_BIOPHYSICAL),
            stokes_out.z
        );
        out_emf_wave[pixel_idx] = atom;
    }
}

// Analytical Forward + Reverse-Mode Adjoint Tape for Cook-Torrance GGX + Lambert Diffuse
fn adjoint_reverse_autodiff_brdf_core(s: AdjointBrdfSample) -> AdjointBrdfParamGrad {
    let n = safe_normalize3(s.normal_roughness.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let v = safe_normalize3(s.view_metallic.xyz, vec3<f32>(0.0, 0.0, 1.0));
    let l = safe_normalize3(s.light_ao.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let h = safe_normalize3(v + l, n);

    let roughness = s.normal_roughness.w;
    let metallic = s.view_metallic.w;
    let ao = s.light_ao.w;
    let albedo = s.albedo_weight.xyz;
    let sample_weight = s.albedo_weight.w;
    let target_rgb = s.target_rgb_radiance.xyz;
    let light_radiance = s.target_rgb_radiance.w;

    let n_dot_v = max(dot(n, v), 1.0e-4);
    let n_dot_l = max(dot(n, l), 0.0);
    let n_dot_l_safe = max(n_dot_l, 1.0e-4);
    let n_dot_h = clamp(dot(n, h), 0.0, 1.0);
    let l_dot_h = clamp(dot(l, h), 0.0, 1.0);

    // Parameter clamping with exact piecewise derivatives
    let r_clamped = clamp(roughness, 0.045, 1.0);
    let dr_drough = select(0.0, 1.0, (roughness > 0.045) && (roughness < 1.0));
    let alpha = r_clamped * r_clamped;
    let a2_raw = alpha * alpha;
    let a2 = max(a2_raw, 1.0e-4);
    let da2_dalpha = select(0.0, 2.0 * alpha, a2_raw > 1.0e-4);

    let metal_clamped = clamp(metallic, 0.0, 1.0);
    let dmetal_dinput = select(0.0, 1.0, (metallic > 0.0) && (metallic < 1.0));

    // Schlick Fresnel
    let m = clamp(1.0 - l_dot_h, 0.0, 1.0);
    let m2 = m * m;
    let m5 = m2 * m2 * m;
    let one_minus_m5 = 1.0 - m5;
    let f0 = mix(vec3<f32>(0.04), albedo, metal_clamped);
    let f = f0 + (vec3<f32>(1.0) - f0) * m5;

    // GGX Normal Distribution
    let nh2 = n_dot_h * n_dot_h;
    let f_ggx = fma(nh2, a2 - 1.0, 1.0);
    let denom_d_raw = ETALON_PI * f_ggx * f_ggx;
    let denom_d = max(denom_d_raw, 1.0e-7);
    let d = a2 / denom_d;

    // Smith-GGX Correlated Visibility
    let one_minus_nv2 = 1.0 - n_dot_v * n_dot_v;
    let one_minus_nl2 = 1.0 - n_dot_l_safe * n_dot_l_safe;
    let rad_v = fma(n_dot_v * (1.0 - a2), n_dot_v, a2);
    let rad_l = fma(n_dot_l_safe * (1.0 - a2), n_dot_l_safe, a2);
    let sqrt_v = sqrt(max(rad_v, 1.0e-12));
    let sqrt_l = sqrt(max(rad_l, 1.0e-12));
    let denom_vis_raw = n_dot_l_safe * sqrt_v + n_dot_v * sqrt_l;
    let denom_vis = max(denom_vis_raw, 1.0e-5);
    let vis = 0.5 / denom_vis;

    // Multi-scattering energy compensation
    let ec_raw = 1.0 - 0.28 * alpha;
    let ec_denom = max(ec_raw, 0.35);
    let ec_factor = (1.0 / ec_denom) - 1.0;
    let energy_comp = vec3<f32>(1.0) + f0 * ec_factor;

    // Forward Cook-Torrance GGX + Lambert Diffuse Radiance
    let dv = d * vis;
    let spec_base = f * energy_comp;
    let specular = spec_base * dv;
    let one_minus_metal = 1.0 - metal_clamped;
    let ao_factor = mix(0.65, 1.0, ao);
    let diff_scale = ETALON_INV_PI * ao_factor;
    let kd = (vec3<f32>(1.0) - f) * one_minus_metal;
    let diffuse = kd * albedo * diff_scale;

    let nl_rad = n_dot_l * light_radiance;
    let pred_rgb = (diffuse + specular) * nl_rad;

    // Loss L = 0.5 * weight * ||pred - target||^2
    let err_rgb = pred_rgb - target_rgb;
    let loss = 0.5 * sample_weight * dot(err_rgb, err_rgb);

    // Reverse-mode adjoint backpropagation
    let bar_brdf = err_rgb * (sample_weight * nl_rad);

    // Diffuse adjoints
    let bar_albedo_diff = bar_brdf * (kd * diff_scale);
    let bar_one_minus_metal = dot(bar_brdf, (vec3<f32>(1.0) - f) * albedo) * diff_scale;
    let bar_f_diff = -bar_brdf * (one_minus_metal * albedo * diff_scale);
    let grad_ao = dot(bar_brdf, kd * albedo) * (ETALON_INV_PI * 0.35);

    // Specular adjoints
    let bar_dv = dot(bar_brdf, spec_base);
    let bar_f_spec = bar_brdf * (dv * energy_comp);
    let bar_energy_comp = bar_brdf * (dv * f);

    // Energy compensation adjoints
    let bar_f0_ec = bar_energy_comp * ec_factor;
    let bar_ec_factor = dot(bar_energy_comp, f0);
    let dec_dalpha = select(0.0, 0.28 / (ec_denom * ec_denom), ec_raw > 0.35);
    let bar_alpha_ec = bar_ec_factor * dec_dalpha;

    // Fresnel F & F0 adjoints
    let bar_f = bar_f_diff + bar_f_spec;
    let bar_f0 = bar_f * one_minus_m5 + bar_f0_ec;
    let grad_albedo = bar_albedo_diff + bar_f0 * metal_clamped;
    let bar_metal_f0 = dot(bar_f0, albedo - vec3<f32>(0.04));
    let grad_metallic = (bar_metal_f0 - bar_one_minus_metal) * dmetal_dinput;

    // GGX D & Smith-GGX V adjoints w.r.t. a2
    let bar_d = bar_dv * vis;
    let bar_vis = bar_dv * d;

    let dd_da2_unclamped = (1.0 - (2.0 * a2 * nh2) / f_ggx) / denom_d;
    let dd_da2 = select(1.0 / denom_d, dd_da2_unclamped, denom_d_raw > 1.0e-7);

    let dsqrt_v_da2 = select(0.0, 0.5 * one_minus_nv2 / sqrt_v, rad_v > 1.0e-12);
    let dsqrt_l_da2 = select(0.0, 0.5 * one_minus_nl2 / sqrt_l, rad_l > 1.0e-12);
    let ddenom_vis_da2 = n_dot_l_safe * dsqrt_v_da2 + n_dot_v * dsqrt_l_da2;
    let dvis_da2 = select(0.0, -0.5 * ddenom_vis_da2 / (denom_vis * denom_vis), denom_vis_raw > 1.0e-5);

    let bar_a2 = bar_d * dd_da2 + bar_vis * dvis_da2;
    let bar_alpha = bar_a2 * da2_dalpha + bar_alpha_ec;
    let grad_roughness = bar_alpha * (2.0 * r_clamped) * dr_drough;

    let pred_luma = dot(pred_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let grad_norm = length(vec3<f32>(length(grad_albedo), grad_roughness, grad_metallic));

    var res: AdjointBrdfParamGrad;
    res.grad_albedo_loss = vec4<f32>(grad_albedo, loss);
    res.grad_rough_metal_ao_ndl = vec4<f32>(grad_roughness, grad_metallic, grad_ao, n_dot_l);
    res.pred_rgb_luma = vec4<f32>(pred_rgb, pred_luma);
    res.residual_rgb_grad_norm = vec4<f32>(err_rgb, grad_norm);
    return res;
}

// Kernel 3: Reverse-Mode Differentiable BRDF Adjoint Driver
@compute @workgroup_size(64, 1, 1)
fn cs_adjoint_reverse_autodiff_brdf(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let sample_len = arrayLength(&brdf_samples);
    let out_len = arrayLength(&brdf_grads_out);
    if (sample_len == 0u || out_len == 0u) {
        return;
    }

    let is_valid = (gid.x < sample_len) && (gid.x < out_len);
    let safe_idx = min(gid.x, sample_len - 1u);
    let s = brdf_samples[safe_idx];
    var grad = adjoint_reverse_autodiff_brdf_core(s);

    // +1-padded cooperative workgroup Kahan-Neumaier loss & gradient-norm reduction
    wg_adj_grad_sum[lid.x] = select(vec4<f32>(0.0), vec4<f32>(grad.grad_albedo_loss.xyz, grad.residual_rgb_grad_norm.w), is_valid);
    if (lid.x == 0u) {
        wg_adj_grad_sum[64u] = vec4<f32>(0.0);
    }
    workgroupBarrier();

    if (ANVIL_HW_PROFILE >= 4u || ENABLE_KULISCH_DETERMINISM) {
        if (lid.x == 0u) {
            var sum_v = vec4<f32>(0.0);
            var comp_v = vec4<f32>(0.0);
            for (var k_i: u32 = 0u; k_i < 64u; k_i = k_i + 1u) {
                let x = wg_adj_grad_sum[k_i];
                let t = sum_v + x;
                comp_v = comp_v + select((x - t) + sum_v, (sum_v - t) + x, abs(sum_v) >= abs(x));
                sum_v = t;
            }
            wg_adj_grad_sum[64u] = sum_v + comp_v;
        }
        workgroupBarrier();
        if (is_valid && lid.x == 0u) {
            grad.residual_rgb_grad_norm.w = wg_adj_grad_sum[64u].w;
        }
    }

    if (is_valid) {
        brdf_grads_out[gid.x] = grad;
    }
}
