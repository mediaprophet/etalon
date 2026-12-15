// Reference Forged Kernel: FLO-11 (Hierarchical Vogel Wind Sway) + FLO-13 (Turgor Wilt) + FLO-20 (PROSPECT-D Spectral Foliar BSDF)
// Standard: STD-ETALON-WESL-SOTA-2026-12-12
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

import etalon::anvil::overrides::{
    ANVIL_HW_PROFILE,
    RENDER_LENS_MODE,
    SANCTUARY_VIS_ONLY_GATE,
    COLOR_OUTPUT_ENCODING
};
import etalon::std::containers::{PgaMotor3D};
import etalon::std::math::{
    ETALON_INV_PI,
    safe_normalize3,
    pga_apply_rotor_translation,
    fullscreen_triangle_ndc,
    fullscreen_triangle_uv
};
import etalon::std::noise::{fbm2d, worley2d_f1f2};
import etalon::std::color::{grade_oklab_perceptual, master_display_output};
import etalon::std::pbr::{d_ggx_isotropic, v_smith_ggx_correlated, d_charlie_sheen};
import etalon::std::sdf_aa::{aa_sdf_coverage, aa_sdf_stroke, aa_isoline_rings};
import etalon::std::emf_observer::{emf_collapse_tristimulus_rgba16f};

override ENABLE_SIF_FLUORESCENCE: bool = true;

// 80-byte 16-byte-aligned botanical instance state (zero unpadded vec3 traps)
struct FloraInstanceState {
    world_motor: PgaMotor3D,
    pigments_packed: vec4<f32>,
    physiology_packed: vec4<f32>,
    wind_hierarchy_packed: vec4<f32>,
};

// 96-byte 16-byte-aligned uniform block (zero unpadded vec3 traps)
struct FoliarOpticsUniforms {
    wind_field_gust: vec4<f32>,
    sun_dir_irradiance: vec4<f32>,
    cam_pos_exposure: vec4<f32>,
    resolution_frame: vec4<f32>,
    optics_params: vec4<f32>,
    flags_tonemap_lens: vec4<u32>,
};

struct Flo20VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@group(0) @binding(0) var<uniform> foliar_optics: FoliarOpticsUniforms;
@group(0) @binding(1) var<storage, read> flora_instances: array<FloraInstanceState>;
@group(0) @binding(2) var<storage, read_write> flo_deformed_out: array<vec4<f32>>;

// +1-padded workgroup shared-memory tile (64 + 1 = 65) for coherent canopy eddy momentum
var<workgroup> flo11_tile_disp: array<vec4<f32>, 65>;

// FLO-11 + FLO-13: 4-Order Hierarchical Vogel Wind Reconfiguration & Hydraulic Turgor Wilt Curl
fn evaluate_foliar_wind_and_turgor(
    local_pos: vec3<f32>,
    branch_coords: vec3<f32>,
    inst: FloraInstanceState
) -> vec3<f32> {
    let u_vec = foliar_optics.wind_field_gust.xyz;
    let u_speed = length(u_vec);
    let u_dir = safe_normalize3(u_vec, vec3<f32>(1.0, 0.0, 0.0));
    let u_perp = safe_normalize3(cross(vec3<f32>(0.0, 0.0, 1.0), u_dir), vec3<f32>(0.0, 1.0, 0.0));
    let t = foliar_optics.wind_field_gust.w;

    // Vogel aerodynamic drag streamlining exponent B in [-1.2, 0.0] reduces effective pressure at gale speeds
    let vogel_b = clamp(inst.wind_hierarchy_packed.w, -1.2, 0.0);
    let eff_pressure = pow(max(u_speed, 0.01), 2.0 + vogel_b) * clamp(u_speed * 20.0, 0.0, 1.0);

    // Order 1 (All profiles H0..H5): Trunk cantilever deflection with arc-length vertical conservation
    let h = clamp(branch_coords.x, 0.0, 2.0);
    let trunk_stiff = max(inst.wind_hierarchy_packed.x, 1.0);
    let phase0 = inst.wind_hierarchy_packed.y;
    let trunk_bend = (eff_pressure / trunk_stiff) * (h * h) * (1.0 + 0.18 * sin(t * 1.3 + phase0));
    var p = local_pos + u_dir * trunk_bend;
    p.z = p.z - 0.5 * (trunk_bend * trunk_bend) / max(h * 10.0, 0.5);

    let twig_flex = clamp(inst.wind_hierarchy_packed.z, 0.0, 2.5);
    let radial_b = clamp(branch_coords.y, 0.0, 2.0);
    let edge_d = clamp(branch_coords.z, -1.0, 1.0);

    // Order 2 (H1..H5): Primary bough modal sway
    if (ANVIL_HW_PROFILE >= 1u) {
        let bough_sway = sin(t * 2.7 + phase0 + radial_b * 1.9) * (0.065 * u_speed / max(trunk_stiff * 0.5, 1.0));
        p += u_dir * (bough_sway * radial_b);
    }

    // Order 3 (H2..H5): Secondary twig vortex-shedding oscillation
    if (ANVIL_HW_PROFILE >= 2u) {
        let twig_wave = sin(t * 6.5 + dot(local_pos, vec3<f32>(2.1, 1.7, 1.3)) + phase0);
        p += u_dir * (twig_wave * 0.045 * u_speed * twig_flex);
    }

    // Order 4 (H3..H5): High-frequency petiole torsional flutter + lamina tip twist (coupled eddies on H4/H5)
    if (ANVIL_HW_PROFILE >= 3u) {
        let flutter = cos(t * 17.0 + radial_b * 11.0 + phase0 * 2.3999632) * edge_d;
        let eddy_gain = select(1.0, 1.0 + 0.25 * sin(t * 23.0 + local_pos.x * 5.0), ANVIL_HW_PROFILE >= 4u);
        p.z += flutter * 0.012 * min(u_speed, 12.0) * twig_flex * eddy_gain;
        p += u_perp * (flutter * 0.008 * min(u_speed, 12.0) * twig_flex);
    }

    // Hydraulic Turgor Wilt & Involute Leaf Curl (FLO-13): droops & curls lamina when turgor drops
    let wilt_deficit = clamp(1.0 - inst.physiology_packed.z, 0.0, 1.0);
    p.z -= wilt_deficit * (radial_b * radial_b * 0.22 + edge_d * edge_d * 0.08);
    p.x -= wilt_deficit * sign(edge_d) * (edge_d * edge_d) * 0.065;
    return p;
}

// Applies Cl(3,0,1) Projective Geometric Algebra rotor + translation to deformed foliar coordinates
fn apply_flora_world_motor(local_deformed: vec3<f32>, inst: FloraInstanceState) -> vec3<f32> {
    let r2 = dot(inst.world_motor.rotor, inst.world_motor.rotor);
    let q_unit = select(
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        inst.world_motor.rotor * inverseSqrt(max(r2, 1.0e-10)),
        r2 > 1.0e-10
    );
    return pga_apply_rotor_translation(q_unit, inst.world_motor.translator.xyz, local_deformed);
}

// SGGX microflake cross-section + Charlie sheen velvet rim for trichomes & glaucous eucalypt waxes
fn eval_sggx_velvet_rim(n_dot_v: f32, n_dot_l: f32, n_dot_h: f32, sigma_velvet: f32) -> f32 {
    let sig = clamp(sigma_velvet, 0.08, 0.95);
    let sig2 = sig * sig;
    let proj_v = sqrt(fma(1.0 - sig2, n_dot_v * n_dot_v, sig2));
    let proj_l = sqrt(fma(1.0 - sig2, n_dot_l * n_dot_l, sig2));
    let charlie = d_charlie_sheen(n_dot_h, sig);
    let grazing_velvet = pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 2.4) * 0.42;
    let sggx_vis = 0.25 / max(proj_v + proj_l, 1.0e-3);
    return charlie * sggx_vis * 0.35 + grazing_velvet * sig;
}

// FLO-20: Biophysical PROSPECT-D Dual-Sided Reflectance, Transmittance, SGGX Velvet & 685/740nm SIF
fn shade_prospect_foliar_bsdf(
    n_adaxial: vec3<f32>,
    v_dir: vec3<f32>,
    l_dir: vec3<f32>,
    is_front_face: bool,
    vein_thickness: f32,
    inst: FloraInstanceState
) -> vec4<f32> {
    let n = safe_normalize3(select(-n_adaxial, n_adaxial, is_front_face), vec3<f32>(0.0, 1.0, 0.0));
    let v = safe_normalize3(v_dir, vec3<f32>(0.0, 0.0, 1.0));
    let l = safe_normalize3(l_dir, vec3<f32>(0.0, 1.0, 0.0));

    let chl = max(inst.pigments_packed.x, 0.0);
    let car = max(inst.pigments_packed.y, 0.0);
    let ant = max(inst.pigments_packed.z, 0.0);
    let ewt = max(inst.pigments_packed.w, 0.0);
    let lma = clamp(foliar_optics.optics_params.y, 0.001, 0.045);
    let vein = clamp(vein_thickness, 0.0, 1.0);

    // 4-lane branchless absorption across [450nm Blue, 550nm Green, 670nm Red, 740nm NIR]
    let k_slab = (
        chl * vec4<f32>(0.042, 0.0065, 0.052, 0.0002) +
        car * vec4<f32>(0.085, 0.0120, 0.000, 0.0000) +
        ant * vec4<f32>(0.015, 0.0680, 0.003, 0.0000) +
        ewt * vec4<f32>(0.001, 0.0015, 0.004, 0.0120) +
        lma * vec4<f32>(5.500, 4.8000, 4.200, 3.2000)
    ) * (1.0 + 0.65 * vein);

    let mesophyll_n = clamp(inst.physiology_packed.x, 1.0, 3.5);
    let slab_trans = exp(-clamp(k_slab / mesophyll_n, vec4<f32>(0.001), vec4<f32>(16.0)));

    // Generalized N-layer plate model enforcing passive energy conservation R + T <= 1.0 - 1e-5
    let r_int = clamp((mesophyll_n - 1.0) / (mesophyll_n + 2.0), 0.02, 0.48);
    let r_plate = clamp(vec4<f32>(r_int) + 0.42 * slab_trans * slab_trans, vec4<f32>(0.0), vec4<f32>(0.96));
    let t_plate = clamp((vec4<f32>(1.0) - r_plate) * slab_trans, vec4<f32>(0.0), vec4<f32>(0.99999) - r_plate);

    let n_dot_l = dot(n, l);
    let front_lit = max(n_dot_l, 0.0);
    let back_lit = max(-n_dot_l, 0.0);
    let n_dot_v = max(dot(n, v), 1.0e-4);

    // Epicuticular crystalline wax GGX specular with Smith correlated visibility + Schlick Fresnel
    let h = safe_normalize3(l + v, n);
    let wax_rough = clamp(inst.physiology_packed.y, 0.06, 0.92);
    let wax_alpha = wax_rough * wax_rough;
    let n_dot_h = clamp(dot(n, h), 0.0, 1.0);
    let h_dot_v = clamp(dot(h, v), 0.0, 1.0);
    let d_wax = d_ggx_isotropic(n_dot_h, wax_alpha);
    let v_wax = v_smith_ggx_correlated(n_dot_v, max(front_lit, 1.0e-4), wax_alpha);
    let m_f = 1.0 - h_dot_v;
    let m_f2 = m_f * m_f;
    let f_wax = 0.032 + 0.968 * (m_f2 * m_f2 * m_f);

    let irr = max(foliar_optics.sun_dir_irradiance.w, 0.0);
    let sggx_rim = eval_sggx_velvet_rim(n_dot_v, front_lit, n_dot_h, foliar_optics.optics_params.z);

    var spectral_out = r_plate * (front_lit * (1.0 - f_wax) * ETALON_INV_PI)
                     + vec4<f32>(d_wax * v_wax * f_wax * front_lit + sggx_rim * 0.18 * (0.35 + 0.65 * front_lit));

    if (ANVIL_HW_PROFILE >= 1u) {
        // Adaxial/abaxial dual-lobe mesophyll transmittance (attenuated by lignified vascular veins)
        let cos_trans = max(dot(v, -l), 0.0);
        let forward_lobe = select(0.55, pow(cos_trans, 3.5) * 0.65 + 0.35, ANVIL_HW_PROFILE >= 2u);
        spectral_out += t_plate * (back_lit * forward_lobe * (1.0 - 0.55 * vein) * ETALON_INV_PI);
    }

    if (ENABLE_SIF_FLUORESCENCE && ANVIL_HW_PROFILE >= 3u) {
        // FLO-05: 685nm Red (PSII) + 740nm Far-Red (PSI) Solar-Induced Chlorophyll Fluorescence
        let absorbed_par = dot(vec3<f32>(1.0) - slab_trans.xyz, vec3<f32>(0.35, 0.25, 0.40)) * abs(n_dot_l);
        let sif_gain = clamp(inst.physiology_packed.w, 0.0, 0.25);
        spectral_out += vec4<f32>(0.0, 0.0, 0.38, 0.62) * (absorbed_par * sif_gain);
    }

    spectral_out *= irr;

    // Map [450nm B, 550nm G, 670nm R, 740nm NIR] -> CIE 1931 tristimulus on H4/H5, fast linear RGB on H0..H3
    let fast_rgb = vec3<f32>(spectral_out.z, spectral_out.y, spectral_out.x);
    let cie_rgb = emf_collapse_tristimulus_rgba16f(
        vec4<f32>(spectral_out.x, spectral_out.y, spectral_out.z, spectral_out.w * 0.06),
        vec4<f32>(450.0, 550.0, 670.0, 710.0),
        vec4<f32>(1.0)
    ).xyz;
    let vis_rgb = select(fast_rgb, cie_rgb, ANVIL_HW_PROFILE >= 4u);
    return vec4<f32>(max(vis_rgb, vec3<f32>(0.0)), max(spectral_out.w, 0.0));
}

@compute @workgroup_size(64, 1, 1)
fn cs_flo11_wind_turgor(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>
) {
    let out_vec_len = arrayLength(&flo_deformed_out);
    let node_count = out_vec_len / 2u;
    if (node_count == 0u) {
        return;
    }
    let is_active = gid.x < node_count;
    let safe_node = min(gid.x, node_count - 1u);

    let inst_count = arrayLength(&flora_instances);
    var inst: FloraInstanceState;
    if (inst_count > 0u) {
        let inst_idx = (safe_node / 16u) % inst_count;
        inst = flora_instances[inst_idx];
    } else {
        inst.world_motor.rotor = vec4<f32>(1.0, 0.0, 0.0, 0.0);
        inst.world_motor.translator = vec4<f32>(0.0);
        inst.pigments_packed = vec4<f32>(42.0, 9.0, 1.5, 0.015);
        inst.physiology_packed = vec4<f32>(1.65, 0.22, 0.85, 0.04);
        inst.wind_hierarchy_packed = vec4<f32>(8.0, 0.4, 0.85, -0.65);
    }

    let u_node = f32(safe_node % 16u) / 15.0;
    let v_side = select(-1.0, 1.0, (safe_node & 1u) == 0u);
    let local_pos = vec3<f32>(v_side * 0.14 * (1.0 - 0.5 * u_node), u_node * 2.4, 0.0);
    let branch_coords = vec3<f32>(0.35 + u_node * 0.65, u_node, v_side * 0.75);

    let deformed_local = evaluate_foliar_wind_and_turgor(local_pos, branch_coords, inst);
    let disp = deformed_local - local_pos;

    // +1-padded shared memory tile for cooperative canopy eddy smoothing
    flo11_tile_disp[lid.x] = vec4<f32>(disp, clamp(1.0 - inst.physiology_packed.z, 0.0, 1.0));
    if (lid.x == 0u) {
        flo11_tile_disp[64u] = flo11_tile_disp[0u];
    }
    workgroupBarrier();

    var smoothed_disp = disp;
    if (ANVIL_HW_PROFILE >= 3u) {
        let prev_i = select(0u, lid.x - 1u, lid.x > 0u);
        let next_i = min(lid.x + 1u, 63u);
        let neighbor_avg = 0.5 * (flo11_tile_disp[prev_i].xyz + flo11_tile_disp[next_i].xyz);
        smoothed_disp = mix(disp, neighbor_avg, 0.22);
    }

    let world_pos = apply_flora_world_motor(local_pos + smoothed_disp, inst);
    let curl_normal = safe_normalize3(
        vec3<f32>(-smoothed_disp.x * 0.8, 0.35, 1.0 - abs(smoothed_disp.z) * 0.2),
        vec3<f32>(0.0, 0.0, 1.0)
    );

    if (is_active) {
        let base_out = gid.x * 2u;
        flo_deformed_out[base_out] = vec4<f32>(world_pos, flo11_tile_disp[lid.x].w);
        flo_deformed_out[base_out + 1u] = vec4<f32>(curl_normal, inst.physiology_packed.w);
    }
}

@vertex
fn vs_flo20_fullscreen(@builtin(vertex_index) vid: u32) -> Flo20VsOut {
    var out: Flo20VsOut;
    out.pos = vec4<f32>(fullscreen_triangle_ndc(vid), 0.0, 1.0);
    out.uv = fullscreen_triangle_uv(vid);
    return out;
}

@fragment
fn fs_flo20_foliar(in: Flo20VsOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let res = max(foliar_optics.resolution_frame.xy, vec2<f32>(1.0));
    let aspect = res.x / res.y;
    let p = vec2<f32>((in.uv.x * 2.0 - 1.0) * aspect, 1.0 - in.uv.y * 2.0);

    let inst_count = arrayLength(&flora_instances);
    var inst: FloraInstanceState;
    if (inst_count > 0u) {
        let idx = min(foliar_optics.flags_tonemap_lens.z, inst_count - 1u);
        inst = flora_instances[idx];
    } else {
        inst.world_motor.rotor = vec4<f32>(1.0, 0.0, 0.0, 0.0);
        inst.world_motor.translator = vec4<f32>(0.0);
        inst.pigments_packed = vec4<f32>(42.0, 9.0, 1.5, 0.015);
        inst.physiology_packed = vec4<f32>(1.65, 0.22, 0.85, 0.04);
        inst.wind_hierarchy_packed = vec4<f32>(8.0, 0.4, 0.85, -0.65);
    }

    // Wind-reconfigured & turgor-curled leaf lamina coordinate
    let branch_coords = vec3<f32>(clamp(0.5 + 0.4 * p.y, 0.05, 1.0), abs(p.y), clamp(p.x * 1.4, -1.0, 1.0));
    let wind_def = evaluate_foliar_wind_and_turgor(vec3<f32>(p, 0.0), branch_coords, inst);
    let q = wind_def.xy;

    // Analytical lanceolate eucalypt leaf SDF + pinnate lateral venation + unconditional fwidth AA
    let leaf_half_w = 0.36 * sqrt(max(1.0 - q.y * q.y * 1.45, 1.0e-4));
    let sd_leaf = abs(q.x) - leaf_half_w;
    let leaf_cov = aa_sdf_coverage(sd_leaf) * aa_sdf_coverage(abs(q.y) - 0.82);
    let midrib_aa = aa_sdf_stroke(q.x, 0.012);
    let lateral_vein_field = q.y * 10.0 - abs(q.x) * 14.0;
    let lateral_vein_aa = aa_isoline_rings(lateral_vein_field, 1.0, 1.15);
    let vein_mask = clamp(max(midrib_aa, lateral_vein_aa * 0.65), 0.0, 1.0) * leaf_cov;
    let seam_rings = aa_isoline_rings((in.uv.x + in.uv.y) * 40.0, 1.0, 1.2);

    let cells = worley2d_f1f2(q * 22.0, 0.88);
    let micro_noise = fbm2d(q * 8.0, 2u);
    let camber_nx = -q.x * 0.95 - (cells.x - 0.35) * 0.14;
    let camber_ny = -q.y * 0.32 + micro_noise * 0.08;
    let n_adaxial = safe_normalize3(vec3<f32>(camber_nx, camber_ny, 1.0), vec3<f32>(0.0, 0.0, 1.0));

    let cam_pos = select(foliar_optics.cam_pos_exposure.xyz, vec3<f32>(0.0, 0.0, 2.4), dot(foliar_optics.cam_pos_exposure.xyz, foliar_optics.cam_pos_exposure.xyz) < 1.0e-5);
    let v_dir = safe_normalize3(cam_pos - vec3<f32>(q, wind_def.z), vec3<f32>(0.0, 0.0, 1.0));
    let l_dir = safe_normalize3(foliar_optics.sun_dir_irradiance.xyz, vec3<f32>(0.42, 0.72, 0.55));
    let vein_thick = clamp(foliar_optics.optics_params.x * 0.35 + vein_mask * 0.85, 0.0, 1.0);

    let bsdf_vis_nir = shade_prospect_foliar_bsdf(n_adaxial, v_dir, l_dir, front_facing, vein_thick, inst);

    let bg_canopy = vec3<f32>(0.014, 0.024, 0.018) * (0.65 + 0.35 * (1.0 - in.uv.y));
    var scene_rgb = mix(bg_canopy, bsdf_vis_nir.xyz, leaf_cov);

    if (RENDER_LENS_MODE == 1u) {
        // Epistemic & NIR Red-Edge / SIF diagnostic seam lens
        let unc = clamp(foliar_optics.optics_params.w, 0.0, 1.0);
        let ndvi = (bsdf_vis_nir.w - bsdf_vis_nir.x) / max(bsdf_vis_nir.w + bsdf_vis_nir.x, 1.0e-4);
        let vig_col = mix(vec3<f32>(0.82, 0.36, 0.12), vec3<f32>(0.16, 0.84, 0.38), clamp(ndvi * 0.5 + 0.5, 0.0, 1.0));
        let seam_col = mix(vig_col, vig_col * (0.45 + 0.55 * seam_rings), unc);
        scene_rgb = mix(bg_canopy, seam_col, leaf_cov);
    }

    let sanctuary_block = SANCTUARY_VIS_ONLY_GATE && ((foliar_optics.flags_tonemap_lens.w & 1u) != 0u);
    scene_rgb = select(scene_rgb, vec3<f32>(0.045, 0.045, 0.045), sanctuary_block);

    let graded = grade_oklab_perceptual(scene_rgb, foliar_optics.cam_pos_exposure.w, 1.04, 1.06);
    let encode_srgb = (COLOR_OUTPUT_ENCODING == 0u);
    let out_rgb = master_display_output(
        graded,
        foliar_optics.flags_tonemap_lens.x,
        in.pos.xy,
        foliar_optics.resolution_frame.z,
        foliar_optics.resolution_frame.w,
        encode_srgb
    );
    return vec4<f32>(out_rgb, 1.0);
}
