import etalon::anvil::overrides::{SANCTUARY_VIS_ONLY_GATE};
import etalon::std::math::{oct_encode_normal, critically_damped_spring, pga_apply_rotor_translation, safe_normalize3};
import etalon::std::color::{linear_srgb_to_oklab, oklab_to_linear_srgb};
import etalon::std::emf_observer::{emf_collapse_tristimulus_rgba16f};

struct PrevisMrtAovOutput64 {
    depth_normal_oct: vec4<f32>,
    flow_pose_id: vec4<f32>,
    cryptomatte_ids: vec4<u32>,
    beauty_proxy_rgba: vec4<f32>,
}

fn stu01_skl2_pga_blend_and_facs_tension(
    rest_pos: vec3<f32>,
    rotor_a: vec4<f32>,
    trans_a: vec3<f32>,
    rotor_b: vec4<f32>,
    trans_b: vec3<f32>,
    weight_b: f32,
    edge_stretch_ratio: f32
) -> vec4<f32> {
    let pa = pga_apply_rotor_translation(rotor_a, trans_a, rest_pos);
    let pb = pga_apply_rotor_translation(rotor_b, trans_b, rest_pos);
    let pos = mix(pa, pb, clamp(weight_b, 0.0, 1.0));
    let wrinkle_compression = clamp((1.0 - edge_stretch_ratio) * 4.0, 0.0, 1.0);
    return vec4<f32>(pos, wrinkle_compression);
}

fn stu02_turnaround_macbeth_neutral_patch(patch_idx: u32, illuminant_scale4: vec4<f32>, lambdas_nm: vec4<f32>) -> vec4<f32> {
    let neutral_step = clamp(0.035 + 0.155 * f32(patch_idx % 6u), 0.03, 0.92);
    let rad4 = vec4<f32>(neutral_step) * max(illuminant_scale4, vec4<f32>(0.0));
    return emf_collapse_tristimulus_rgba16f(rad4, lambdas_nm, vec4<f32>(1.0));
}

fn stu03_storyboard_klod2_npr_ink_wash(ndotl: f32, ndotv: f32, paper_grain: f32, ink_threshold: f32) -> vec3<f32> {
    let contour = smoothstep(ink_threshold - 0.06, ink_threshold + 0.06, ndotv);
    let wash_band = floor(clamp(ndotl * 0.85 + paper_grain * 0.15, 0.0, 0.999) * 4.0) / 3.0;
    let tone = mix(0.08, 0.94, contour * (0.25 + 0.75 * wash_band));
    return vec3<f32>(tone * 0.98, tone * 0.96, tone * 0.91);
}

fn stu04_abstraction_aura_origami_silhouette(world_normal: vec3<f32>, trauma_safe_level01: f32, warm_tint: vec3<f32>) -> vec3<f32> {
    let quant_n = safe_normalize3(round(world_normal * 3.0), vec3<f32>(0.0, 1.0, 0.0));
    let facet_lit = 0.45 + 0.55 * max(dot(quant_n, vec3<f32>(0.36, 0.82, 0.44)), 0.0);
    let origami_rgb = clamp(warm_tint, vec3<f32>(0.1), vec3<f32>(0.95)) * facet_lit;
    return mix(warm_tint, origami_rgb, clamp(trauma_safe_level01, 0.0, 1.0));
}

fn stu05_previs_sanctuary_gbuffer_depth_normal(linear_depth_m: f32, world_normal: vec3<f32>, sanctuary_tainted: bool) -> vec4<f32> {
    let gated = sanctuary_tainted && SANCTUARY_VIS_ONLY_GATE;
    let oct_n = oct_encode_normal(world_normal);
    return select(vec4<f32>(max(linear_depth_m, 0.0), oct_n.x, oct_n.y, 1.0), vec4<f32>(0.0, 0.0, 0.0, 0.0), gated);
}

fn stu06_pack_previs_guide_packet64(
    linear_depth_m: f32,
    world_normal: vec3<f32>,
    optical_flow_px: vec2<f32>,
    skl2_joint_id: u32,
    facs_au_dominant: f32,
    actor_cryptomatte_id: u32,
    region_cryptomatte_id: u32,
    beauty_radiance4: vec4<f32>,
    lambdas_nm: vec4<f32>
) -> PrevisMrtAovOutput64 {
    var pkt: PrevisMrtAovOutput64;
    let oct_n = oct_encode_normal(world_normal);
    pkt.depth_normal_oct = vec4<f32>(max(linear_depth_m, 0.0), oct_n.x, oct_n.y, 1.0);
    pkt.flow_pose_id = vec4<f32>(optical_flow_px.x, optical_flow_px.y, f32(skl2_joint_id), clamp(facs_au_dominant, 0.0, 1.0));
    pkt.cryptomatte_ids = vec4<u32>(actor_cryptomatte_id, region_cryptomatte_id, skl2_joint_id, 0x55AA0001u);
    pkt.beauty_proxy_rgba = emf_collapse_tristimulus_rgba16f(beauty_radiance4, lambdas_nm, vec4<f32>(1.0));
    return pkt;
}

fn stu07_previs_cryptomatte_murmur_rank(actor_hash_u32: u32, region_hash_u32: u32, coverage01: f32, sanctuary_tainted: bool) -> vec4<u32> {
    let cov_bits = bitcast<u32>(clamp(coverage01, 0.0, 1.0));
    let raw = vec4<u32>(actor_hash_u32, cov_bits, region_hash_u32, 0x80000000u);
    return select(raw, vec4<u32>(0u, 0u, 0u, 0x80000000u), sanctuary_tainted);
}

fn stu08_previs_pose_landmark_heatmap(uv: vec2<f32>, joint_uv: vec2<f32>, sigma_uv: f32, confidence01: f32) -> f32 {
    let d2 = dot(uv - joint_uv, uv - joint_uv);
    let s2 = max(sigma_uv * sigma_uv, 1.0e-6);
    return clamp(confidence01, 0.0, 1.0) * exp(-0.5 * d2 / s2);
}

fn stu09_line_of_action_side_sign(
    actor_a_xz: vec2<f32>,
    actor_b_xz: vec2<f32>,
    prev_cam_xz: vec2<f32>,
    curr_cam_xz: vec2<f32>
) -> f32 {
    let axis = actor_b_xz - actor_a_xz;
    let rel_prev = prev_cam_xz - actor_a_xz;
    let rel_curr = curr_cam_xz - actor_a_xz;
    let cross_prev = axis.x * rel_prev.y - axis.y * rel_prev.x;
    let cross_curr = axis.x * rel_curr.y - axis.y * rel_curr.x;
    return select(-1.0, 1.0, (cross_prev * cross_curr) >= 0.0);
}

fn stu10_rayquery_hero_mis_throughput4(throughput4: vec4<f32>, bsdf_eval4: vec4<f32>, pdf_lanes4: vec4<f32>, cos_theta: f32) -> vec4<f32> {
    let sum_pdf = max(dot(pdf_lanes4, vec4<f32>(1.0)), 1.0e-6);
    let mis_hero = (4.0 * pdf_lanes4.x) / sum_pdf;
    return max(throughput4 * bsdf_eval4 * (max(cos_theta, 0.0) * mis_hero / max(pdf_lanes4.x, 1.0e-5)), vec4<f32>(0.0));
}

fn stu11_surf_3dgs_tile_depth_key(view_z_m: f32, tile_id_u16: u32) -> u32 {
    let quant_z = u32(clamp(view_z_m * 64.0, 0.0, 14000.0));
    return ((tile_id_u16 & 0xFFFFu) << 16u) | (quant_z & 0xFFFFu);
}

fn stu12_gaussian_surfel_ewa_alpha(pixel_offset_px: vec2<f32>, conic_inv_cov: vec3<f32>, base_opacity: f32) -> f32 {
    let dx = pixel_offset_px.x;
    let dy = pixel_offset_px.y;
    let power = -0.5 * (conic_inv_cov.x * dx * dx + conic_inv_cov.z * dy * dy) - conic_inv_cov.y * dx * dy;
    let gauss = exp(clamp(power, -20.0, 0.0));
    return select(0.0, clamp(base_opacity * gauss, 0.0, 0.999), power <= 0.0);
}

fn stu13_svgf_aov_edge_stopping_weight(
    center_xyz: vec3<f32>,
    tap_xyz: vec3<f32>,
    center_n: vec3<f32>,
    tap_n: vec3<f32>,
    depth_diff_m: f32,
    sigma_luma: f32
) -> f32 {
    let w_n = pow(max(dot(center_n, tap_n), 0.0), 32.0);
    let w_z = exp(-abs(depth_diff_m) * 12.0);
    let w_y = exp(-abs(center_xyz.y - tap_xyz.y) / max(sigma_luma, 1.0e-3));
    return clamp(w_n * w_z * w_y, 0.0, 1.0);
}

fn stu14_ibk_chroma_despill_lightwrap(fg_rgb: vec3<f32>, bg_rgb: vec3<f32>, clean_plate_rgb: vec3<f32>, wrap_gain: f32) -> vec4<f32> {
    let screen_g = max(clean_plate_rgb.y - max(clean_plate_rgb.x, clean_plate_rgb.z), 1.0e-4);
    let fg_excess_g = max(fg_rgb.y - max(fg_rgb.x, fg_rgb.z), 0.0);
    let matte_a = clamp(1.0 - fg_excess_g / screen_g, 0.0, 1.0);
    let despilled = vec3<f32>(fg_rgb.x, min(fg_rgb.y, 0.5 * (fg_rgb.x + fg_rgb.z) + 0.02), fg_rgb.z);
    let edge_wrap = matte_a * (1.0 - matte_a) * 4.0 * clamp(wrap_gain, 0.0, 1.0);
    let comp = despilled * matte_a + bg_rgb * (1.0 - matte_a + edge_wrap * 0.35);
    return vec4<f32>(max(comp, vec3<f32>(0.0)), matte_a);
}

fn stu15_deep_exr_segment_over(accum_rgba: vec4<f32>, seg_premult_rgb: vec3<f32>, seg_optical_depth: f32) -> vec4<f32> {
    let seg_alpha = 1.0 - exp(-max(seg_optical_depth, 0.0));
    let trans_rem = max(1.0 - accum_rgba.w, 0.0);
    let out_rgb = accum_rgba.xyz + trans_rem * seg_premult_rgb * seg_alpha;
    let out_a = accum_rgba.w + trans_rem * seg_alpha;
    return vec4<f32>(out_rgb, clamp(out_a, 0.0, 1.0));
}

fn stu16_anamorphic_bokeh_coc_ellipse(depth_m: f32, focus_dist_m: f32, aperture_fstop: f32, focal_mm: f32, squeeze_ratio: f32) -> vec2<f32> {
    let f_m = max(focal_mm, 8.0) * 0.001;
    let z = max(depth_m, f_m + 0.01);
    let zf = max(focus_dist_m, f_m + 0.01);
    let coc_m = abs(z - zf) * (f_m * f_m) / max(max(aperture_fstop, 0.95) * z * (zf - f_m), 1.0e-5);
    let coc_px = min((coc_m * 4200.0) * 10.0, 64.0);
    return vec2<f32>(coc_px / max(squeeze_ratio, 1.0), coc_px);
}

fn stu17_anamorphic_streak_halation(bright_rgb: vec3<f32>, dx_uv: f32, threshold_nits: f32) -> vec3<f32> {
    let excess = max(bright_rgb - vec3<f32>(threshold_nits), vec3<f32>(0.0));
    let streak = exp(-abs(dx_uv) * 14.0) * vec3<f32>(0.18, 0.46, 1.0);
    let halation = exp(-abs(dx_uv) * 42.0) * vec3<f32>(1.0, 0.22, 0.06);
    return excess * (streak * 0.35 + halation * 0.22);
}

fn stu18_shutter_angle_motion_blur_step(flow_px: vec2<f32>, shutter_deg: f32, tap_t01: f32) -> vec2<f32> {
    let frac = clamp(shutter_deg / 360.0, 0.01, 1.0);
    return flow_px * frac * (clamp(tap_t01, 0.0, 1.0) - 0.5);
}

fn stu19_optical_flow_temporal_deflicker(curr_rgb: vec3<f32>, warped_prev_rgb: vec3<f32>, frame_mean_ratio: f32, flow_confidence: f32) -> vec3<f32> {
    let stabilized = curr_rgb * clamp(frame_mean_ratio, 0.75, 1.33);
    return mix(stabilized, warped_prev_rgb, 0.28 * clamp(flow_confidence, 0.0, 1.0));
}

fn stu20_aces_cdl_slope_offset_power(acescg_rgb: vec3<f32>, slope: vec3<f32>, offset: vec3<f32>, power: vec3<f32>, sat: f32) -> vec3<f32> {
    let sop = pow(max(acescg_rgb * slope + offset, vec3<f32>(0.0)), max(power, vec3<f32>(0.05)));
    let luma = dot(sop, vec3<f32>(0.2722287, 0.6740818, 0.0536895));
    return max(vec3<f32>(luma) + (sop - vec3<f32>(luma)) * max(sat, 0.0), vec3<f32>(0.0));
}

fn stu21_oklab_shot_continuity_match(
    shot_linear_rgb: vec3<f32>,
    shot_mean_lab: vec3<f32>,
    shot_std_lab: vec3<f32>,
    bible_mean_lab: vec3<f32>,
    bible_std_lab: vec3<f32>,
    blend_strength: f32
) -> vec3<f32> {
    let lab = linear_srgb_to_oklab(max(shot_linear_rgb, vec3<f32>(0.0)));
    let norm_lab = (lab - shot_mean_lab) / max(shot_std_lab, vec3<f32>(1.0e-3));
    let matched_lab = norm_lab * bible_std_lab + bible_mean_lab;
    let matched_rgb = max(oklab_to_linear_srgb(matched_lab), vec3<f32>(0.0));
    return mix(shot_linear_rgb, matched_rgb, clamp(blend_strength, 0.0, 1.0));
}

fn stu22_sensor_film_regrain(linear_rgb: vec3<f32>, blue_noise_m1_1: f32, iso_gain: f32) -> vec3<f32> {
    let luma = clamp(dot(linear_rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
    let mid_mask = 4.0 * luma * (1.0 - 0.85 * luma);
    let grain = blue_noise_m1_1 * clamp(iso_gain, 0.0, 0.12) * sqrt(max(mid_mask, 0.02));
    return max(linear_rgb + vec3<f32>(grain, grain * 0.92, grain * 1.08), vec3<f32>(0.0));
}

fn stu23_hdr10_st2084_pq_encode(linear_rec2020_nits: vec3<f32>) -> vec3<f32> {
    let y = clamp(linear_rec2020_nits / 10000.0, vec3<f32>(0.0), vec3<f32>(1.0));
    let ym1 = pow(y, vec3<f32>(0.15930176));
    let num = vec3<f32>(0.8359375) + vec3<f32>(18.8515625) * ym1;
    let den = vec3<f32>(1.0) + vec3<f32>(18.6875) * ym1;
    return pow(num / den, vec3<f32>(78.84375));
}

fn stu24_vertical_salience_crop_x(curr_x: f32, vel_x: f32, actor_salience_x: f32, omega: f32, dt: f32) -> vec2<f32> {
    let half_9_16_in_16_9 = 0.5 * (81.0 / 256.0);
    let safe_goal = clamp(actor_salience_x, half_9_16_in_16_9, 1.0 - half_9_16_in_16_9);
    return critically_damped_spring(curr_x, vel_x, safe_goal, max(omega, 1.0), dt);
}

fn stu25_counterfactual_branch_ab_wipe(branch_a_rgb: vec3<f32>, branch_b_rgb: vec3<f32>, uv: vec2<f32>, split_x: f32) -> vec3<f32> {
    let d = uv.x - clamp(split_x, 0.02, 0.98);
    let side = smoothstep(-0.003, 0.003, d);
    let divider = 1.0 - smoothstep(0.0, 0.0025, abs(d));
    return mix(mix(branch_a_rgb, branch_b_rgb, side), vec3<f32>(0.92, 0.88, 0.78), divider * 0.85);
}

fn stu26_waveform_cie_xy_scope_coord(cie_xyz: vec3<f32>) -> vec3<f32> {
    let sum_xyz = max(cie_xyz.x + cie_xyz.y + cie_xyz.z, 1.0e-5);
    let cx = clamp(cie_xyz.x / sum_xyz, 0.0, 0.85);
    let cy = clamp(cie_xyz.y / sum_xyz, 0.0, 0.90);
    let ire = clamp(pow(clamp(cie_xyz.y, 0.0, 1.0), 0.45) * 100.0, 0.0, 100.0);
    return vec3<f32>(cx, cy, ire);
}

fn stu27_harding_flash_violation_flag(prev_luma: f32, curr_luma: f32, opposing_transitions_1s: u32) -> f32 {
    let delta = abs(curr_luma - prev_luma);
    let darker = min(prev_luma, curr_luma);
    let is_harding_pair = (delta >= 0.10) && (darker < 0.80);
    let exceeds_3hz = is_harding_pair && (opposing_transitions_1s >= 6u);
    return select(0.0, 1.0, exceeds_3hz);
}

fn stu28_c2pa_dwt_haar_watermark_embed(pair_even_odd: vec2<f32>, payload_bit_pm1: f32, strength_q: f32) -> vec2<f32> {
    let avg = 0.5 * (pair_even_odd.x + pair_even_odd.y);
    let detail = 0.5 * (pair_even_odd.x - pair_even_odd.y) + clamp(payload_bit_pm1, -1.0, 1.0) * clamp(strength_q, 0.0, 0.008);
    return max(vec2<f32>(avg + detail, avg - detail), vec2<f32>(0.0));
}
