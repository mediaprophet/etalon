import etalon::std::math::{oct_encode_normal, critically_damped_spring, pga_apply_rotor_translation};
import etalon::std::color::{linear_srgb_to_oklab, oklab_to_linear_srgb};
import etalon::std::emf_observer::{emf_collapse_tristimulus_rgba16f};

struct PrevisMrtAovOutput64 {
    depth_normal_oct: vec4<f32>,
    flow_pose_id: vec4<f32>,
    cryptomatte_ids: vec4<u32>,
    beauty_proxy_rgba: vec4<f32>,
}

// STU-01..02: SKL2 PGA Dual-Motor Skinning + 52-FACS Compressional Wrinkle Tension Factor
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

// STU-05..08: 6-Channel Synth Previs Conditioning Guide Packer (Sink 0 Rgba16Float BeautyProxy + Depth/Normal/Flow/Pose/Cryptomatte)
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

// STU-09: Cinematographic 180-Degree Line-of-Action Continuity Check
// Returns +1.0 when camera stays on established stage side of actorA->actorB axis, -1.0 on illegal axis jump!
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

// STU-12: SURF 3D Gaussian Splatting EWA Screen-Space Conic Opacity Falloff
fn stu12_gaussian_surfel_ewa_alpha(pixel_offset_px: vec2<f32>, conic_inv_cov: vec3<f32>, base_opacity: f32) -> f32 {
    let dx = pixel_offset_px.x;
    let dy = pixel_offset_px.y;
    let power = -0.5 * (conic_inv_cov.x * dx * dx + conic_inv_cov.z * dy * dy) - conic_inv_cov.y * dx * dy;
    let gauss = exp(clamp(power, -20.0, 0.0));
    return select(0.0, clamp(base_opacity * gauss, 0.0, 0.999), power <= 0.0);
}

// STU-15: Deep EXR Volumetric Segment Front-to-Back Beer-Lambert Alpha/Color Merge
fn stu15_deep_exr_segment_over(accum_rgba: vec4<f32>, seg_premult_rgb: vec3<f32>, seg_optical_depth: f32) -> vec4<f32> {
    let seg_alpha = 1.0 - exp(-max(seg_optical_depth, 0.0));
    let trans_rem = max(1.0 - accum_rgba.w, 0.0);
    let out_rgb = accum_rgba.xyz + trans_rem * seg_premult_rgb * seg_alpha;
    let out_a = accum_rgba.w + trans_rem * seg_alpha;
    return vec4<f32>(out_rgb, clamp(out_a, 0.0, 1.0));
}

// STU-21..22: Cross-Shot Oklab Perceptual Color Continuity Harmonizer (Reinhard-Oklab mean/std transfer)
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

// STU-24: 16:9 -> 9:16 Vertical Salience Critically Damped Spring Pan-and-Scan Crop Center X
fn stu24_vertical_salience_crop_x(curr_x: f32, vel_x: f32, actor_salience_x: f32, omega: f32, dt: f32) -> vec2<f32> {
    let half_9_16_in_16_9 = 0.5 * (81.0 / 256.0);
    let safe_goal = clamp(actor_salience_x, half_9_16_in_16_9, 1.0 - half_9_16_in_16_9);
    return critically_damped_spring(curr_x, vel_x, safe_goal, max(omega, 1.0), dt);
}

// STU-27: Broadcast Gate `gate_story_v3` ITU-R BT.1702 / Harding Flash Violation Detector (returns 1.0 if flash violates >= 3.0 Hz)
fn stu27_harding_flash_violation_flag(
    prev_luma: f32,
    curr_luma: f32,
    opposing_transitions_1s: u32
) -> f32 {
    let delta = abs(curr_luma - prev_luma);
    let darker = min(prev_luma, curr_luma);
    let is_harding_pair = (delta >= 0.10) && (darker < 0.80);
    // 3 full flash cycles/sec == 6 opposing luminance reversals in a 1.0-second sliding window
    let exceeds_3hz = is_harding_pair && (opposing_transitions_1s >= 6u);
    return select(0.0, 1.0, exceeds_3hz);
}
