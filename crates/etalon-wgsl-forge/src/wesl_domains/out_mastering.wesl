import etalon::anvil::overrides::{ANVIL_HW_PROFILE, SANCTUARY_VIS_ONLY_GATE};
import etalon::std::math::{ETALON_TAU, safe_normalize3};
import etalon::std::color::{tonemap_agx_punchy};
import etalon::std::emf_observer::{emf_xyz_to_rec2020};

fn out01_aces_rec2020_agx_tonemap(cie_xyz: vec3<f32>, exposure_ev: f32) -> vec3<f32> {
    let rec2020 = max(emf_xyz_to_rec2020(cie_xyz) * exp2(clamp(exposure_ev, -12.0, 12.0)), vec3<f32>(0.0));
    return tonemap_agx_punchy(rec2020);
}

fn out02_fulldome_fisheye_ray(ndc_xy: vec2<f32>, fov_rad: f32) -> vec4<f32> {
    let r = length(ndc_xy);
    let inside_dome = step(r, 1.0);
    let theta = clamp(r, 0.0, 1.0) * (0.5 * max(fov_rad, 0.01));
    let phi = atan2(ndc_xy.y, ndc_xy.x + 1.0e-7);
    let sin_t = sin(theta);
    let dir = safe_normalize3(vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos(theta)), vec3<f32>(0.0, 0.0, 1.0));
    return vec4<f32>(dir, inside_dome);
}

fn out02_icvfx_frustum_uv(wall_uv: vec2<f32>, tracker_offset_uv: vec2<f32>, frustum_scale: vec2<f32>) -> vec3<f32> {
    let shifted = (wall_uv - vec2<f32>(0.5) - tracker_offset_uv) * max(frustum_scale, vec2<f32>(0.05)) + vec2<f32>(0.5);
    let edge_x = smoothstep(0.0, 0.04, shifted.x) * (1.0 - smoothstep(0.96, 1.0, shifted.x));
    let edge_y = smoothstep(0.0, 0.04, shifted.y) * (1.0 - smoothstep(0.96, 1.0, shifted.y));
    return vec3<f32>(clamp(shifted, vec2<f32>(0.0), vec2<f32>(1.0)), edge_x * edge_y);
}

fn out03_plenoptic_quilt_uv(quilt_uv: vec2<f32>, cols: u32, rows: u32, view_cone_rad: f32) -> vec3<f32> {
    let c = max(f32(cols), 1.0);
    let r = max(f32(rows), 1.0);
    let total_views = max(c * r - 1.0, 1.0);
    let scaled = vec2<f32>(quilt_uv.x * c, quilt_uv.y * r);
    let tile_xy = floor(scaled);
    let local_uv = fract(scaled);
    let view_idx = tile_xy.y * c + tile_xy.x;
    let view_norm = clamp(view_idx / total_views, 0.0, 1.0) - 0.5;
    return vec3<f32>(local_uv, view_norm * view_cone_rad);
}

fn out03_cgh_angular_spectrum_phase(fx_per_um: f32, fy_per_um: f32, lambda_nm: f32, z_mm: f32) -> f32 {
    let wl_um = max(lambda_nm * 0.001, 0.25);
    let u = fx_per_um * wl_um;
    let v = fy_per_um * wl_um;
    let rad2 = max(1.0 - fma(u, u, v * v), 0.0);
    let kz_cycles_per_mm = (sqrt(rad2) / wl_um) * 1000.0;
    let cycles = fract(kz_cycles_per_mm * z_mm);
    return cycles * ETALON_TAU;
}

fn out04_foveated_xr_remap(uv: vec2<f32>, gaze_uv: vec2<f32>, inner_radius: f32, periphery_compression: f32) -> vec2<f32> {
    let delta = uv - gaze_uv;
    let dist = length(delta);
    let dir = delta * inverseSqrt(max(dot(delta, delta), 1.0e-12));
    let excess = max(dist - max(inner_radius, 0.02), 0.0);
    let warped_r = dist + excess * excess * clamp(periphery_compression, 0.0, 1.5);
    return clamp(gaze_uv + dir * warped_r, vec2<f32>(0.0), vec2<f32>(1.0));
}

fn out05_harding_flash_duty_of_care_clamp(
    curr_linear_rgb: vec3<f32>,
    prev_linear_rgb: vec3<f32>,
    dt_sec: f32,
    max_flash_hz: f32
) -> vec3<f32> {
    let luma_w = vec3<f32>(0.2126, 0.7152, 0.0722);
    let y_curr = max(dot(curr_linear_rgb, luma_w), 1.0e-5);
    let y_prev = max(dot(prev_linear_rgb, luma_w), 1.0e-5);
    let safe_hz = min(max(max_flash_hz, 0.5), 2.95);
    let max_delta_y = clamp(0.095 * max(dt_sec * safe_hz * 20.0, 0.25), 0.015, 0.098);
    let y_clamped = clamp(y_curr, max(y_prev - max_delta_y, 1.0e-5), y_prev + max_delta_y);
    let scale = y_clamped / y_curr;
    let regulated = curr_linear_rgb * scale;
    let needs_clamp = abs(y_curr - y_prev) > max_delta_y;
    return select(curr_linear_rgb, regulated, needs_clamp);
}

fn out05_vestibular_shear_damper(
    curr_linear_rgb: vec3<f32>,
    history_linear_rgb: vec3<f32>,
    uv: vec2<f32>,
    flow_px: vec2<f32>,
    comfort_strength: f32
) -> vec3<f32> {
    let r_periph = smoothstep(0.32, 0.88, length(uv - vec2<f32>(0.5)) * 1.41421356);
    let shear_mag = smoothstep(4.0, 28.0, length(flow_px));
    let blend = clamp(r_periph * shear_mag * clamp(comfort_strength, 0.0, 1.0), 0.0, 0.85);
    let calm_luma = vec3<f32>(dot(history_linear_rgb, vec3<f32>(0.2126, 0.7152, 0.0722)));
    let calmed = mix(history_linear_rgb, calm_luma, 0.25 * blend);
    let hw_scale = select(1.0, 0.95, (ANVIL_HW_PROFILE == 0u) && SANCTUARY_VIS_ONLY_GATE);
    return mix(curr_linear_rgb, calmed, blend * hw_scale);
}

fn out06_webgl2_single_tu_atlas_uv(local_uv: vec2<f32>, slot_idx: u32, grid_dim: u32, guard_uv: f32) -> vec2<f32> {
    let g = max(grid_dim, 1u);
    let gx = f32(slot_idx % g);
    let gy = f32((slot_idx / g) % g);
    let inv_g = 1.0 / f32(g);
    let pad = clamp(guard_uv, 0.0, 0.25);
    let safe_local = mix(vec2<f32>(pad), vec2<f32>(1.0 - pad), clamp(local_uv, vec2<f32>(0.0), vec2<f32>(1.0)));
    return (vec2<f32>(gx, gy) + safe_local) * inv_g;
}
