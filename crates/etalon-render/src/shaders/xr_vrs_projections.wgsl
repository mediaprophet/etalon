// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0

// Pure WGSL library: VRS/VRRT tiering, foveated UV warp, 6-DoF ASW/PTW,
// equirectangular, fulldome equidistant fisheye, and plenoptic quilt helpers.

const XVP_PI: f32 = 3.14159265359;
const XVP_TAU: f32 = 6.28318530718;
const XVP_INV_PI: f32 = 0.31830988618;
const XVP_INV_TAU: f32 = 0.15915494309;
const XVP_EPS: f32 = 1.0e-6;
const XVP_NORM_EPS: f32 = 1.0e-10;
const XVP_FOVEA_REF_RADIUS: f32 = 0.5;
const XVP_FOVEA_MAX_STRENGTH: f32 = 8.0;

const XVP_RATE_1X1: u32 = 0u;
const XVP_RATE_1X2: u32 = 1u;
const XVP_RATE_2X2: u32 = 2u;
const XVP_RATE_4X4: u32 = 3u;

const XVP_VRS_FOVEA_DEG: f32 = 10.0;
const XVP_VRS_MID_DEG: f32 = 22.0;
const XVP_VRS_FAR_DEG: f32 = 38.0;
const XVP_VRS_EDGE_CONTRAST: f32 = 0.12;
const XVP_VRS_MED_CONTRAST: f32 = 0.05;
const XVP_VRS_LOW_CONTRAST: f32 = 0.025;
const XVP_VRS_FAST_MOTION_PX: f32 = 8.0;
const XVP_VRS_VERY_FAST_MOTION_PX: f32 = 20.0;

struct XvpVrsParams {
    fovea_deg: f32,
    mid_deg: f32,
    far_deg: f32,
    edge_contrast: f32,
    med_contrast: f32,
    low_contrast: f32,
    fast_motion_px: f32,
    very_fast_motion_px: f32,
};

struct XvpQuiltLayout {
    cols: u32,
    rows: u32,
    total_views: u32,
    fov_deg: f32,
};

fn xvp_safe_pow(base: f32, exponent: f32) -> f32 {
    let clamped = max(base, 1.0e-6);
    return select(0.0, pow(clamped, exponent), base > 0.0);
}

fn xvp_safe_atan2(y: f32, x: f32) -> f32 {
    let near_zero = (abs(x) < 1.0e-7) && (abs(y) < 1.0e-7);
    let sx = select(x, 1.0, near_zero);
    let sy = select(y, 0.0, near_zero);
    return atan2(sy, sx);
}

fn xvp_safe_normalize3(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let m2 = dot(v, v);
    let valid = (m2 > XVP_NORM_EPS) && (m2 < 1.0e20);
    let inv_m = inverseSqrt(max(m2, XVP_NORM_EPS));
    return select(fallback, v * inv_m, valid);
}

// VRS/VRRT shading-rate selector using explicit threshold parameters.
// Returns 0u=1x1, 1u=1x2/2x1, 2u=2x2, 3u=4x4. Fails closed to 1x1 on NaN.
fn vrs_select_tile_rate_params(
    luma_contrast: f32,
    motion_px: f32,
    gaze_eccentricity_deg: f32,
    tier_max: u32,
    cfg: XvpVrsParams,
) -> u32 {
    let cap = min(tier_max, XVP_RATE_4X4);
    if (cap == XVP_RATE_1X1) {
        return XVP_RATE_1X1;
    }
    if (!(gaze_eccentricity_deg > cfg.fovea_deg)) {
        return XVP_RATE_1X1;
    }
    if (!(luma_contrast < cfg.edge_contrast)) {
        return XVP_RATE_1X1;
    }
    if (!(motion_px >= 0.0) || !(motion_px <= 1.0e20)) {
        return XVP_RATE_1X1;
    }

    let fast_m = motion_px >= cfg.fast_motion_px;
    let vfast_m = motion_px >= cfg.very_fast_motion_px;
    var rate: u32 = XVP_RATE_1X1;

    if (gaze_eccentricity_deg > cfg.far_deg) {
        if ((luma_contrast < cfg.low_contrast) || vfast_m) {
            rate = XVP_RATE_4X4;
        } else if ((luma_contrast < cfg.med_contrast) || fast_m) {
            rate = XVP_RATE_2X2;
        } else {
            rate = XVP_RATE_1X2;
        }
    } else if (gaze_eccentricity_deg > cfg.mid_deg) {
        if ((luma_contrast < cfg.low_contrast) && fast_m) {
            rate = XVP_RATE_4X4;
        } else if ((luma_contrast < cfg.med_contrast) || fast_m) {
            rate = XVP_RATE_2X2;
        } else {
            rate = XVP_RATE_1X2;
        }
    } else {
        if ((luma_contrast < cfg.low_contrast) && vfast_m) {
            rate = XVP_RATE_2X2;
        } else if ((luma_contrast < cfg.med_contrast) || fast_m) {
            rate = XVP_RATE_1X2;
        } else {
            rate = XVP_RATE_1X1;
        }
    }

    return min(rate, cap);
}

// VRS/VRRT shading-rate tier evaluator with canonical visual-acuity thresholds.
fn vrs_select_tile_rate(
    luma_contrast: f32,
    motion_px: f32,
    gaze_eccentricity_deg: f32,
    tier_max: u32,
) -> u32 {
    let cfg = XvpVrsParams(
        XVP_VRS_FOVEA_DEG,
        XVP_VRS_MID_DEG,
        XVP_VRS_FAR_DEG,
        XVP_VRS_EDGE_CONTRAST,
        XVP_VRS_MED_CONTRAST,
        XVP_VRS_LOW_CONTRAST,
        XVP_VRS_FAST_MOTION_PX,
        XVP_VRS_VERY_FAST_MOTION_PX,
    );
    return vrs_select_tile_rate_params(
        luma_contrast,
        motion_px,
        gaze_eccentricity_deg,
        tier_max,
        cfg,
    );
}

// Symmetric C1 radial foveation warp (screen UV -> warped render UV).
// Magnifies texel density near gaze_uv and compresses periphery; k=0 is identity.
fn foveated_uv_remap(uv: vec2<f32>, gaze_uv: vec2<f32>, strength: f32) -> vec2<f32> {
    let r_ref = XVP_FOVEA_REF_RADIUS;
    if (!(strength == strength) || !(r_ref == r_ref) || !(r_ref > 0.0)) {
        return uv;
    }
    let k = clamp(strength, 0.0, XVP_FOVEA_MAX_STRENGTH);
    let delta = uv - gaze_uv;
    let radius = sqrt(max(dot(delta, delta), 0.0));
    if ((radius <= XVP_EPS) || (k <= XVP_EPS)) {
        return uv;
    }

    let s = radius / r_ref;
    let r_inner = r_ref * (((1.0 + k) * s) / max(1.0 + k * s, 1.0));
    let r_outer = r_ref + (radius - r_ref) / max(1.0 + k, 1.0);
    let warped_r = select(r_outer, r_inner, s <= 1.0);
    return gaze_uv + delta * (warped_r / max(radius, XVP_EPS));
}

// Exact closed-form inverse of foveated_uv_remap (warped render UV -> screen UV).
fn foveated_inv_uv_remap(warped_uv: vec2<f32>, gaze_uv: vec2<f32>, strength: f32) -> vec2<f32> {
    let r_ref = XVP_FOVEA_REF_RADIUS;
    if (!(strength == strength) || !(r_ref == r_ref) || !(r_ref > 0.0)) {
        return warped_uv;
    }
    let k = clamp(strength, 0.0, XVP_FOVEA_MAX_STRENGTH);
    let delta = warped_uv - gaze_uv;
    let warped_r = sqrt(max(dot(delta, delta), 0.0));
    if ((warped_r <= XVP_EPS) || (k <= XVP_EPS)) {
        return warped_uv;
    }

    let t = warped_r / r_ref;
    let r_inner = r_ref * (t / max(1.0 + k * (1.0 - t), 1.0));
    let r_outer = r_ref + (warped_r - r_ref) * (1.0 + k);
    let radius = select(r_outer, r_inner, t <= 1.0);
    return gaze_uv + delta * (radius / max(warped_r, XVP_EPS));
}

// Optional gamma-weighted eccentricity radial density factor in [0, 1].
fn foveated_density_weight(uv: vec2<f32>, gaze_uv: vec2<f32>, falloff_gamma: f32) -> f32 {
    let delta = uv - gaze_uv;
    let norm_r = clamp(sqrt(max(dot(delta, delta), 0.0)) / XVP_FOVEA_REF_RADIUS, 0.0, 1.0);
    let g = clamp(falloff_gamma, 0.25, 8.0);
    return 1.0 - xvp_safe_pow(norm_r, g);
}

// 6-DoF asynchronous frame warp (ATW/PTW): reprojects pixel UV and positive
// linear view depth from pose_render to pose_display.
// Returns vec3(reproj_u, reproj_v, valid_flag) where valid_flag is 1.0 if in [0,1]^2.
fn asw_reproject_6dof_uv(
    uv: vec2<f32>,
    linear_depth: f32,
    inv_proj_render: mat4x4<f32>,
    proj_display: mat4x4<f32>,
    pose_render_to_display: mat4x4<f32>,
) -> vec3<f32> {
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let near_h = inv_proj_render * vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    let far_h = inv_proj_render * vec4<f32>(ndc_x, ndc_y, 1.0, 1.0);
    let nw_ok = abs(near_h.w) > XVP_EPS;
    let fw_ok = abs(far_h.w) > XVP_EPS;
    let pos_near = near_h.xyz / select(1.0, near_h.w, nw_ok);
    let pos_far = far_h.xyz / select(1.0, far_h.w, fw_ok);

    let dz = pos_far.z - pos_near.z;
    let dz_ok = abs(dz) > XVP_EPS;
    let depth_safe = max(linear_depth, 1.0e-4);
    let t_ray = (-depth_safe - pos_near.z) / select(-1.0, dz, dz_ok);
    let pos_render = pos_near + (pos_far - pos_near) * t_ray;

    let pos_display = (pose_render_to_display * vec4<f32>(pos_render, 1.0)).xyz;
    let clip_display = proj_display * vec4<f32>(pos_display, 1.0);
    let cw_ok = clip_display.w > XVP_EPS;
    let safe_cw = select(1.0, clip_display.w, cw_ok);
    let ndc_d = clip_display.xy / safe_cw;
    let reproj_uv = vec2<f32>(ndc_d.x * 0.5 + 0.5, 0.5 - ndc_d.y * 0.5);

    let base_ok = nw_ok && fw_ok && dz_ok && cw_ok;
    let in_bounds = base_ok
        && (reproj_uv.x >= 0.0) && (reproj_uv.x <= 1.0)
        && (reproj_uv.y >= 0.0) && (reproj_uv.y <= 1.0);
    let out_uv = select(uv, reproj_uv, base_ok);
    return vec3<f32>(out_uv.x, out_uv.y, select(0.0, 1.0, in_bounds));
}

// Equirectangular 360 UV -> unit Y-up direction.
// u=0.5 faces +Z, v=0.0 is zenith +Y, v=1.0 is nadir -Y.
fn proj_equirect_to_dir(uv: vec2<f32>) -> vec3<f32> {
    let u = clamp(uv.x, 0.0, 1.0);
    let v = clamp(uv.y, 0.0, 1.0);
    let lon = (u - 0.5) * XVP_TAU;
    let lat = (0.5 - v) * XVP_PI;
    let cos_lat = cos(lat);
    let raw = vec3<f32>(cos_lat * sin(lon), sin(lat), cos_lat * cos(lon));
    return xvp_safe_normalize3(raw, vec3<f32>(0.0, 0.0, 1.0));
}

// Unit direction -> equirectangular 360 UV (exact inverse of proj_equirect_to_dir).
fn proj_dir_to_equirect(dir_in: vec3<f32>) -> vec2<f32> {
    let d = xvp_safe_normalize3(dir_in, vec3<f32>(0.0, 0.0, 1.0));
    let lon = xvp_safe_atan2(d.x, d.z);
    let lat = asin(clamp(d.y, -1.0, 1.0));
    return vec2<f32>(
        clamp(lon * XVP_INV_TAU + 0.5, 0.0, 1.0),
        clamp(0.5 - lat * XVP_INV_PI, 0.0, 1.0),
    );
}

// Fulldome equidistant fisheye UV (180 deg or 210 deg) -> vec4(dir.xyz, valid).
// Dome center (0.5, 0.5) maps to zenith +Y; disk rim r=1.0 maps to theta=fov_rad/2.
fn proj_fulldome_to_dir(uv: vec2<f32>, fov_rad: f32) -> vec4<f32> {
    let half_fov = clamp(fov_rad, 0.01, XVP_TAU) * 0.5;
    let p = (uv - vec2<f32>(0.5, 0.5)) * 2.0;
    let r = sqrt(max(dot(p, p), 0.0));
    let inside = r <= (1.0 + 1.0e-5);
    let r_clamped = min(r, 1.0);
    let theta = r_clamped * half_fov;

    if (r <= XVP_EPS) {
        return vec4<f32>(0.0, 1.0, 0.0, 1.0);
    }

    let inv_r = 1.0 / max(r, XVP_EPS);
    let disk_dir = p * inv_r;
    let sin_t = sin(theta);
    let cos_t = cos(theta);
    let raw = vec3<f32>(disk_dir.x * sin_t, cos_t, disk_dir.y * sin_t);
    let dir = xvp_safe_normalize3(raw, vec3<f32>(0.0, 1.0, 0.0));
    return vec4<f32>(dir.x, dir.y, dir.z, select(0.0, 1.0, inside));
}

// Unit direction -> fulldome equidistant fisheye vec3(uv.x, uv.y, valid).
// Uses atan2(xz_len, y) to avoid f32 acos precision loss near zenith.
fn proj_dir_to_fulldome(dir_in: vec3<f32>, fov_rad: f32) -> vec3<f32> {
    let half_fov = clamp(fov_rad, 0.01, XVP_TAU) * 0.5;
    let d = xvp_safe_normalize3(dir_in, vec3<f32>(0.0, 1.0, 0.0));
    let xz_len = sqrt(max(d.x * d.x + d.z * d.z, 0.0));
    let theta = xvp_safe_atan2(xz_len, clamp(d.y, -1.0, 1.0));
    let inside = theta <= (half_fov + 1.0e-5);
    let r = theta / max(half_fov, XVP_EPS);

    if (xz_len <= XVP_EPS) {
        if (d.y < 0.0) {
            return vec3<f32>(0.5 + 0.5 * min(r, 1.0), 0.5, select(0.0, 1.0, inside));
        }
        return vec3<f32>(0.5, 0.5, 1.0);
    }

    let inv_xz = 1.0 / max(xz_len, XVP_EPS);
    let p = vec2<f32>(d.x, d.z) * (inv_xz * r);
    let uv = p * 0.5 + vec2<f32>(0.5, 0.5);
    return vec3<f32>(uv.x, uv.y, select(0.0, 1.0, inside));
}

// Packs a per-view local UV in [0, 1]^2 into a plenoptic quilt atlas UV.
fn proj_quilt_tile_uv(local_uv: vec2<f32>, view_index: u32, cols: u32, rows: u32) -> vec2<f32> {
    let c_safe = max(cols, 1u);
    let r_safe = max(rows, 1u);
    let total = c_safe * r_safe;
    let idx = min(view_index, total - 1u);
    let col = idx % c_safe;
    let row = idx / c_safe;
    let lu = clamp(local_uv.x, 0.0, 1.0);
    let lv = clamp(local_uv.y, 0.0, 1.0);
    return vec2<f32>(
        (f32(col) + lu) / f32(c_safe),
        (f32(row) + lv) / f32(r_safe),
    );
}

// Unpacks a plenoptic quilt atlas UV into vec3(local_u, local_v, view_index_f32).
fn proj_quilt_unpack_uv(quilt_uv: vec2<f32>, cols: u32, rows: u32) -> vec3<f32> {
    let c_safe = max(cols, 1u);
    let r_safe = max(rows, 1u);
    let u = clamp(quilt_uv.x, 0.0, 1.0);
    let v = clamp(quilt_uv.y, 0.0, 1.0);
    let sx = u * f32(c_safe);
    let sy = v * f32(r_safe);
    let col = min(u32(floor(sx)), c_safe - 1u);
    let row = min(u32(floor(sy)), r_safe - 1u);
    let lu = clamp(sx - f32(col), 0.0, 1.0);
    let lv = clamp(sy - f32(row), 0.0, 1.0);
    let idx = row * c_safe + col;
    return vec3<f32>(lu, lv, f32(idx));
}

// Computes symmetric horizontal camera offset and off-axis frustum shift
// for view_index across a plenoptic quilt view cone.
// Returns vec2(camera_offset_x_m, frustum_shift_x).
fn proj_quilt_view_offset(
    view_index: u32,
    total_views: u32,
    view_cone_rad: f32,
    focal_distance: f32,
) -> vec2<f32> {
    if (total_views <= 1u) {
        return vec2<f32>(0.0, 0.0);
    }
    let idx = min(view_index, total_views - 1u);
    let t = f32(idx) / f32(total_views - 1u);
    let u_sym = t * 2.0 - 1.0;
    let half_cone = clamp(view_cone_rad, 0.0, XVP_PI * 0.9) * 0.5;
    let angle = u_sym * half_cone;
    let d_focal = max(focal_distance, 1.0e-4);
    let cam_offset_x = d_focal * tan(angle);
    let frustum_shift_x = -cam_offset_x / d_focal;
    return vec2<f32>(cam_offset_x, frustum_shift_x);
}
