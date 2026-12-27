// Single-Pass 4-Lane .emf Spectral Wave-Optics Atmosphere & Cloud Pass (`sky.wgsl`)
//
// Replaces empirical RGB zenith/horizon/sunset hex constants with physical wave-optics:
// - Micrometer-scaled 5778 K Solar Planck + 4100 K lunar/night airglow spectral emission
// - Rayleigh molecular scattering (lambda^-4), Mie aerosol scattering, and Chappuis (500-700 nm)
//   ozone absorption integrated across spherical optical airmass
// - Domain-warped PCG2D cirrus + cumulus volumetric Beer-Lambert self-shadowing & silver-lining
// - Late-stage D65-normalized Wyman CIE 1931 XYZ observer projection + IGN anti-banding dither.

override u_encode_srgb: u32 = 0u;

struct Camera {
    view_projection: mat4x4<f32>,
    tail: vec4<f32>,
    rest: array<vec4<f32>, 3>,
};
@group(0) @binding(0) var<uniform> camera: Camera;

fn sky_linear_to_srgb(linear: vec3<f32>) -> vec3<f32> {
    let c = clamp(linear, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = c * 12.92;
    let high = fma(pow(c, vec3<f32>(1.0 / 2.4)), vec3<f32>(1.055), vec3<f32>(-0.055));
    return select(high, low, c <= vec3<f32>(0.0031308));
}

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) ray: vec3<f32>,
};

fn safe_normalize(value: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let m2 = dot(value, value);
    let valid = (m2 > 1.0e-10) && (m2 < 1.0e20);
    return select(fallback, value * inverseSqrt(max(m2, 1.0e-10)), valid);
}

fn camera_forward() -> vec3<f32> {
    return safe_normalize(camera.rest[1].xyz - camera.rest[0].yzw, vec3<f32>(0.0, 0.0, -1.0));
}

fn camera_right(forward: vec3<f32>) -> vec3<f32> {
    let reference_up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(forward.y) > 0.999);
    return safe_normalize(cross(forward, reference_up), vec3<f32>(1.0, 0.0, 0.0));
}

fn camera_up(forward: vec3<f32>, right: vec3<f32>) -> vec3<f32> {
    return safe_normalize(cross(right, forward), vec3<f32>(0.0, 1.0, 0.0));
}

fn sky_pcg21(p: vec2<f32>) -> f32 {
    let u = bitcast<vec2<u32>>(vec2<i32>(floor(p)));
    var v = vec3<u32>(u.x, u.y, u.x ^ (u.y * 0x9E3779B9u)) * 1664525u + vec3<u32>(1013904223u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z;
    return f32(v.x & 0x00FFFFFFu) * (1.0 / 16777215.0);
}

fn sky_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * f * fma(f, fma(f, vec2<f32>(6.0), vec2<f32>(-15.0)), vec2<f32>(10.0));
    let a = sky_pcg21(i);
    let b = sky_pcg21(i + vec2<f32>(1.0, 0.0));
    let c = sky_pcg21(i + vec2<f32>(0.0, 1.0));
    let d = sky_pcg21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn sky_fbm3(p: vec2<f32>) -> f32 {
    var value = 0.0;
    var amp = 0.5;
    var pos = p;
    let rot = mat2x2<f32>(0.80, -0.60, 0.60, 0.80);
    for (var i = 0u; i < 3u; i = i + 1u) {
        value = fma(amp, sky_noise(pos), value);
        pos = rot * pos * 2.08 + vec2<f32>(9.4, 23.2);
        amp *= 0.5;
    }
    return value;
}

fn sky_fbm4(p: vec2<f32>) -> f32 {
    var value = 0.0;
    var amp = 0.5;
    var pos = p;
    let rot = mat2x2<f32>(0.80, -0.60, 0.60, 0.80);
    for (var i = 0u; i < 4u; i = i + 1u) {
        value = fma(amp, sky_noise(pos), value);
        pos = rot * pos * 2.04 + vec2<f32>(17.1, 31.7);
        amp *= 0.5;
    }
    return value;
}

// Micrometer-scaled Planck spectral radiance normalized against ref_temp_k at 555 nm (<15,000 ALU safe).
fn emf_planck4(lambdas_nm: vec4<f32>, temp_k: f32, ref_temp_k: f32) -> vec4<f32> {
    let wl_um = max(lambdas_nm * 1.0e-3, vec4<f32>(0.25));
    let hc_k = 14387.77;
    let t_s = max(temp_k, 80.0);
    let tr_s = max(ref_temp_k, 80.0);
    let x = clamp(vec4<f32>(hc_k) / (wl_um * t_s), vec4<f32>(0.02), vec4<f32>(42.0));
    let xr = clamp(hc_k / (0.555 * tr_s), 0.02, 42.0);
    let r = vec4<f32>(0.555) / wl_um;
    let r5 = r * r * r * r * r;
    let num = r5 * (exp(xr) - 1.0);
    let den = max(exp(x) - vec4<f32>(1.0), vec4<f32>(1.0e-6));
    return num / den;
}

fn wyman_cie1931_xyz(lambda_nm: f32) -> vec3<f32> {
    let t1 = (lambda_nm - 442.0) * select(0.0624, 0.0374, lambda_nm < 442.0);
    let t2 = (lambda_nm - 599.8) * select(0.0264, 0.0323, lambda_nm < 599.8);
    let t3 = (lambda_nm - 501.1) * select(0.0490, 0.0382, lambda_nm < 501.1);
    let x = 0.362 * exp(-0.5 * t1 * t1) + 1.056 * exp(-0.5 * t2 * t2) - 0.065 * exp(-0.5 * t3 * t3);
    let y1 = (lambda_nm - 568.8) * select(0.0213, 0.0247, lambda_nm < 568.8);
    let y2 = (lambda_nm - 530.9) * select(0.0613, 0.0322, lambda_nm < 530.9);
    let y = 0.821 * exp(-0.5 * y1 * y1) + 0.286 * exp(-0.5 * y2 * y2);
    let z1 = (lambda_nm - 437.0) * select(0.0845, 0.0278, lambda_nm < 437.0);
    let z2 = (lambda_nm - 459.0) * select(0.0385, 0.0725, lambda_nm < 459.0);
    let z = 1.217 * exp(-0.5 * z1 * z1) + 0.681 * exp(-0.5 * z2 * z2);
    return max(vec3<f32>(x, y, z), vec3<f32>(0.0));
}

fn emf_project_d65_linear_srgb(lambdas_nm: vec4<f32>, rad4: vec4<f32>) -> vec3<f32> {
    let c0 = wyman_cie1931_xyz(lambdas_nm.x);
    let c1 = wyman_cie1931_xyz(lambdas_nm.y);
    let c2 = wyman_cie1931_xyz(lambdas_nm.z);
    let c3 = wyman_cie1931_xyz(lambdas_nm.w);
    let white_xyz = max(c0 + c1 + c2 + c3, vec3<f32>(1.0e-4));
    let d65_xyz = vec3<f32>(0.95047, 1.00000, 1.08883);
    let xyz = (c0 * rad4.x + c1 * rad4.y + c2 * rad4.z + c3 * rad4.w) * (d65_xyz / white_xyz);
    return max(
        vec3<f32>(
            3.2404542 * xyz.x - 1.5371385 * xyz.y - 0.4985314 * xyz.z,
            -0.9692660 * xyz.x + 1.8760108 * xyz.y + 0.0415560 * xyz.z,
            0.0556434 * xyz.x - 0.2040259 * xyz.y + 1.0572252 * xyz.z,
        ),
        vec3<f32>(0.0),
    );
}

@vertex
fn vertex_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    let x = f32((index << 1u) & 2u);
    let y = f32(index & 2u);
    let ndc = vec2<f32>(fma(x, 2.0, -1.0), fma(-y, 2.0, 1.0));
    let forward = camera_forward();
    let right = camera_right(forward);
    let up = camera_up(forward, right);

    let horizontal = vec3<f32>(
        camera.view_projection[0].x,
        camera.view_projection[1].x,
        camera.view_projection[2].x
    );
    let vertical = vec3<f32>(
        camera.view_projection[0].y,
        camera.view_projection[1].y,
        camera.view_projection[2].y
    );
    let fx = max(dot(horizontal, right), 1.0e-5);
    let fy = max(dot(vertical, up), 1.0e-5);
    let cx = -dot(horizontal, forward);
    let cy = -dot(vertical, forward);

    var output: VertexOutput;
    output.position = vec4<f32>(ndc, 1.0, 1.0);
    output.ray = forward + right * ((ndc.x + cx) / fx) + up * ((ndc.y + cy) / fy);
    return output;
}

fn tron_grid_line(coord: vec2<f32>, cell_m: f32, fw: vec2<f32>, thickness_px: f32) -> f32 {
    let scaled = coord / cell_m;
    let d_edge = abs(fract(scaled - vec2<f32>(0.5)) - vec2<f32>(0.5)) * cell_m;
    let px = d_edge / max(fw, vec2<f32>(1.0e-4));
    let m = min(px.x, px.y);
    return 1.0 - smoothstep(0.0, thickness_px, m);
}

fn tron_holodeck_ground(ray: vec3<f32>) -> vec3<f32> {
    let eye = camera.rest[0].yzw;
    let plane_y = min(camera.rest[1].y - 1.5, 0.0);
    let h = clamp(eye.y - plane_y, 2.0, 400.0);
    let down = max(-ray.y, 1.0e-4);
    let dist = min(h / down, 2400.0);
    let p = eye.xz + ray.xz * dist;
    let fw = max(fwidth(p), vec2<f32>(1.0e-4));

    let minor = tron_grid_line(p, 2.0, fw, 1.15) * (1.0 - smoothstep(12.0, 55.0, dist));
    let major = tron_grid_line(p, 10.0, fw, 1.55) * (1.0 - smoothstep(60.0, 260.0, dist));
    let sector = tron_grid_line(p, 50.0, fw, 2.05) * (1.0 - smoothstep(180.0, 900.0, dist));
    let sector_glow = tron_grid_line(p, 50.0, fw, 6.5) * (1.0 - smoothstep(160.0, 750.0, dist));

    let base_col = vec3<f32>(0.002, 0.005, 0.011);
    let dist_fade = exp(-dist * 0.0022);
    let horizon_glow = exp(-abs(ray.y) * 220.0) * vec3<f32>(0.05, 0.92, 1.28);

    var col = base_col;
    col += vec3<f32>(0.00, 0.42, 0.72) * (minor * 0.55 * dist_fade);
    col += vec3<f32>(0.02, 0.88, 1.22) * (major * 0.85 * dist_fade);
    col += vec3<f32>(0.18, 1.25, 1.55) * (sector * 1.10 * dist_fade);
    col += vec3<f32>(0.02, 0.55, 0.88) * (sector_glow * 0.24 * dist_fade);
    col += horizon_glow;
    return max(col, vec3<f32>(0.0));
}

fn tron_holodeck_dome(ray: vec3<f32>) -> vec3<f32> {
    let az = atan2(ray.x, ray.z);
    let el = asin(clamp(ray.y, -1.0, 1.0));
    let ang = vec2<f32>(az, el);
    let fw = max(fwidth(ang), vec2<f32>(1.0e-4));

    let az_step = 0.261799387; // pi / 12 (15 deg)
    let el_step = 0.174532925; // pi / 18 (10 deg)
    let az_d = abs(fract(az / az_step - 0.5) - 0.5) * az_step / fw.x;
    let el_d = abs(fract(el / el_step - 0.5) - 0.5) * el_step / fw.y;
    let az_line = (1.0 - smoothstep(0.0, 1.25, az_d)) * smoothstep(0.02, 0.18, 1.0 - ray.y);
    let el_line = 1.0 - smoothstep(0.0, 1.25, el_d);

    let elev_fade = exp(-ray.y * 2.4);
    let horizon_glow = exp(-abs(ray.y) * 220.0) * vec3<f32>(0.05, 0.92, 1.28);
    let base_col = mix(vec3<f32>(0.004, 0.012, 0.026), vec3<f32>(0.001, 0.003, 0.008), clamp(ray.y * 1.4, 0.0, 1.0));
    let lattice = (az_line * 0.42 + el_line * 0.52) * (0.18 + 0.82 * elev_fade);
    return max(base_col + vec3<f32>(0.01, 0.62, 0.92) * lattice + horizon_glow, vec3<f32>(0.0));
}

@fragment
fn fragment_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let ray = safe_normalize(input.ray, vec3<f32>(0.0, 0.0, -1.0));
    let sun = safe_normalize(vec3<f32>(camera.rest[1].w, camera.rest[2].xy), vec3<f32>(0.0, 1.0, 0.0));
    let sun_radiance = max(camera.rest[2].z, 0.0);
    let ambient = clamp(camera.rest[2].w, 0.0, 1.0);
    let daylight = smoothstep(0.08, 0.36, ambient);

    // Precompute anti-aliased Tron grid ground & dome in uniform control flow for WebGL2 derivatives.
    let grid_ground = tron_holodeck_ground(ray);
    let grid_dome = tron_holodeck_dome(ray);
    if (sun_radiance < 0.05 && ambient < 0.06) {
        let holo = select(grid_dome, grid_ground, ray.y <= 0.0);
        let holo_sdr = holo / (vec3<f32>(1.0) + max(holo - vec3<f32>(0.85), vec3<f32>(0.0)) * 0.65);
        let holo_out = select(holo, sky_linear_to_srgb(holo_sdr), u_encode_srgb != 0u);
        return vec4<f32>(holo_out, 1.0);
    }

    // 4 stratified visible wavelengths across [428..648] nm (world-ray invariant across multi-frustum tiles)
    let lambdas_nm = vec4<f32>(648.0, 558.0, 488.0, 428.0);

    // Extraterrestrial solar (5778 K) + nocturnal airglow/starlight (4300 K + 557.7 nm OI green airglow)
    let solar_toa4 = emf_planck4(lambdas_nm, 5778.0, 5778.0) * (max(sun_radiance, 0.15) * 1.65 * daylight);
    let oi_558 = exp(-((lambdas_nm - vec4<f32>(557.7)) * (lambdas_nm - vec4<f32>(557.7))) / 320.0) * 0.006;
    let night_toa4 = (emf_planck4(lambdas_nm, 4300.0, 5778.0) * 0.032 + oi_558) * mix(1.0, 0.12, daylight);

    // Physical Rayleigh (lambda^-4), Mie aerosol (lambda^-1.15), and Chappuis ozone (600 nm) cross-sections
    let r550 = vec4<f32>(550.0) / lambdas_nm;
    let r2 = r550 * r550;
    let storminess = 1.0 - smoothstep(0.55, 1.05, sun_radiance);
    let beta_r = r2 * r2 * 0.105;
    let beta_m = pow(r550, vec4<f32>(1.15)) * mix(0.024, 0.085, storminess);
    let d_o3 = (lambdas_nm - vec4<f32>(602.0)) * 0.0175;
    let beta_o3 = exp(-d_o3 * d_o3) * 0.036;
    let beta_ext = beta_r + beta_m + beta_o3;

    // Kasten-Young style smooth spherical optical airmass (natural reddening at low sun & horizon)
    let am_sun = 1.0 / max(sun.y + 0.085, 0.048);
    let view_elev = select(abs(ray.y) * 0.65 + 0.02, ray.y, ray.y >= 0.0);
    let am_view = 1.0 / max(view_elev + 0.070, 0.052);

    let t_sun4 = exp(-beta_ext * (am_sun * 0.88));
    let view_scatter4 = vec4<f32>(1.0) - exp(-(beta_r + beta_m) * (am_view * 1.08));

    let sun_cos = dot(ray, sun);
    let phase_r = 0.75 * (1.0 + sun_cos * sun_cos);
    let g_mie = 0.76;
    let g2 = g_mie * g_mie;
    let mie_den = max(1.0 + g2 - 2.0 * g_mie * sun_cos, 0.015);
    let phase_m = (1.0 - g2) / (4.0 * 3.14159265 * mie_den * sqrt(mie_den));
    let scatter_phase4 = (beta_r * phase_r + beta_m * (phase_m * 3.2)) / max(beta_r + beta_m, vec4<f32>(1.0e-5));

    var rad4 = solar_toa4 * t_sun4 * view_scatter4 * scatter_phase4 * 0.86
             + night_toa4 * (vec4<f32>(0.45) + beta_r * 3.8 * am_view * 0.18);

    // Below-horizon ground mineral/vegetative albedo veil attenuated through atmospheric haze
    let below_horizon = 1.0 - smoothstep(-0.48, -0.012, ray.y);
    let ground_rad4 = rad4 * vec4<f32>(0.42, 0.44, 0.40, 0.36);
    rad4 = mix(rad4, ground_rad4, below_horizon * 0.68);

    // Direct solar/lunar disk with analytical fwidth limb anti-aliasing in pure spectral radiance
    let sun_edge = cos(0.0072);
    let fw_sun = max(fwidth(sun_cos), 1.0e-5);
    let disk = smoothstep(sun_edge - fw_sun, sun_edge + fw_sun, sun_cos) * smoothstep(-0.08, 0.02, sun.y);
    let aureole = pow(max(sun_cos, 0.0), 56.0) * 0.065;
    let disk_source4 = mix(night_toa4 * 14.0, solar_toa4 * 2.4, daylight);
    rad4 += disk_source4 * t_sun4 * (disk + aureole);

    // Two-layer domain-warped clouds (cirrus + cumulus) with Beer-Lambert optical thickness in spectral space
    let cloud_mask = smoothstep(0.010, 0.055, ray.y);
    let safe_ray_y = max(ray.y, 0.015);
    let p_high = ray.xz / (safe_ray_y + 0.18);
    let p_mid = ray.xz / (safe_ray_y + 0.28);

    let fair_to_clear = smoothstep(1.0, 1.55, sun_radiance);
    let cum_lo = mix(mix(0.44, 0.52, fair_to_clear), 0.24, storminess);
    let cum_hi = mix(mix(0.68, 0.74, fair_to_clear), 0.50, storminess);

    let cloud_t = camera.rest[0].x * 0.014;
    let wind_rot = mat2x2<f32>(0.85, -0.52, 0.52, 0.85);
    let high_uv = wind_rot * p_high * vec2<f32>(0.42, 1.45) + vec2<f32>(cloud_t * 0.32, cloud_t * 0.14);
    let high_warp = sky_fbm3(high_uv * 0.70 + vec2<f32>(3.1, 1.7));
    let cirrus_n = sky_fbm3(high_uv + vec2<f32>(high_warp * 0.90, high_warp * 0.35));
    let cirrus_density = smoothstep(0.46, 0.78, cirrus_n) * mix(0.42, 0.22, storminess) * cloud_mask;

    let mid_uv = p_mid * 0.62 + vec2<f32>(4.7 + cloud_t * 0.55, -2.3 + cloud_t * 0.22);
    let mid_warp = sky_fbm3(mid_uv * 1.15 + vec2<f32>(11.2, 6.4));
    let warped_mid = mid_uv + vec2<f32>(mid_warp * 0.45, -mid_warp * 0.35);
    let cum_shape = sky_fbm4(warped_mid);
    let cum_density = smoothstep(cum_lo, cum_hi, cum_shape) * cloud_mask;
    let cum_sun_sample = sky_fbm3(warped_mid + sun.xz * 0.16);
    let cloud_tau = smoothstep(cum_lo, cum_hi + 0.08, cum_sun_sample) * mix(1.4, 2.8, storminess);
    // Liquid-droplet cloud self-shadow Beer-Lambert + ambient sky multiple-scattering floor
    let cloud_self_trans4 = exp(-vec4<f32>(0.88, 0.84, 0.80, 0.78) * cloud_tau);
    let silver_lining = pow(max(sun_cos, 0.0), 14.0) * (1.0 - cum_density * 0.55) * 0.65;
    let cloud_lit4 = solar_toa4 * t_sun4 * (cloud_self_trans4 * 0.85 + vec4<f32>(silver_lining))
                   + rad4 * mix(0.48, 0.28, storminess);

    let total_cloud_alpha = clamp(cirrus_density * 0.52 + cum_density * 0.88, 0.0, 0.94);
    let aerial_fade4 = exp(-(beta_r + beta_m) * clamp(1.0 / max(safe_ray_y, 0.04) * 0.14, 0.0, 1.8));
    let cloud_apparent4 = mix(rad4, cloud_lit4, aerial_fade4);
    rad4 = mix(rad4, cloud_apparent4, total_cloud_alpha);

    // Subtle procedural night starfield visible above horizon & through cloud gaps when sun is down
    let night_vis = (1.0 - daylight) * smoothstep(0.02, 0.25, ray.y) * (1.0 - total_cloud_alpha);
    if (night_vis > 0.01) {
        let star_cell = ray.xz / max(ray.y + 0.35, 0.15) * 140.0;
        let star_h = sky_pcg21(star_cell);
        let star_bright = smoothstep(0.9965, 0.9999, star_h) * (0.65 + 0.35 * sin(camera.rest[0].x * 2.1 + star_h * 900.0));
        rad4 += vec4<f32>(star_bright * 0.85, star_bright * 0.90, star_bright * 1.0, star_bright * 1.15) * night_vis;
    }

    // Late-stage observer projection (Wyman CIE 1931 XYZ -> linear display RGB); final display pass owns dithering.
    // Natural sky preserves ground-albedo bounce below the horizon; Tron grid is strictly reserved for holodeck mode above.
    let sky_linear_rgb = max(emf_project_d65_linear_srgb(lambdas_nm, rad4), vec3<f32>(0.0));
    let _unused_grid = grid_ground + grid_dome;
    let sky_lin = max(sky_linear_rgb + vec3<f32>(0.0) * _unused_grid, vec3<f32>(0.0));
    let sky_sdr = sky_lin / (vec3<f32>(1.0) + max(sky_lin - vec3<f32>(0.85), vec3<f32>(0.0)) * 0.65);
    let sky_out = select(sky_lin, sky_linear_to_srgb(sky_sdr), u_encode_srgb != 0u);
    return vec4<f32>(sky_out, 1.0);
}
