// Low-cost analytic sky. Camera projection, sun direction/radiance and ambient level all come
// from the scene camera uniform, so the background tracks the same lighting state as the meshes.
struct Camera {
    view_projection: mat4x4<f32>,
    tail: vec4<f32>,
    rest: array<vec4<f32>, 3>,
};
@group(0) @binding(0) var<uniform> camera: Camera;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) ray: vec3<f32>,
};

fn camera_forward() -> vec3<f32> {
    return safe_normalize(camera.rest[1].xyz - camera.rest[0].yzw, vec3<f32>(0.0, 0.0, -1.0));
}

fn camera_right(forward: vec3<f32>) -> vec3<f32> {
    var reference_up = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(forward.y) > 0.999) {
        reference_up = vec3<f32>(0.0, 0.0, 1.0);
    }
    return safe_normalize(cross(forward, reference_up), vec3<f32>(1.0, 0.0, 0.0));
}

fn camera_up(forward: vec3<f32>, right: vec3<f32>) -> vec3<f32> {
    return safe_normalize(cross(right, forward), vec3<f32>(0.0, 1.0, 0.0));
}

fn safe_normalize(value: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let magnitude_squared = dot(value, value);
    if (magnitude_squared > 1e-10 && magnitude_squared < 1e20) {
        return value * inverseSqrt(magnitude_squared);
    }
    return fallback;
}

fn sky_hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(127.1, 311.7));
    let d = dot(q, q + vec2<f32>(34.53, 34.53));
    return fract((q.x + q.y) * d);
}

fn sky_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec2<f32>(3.0, 3.0) - 2.0 * f);
    let a = sky_hash21(i);
    let b = sky_hash21(i + vec2<f32>(1.0, 0.0));
    let c = sky_hash21(i + vec2<f32>(0.0, 1.0));
    let d = sky_hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn sky_fbm3(p: vec2<f32>) -> f32 {
    var value = 0.0;
    var amp = 0.5;
    var pos = p;
    let rot = mat2x2<f32>(0.80, -0.60, 0.60, 0.80);
    for (var i = 0u; i < 3u; i = i + 1u) {
        value = value + amp * sky_noise(pos);
        pos = rot * pos * 2.08 + vec2<f32>(9.4, 23.2);
        amp = amp * 0.5;
    }
    return value;
}

fn sky_fbm4(p: vec2<f32>) -> f32 {
    var value = 0.0;
    var amp = 0.5;
    var pos = p;
    let rot = mat2x2<f32>(0.80, -0.60, 0.60, 0.80);
    for (var i = 0u; i < 4u; i = i + 1u) {
        value = value + amp * sky_noise(pos);
        pos = rot * pos * 2.04 + vec2<f32>(17.1, 31.7);
        amp = amp * 0.5;
    }
    return value;
}

@vertex
fn vertex_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    let x = f32((index << 1u) & 2u);
    let y = f32(index & 2u);
    let ndc = vec2<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0);
    let forward = camera_forward();
    let right = camera_right(forward);
    let up = camera_up(forward, right);

    // Recover FOV and aspect from the rows of the view-projection matrix. The row norms cancel
    // camera rotation, so this remains exact for the current perspective camera without another
    // uniform or an inverse matrix.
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
    let vertical_scale = max(length(vertical), 1e-5);
    let aspect = vertical_scale / max(length(horizontal), 1e-5);
    let tan_half_fov = 1.0 / vertical_scale;

    var output: VertexOutput;
    output.position = vec4<f32>(ndc, 1.0, 1.0);
    output.ray = forward
        + right * (ndc.x * aspect * tan_half_fov)
        + up * (ndc.y * tan_half_fov);
    return output;
}

@fragment
fn fragment_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let ray = safe_normalize(input.ray, vec3<f32>(0.0, 0.0, -1.0));
    let sun = safe_normalize(vec3<f32>(camera.rest[1].w, camera.rest[2].xy), vec3<f32>(0.0, 1.0, 0.0));
    let sun_radiance = max(camera.rest[2].z, 0.0);
    let ambient = clamp(camera.rest[2].w, 0.0, 1.0);

    // Authored day/night transition with a warm horizon near the sunset sun elevation.
    let daylight = smoothstep(0.12, 0.38, ambient);
    let dusk = daylight * (1.0 - smoothstep(0.18, 0.62, sun.y));
    let night_zenith = vec3<f32>(0.008, 0.018, 0.055);
    let day_zenith = vec3<f32>(0.055, 0.22, 0.52);
    let dusk_zenith = vec3<f32>(0.12, 0.16, 0.30);
    let night_horizon = vec3<f32>(0.035, 0.060, 0.14);
    let day_horizon = vec3<f32>(0.58, 0.73, 0.88);
    let dusk_horizon = vec3<f32>(0.92, 0.34, 0.14);
    let day_night_zenith = mix(night_zenith, day_zenith, daylight);
    let day_night_horizon = mix(night_horizon, day_horizon, daylight);
    let zenith = mix(day_night_zenith, dusk_zenith, dusk);
    let horizon = mix(day_night_horizon, dusk_horizon, dusk);
    let horizon_weight = smoothstep(-0.16, 0.56, ray.y);
    let below_horizon = 1.0 - smoothstep(-0.52, -0.015, ray.y);
    let sky = mix(horizon, zenith, horizon_weight);
    let ground_haze = mix(vec3<f32>(0.035, 0.040, 0.045), horizon, 0.5);
    var color = mix(sky, ground_haze, below_horizon);

    let sun_cos = dot(ray, sun);
    let disk = smoothstep(cos(0.010), cos(0.004), sun_cos)
        * smoothstep(-0.08, 0.02, sun.y);
    let halo = pow(max(sun_cos, 0.0), 48.0) * 0.055;
    let moon_color = vec3<f32>(0.48, 0.62, 1.0);
    let day_sun_color = vec3<f32>(1.0, 0.84, 0.64);
    let dusk_sun_color = vec3<f32>(1.0, 0.34, 0.12);
    let sun_color = mix(mix(moon_color, day_sun_color, daylight), dusk_sun_color, dusk);
    color += sun_color * (disk * sun_radiance + halo * min(sun_radiance, 1.5));

    // Multi-layer procedural Australian cloud dome; omitted at night/space views.
    let cloud_day_mask = smoothstep(0.15, 0.35, daylight);
    if (daylight > 0.15 && ray.y > 0.015) {
        let p_high = ray.xz / (ray.y + 0.18);
        let p_mid = ray.xz / (ray.y + 0.28);

        let fair_to_clear = smoothstep(1.0, 1.55, sun_radiance);
        let storminess = 1.0 - smoothstep(0.55, 1.05, sun_radiance);
        let base_lo = mix(0.44, 0.52, fair_to_clear);
        let base_hi = mix(0.68, 0.74, fair_to_clear);
        let cum_lo = mix(base_lo, 0.24, storminess);
        let cum_hi = mix(base_hi, 0.50, storminess);

        // High-altitude wispy cirrus streaks stretched along the wind axis.
        let wind_rot = mat2x2<f32>(0.85, -0.52, 0.52, 0.85);
        let high_uv = wind_rot * p_high * vec2<f32>(0.42, 1.45);
        let high_warp = sky_fbm3(high_uv * 0.70 + vec2<f32>(3.1, 1.7));
        let cirrus_n = sky_fbm3(high_uv + vec2<f32>(high_warp * 0.90, high_warp * 0.35));
        let cirrus_density = smoothstep(0.46, 0.78, cirrus_n) * mix(0.44, 0.22, storminess);

        // Mid-altitude billowing cumulus / stratocumulus deck with 1-tap sun self-shadowing.
        let mid_uv = p_mid * 0.62 + vec2<f32>(4.7, -2.3);
        let mid_warp = sky_fbm3(mid_uv * 1.15 + vec2<f32>(11.2, 6.4));
        let warped_mid = mid_uv + vec2<f32>(mid_warp * 0.45, -mid_warp * 0.35);
        let cum_shape = sky_fbm4(warped_mid);
        let cum_density = smoothstep(cum_lo, cum_hi, cum_shape);
        let cum_sun_sample = sky_fbm3(warped_mid + sun.xz * 0.16);
        let self_shadow = clamp(1.0 - smoothstep(cum_lo, cum_hi + 0.08, cum_sun_sample) * 0.75, 0.18, 1.0);

        let forward_scatter = pow(max(sun_cos, 0.0), 8.0) * 0.55 + pow(max(sun_cos, 0.0), 42.0) * 0.65;
        let sun_boost = min(max(sun_radiance, 0.35), 1.45);
        let lit_day = mix(vec3<f32>(0.98, 0.97, 0.94), vec3<f32>(0.76, 0.80, 0.85), storminess);
        let lit_col = mix(lit_day, vec3<f32>(1.0, 0.58, 0.30), dusk);
        let base_day = mix(vec3<f32>(0.48, 0.55, 0.65), vec3<f32>(0.22, 0.26, 0.33), storminess);
        let base_col = mix(base_day, vec3<f32>(0.36, 0.28, 0.34), dusk);
        let rim = (1.0 - cum_density * 0.65) * forward_scatter * mix(0.75, 1.15, storminess);
        let cum_color = mix(base_col, lit_col, clamp(self_shadow * 0.85 + 0.15, 0.0, 1.0))
            + sun_color * rim * sun_boost * 0.55;

        let cirrus_col = mix(vec3<f32>(0.94, 0.96, 1.0), vec3<f32>(1.0, 0.68, 0.44), dusk)
            + sun_color * forward_scatter * 0.22;

        let horizon_fade = smoothstep(0.015, 0.16, ray.y);
        let aerial = 1.0 - smoothstep(0.02, 0.32, ray.y);
        let cirrus_final = mix(cirrus_col, horizon, aerial * 0.65);
        let cum_final = mix(cum_color, horizon, aerial * 0.55);
        color = mix(color, cirrus_final, clamp(cirrus_density * horizon_fade * cloud_day_mask, 0.0, 0.72));
        color = mix(color, cum_final, clamp(cum_density * horizon_fade * cloud_day_mask * 0.94, 0.0, 0.94));
    }

    return vec4<f32>(color, 1.0);
}
