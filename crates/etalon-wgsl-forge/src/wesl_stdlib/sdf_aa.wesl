fn aa_sdf_coverage(sd: f32) -> f32 {
    let fw = max(fwidth(sd), 1.0e-5);
    return 1.0 - smoothstep(-0.5 * fw, 0.5 * fw, sd);
}

fn aa_sdf_stroke(sd: f32, half_width: f32) -> f32 {
    let d = abs(sd) - half_width;
    let fw = max(fwidth(sd), 1.0e-5);
    return 1.0 - smoothstep(-0.5 * fw, 0.5 * fw, d);
}

fn aa_isoline_rings(scalar_field: f32, spacing: f32, width_px: f32) -> f32 {
    let scaled = scalar_field / max(spacing, 1.0e-5);
    let fw = max(fwidth(scaled), 1.0e-5);
    let dist_px = abs(fract(scaled - 0.5) - 0.5) / fw;
    let fade = 1.0 - smoothstep(0.35, 0.85, fw);
    return (1.0 - smoothstep(width_px * 0.5 - 0.5, width_px * 0.5 + 0.5, dist_px)) * fade;
}

fn aa_pristine_grid2d(uv: vec2<f32>, line_width_uv: vec2<f32>) -> f32 {
    let dx = dpdx(uv);
    let dy = dpdy(uv);
    let uv_deriv = vec2<f32>(length(vec2<f32>(dx.x, dy.x)), length(vec2<f32>(dx.y, dy.y)));
    let safe_deriv = max(uv_deriv, vec2<f32>(1.0e-5));
    let target_w = clamp(line_width_uv, vec2<f32>(0.001), vec2<f32>(0.5));
    let draw_w = clamp(target_w, safe_deriv, vec2<f32>(0.5));
    let line_aa = safe_deriv * 1.5;
    let grid_uv = 1.0 - abs(fract(uv) * 2.0 - 1.0);
    var grid2 = 1.0 - smoothstep(draw_w - line_aa, draw_w + line_aa, grid_uv);
    grid2 *= clamp(target_w / max(draw_w, vec2<f32>(1.0e-5)), vec2<f32>(0.0), vec2<f32>(1.0));
    grid2 = mix(grid2, target_w, clamp(uv_deriv * 2.0 - 1.0, vec2<f32>(0.0), vec2<f32>(1.0)));
    return mix(grid2.x, 1.0, grid2.y);
}

fn smin_cubic(a: f32, b: f32, k: f32) -> f32 {
    let ks = max(k, 1.0e-5);
    let h = max(ks - abs(a - b), 0.0) / ks;
    return min(a, b) - h * h * h * ks * (1.0 / 6.0);
}

fn smax_cubic(a: f32, b: f32, k: f32) -> f32 {
    return -smin_cubic(-a, -b, k);
}

fn sd_box3(p: vec3<f32>, b: vec3<f32>) -> f32 {
    let q = abs(p) - b;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

fn sd_torus(p: vec3<f32>, t: vec2<f32>) -> f32 {
    let q = vec2<f32>(length(p.xz) - t.x, p.y);
    return length(q) - t.y;
}

fn sd_capsule(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, r: f32) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1.0e-6), 0.0, 1.0);
    return length(pa - ba * h) - r;
}

fn sd_cylinder_y(p: vec3<f32>, h: f32, r: f32) -> f32 {
    let d = abs(vec2<f32>(length(p.xz), p.y)) - vec2<f32>(r, h);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0)));
}
