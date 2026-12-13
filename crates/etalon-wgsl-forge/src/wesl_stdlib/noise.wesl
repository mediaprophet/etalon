fn pcg3d(v_in: vec3<u32>) -> vec3<u32> {
    var v = v_in * 1664525u + vec3<u32>(1013904223u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

fn hash22_unit(p: vec2<f32>) -> vec2<f32> {
    let u = bitcast<vec2<u32>>(vec2<i32>(floor(p)));
    let h = pcg3d(vec3<u32>(u.x, u.y, u.x ^ (u.y * 0x9E3779B9u)));
    return vec2<f32>(h.xy & vec2<u32>(0x00FFFFFFu)) * (1.0 / 16777215.0);
}

fn hash33_unit(p: vec3<f32>) -> vec3<f32> {
    let u = bitcast<vec3<u32>>(vec3<i32>(floor(p)));
    let h = pcg3d(u);
    return vec3<f32>(h & vec3<u32>(0x00FFFFFFu)) * (1.0 / 16777215.0);
}

fn simplex2d(p: vec2<f32>) -> f32 {
    let k1 = 0.366025404;
    let k2 = 0.211324865;
    let i = floor(p + (p.x + p.y) * k1);
    let a = p - i + (i.x + i.y) * k2;
    let o = step(a.yx, a.xy);
    let b = a - o + k2;
    let c = a - 1.0 + 2.0 * k2;
    let h = max(vec3<f32>(0.5) - vec3<f32>(dot(a, a), dot(b, b), dot(c, c)), vec3<f32>(0.0));
    let ga = fma(hash22_unit(i), vec2<f32>(2.0), vec2<f32>(-1.0));
    let gb = fma(hash22_unit(i + o), vec2<f32>(2.0), vec2<f32>(-1.0));
    let gc = fma(hash22_unit(i + vec2<f32>(1.0)), vec2<f32>(2.0), vec2<f32>(-1.0));
    let n = h * h * h * h * vec3<f32>(dot(a, ga), dot(b, gb), dot(c, gc));
    return dot(n, vec3<f32>(70.0));
}

fn gradient_noise3d(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * f * fma(f, fma(f, vec3<f32>(6.0), vec3<f32>(-15.0)), vec3<f32>(10.0));

    let g000 = fma(hash33_unit(i + vec3<f32>(0.0, 0.0, 0.0)), vec3<f32>(2.0), vec3<f32>(-1.0));
    let g100 = fma(hash33_unit(i + vec3<f32>(1.0, 0.0, 0.0)), vec3<f32>(2.0), vec3<f32>(-1.0));
    let g010 = fma(hash33_unit(i + vec3<f32>(0.0, 1.0, 0.0)), vec3<f32>(2.0), vec3<f32>(-1.0));
    let g110 = fma(hash33_unit(i + vec3<f32>(1.0, 1.0, 0.0)), vec3<f32>(2.0), vec3<f32>(-1.0));
    let g001 = fma(hash33_unit(i + vec3<f32>(0.0, 0.0, 1.0)), vec3<f32>(2.0), vec3<f32>(-1.0));
    let g101 = fma(hash33_unit(i + vec3<f32>(1.0, 0.0, 1.0)), vec3<f32>(2.0), vec3<f32>(-1.0));
    let g011 = fma(hash33_unit(i + vec3<f32>(0.0, 1.0, 1.0)), vec3<f32>(2.0), vec3<f32>(-1.0));
    let g111 = fma(hash33_unit(i + vec3<f32>(1.0, 1.0, 1.0)), vec3<f32>(2.0), vec3<f32>(-1.0));

    let n000 = dot(g000, f - vec3<f32>(0.0, 0.0, 0.0));
    let n100 = dot(g100, f - vec3<f32>(1.0, 0.0, 0.0));
    let n010 = dot(g010, f - vec3<f32>(0.0, 1.0, 0.0));
    let n110 = dot(g110, f - vec3<f32>(1.0, 1.0, 0.0));
    let n001 = dot(g001, f - vec3<f32>(0.0, 0.0, 1.0));
    let n101 = dot(g101, f - vec3<f32>(1.0, 0.0, 1.0));
    let n011 = dot(g011, f - vec3<f32>(0.0, 1.0, 1.0));
    let n111 = dot(g111, f - vec3<f32>(1.0, 1.0, 1.0));

    return mix(
        mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
        mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y),
        u.z
    );
}

fn worley2d_f1f2(p: vec2<f32>, jitter: f32) -> vec2<f32> {
    let n = floor(p);
    let f = fract(p);
    var f1 = 8.0;
    var f2 = 8.0;
    for (var j: i32 = -1; j <= 1; j = j + 1) {
        for (var i: i32 = -1; i <= 1; i = i + 1) {
            let g = vec2<f32>(f32(i), f32(j));
            let o = mix(vec2<f32>(0.5), hash22_unit(n + g), clamp(jitter, 0.0, 1.0));
            let r = g + o - f;
            let d = dot(r, r);
            let new_f2 = select(min(f2, d), f1, d < f1);
            let new_f1 = min(f1, d);
            f1 = new_f1;
            f2 = new_f2;
        }
    }
    return sqrt(vec2<f32>(f1, f2));
}

fn fbm2d(p_in: vec2<f32>, octaves: u32) -> f32 {
    var val = 0.0;
    var amp = 0.5;
    var p = p_in;
    let rot = mat2x2<f32>(0.80, -0.60, 0.60, 0.80);
    let count = clamp(octaves, 1u, 7u);
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        val = fma(amp, simplex2d(p), val);
        p = rot * p * 2.03 + vec2<f32>(13.7, 29.1);
        amp *= 0.5;
    }
    return val;
}

fn fbm3d(p_in: vec3<f32>, octaves: u32) -> f32 {
    var val = 0.0;
    var amp = 0.5;
    var p = p_in;
    let count = clamp(octaves, 1u, 6u);
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        val = fma(amp, gradient_noise3d(p), val);
        p = vec3<f32>(
            0.00 * p.x + 0.80 * p.y + 0.60 * p.z,
           -0.80 * p.x + 0.36 * p.y - 0.48 * p.z,
           -0.60 * p.x - 0.48 * p.y + 0.64 * p.z
        ) * 2.02 + vec3<f32>(7.3, 19.1, 11.7);
        amp *= 0.5;
    }
    return val;
}

fn domain_warped_fbm2d(p: vec2<f32>, warp_strength: f32, t: f32) -> vec3<f32> {
    let q = vec2<f32>(
        fbm2d(p + vec2<f32>(0.0, 0.0) + 0.05 * t, 4u),
        fbm2d(p + vec2<f32>(5.2, 1.3) - 0.04 * t, 4u)
    );
    let r = vec2<f32>(
        fbm2d(p + warp_strength * q + vec2<f32>(1.7, 9.2) + 0.08 * t, 4u),
        fbm2d(p + warp_strength * q + vec2<f32>(8.3, 2.8) + 0.06 * t, 4u)
    );
    let f = fbm2d(p + warp_strength * r, 5u);
    return vec3<f32>(f, length(q), length(r));
}

fn ign_noise(pixel_xy: vec2<f32>, frame_index: f32) -> f32 {
    let p = pixel_xy + 5.588238 * fract(frame_index * 0.015625) * 64.0;
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn triangular_dither_rgb(pixel_xy: vec2<f32>, frame_index: f32, strength: f32) -> vec3<f32> {
    let n0 = ign_noise(pixel_xy, frame_index);
    let n1 = ign_noise(pixel_xy + vec2<f32>(17.0, 31.0), frame_index);
    let tri = (n0 + n1 - 1.0) * (strength / 255.0);
    return vec3<f32>(tri, -tri * 0.85, tri * 0.92);
}
