import etalon::std::noise::{triangular_dither_rgb};

fn linear_to_srgb_exact(c_in: vec3<f32>) -> vec3<f32> {
    let c = max(c_in, vec3<f32>(0.0));
    let lo = c * 12.92;
    let hi = fma(pow(c, vec3<f32>(1.0 / 2.4)), vec3<f32>(1.055), vec3<f32>(-0.055));
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn srgb_to_linear_exact(c_in: vec3<f32>) -> vec3<f32> {
    let c = clamp(c_in, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = c * (1.0 / 12.92);
    let hi = pow((c + vec3<f32>(0.055)) * (1.0 / 1.055), vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn linear_srgb_to_oklab(c_in: vec3<f32>) -> vec3<f32> {
    let c = max(c_in, vec3<f32>(0.0));
    let l = pow(dot(c, vec3<f32>(0.4122214708, 0.5363325363, 0.0514459929)), 1.0 / 3.0);
    let m = pow(dot(c, vec3<f32>(0.2119034982, 0.6806995451, 0.1073969566)), 1.0 / 3.0);
    let s = pow(dot(c, vec3<f32>(0.0883024619, 0.2817188376, 0.6299787005)), 1.0 / 3.0);
    let lms = vec3<f32>(l, m, s);
    return vec3<f32>(
        dot(lms, vec3<f32>(0.2104542553, 0.7936177850, -0.0040720468)),
        dot(lms, vec3<f32>(1.9779984951, -2.4285922050, 0.4505937099)),
        dot(lms, vec3<f32>(0.0259040371, 0.7827717662, -0.8086757660))
    );
}

fn oklab_to_linear_srgb(lab: vec3<f32>) -> vec3<f32> {
    let l_ = dot(lab, vec3<f32>(1.0, 0.3963377774, 0.2158037573));
    let m_ = dot(lab, vec3<f32>(1.0, -0.1055613458, -0.0638541728));
    let s_ = dot(lab, vec3<f32>(1.0, -0.0894841775, -1.2914855480));
    let lms = vec3<f32>(l_ * l_ * l_, m_ * m_ * m_, s_ * s_ * s_);
    return max(
        vec3<f32>(
            dot(lms, vec3<f32>(4.0767416621, -3.3077115913, 0.2309699292)),
            dot(lms, vec3<f32>(-1.2684380046, 2.6097574011, -0.3413193965)),
            dot(lms, vec3<f32>(-0.0041960863, -0.7034186147, 1.7076147010))
        ),
        vec3<f32>(0.0)
    );
}

fn oklab_mix_linear(rgb_a: vec3<f32>, rgb_b: vec3<f32>, t: f32) -> vec3<f32> {
    let lab_a = linear_srgb_to_oklab(rgb_a);
    let lab_b = linear_srgb_to_oklab(rgb_b);
    return oklab_to_linear_srgb(mix(lab_a, lab_b, clamp(t, 0.0, 1.0)));
}

fn grade_oklab_perceptual(scene_linear: vec3<f32>, exposure_ev: f32, contrast: f32, chroma_boost: f32) -> vec3<f32> {
    let exposed = max(scene_linear, vec3<f32>(0.0)) * exp2(clamp(exposure_ev, -8.0, 8.0));
    var lab = linear_srgb_to_oklab(exposed);
    let pivot = 0.62;
    lab.x = max(fma(lab.x - pivot, max(contrast, 0.1), pivot), 0.0);
    let chroma_scale = max(chroma_boost, 0.0);
    lab.y *= chroma_scale;
    lab.z *= chroma_scale;
    return oklab_to_linear_srgb(lab);
}

fn tonemap_pbr_neutral_branchless(c_in: vec3<f32>) -> vec3<f32> {
    let c0 = max(c_in, vec3<f32>(0.0));
    let x = min(c0.r, min(c0.g, c0.b));
    let offset = select(0.04, fma(-6.25 * x, x, x), x < 0.08);
    let c = max(c0 - vec3<f32>(offset), vec3<f32>(0.0));
    let peak = max(c.r, max(c.g, c.b));
    let start_comp = 0.76;
    let d = 1.0 - start_comp;
    let safe_peak = max(peak, start_comp + 1.0e-5);
    let new_peak = 1.0 - (d * d) / (safe_peak + d - start_comp);
    let compressed = c * (new_peak / safe_peak);
    let g = 1.0 - 1.0 / fma(0.15, safe_peak - new_peak, 1.0);
    let rolled = mix(compressed, vec3<f32>(new_peak), g);
    return select(rolled, c, peak < start_comp);
}

fn agx_default_contrast_approx(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return fma(vec3<f32>(15.5), x4 * x2,
        fma(vec3<f32>(-40.14), x4 * x,
        fma(vec3<f32>(31.96), x4,
        fma(vec3<f32>(-6.868), x2 * x,
        fma(vec3<f32>(0.4298), x2,
        fma(vec3<f32>(0.1191), x, vec3<f32>(-0.00232)))))));
}

fn tonemap_agx_punchy(c_in: vec3<f32>) -> vec3<f32> {
    let v = max(c_in, vec3<f32>(1.0e-6));
    let agx_in = vec3<f32>(
        dot(v, vec3<f32>(0.842479062253094, 0.0784335999999992, 0.0792237451477643)),
        dot(v, vec3<f32>(0.0423282422610123, 0.878468636469772, 0.0791661274605434)),
        dot(v, vec3<f32>(0.0423756549057051, 0.0784336, 0.879142973793104))
    );
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    let ev = clamp((log2(max(agx_in, vec3<f32>(1.0e-6))) - vec3<f32>(min_ev)) / (max_ev - min_ev), vec3<f32>(0.0), vec3<f32>(1.0));
    let curved = clamp(agx_default_contrast_approx(ev), vec3<f32>(0.0), vec3<f32>(1.0));

    let luma = dot(curved, vec3<f32>(0.2126, 0.7152, 0.0722));
    let punchy = pow(max(vec3<f32>(luma) + (curved - vec3<f32>(luma)) * 1.24, vec3<f32>(0.0)), vec3<f32>(1.18));

    let agx_out = vec3<f32>(
        dot(punchy, vec3<f32>(1.19687900512017, -0.0980208811401368, -0.0990297440797205)),
        dot(punchy, vec3<f32>(-0.0528968517574562, 1.15190312990417, -0.0989611768448433)),
        dot(punchy, vec3<f32>(-0.0529716355144438, -0.0980434501171241, 1.15107367264116))
    );
    return clamp(srgb_to_linear_exact(clamp(agx_out, vec3<f32>(0.0), vec3<f32>(1.0))), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tonemap_aces_filmic_hill(c_in: vec3<f32>) -> vec3<f32> {
    let v = max(c_in, vec3<f32>(0.0));
    let aces_in = vec3<f32>(
        dot(v, vec3<f32>(0.59719, 0.35458, 0.04823)),
        dot(v, vec3<f32>(0.07600, 0.90834, 0.01566)),
        dot(v, vec3<f32>(0.02840, 0.13383, 0.83777))
    );
    let a = aces_in * (aces_in + vec3<f32>(0.0245786)) - vec3<f32>(0.000090537);
    let b = aces_in * fma(aces_in, vec3<f32>(0.983729), vec3<f32>(0.4329510)) + vec3<f32>(0.238081);
    let rrt = a / max(b, vec3<f32>(1.0e-6));
    let aces_out = vec3<f32>(
        dot(rrt, vec3<f32>(1.60475, -0.53108, -0.07367)),
        dot(rrt, vec3<f32>(-0.10208, 1.10813, -0.00605)),
        dot(rrt, vec3<f32>(-0.00327, -0.07276, 1.07602))
    );
    return clamp(aces_out, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn master_display_output(
    scene_linear: vec3<f32>,
    tonemap_mode: u32,
    pixel_xy: vec2<f32>,
    frame_index: f32,
    dither_strength: f32,
    encode_srgb: bool
) -> vec3<f32> {
    let agx = tonemap_agx_punchy(scene_linear);
    let aces = tonemap_aces_filmic_hill(scene_linear);
    let pbr_n = tonemap_pbr_neutral_branchless(scene_linear);
    let mapped_01 = select(agx, aces, tonemap_mode == 1u);
    let display_linear = select(mapped_01, pbr_n, tonemap_mode == 2u);
    let encoded = select(display_linear, linear_to_srgb_exact(display_linear), encode_srgb);
    return clamp(encoded + triangular_dither_rgb(pixel_xy, frame_index, dither_strength), vec3<f32>(0.0), vec3<f32>(1.0));
}
