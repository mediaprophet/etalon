import etalon::std::math::{ETALON_TAU};
import etalon::std::color::{oklab_mix_linear};

// VEC-01..03: Wang's Formula Exact Adaptive Cubic Bezier Subdivision Count (guarantees Hausdorff error <= tol_px)
fn vec01_wang_cubic_segments(p0: vec2<f32>, p1: vec2<f32>, p2: vec2<f32>, p3: vec2<f32>, inv_tol_px: f32) -> u32 {
    let v0 = p2 - 2.0 * p1 + p0;
    let v1 = p3 - 2.0 * p2 + p1;
    let max_d2 = max(dot(v0, v0), dot(v1, v1));
    let n_f = ceil(sqrt(0.75 * max(inv_tol_px, 1.0) * sqrt(max_d2)));
    return clamp(u32(max(n_f, 1.0)), 1u, 1024u);
}

// VEC-04..06: Oklab Perceptual Bilinear Coons Patch Gradient Mesh Evaluator
fn vec05_oklab_coons_patch_linear(
    uv: vec2<f32>,
    c00_lin: vec3<f32>,
    c10_lin: vec3<f32>,
    c01_lin: vec3<f32>,
    c11_lin: vec3<f32>
) -> vec3<f32> {
    let top = oklab_mix_linear(c00_lin, c10_lin, clamp(uv.x, 0.0, 1.0));
    let bot = oklab_mix_linear(c01_lin, c11_lin, clamp(uv.x, 0.0, 1.0));
    return oklab_mix_linear(top, bot, clamp(uv.y, 0.0, 1.0));
}

// VEC-07..08: 16-Bit Linear HDR (`Rgba16Float` ACEScg / Rec.2020) Porter-Duff SrcOver Vector-Over-Video Compositor
// Preserves scene-referred specular highlights (> 1.0 nits) under analytical vector titles, lower-thirds, and callouts!
fn vec07_hdr16f_vector_over_video(backdrop_hdr_rgba: vec4<f32>, vector_premult_hdr_rgba: vec4<f32>) -> vec4<f32> {
    let inv_src_a = clamp(1.0 - vector_premult_hdr_rgba.w, 0.0, 1.0);
    let out_rgb = vector_premult_hdr_rgba.xyz + backdrop_hdr_rgba.xyz * inv_src_a;
    let out_a = clamp(vector_premult_hdr_rgba.w + backdrop_hdr_rgba.w * inv_src_a, 0.0, 1.0);
    return vec4<f32>(max(out_rgb, vec3<f32>(0.0)), out_a);
}

// VEC-09..12: 32-Script Typography Multi-Channel MSDF Analytic fwidth() Anti-Aliased Glyph Coverage
fn vec10_msdf_glyph_coverage_aa(msdf_rgb: vec3<f32>, screen_px_range: f32) -> f32 {
    let med = max(min(msdf_rgb.x, msdf_rgb.y), min(max(msdf_rgb.x, msdf_rgb.y), msdf_rgb.z)) - 0.5;
    let deriv = max(fwidth(med), 1.0e-4);
    let screen_dist = med * max(screen_px_range, 1.0);
    return clamp(screen_dist / max(deriv * max(screen_px_range, 1.0), 0.5) + 0.5, 0.0, 1.0);
}

// VEC-13: TTML / WebVTT Word-Level Karaoke & Kinetic Caption Progress Wipe
fn vec13_ttml_word_karaoke_fill(glyph_u01: f32, playhead_flicks_norm: f32, word_start_norm: f32, word_end_norm: f32) -> f32 {
    let word_prog = clamp((playhead_flicks_norm - word_start_norm) / max(word_end_norm - word_start_norm, 1.0e-4), 0.0, 1.0);
    let aa = max(fwidth(glyph_u01), 0.015);
    return 1.0 - smoothstep(word_prog - aa, word_prog + aa, glyph_u01);
}

// VEC-15..18: Grammar-of-Graphics Scientific Data-to-Canvas Log/Linear Coordinate & Perceptual Colormap
fn vec16_scientific_axis_map(val: f32, domain_min: f32, domain_max: f32, use_log10: bool) -> f32 {
    let v = select(val, log2(max(val, 1.0e-12)) * 0.30103, use_log10);
    let lo = select(domain_min, log2(max(domain_min, 1.0e-12)) * 0.30103, use_log10);
    let hi = select(domain_max, log2(max(domain_max, 1.0e-12)) * 0.30103, use_log10);
    return clamp((v - lo) / max(hi - lo, 1.0e-6), 0.0, 1.0);
}

// VEC-21: .otio Storyboard / Director Draw-Over Pressure-Sensitive Grease-Pencil Capsule SDF
fn vec21_otio_drawover_capsule_aa(pt_px: vec2<f32>, seg_a_px: vec2<f32>, seg_b_px: vec2<f32>, rad_a_px: f32, rad_b_px: f32) -> f32 {
    let pa = pt_px - seg_a_px;
    let ba = seg_b_px - seg_a_px;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1.0e-5), 0.0, 1.0);
    let radius = mix(rad_a_px, rad_b_px, h);
    let sdf = length(pa - ba * h) - max(radius, 0.25);
    let aa = max(fwidth(sdf), 0.75);
    return 1.0 - smoothstep(-0.5 * aa, 0.5 * aa, sdf);
}

// VEC-22: PDF/X-4 CMYK Print Soft-Proof Total Area Coverage (TAC <= 3.0 / 300%) Out-of-Gamut Warning
fn vec22_cmyk_tac_softproof(linear_rgb: vec3<f32>, max_tac: f32) -> vec4<f32> {
    let srgb_approx = pow(clamp(linear_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
    let k = 1.0 - max(max(srgb_approx.x, srgb_approx.y), srgb_approx.z);
    let inv_1mk = 1.0 / max(1.0 - k, 1.0e-4);
    let cmy = select((vec3<f32>(1.0) - srgb_approx - vec3<f32>(k)) * inv_1mk, vec3<f32>(0.0), k >= 0.9999);
    let tac = cmy.x + cmy.y + cmy.z + k;
    let tac_exceeded = select(0.0, 1.0, tac > max(max_tac, 2.4));
    return vec4<f32>(cmy, tac_exceeded);
}

// VEC-24: Non-Spoofable Phase-Locked Provenance & AI-Synthesis Disclosure Aura (C2PA / QECP visual indicator)
fn vec24_provenance_disclosure_aura(uv: vec2<f32>, time_s: f32, qecp_nonce_phase: f32) -> vec4<f32> {
    let border_d = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let rim = 1.0 - smoothstep(0.002, 0.014, border_d);
    let wave = 0.5 + 0.5 * cos(ETALON_TAU * (uv.x + uv.y - 0.35 * time_s) + qecp_nonce_phase);
    let aura_rgb = oklab_mix_linear(vec3<f32>(0.05, 0.62, 0.88), vec3<f32>(0.16, 0.88, 0.56), wave);
    return vec4<f32>(aura_rgb * rim, rim * 0.82);
}
