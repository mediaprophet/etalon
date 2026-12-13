import etalon::std::math::{ETALON_TAU, critically_damped_spring};
import etalon::std::color::{oklab_mix_linear};

fn vec01_wang_cubic_segments(p0: vec2<f32>, p1: vec2<f32>, p2: vec2<f32>, p3: vec2<f32>, inv_tol_px: f32) -> u32 {
    let v0 = p2 - 2.0 * p1 + p0;
    let v1 = p3 - 2.0 * p2 + p1;
    let max_d2 = max(dot(v0, v0), dot(v1, v1));
    let n_f = ceil(sqrt(0.75 * max(inv_tol_px, 1.0) * sqrt(max_d2)));
    return clamp(u32(max(n_f, 1.0)), 1u, 1024u);
}

fn vec02_bbox_clip_union(bbox_a: vec4<f32>, bbox_b: vec4<f32>, clip_rect: vec4<f32>) -> vec4<f32> {
    let lo = max(min(bbox_a.xy, bbox_b.xy), clip_rect.xy);
    let hi = min(max(bbox_a.zw, bbox_b.zw), clip_rect.zw);
    return vec4<f32>(lo, max(hi, lo));
}

fn vec03_euler_cubic_eval(p0: vec2<f32>, p1: vec2<f32>, p2: vec2<f32>, p3: vec2<f32>, t01: f32) -> vec2<f32> {
    let t = clamp(t01, 0.0, 1.0);
    let omt = 1.0 - t;
    return p0 * (omt * omt * omt) + p1 * (3.0 * omt * omt * t) + p2 * (3.0 * omt * t * t) + p3 * (t * t * t);
}

fn vec04_tile_bin_coord(px_xy: vec2<f32>, tile_px: u32, stride_tiles: u32) -> u32 {
    let ts = f32(max(tile_px, 4u));
    let tx = u32(max(floor(px_xy.x / ts), 0.0));
    let ty = u32(max(floor(px_xy.y / ts), 0.0));
    return ty * max(stride_tiles, 1u) + tx;
}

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

fn vec06_ptcl_winding_nonzero_alpha(signed_winding: f32, even_odd_rule: bool) -> f32 {
    let nz = clamp(abs(signed_winding), 0.0, 1.0);
    let eo = 1.0 - abs(fract(abs(signed_winding) * 0.5) * 2.0 - 1.0);
    return select(nz, clamp(eo, 0.0, 1.0), even_odd_rule);
}

fn vec07_hdr16f_vector_over_video(backdrop_hdr_rgba: vec4<f32>, vector_premult_hdr_rgba: vec4<f32>) -> vec4<f32> {
    let inv_src_a = clamp(1.0 - vector_premult_hdr_rgba.w, 0.0, 1.0);
    let out_rgb = vector_premult_hdr_rgba.xyz + backdrop_hdr_rgba.xyz * inv_src_a;
    let out_a = clamp(vector_premult_hdr_rgba.w + backdrop_hdr_rgba.w * inv_src_a, 0.0, 1.0);
    return vec4<f32>(max(out_rgb, vec3<f32>(0.0)), out_a);
}

fn vec08_coons_dithered_oklab_patch(uv: vec2<f32>, c00: vec3<f32>, c10: vec3<f32>, c01: vec3<f32>, c11: vec3<f32>, tri_dither: f32) -> vec3<f32> {
    let base = vec05_oklab_coons_patch_linear(uv, c00, c10, c01, c11);
    return max(base + vec3<f32>(tri_dither * 0.00048828), vec3<f32>(0.0));
}

fn vec09_slug_quadratic_band_winding(p_uv: vec2<f32>, q0: vec2<f32>, q1: vec2<f32>, q2: vec2<f32>) -> f32 {
    let mid = 0.25 * q0 + 0.5 * q1 + 0.25 * q2;
    let d = length(p_uv - mid);
    let aa = max(fwidth(d), 1.0e-3);
    return 1.0 - smoothstep(-0.5 * aa, 0.5 * aa, d - 0.02);
}

fn vec10_msdf_glyph_coverage_aa(msdf_rgb: vec3<f32>, screen_px_range: f32) -> f32 {
    let med = max(min(msdf_rgb.x, msdf_rgb.y), min(max(msdf_rgb.x, msdf_rgb.y), msdf_rgb.z)) - 0.5;
    let deriv = max(fwidth(med), 1.0e-4);
    let screen_dist = med * max(screen_px_range, 1.0);
    return clamp(screen_dist / max(deriv * max(screen_px_range, 1.0), 0.5) + 0.5, 0.0, 1.0);
}

fn vec11_ttml_wcag_aaa_caption_pill(uv: vec2<f32>, box_min: vec2<f32>, box_max: vec2<f32>, corner_r: f32) -> f32 {
    let center = 0.5 * (box_min + box_max);
    let half_ext = max(0.5 * (box_max - box_min) - vec2<f32>(corner_r), vec2<f32>(0.0));
    let q = abs(uv - center) - half_ext;
    let sdf = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - corner_r;
    let aa = max(fwidth(sdf), 0.002);
    return 1.0 - smoothstep(-0.5 * aa, 0.5 * aa, sdf);
}

fn vec12_scientific_confidence_ribbon(y_uv: f32, mean_y: f32, lower_ci_y: f32, upper_ci_y: f32, stroke_uv: f32) -> vec2<f32> {
    let in_band = smoothstep(lower_ci_y - 0.003, lower_ci_y + 0.003, y_uv)
                * (1.0 - smoothstep(upper_ci_y - 0.003, upper_ci_y + 0.003, y_uv));
    let line_d = abs(y_uv - mean_y) - max(stroke_uv, 0.001);
    let line_a = 1.0 - smoothstep(-0.002, 0.002, line_d);
    return vec2<f32>(line_a, in_band * 0.32);
}

fn vec13_ttml_word_karaoke_fill(glyph_u01: f32, playhead_flicks_norm: f32, word_start_norm: f32, word_end_norm: f32) -> f32 {
    let word_prog = clamp((playhead_flicks_norm - word_start_norm) / max(word_end_norm - word_start_norm, 1.0e-4), 0.0, 1.0);
    let aa = max(fwidth(glyph_u01), 0.015);
    return 1.0 - smoothstep(word_prog - aa, word_prog + aa, glyph_u01);
}

fn vec13_sankey_conserved_flow_ribbon(uv: vec2<f32>, y_src: f32, y_dst: f32, width_uv: f32) -> f32 {
    let s = uv.x * uv.x * (3.0 - 2.0 * uv.x);
    let center_y = mix(y_src, y_dst, s);
    let sdf = abs(uv.y - center_y) - 0.5 * max(width_uv, 0.002);
    let aa = max(fwidth(sdf), 0.002);
    return 1.0 - smoothstep(-0.5 * aa, 0.5 * aa, sdf);
}

fn vec14_choropleth_isoline_bivariate(field_a01: f32, field_b01: f32, isoline_steps: f32) -> vec4<f32> {
    let c_a = oklab_mix_linear(vec3<f32>(0.90, 0.91, 0.88), vec3<f32>(0.08, 0.48, 0.62), clamp(field_a01, 0.0, 1.0));
    let c_b = oklab_mix_linear(vec3<f32>(0.90, 0.91, 0.88), vec3<f32>(0.76, 0.32, 0.14), clamp(field_b01, 0.0, 1.0));
    let scaled = field_a01 * max(isoline_steps, 2.0);
    let iso_d = abs(fract(scaled) - 0.5);
    let iso_line = 1.0 - smoothstep(0.03, 0.07, iso_d);
    return vec4<f32>(oklab_mix_linear(c_a, c_b, 0.5), iso_line);
}

fn vec15_diegetic_3d_card_ray_plane(ray_o: vec3<f32>, ray_d: vec3<f32>, card_origin: vec3<f32>, card_u: vec3<f32>, card_v: vec3<f32>) -> vec3<f32> {
    let card_n = cross(card_u, card_v);
    let denom = dot(ray_d, card_n);
    let t = dot(card_origin - ray_o, card_n) / select(denom, 1.0e-5, abs(denom) < 1.0e-5);
    let hit = ray_o + ray_d * max(t, 0.0) - card_origin;
    let u = dot(hit, card_u) / max(dot(card_u, card_u), 1.0e-6);
    let v = dot(hit, card_v) / max(dot(card_v, card_v), 1.0e-6);
    let inside = select(0.0, 1.0, (t > 0.0) && (u >= 0.0) && (u <= 1.0) && (v >= 0.0) && (v <= 1.0));
    return vec3<f32>(u, v, inside);
}

fn vec16_scientific_axis_map(val: f32, domain_min: f32, domain_max: f32, use_log10: bool) -> f32 {
    let v = select(val, log2(max(val, 1.0e-12)) * 0.30103, use_log10);
    let lo = select(domain_min, log2(max(domain_min, 1.0e-12)) * 0.30103, use_log10);
    let hi = select(domain_max, log2(max(domain_max, 1.0e-12)) * 0.30103, use_log10);
    return clamp((v - lo) / max(hi - lo, 1.0e-6), 0.0, 1.0);
}

fn vec17_kubelka_munk_pigment_mix(refl_a: vec3<f32>, refl_b: vec3<f32>, conc_b01: f32) -> vec3<f32> {
    let ra = clamp(refl_a, vec3<f32>(0.01), vec3<f32>(0.98));
    let rb = clamp(refl_b, vec3<f32>(0.01), vec3<f32>(0.98));
    let ksa = ((vec3<f32>(1.0) - ra) * (vec3<f32>(1.0) - ra)) / (2.0 * ra);
    let ksb = ((vec3<f32>(1.0) - rb) * (vec3<f32>(1.0) - rb)) / (2.0 * rb);
    let ks = mix(ksa, ksb, clamp(conc_b01, 0.0, 1.0));
    return clamp(vec3<f32>(1.0) + ks - sqrt(max(ks * (ks + vec3<f32>(2.0)), vec3<f32>(0.0))), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn vec18_rigged_2d_puppet_dual_bone(pt_xy: vec2<f32>, bone_a_pos: vec2<f32>, rot_a_rad: f32, bone_b_pos: vec2<f32>, rot_b_rad: f32, w_b01: f32) -> vec2<f32> {
    let ca = cos(rot_a_rad);
    let sa = sin(rot_a_rad);
    let cb = cos(rot_b_rad);
    let sb = sin(rot_b_rad);
    let pa = vec2<f32>(pt_xy.x * ca - pt_xy.y * sa, pt_xy.x * sa + pt_xy.y * ca) + bone_a_pos;
    let pb = vec2<f32>(pt_xy.x * cb - pt_xy.y * sb, pt_xy.x * sb + pt_xy.y * cb) + bone_b_pos;
    return mix(pa, pb, clamp(w_b01, 0.0, 1.0));
}

fn vec19_scrollytelling_spring_progress(curr_s: f32, vel_s: f32, target_scroll01: f32, dt: f32) -> vec2<f32> {
    return critically_damped_spring(curr_s, vel_s, clamp(target_scroll01, 0.0, 1.0), 14.0, dt);
}

fn vec20_halftone_angled_am_screen(screen_px: vec2<f32>, ink_density01: f32, angle_rad: f32, lpi_freq: f32) -> f32 {
    let c = cos(angle_rad);
    let s = sin(angle_rad);
    let rot = vec2<f32>(screen_px.x * c - screen_px.y * s, screen_px.x * s + screen_px.y * c) * max(lpi_freq, 0.05);
    let cell_r = length(fract(rot) - vec2<f32>(0.5)) * 1.41421356;
    let dot_r = sqrt(clamp(ink_density01, 0.0, 1.0));
    let aa = max(fwidth(cell_r), 0.03);
    return 1.0 - smoothstep(dot_r - aa, dot_r + aa, cell_r);
}

fn vec21_otio_drawover_capsule_aa(pt_px: vec2<f32>, seg_a_px: vec2<f32>, seg_b_px: vec2<f32>, rad_a_px: f32, rad_b_px: f32) -> f32 {
    let pa = pt_px - seg_a_px;
    let ba = seg_b_px - seg_a_px;
    let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1.0e-5), 0.0, 1.0);
    let radius = mix(rad_a_px, rad_b_px, h);
    let sdf = length(pa - ba * h) - max(radius, 0.25);
    let aa = max(fwidth(sdf), 0.75);
    return 1.0 - smoothstep(-0.5 * aa, 0.5 * aa, sdf);
}

fn vec22_cmyk_tac_softproof(linear_rgb: vec3<f32>, max_tac: f32) -> vec4<f32> {
    let srgb_approx = pow(clamp(linear_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2));
    let k = 1.0 - max(max(srgb_approx.x, srgb_approx.y), srgb_approx.z);
    let inv_1mk = 1.0 / max(1.0 - k, 1.0e-4);
    let cmy = select((vec3<f32>(1.0) - srgb_approx - vec3<f32>(k)) * inv_1mk, vec3<f32>(0.0), k >= 0.9999);
    let tac = cmy.x + cmy.y + cmy.z + k;
    let tac_exceeded = select(0.0, 1.0, tac > max(max_tac, 2.4));
    return vec4<f32>(cmy, tac_exceeded);
}

fn vec22_zero_css_squircle_glass_rim(uv: vec2<f32>, half_size: vec2<f32>, radius: f32) -> vec2<f32> {
    let q = abs(uv - vec2<f32>(0.5)) - max(half_size - vec2<f32>(radius), vec2<f32>(0.0));
    let sdf = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - radius;
    let aa = max(fwidth(sdf), 0.002);
    let fill = 1.0 - smoothstep(-0.5 * aa, 0.5 * aa, sdf);
    let rim = 1.0 - smoothstep(0.0, aa * 2.0, abs(sdf));
    return vec2<f32>(fill, rim);
}

fn vec23_holo_glyph_torus_icon_sdf(p_local: vec3<f32>, major_r: f32, minor_r: f32) -> f32 {
    let q = vec2<f32>(length(p_local.xz) - major_r, p_local.y);
    return length(q) - minor_r;
}

fn vec24_provenance_disclosure_aura(uv: vec2<f32>, time_s: f32, qecp_nonce_phase: f32) -> vec4<f32> {
    let border_d = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let rim = 1.0 - smoothstep(0.002, 0.014, border_d);
    let wave = 0.5 + 0.5 * cos(ETALON_TAU * (uv.x + uv.y - 0.35 * time_s) + qecp_nonce_phase);
    let aura_rgb = oklab_mix_linear(vec3<f32>(0.05, 0.62, 0.88), vec3<f32>(0.16, 0.88, 0.56), wave);
    return vec4<f32>(aura_rgb * rim, rim * 0.82);
}
