import etalon::anvil::overrides;
import etalon::std::containers::{ArtisticDebugUniforms};
import etalon::std::math::{
    fullscreen_triangle_ndc, fullscreen_triangle_uv
};
import etalon::std::color::{
    grade_oklab_perceptual, master_display_output
};
import etalon::std::sdf_aa::{aa_sdf_coverage, aa_sdf_stroke, aa_pristine_grid2d};
import etalon::std::emf_core::{
    EMF_STANDPOINT_PHOTOPIC_CIE1931,
    emf_stratified_hero_wavelengths4
};
import etalon::std::emf_optics::{
    emf_cauchy_ior4,
    emf_quan_fry_water_ior4
};
import etalon::std::emf_observer::{
    emf_wyman_cmf_y4,
    emf_radiance4_to_photopic_srgb
};

@group(0) @binding(0) var<uniform> dbg: ArtisticDebugUniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var out: VsOut;
    out.pos = vec4<f32>(fullscreen_triangle_ndc(vid), 0.0, 1.0);
    out.uv = fullscreen_triangle_uv(vid);
    return out;
}

fn sd_rounded_rect(p: vec2<f32>, half_ext: vec2<f32>, r: f32) -> f32 {
    let q = abs(p) - half_ext + vec2<f32>(r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

fn emf_monochromatic_line_srgb(center_nm: f32, width_nm: f32, lambdas_nm: vec4<f32>) -> vec3<f32> {
    let rad4 = exp(-0.5 * pow((lambdas_nm - vec4<f32>(center_nm)) / vec4<f32>(width_nm), vec4<f32>(2.0)));
    return emf_radiance4_to_photopic_srgb(rad4, lambdas_nm);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let res = max(dbg.resolution_time.xy, vec2<f32>(1.0));
    let t = dbg.resolution_time.z;
    let aspect = res.x / res.y;
    let p = vec2<f32>((in.uv.x - 0.5) * aspect, 0.5 - in.uv.y);
    let vis_lambdas = emf_stratified_hero_wavelengths4(EMF_STANDPOINT_PHOTOPIC_CIE1931, in.pos.xy, 0.0, 0.0);

    // Spectral studio backdrop projected from narrowband 465nm deep-indigo field
    let c_cyan = emf_monochromatic_line_srgb(488.0, 34.0, vis_lambdas);
    let c_amber = emf_monochromatic_line_srgb(596.0, 36.0, vis_lambdas);
    let c_emerald = emf_monochromatic_line_srgb(532.0, 32.0, vis_lambdas);
    let c_blue = emf_monochromatic_line_srgb(455.0, 38.0, vis_lambdas);

    var col = c_blue * (0.045 + 0.055 * (1.0 - in.uv.y));
    let bg_grid = aa_pristine_grid2d(p * 10.0, vec2<f32>(0.018));
    col = mix(col, c_cyan * 0.28, bg_grid * 0.42);

    // Left Card: Live .emf Cauchy Bio-Quartz Dispersion n(lambda), Quan-Fry Seawater IOR & Wyman CIE y-bar(lambda) Plot!
    let card_l_center = vec2<f32>(-0.435, 0.085);
    let card_l_half = vec2<f32>(0.395, 0.295);
    let sd_card_l = sd_rounded_rect(p - card_l_center, card_l_half, 0.026);
    let fill_l = aa_sdf_coverage(sd_card_l);
    let rim_l = aa_sdf_stroke(sd_card_l, 0.0024);
    col = mix(col, c_blue * 0.08, fill_l * 0.94);

    let plot_uv = (p - (card_l_center - card_l_half + vec2<f32>(0.038))) / (card_l_half * 2.0 - vec2<f32>(0.076));
    let in_plot = fill_l * step(0.0, plot_uv.x) * step(plot_uv.x, 1.0) * step(0.0, plot_uv.y) * step(plot_uv.y, 1.0);
    let sub_grid = aa_pristine_grid2d(plot_uv * vec2<f32>(8.0, 5.0), vec2<f32>(0.025));
    col = mix(col, c_cyan * 0.34, sub_grid * in_plot * 0.52);

    let wl_x = mix(360.0, 760.0, clamp(plot_uv.x, 0.0, 1.0));
    let n_cryst = emf_cauchy_ior4(vec4<f32>(wl_x), 1.54, 2.45e4, 1.6e9).x;
    let n_water = emf_quan_fry_water_ior4(vec4<f32>(wl_x), 18.5 + 8.0 * sin(t * 0.8), 35.0).x;
    let cmf_y = emf_wyman_cmf_y4(vec4<f32>(wl_x)).x;

    let y_cryst = clamp((n_cryst - 1.28) * 1.45, 0.08, 0.94);
    let y_water = clamp((n_water - 1.20) * 2.15, 0.08, 0.92);
    let y_cmf = clamp(0.10 + cmf_y * 0.72, 0.06, 0.94);

    let conf_w = 0.055 + 0.025 * (1.0 - plot_uv.x);
    let ribbon_cov = aa_sdf_coverage(abs(plot_uv.y - y_cryst) - conf_w) * in_plot;
    col = mix(col, c_cyan * 0.85, ribbon_cov * 0.25);

    let curve_cryst = aa_sdf_stroke(plot_uv.y - y_cryst, 0.0075) * in_plot;
    let curve_water = aa_sdf_stroke(plot_uv.y - y_water, 0.0068) * in_plot;
    let curve_cmf = aa_sdf_stroke(plot_uv.y - y_cmf, 0.0062) * in_plot;
    col = mix(col, c_cyan * 1.75, curve_cryst);
    col = mix(col, c_amber * 1.75, curve_water);
    col = mix(col, c_emerald * 1.55, curve_cmf * 0.85);
    col = mix(col, c_cyan * 0.92, rim_l * 0.88);

    // Right Card: .emf 4-Layer Wave-Optics Flow Sankey (Left 62%) + ITU-R BT.1702 Harding <3.0 Hz Safety Ring (Right 38%)
    let card_r_center = vec2<f32>(0.435, 0.085);
    let card_r_half = vec2<f32>(0.395, 0.295);
    let sd_card_r = sd_rounded_rect(p - card_r_center, card_r_half, 0.026);
    let fill_r = aa_sdf_coverage(sd_card_r);
    let rim_r = aa_sdf_stroke(sd_card_r, 0.0024);
    col = mix(col, c_blue * 0.08, fill_r * 0.94);

    let sankey_origin = card_r_center - card_r_half + vec2<f32>(0.045, 0.045);
    let sankey_size = vec2<f32>(0.45, card_r_half.y * 2.0 - 0.09);
    let r_uv = (p - sankey_origin) / sankey_size;
    let in_r = fill_r * step(0.0, r_uv.x) * step(r_uv.x, 1.0) * step(0.0, r_uv.y) * step(r_uv.y, 1.0);
    let s_ease = r_uv.x * r_uv.x * (3.0 - 2.0 * r_uv.x);
    let flow_y0 = mix(0.56, 0.80, s_ease);
    let flow_y1 = mix(0.44, 0.22, s_ease);
    let pulse = 0.82 + 0.18 * sin(r_uv.x * 14.0 - t * 2.4);
    let sankey_0 = aa_sdf_coverage(abs(r_uv.y - flow_y0) - 0.072) * in_r;
    let sankey_1 = aa_sdf_coverage(abs(r_uv.y - flow_y1) - 0.052) * in_r;
    let c_sankey0 = mix(c_cyan, c_emerald, s_ease) * pulse * 1.45;
    let c_sankey1 = mix(c_cyan, c_amber, s_ease) * pulse * 1.45;
    col = mix(col, c_sankey0, sankey_0 * 0.90);
    col = mix(col, c_sankey1, sankey_1 * 0.90);

    let node_src = aa_sdf_coverage(sd_rounded_rect(p - (sankey_origin + vec2<f32>(0.0, sankey_size.y * 0.50)), vec2<f32>(0.012, 0.075), 0.004)) * fill_r;
    let node_dst0 = aa_sdf_coverage(sd_rounded_rect(p - (sankey_origin + vec2<f32>(sankey_size.x, sankey_size.y * 0.80)), vec2<f32>(0.012, 0.046), 0.004)) * fill_r;
    let node_dst1 = aa_sdf_coverage(sd_rounded_rect(p - (sankey_origin + vec2<f32>(sankey_size.x, sankey_size.y * 0.22)), vec2<f32>(0.012, 0.036), 0.004)) * fill_r;
    col = mix(col, (c_cyan + c_emerald) * 0.95, max(node_src, max(node_dst0, node_dst1)));

    let div_x = aa_sdf_stroke(p.x - (card_r_center.x + 0.135), 0.0012) * fill_r;
    col = mix(col, c_cyan * 0.42, div_x * 0.7);
    let gauge_p = p - (card_r_center + vec2<f32>(0.265, 0.0));
    let gauge_r = length(gauge_p);
    let gauge_ring = aa_sdf_stroke(gauge_r - 0.088, 0.013) * fill_r;
    let gauge_core = aa_sdf_coverage(gauge_r - 0.036) * fill_r;
    let gauge_ang = atan2(gauge_p.y, gauge_p.x);
    let safe_arc = smoothstep(-3.14, 1.45 + 0.20 * sin(t * 1.2), gauge_ang);
    col = mix(col, mix(c_blue * 0.25, c_emerald * 1.55, safe_arc), gauge_ring);
    col = mix(col, c_emerald * 1.25, gauge_core * 0.85);
    col = mix(col, c_cyan * 0.92, rim_r * 0.88);

    let graded_canvas = grade_oklab_perceptual(
        col,
        dbg.exposure_contrast_chroma_grain.x,
        dbg.exposure_contrast_chroma_grain.y,
        dbg.exposure_contrast_chroma_grain.z
    );
    var final_srgb = master_display_output(
        graded_canvas,
        dbg.tonemap_epistemic_flags.x,
        in.pos.xy,
        t * 60.0,
        dbg.exposure_contrast_chroma_grain.w,
        true
    );

    // Bottom Strip: Pure .emf Monochromatic Spectral Sweep (415nm -> 665nm, -2.2 EV -> +4.2 EV) via Wyman CIE XYZ -> AgX / ACES / PBR-Neutral
    let strip_c = vec2<f32>(0.0, -0.345);
    let strip_h = vec2<f32>(0.830, 0.088);
    let sd_strip = sd_rounded_rect(p - strip_c, strip_h, 0.020);
    let fill_s = aa_sdf_coverage(sd_strip);
    let rim_s = aa_sdf_stroke(sd_strip, 0.0022);
    let s_uv = clamp((p - (strip_c - strip_h)) / (strip_h * 2.0), vec2<f32>(0.0), vec2<f32>(1.0));

    let sweep_wl = mix(655.0, 430.0, fract(s_uv.x * 3.0));
    let zone_ev = mix(-2.0, 4.2, s_uv.x);
    let spectral_hdr = emf_monochromatic_line_srgb(sweep_wl, 36.0, vis_lambdas) * exp2(zone_ev) * 1.45;

    let row_agx = master_display_output(spectral_hdr, 0u, in.pos.xy, t * 60.0, dbg.exposure_contrast_chroma_grain.w, true);
    let row_aces = master_display_output(spectral_hdr, 1u, in.pos.xy, t * 60.0, dbg.exposure_contrast_chroma_grain.w, true);
    let row_pbrn = master_display_output(spectral_hdr, 2u, in.pos.xy, t * 60.0, dbg.exposure_contrast_chroma_grain.w, true);
    var wedge_srgb = select(row_pbrn, row_aces, s_uv.y > 0.3333);
    wedge_srgb = select(wedge_srgb, row_agx, s_uv.y > 0.6667);
    let row_div = aa_sdf_stroke(abs(s_uv.y - 0.5) - 0.1667, 0.007);
    wedge_srgb = mix(wedge_srgb, c_blue * 0.12, row_div);

    final_srgb = mix(final_srgb, wedge_srgb, fill_s);
    final_srgb = mix(final_srgb, c_cyan * 1.05, rim_s * 0.88);
    return vec4<f32>(final_srgb, 1.0);
}
