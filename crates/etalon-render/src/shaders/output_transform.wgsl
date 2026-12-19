fn pbr_neutral_v1(input_color: vec3<f32>) -> vec3<f32> {
    let c0 = max(input_color, vec3<f32>(0.0));
    let min_ch = min(c0.r, min(c0.g, c0.b));
    let offset = select(0.04, fma(-6.25 * min_ch, min_ch, min_ch), min_ch < 0.08);
    let color = max(c0 - vec3<f32>(offset), vec3<f32>(0.0));

    let peak = max(color.r, max(color.g, color.b));
    let start_compression = 0.76;
    let d = 1.0 - start_compression;
    let safe_peak = max(peak, start_compression + 1.0e-5);
    let new_peak = 1.0 - (d * d) / (safe_peak + d - start_compression);
    let scaled = color * (new_peak / safe_peak);
    let gray_mix = 1.0 - 1.0 / fma(0.15, safe_peak - new_peak, 1.0);
    let compressed = mix(scaled, vec3<f32>(new_peak), gray_mix);
    return select(compressed, color, peak < start_compression);
}

fn srgb_to_linear_ot(c_in: vec3<f32>) -> vec3<f32> {
    let c = clamp(c_in, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = c * (1.0 / 12.92);
    let hi = pow((c + vec3<f32>(0.055)) * (1.0 / 1.055), vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn tonemap_agx_ot(input_color: vec3<f32>) -> vec3<f32> {
    let v = max(input_color, vec3<f32>(1.0e-6));
    let agx_in = vec3<f32>(
        dot(v, vec3<f32>(0.84247906, 0.07843360, 0.07922375)),
        dot(v, vec3<f32>(0.04232824, 0.87846864, 0.07916613)),
        dot(v, vec3<f32>(0.04237565, 0.07843360, 0.87914297))
    );
    let ev = clamp((log2(max(agx_in, vec3<f32>(1.0e-6))) + vec3<f32>(12.47393)) / 16.5, vec3<f32>(0.0), vec3<f32>(1.0));
    let x2 = ev * ev;
    let x4 = x2 * x2;
    let curved = clamp(
        fma(vec3<f32>(15.5), x4 * x2,
            fma(vec3<f32>(-40.14), x4 * ev,
            fma(vec3<f32>(31.96), x4,
            fma(vec3<f32>(-6.868), x2 * ev,
            fma(vec3<f32>(0.4298), x2,
            fma(vec3<f32>(0.1191), ev, vec3<f32>(-0.00232))))))),
        vec3<f32>(0.0),
        vec3<f32>(1.0)
    );
    let luma = dot(curved, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sat = max(vec3<f32>(luma) + (curved - vec3<f32>(luma)) * 1.24, vec3<f32>(0.0));
    let punchy = select(
        vec3<f32>(0.0),
        pow(max(sat, vec3<f32>(1.0e-6)), vec3<f32>(1.18)),
        sat > vec3<f32>(1.0e-6)
    );
    let agx_out = vec3<f32>(
        dot(punchy, vec3<f32>(1.19687901, -0.09802088, -0.09902974)),
        dot(punchy, vec3<f32>(-0.05289685, 1.15190313, -0.09896118)),
        dot(punchy, vec3<f32>(-0.05297164, -0.09804345, 1.15107367))
    );
    return clamp(srgb_to_linear_ot(clamp(agx_out, vec3<f32>(0.0), vec3<f32>(1.0))), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tonemap_aces_filmic_ot(input_color: vec3<f32>) -> vec3<f32> {
    let v = max(input_color, vec3<f32>(0.0));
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

fn linear_to_srgb(linear: vec3<f32>) -> vec3<f32> {
    let c = max(linear, vec3<f32>(0.0));
    let low = c * 12.92;
    let high = fma(pow(c, vec3<f32>(1.0 / 2.4)), vec3<f32>(1.055), vec3<f32>(-0.055));
    return select(high, low, c <= vec3<f32>(0.0031308));
}

fn ign_triangular_dither_ot(pixel_xy: vec2<f32>, strength: f32) -> vec3<f32> {
    let n0 = fract(52.9829189 * fract(dot(pixel_xy, vec2<f32>(0.06711056, 0.00583715))));
    let n1 = fract(52.9829189 * fract(dot(pixel_xy + vec2<f32>(17.0, 31.0), vec2<f32>(0.06711056, 0.00583715))));
    let tri = (n0 + n1 - 1.0) * (strength / 255.0);
    return vec3<f32>(tri, -tri * 0.85, tri * 0.92);
}

fn qualia_balance_scene_linear(
    scene_linear: vec3<f32>,
    exposure: f32,
    white_balance_gains: vec3<f32>
) -> vec3<f32> {
    return max(scene_linear * exposure * white_balance_gains, vec3<f32>(0.0));
}

fn qualia_sdr_output(
    scene_linear: vec3<f32>,
    exposure: f32,
    white_balance_gains: vec3<f32>,
    surface_is_srgb: f32
) -> vec3<f32> {
    let display_linear = pbr_neutral_v1(qualia_balance_scene_linear(scene_linear, exposure, white_balance_gains));
    return select(linear_to_srgb(display_linear), display_linear, surface_is_srgb > 0.5);
}

fn qualia_sdr_output_graded(
    scene_linear: vec3<f32>,
    exposure: f32,
    white_balance_gains: vec3<f32>,
    surface_is_srgb: f32,
    curve_selector: f32,
    dither_strength: f32,
    pixel_xy: vec2<f32>
) -> vec3<f32> {
    let balanced = qualia_balance_scene_linear(scene_linear, exposure, white_balance_gains);
    let c_pbr = pbr_neutral_v1(balanced);
    let c_agx = tonemap_agx_ot(balanced);
    let c_aces = tonemap_aces_filmic_ot(balanced);
    let sel_01 = select(c_pbr, c_agx, curve_selector >= 0.5 && curve_selector < 1.5);
    let display_linear = select(sel_01, c_aces, curve_selector >= 1.5);
    let encoded = select(linear_to_srgb(display_linear), display_linear, surface_is_srgb > 0.5);
    let max_ch = max(encoded.r, max(encoded.g, encoded.b));
    let dither_gate = smoothstep(0.0, 0.002, max_ch);
    return clamp(
        encoded + ign_triangular_dither_ot(pixel_xy, max(dither_strength, 0.0)) * dither_gate,
        vec3<f32>(0.0),
        vec3<f32>(1.0)
    );
}

// Exact CIE 1931 XYZ (D65) -> ITU-R BT.2020 linear wide-gamut primaries.
fn cie_xyz_to_rec2020_ot(xyz: vec3<f32>) -> vec3<f32> {
    return max(
        vec3<f32>(
            dot(xyz, vec3<f32>(1.7166512, -0.3556708, -0.2533663)),
            dot(xyz, vec3<f32>(-0.6666844, 1.6164812, 0.0157685)),
            dot(xyz, vec3<f32>(0.0176399, -0.0427706, 0.9421031)),
        ),
        vec3<f32>(0.0),
    );
}

// ITU-R BT.2020 linear -> BT.709 / linear sRGB display primaries.
fn rec2020_to_linear_srgb_ot(rec2020: vec3<f32>) -> vec3<f32> {
    return max(
        vec3<f32>(
            dot(rec2020, vec3<f32>(1.6604910, -0.5876411, -0.0728499)),
            dot(rec2020, vec3<f32>(-0.1245505, 1.1328999, -0.0083494)),
            dot(rec2020, vec3<f32>(-0.0181508, -0.1005789, 1.1187297)),
        ),
        vec3<f32>(0.0),
    );
}

// SMPTE ST.2084 (PQ) HDR10 Electro-Optical Transfer Function (100 nits diffuse white -> 10,000 nits peak).
fn linear_to_pq_st2084_ot(rec2020_linear: vec3<f32>) -> vec3<f32> {
    let l_norm = clamp(rec2020_linear * (100.0 / 10000.0), vec3<f32>(0.0), vec3<f32>(1.0));
    let ym1 = pow(l_norm, vec3<f32>(0.1593017578));
    let num = fma(vec3<f32>(18.8515625), ym1, vec3<f32>(0.8359375));
    let den = fma(vec3<f32>(18.6875), ym1, vec3<f32>(1.0));
    return pow(num / den, vec3<f32>(78.84375));
}

// Late-stage .emf presentation pipeline (`OUT-01`):
//   Linear CIE 1931 XYZ -> Linear Rec.2020 -> AgX Wide-Gamut Tone Map -> Target Display Transfer + IGN Dither.
// `space_mode`: 1.0 = XYZ -> Rec.2020 -> AgX -> sRGB/Linear, 2.0 = XYZ -> Rec.2020 -> ACES -> sRGB/Linear,
//               3.0 = XYZ -> Rec.2020 -> ST.2084 PQ HDR10.
fn qualia_cie_xyz_wide_gamut_output(
    cie_xyz: vec3<f32>,
    exposure: f32,
    white_balance_gains: vec3<f32>,
    surface_is_srgb: f32,
    space_mode: f32,
    dither_strength: f32,
    pixel_xy: vec2<f32>
) -> vec3<f32> {
    let rec2020_bal = cie_xyz_to_rec2020_ot(max(cie_xyz, vec3<f32>(0.0))) * max(exposure, 0.0) * white_balance_gains;
    // Tone-map directly inside wide-gamut Rec.2020 so saturated spectral primaries roll off cleanly without premature sRGB clipping.
    let agx_2020 = tonemap_agx_ot(rec2020_bal);
    let aces_2020 = tonemap_aces_filmic_ot(rec2020_bal);
    let graded_2020 = select(agx_2020, aces_2020, space_mode >= 1.5 && space_mode < 2.5);
    let sdr_linear = rec2020_to_linear_srgb_ot(graded_2020);
    let sdr_encoded = select(linear_to_srgb(sdr_linear), sdr_linear, surface_is_srgb > 0.5);
    let pq_encoded = linear_to_pq_st2084_ot(rec2020_bal);
    let final_out = select(sdr_encoded, pq_encoded, space_mode >= 2.5);
    return clamp(final_out + ign_triangular_dither_ot(pixel_xy, max(dither_strength, 0.0)), vec3<f32>(0.0), vec3<f32>(1.0));
}

