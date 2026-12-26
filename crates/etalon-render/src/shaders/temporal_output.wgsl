struct TemporalOutputParams {
    exposure: f32,
    surface_is_srgb: f32,
    // 0.0 = legacy linear sRGB + PBR Neutral; >= 0.5 = linear CIE 1931 XYZ -> Rec.2020 -> AgX/ACES/PQ
    cie_xyz_space_mode: f32,
    dither_strength: f32,
    white_balance_gains: vec3<f32>,
    _padding2: f32,
};

@group(0) @binding(0) var resolved_scene: texture_2d<f32>;
@group(0) @binding(1) var<uniform> output_params: TemporalOutputParams;

@vertex
fn temporal_output_vs(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vertex_index << 1u) & 2u);
    let y = f32(vertex_index & 2u);
    return vec4<f32>(fma(x, 2.0, -1.0), fma(y, 2.0, -1.0), 0.0, 1.0);
}

@fragment
fn temporal_output_fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let dimensions = vec2<i32>(vec2<f32>(textureDimensions(resolved_scene)));
    let pixel = clamp(
        vec2<i32>(floor(position.xy)),
        vec2<i32>(0),
        dimensions - vec2<i32>(1)
    );
    let scene_linear = textureLoad(resolved_scene, pixel, 0).rgb;
    let legacy_out = qualia_sdr_output(
        scene_linear,
        output_params.exposure,
        output_params.white_balance_gains,
        output_params.surface_is_srgb
    );
    let xyz_out = qualia_cie_xyz_wide_gamut_output(
        scene_linear,
        output_params.exposure,
        output_params.white_balance_gains,
        output_params.surface_is_srgb,
        output_params.cie_xyz_space_mode,
        output_params.dither_strength,
        position.xy
    );
    let output = select(legacy_out, xyz_out, output_params.cie_xyz_space_mode >= 0.5);
    return vec4<f32>(output, 1.0);
}
