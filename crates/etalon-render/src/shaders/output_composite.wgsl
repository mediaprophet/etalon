struct OutputParams {
    exposure: f32,
    surface_is_srgb: f32,
    tonemap_curve: f32,
    dither_strength: f32,
    white_balance_gains: vec3<f32>,
    // 0.0 = linear sRGB scene input; >= 0.5 = linear CIE 1931 XYZ scene input -> Rec.2020 -> AgX/ACES/PQ
    cie_xyz_space_mode: f32,
};

@group(0) @binding(0) var output_sampler: sampler;
@group(0) @binding(1) var scene_texture: texture_2d<f32>;
@group(0) @binding(2) var<uniform> output_params: OutputParams;

fn output_fullscreen_pos(vertex_index: u32) -> vec4<f32> {
    let x = f32((vertex_index << 1u) & 2u);
    let y = f32(vertex_index & 2u);
    return vec4<f32>(fma(x, 2.0, -1.0), fma(y, 2.0, -1.0), 0.0, 1.0);
}

@vertex
fn output_vs(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    return output_fullscreen_pos(vertex_index);
}

@fragment
fn output_fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let dimensions = max(vec2<f32>(textureDimensions(scene_texture)), vec2<f32>(1.0));
    let uv = position.xy / dimensions;
    let scene_linear = textureSample(scene_texture, output_sampler, uv).rgb;
    let srgb_graded = qualia_sdr_output_graded(
        scene_linear,
        output_params.exposure,
        output_params.white_balance_gains,
        output_params.surface_is_srgb,
        output_params.tonemap_curve,
        output_params.dither_strength,
        position.xy
    );
    let xyz_graded = qualia_cie_xyz_wide_gamut_output(
        scene_linear,
        output_params.exposure,
        output_params.white_balance_gains,
        output_params.surface_is_srgb,
        output_params.cie_xyz_space_mode,
        output_params.dither_strength,
        position.xy
    );
    let output = select(srgb_graded, xyz_graded, output_params.cie_xyz_space_mode >= 0.5);
    return vec4<f32>(output, 1.0);
}
