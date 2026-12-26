struct FragmentInput {
    @location(0) color: vec4<f32>,
    @location(1) world_position: vec3<f32>,
}

struct FragmentOutput {
    @location(0) color: vec4<f32>,
}

struct EpistemicParams {
    confidence: f32,
    intensity: f32,
    _pad: vec2<f32>,
}

@group(0) @binding(3)
var<uniform> epistemic_params: EpistemicParams;

fn epistemic_isoline_aa(world_pos: vec3<f32>, spacing: f32) -> f32 {
    let field = length(world_pos) / max(spacing, 1.0e-4);
    let fw = max(fwidth(field), 1.0e-5);
    let dist_px = abs(fract(field - 0.5) - 0.5) / fw;
    let fade = 1.0 - smoothstep(0.35, 0.85, fw);
    return (1.0 - smoothstep(0.35, 1.35, dist_px)) * fade;
}

fn epistemic_lod(base_color: vec4<f32>, world_pos: vec3<f32>, confidence: f32, intensity: f32) -> vec4<f32> {
    let conf = clamp(confidence, 0.0, 1.0);
    let certainty_opacity = mix(0.3, 1.0, conf);
    let intensity_factor = mix(0.5, 1.0, clamp(intensity, 0.0, 1.0));
    let gum_contour = epistemic_isoline_aa(world_pos, 0.5) * (1.0 - conf) * 0.28;
    let shaded_rgb = base_color.rgb * intensity_factor + vec3<f32>(0.22, 0.62, 0.95) * gum_contour;
    return vec4<f32>(shaded_rgb, base_color.a * certainty_opacity);
}

@fragment
fn fragment_main(input: FragmentInput) -> FragmentOutput {
    var output: FragmentOutput;
    output.color = epistemic_lod(
        input.color,
        input.world_position,
        epistemic_params.confidence,
        epistemic_params.intensity
    );
    return output;
}
