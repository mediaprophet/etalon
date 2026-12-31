// T2 bloom post-pass — Kawase dual-filter (low bandwidth, few dispatches).
// Unified bind group: sampler + tex_a + tex_b + bloom_params + composite_params.

struct BloomParams {
    threshold: f32,
    intensity: f32,
    offset: f32,
    _pad: f32,
};

struct CompositeParams {
    exposure: f32,
    bloom_strength: f32,
    surface_is_srgb: f32,
    tonemap_curve: f32,
    white_balance_gains: vec3<f32>,
    dither_strength: f32,
};

struct BloomUniformBlock {
    bloom: BloomParams,
    composite: CompositeParams,
};

@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var tex_a: texture_2d<f32>;
@group(0) @binding(2) var tex_b: texture_2d<f32>;
@group(0) @binding(3) var<uniform> uniforms: BloomUniformBlock;

fn fullscreen_pos(vi: u32) -> vec4<f32> {
    let pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    return vec4<f32>(pos[vi], 0.0, 1.0);
}

fn uv_from_pos(pos: vec4<f32>, dims: vec2<u32>) -> vec2<f32> {
    return pos.xy / vec2<f32>(dims);
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

@vertex
fn extract_vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    return fullscreen_pos(vi);
}

@fragment
fn extract_fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let full = vec2<f32>(textureDimensions(tex_a));
    // Render target is half-res — scale UV to sample full HDR scene.
    let uv = pos.xy / (full * 0.5);
    let raw = textureSample(tex_a, samp, uv).rgb;
    let safe_raw = select(
        vec3<f32>(0.0),
        select(vec3<f32>(0.0), raw, raw == raw),
        abs(raw) < vec3<f32>(65000.0),
    );
    let c = clamp(safe_raw, vec3<f32>(0.0), vec3<f32>(8.0));
    let pre_luma = luminance(c);
    let threshold = max(uniforms.bloom.threshold, 0.0);
    let knee = max(threshold * 0.25, 0.125);
    let weight = smoothstep(threshold, threshold + knee, pre_luma);
    let excess = max(pre_luma - threshold, 0.0) / max(pre_luma, 1.0e-5);
    let bloom = clamp(c * excess * weight * uniforms.bloom.intensity, vec3<f32>(0.0), vec3<f32>(4.0));
    return vec4<f32>(bloom, 1.0);
}

@vertex
fn kawase_vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    return fullscreen_pos(vi);
}

@fragment
fn kawase_fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = textureDimensions(tex_a);
    let uv = uv_from_pos(pos, dims);
    let texel = 1.0 / vec2<f32>(dims);
    let o = uniforms.bloom.offset * texel;
    var sum = textureSample(tex_a, samp, uv) * 4.0;
    sum += textureSample(tex_a, samp, uv + vec2<f32>(o.x, o.y));
    sum += textureSample(tex_a, samp, uv + vec2<f32>(-o.x, o.y));
    sum += textureSample(tex_a, samp, uv + vec2<f32>(o.x, -o.y));
    sum += textureSample(tex_a, samp, uv + vec2<f32>(-o.x, -o.y));
    let avg = sum.rgb / 8.0;
    let safe_avg = select(
        vec3<f32>(0.0),
        select(vec3<f32>(0.0), avg, avg == avg),
        abs(avg) < vec3<f32>(65000.0),
    );
    return vec4<f32>(clamp(safe_avg, vec3<f32>(0.0), vec3<f32>(8.0)), 1.0);
}

@vertex
fn composite_vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    return fullscreen_pos(vi);
}

@fragment
fn composite_fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = textureDimensions(tex_a);
    let uv = uv_from_pos(pos, dims);
    let hdr = textureSample(tex_a, samp, uv).rgb;
    let bloom = textureSample(tex_b, samp, uv).rgb;
    // Exposure and tone mapping are owned by qualia_sdr_output_graded; keep bloom/scene energy linear.
    let combined = hdr + bloom * uniforms.composite.bloom_strength;
    let output = qualia_sdr_output_graded(
        combined,
        uniforms.composite.exposure,
        uniforms.composite.white_balance_gains,
        uniforms.composite.surface_is_srgb,
        uniforms.composite.tonemap_curve,
        uniforms.composite.dither_strength,
        pos.xy
    );
    return vec4<f32>(output, 1.0);
}
