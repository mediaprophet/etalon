//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

#[cfg(feature = "prism-validate")]
use super::*;

#[cfg(feature = "prism-validate")]
fn expr_h(idx: usize) -> ExprH {
    let mut arena = prism::Arena::new();
    let mut last = arena.append(
        prism::Expression::Literal(prism::Literal::Bool(false)),
        prism::Span::UNDEFINED,
    );
    for _ in 0..idx {
        last = arena.append(
            prism::Expression::Literal(prism::Literal::Bool(false)),
            prism::Span::UNDEFINED,
        );
    }
    last
}

#[cfg(feature = "prism-validate")]
fn if_stmt(cond: ExprH, accept_stmt: prism::Statement) -> prism::Statement {
    let mut accept = prism::Block::new();
    accept.push(accept_stmt, prism::Span::UNDEFINED);
    prism::Statement::If {
        condition: cond,
        accept,
        reject: prism::Block::new(),
    }
}

#[cfg(feature = "prism-validate")]
#[test]
fn round3_uniformity_regressions_all_pass_validation() {
    let cases = [
        "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { var a = vec4<f32>(0.0); if (uv.x > 0.25) { a = textureSample(tex, samp, uv); } if (uv.y > 0.5) { a = a + textureSample(tex, samp, uv * 0.5); } return a; }",
        "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @group(0) @binding(2) var<uniform> uniform_flag: u32; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { if (uniform_flag > 0u) { if (uv.x > 0.5) { return vec4<f32>(0.0); } } return textureSample(tex, samp, uv); }",
        "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { var i = 0u; loop { if (uv.x > 0.5) { break; } i = i + 1u; if (i > 2u) { break; } } return textureSample(tex, samp, uv); }",
        "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; fn maybe_discard(x: f32) { if (x > 0.5) { discard; } } @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { maybe_discard(uv.x); return textureSample(tex, samp, uv); }",
        "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @group(0) @binding(2) var<uniform> flag: u32; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { var acc = vec4<f32>(0.0); loop { acc = acc + textureSample(tex, samp, uv); if (uv.x > 0.5) { break; } continuing { acc = acc + textureSample(tex, samp, uv * 0.5); break if flag > 0u; } } return acc; }",
    ];
    for src in cases {
        let mut m = prism::front::wgsl::parse_str(src).unwrap();
        assert!(
            !analyze_and_lower_uniformity(&mut m, UniformityStrategy::HoistDerivativesToSampleGrad)
                .unwrap()
                .rewritten_samples
                .is_empty()
        );
        verify_no_nonuniform_implicit_samples(&m).unwrap();
        prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        )
        .validate(&m)
        .unwrap();
    }
}

#[cfg(feature = "prism-validate")]
#[test]
fn hoisting_remaps_atomic_compare_exchange_handle() {
    let src = "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @group(0) @binding(2) var<storage, read_write> cell: atomic<u32>; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { var out_c = vec4<f32>(0.0); if (uv.x > 0.5) { out_c = textureSample(tex, samp, uv); } let cmp = u32(uv.y * 4.0); _ = atomicCompareExchangeWeak(&cell, cmp, 1u); return out_c; }";
    let mut m = prism::front::wgsl::parse_str(src).unwrap();
    assert!(
        !analyze_and_lower_uniformity(&mut m, UniformityStrategy::HoistDerivativesToSampleGrad)
            .unwrap()
            .rewritten_samples
            .is_empty()
    );
    verify_no_nonuniform_implicit_samples(&m).unwrap();
    prism::valid::Validator::new(
        prism::valid::ValidationFlags::all(),
        prism::valid::Capabilities::all(),
    )
    .validate(&m)
    .unwrap();
}

#[cfg(feature = "prism-validate")]
#[test]
fn uniform_loop_without_break_if_stays_uniform() {
    let lvls = [UniformityLevel::Uniform];
    let mut body = prism::Block::new();
    body.push(if_stmt(expr_h(0), prism::Statement::Break), prism::Span::UNDEFINED);
    let (hdr, cont_c, ex) = loop_uniformity_header(
        &body,
        &prism::Block::new(),
        None,
        &lvls,
        UniformityLevel::Uniform,
        &BTreeMap::new(),
    );
    assert_eq!(hdr, UniformityLevel::Uniform);
    assert_eq!(cont_c, UniformityLevel::Uniform);
    assert_eq!(ex.brk, Some(UniformityLevel::Uniform));

    let src = "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @group(0) @binding(2) var<uniform> limit: u32; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { var i = 0u; var acc = vec4<f32>(0.0); loop { if (i >= limit) { break; } acc = acc + textureSample(tex, samp, uv); i = i + 1u; } return acc + textureSample(tex, samp, uv * 0.5); }";
    let mut m = prism::front::wgsl::parse_str(src).unwrap();
    let report =
        analyze_and_lower_uniformity(&mut m, UniformityStrategy::HoistDerivativesToSampleGrad)
            .unwrap();
    assert_eq!(report.divergent_branch_count, 0);
    assert!(report.rewritten_samples.is_empty());
    verify_no_nonuniform_implicit_samples(&m).unwrap();
    prism::valid::Validator::new(
        prism::valid::ValidationFlags::all(),
        prism::valid::Capabilities::all(),
    )
    .validate(&m)
    .unwrap();
}

#[cfg(feature = "prism-validate")]
#[test]
fn loop_without_break_if_varying_break_taints_header_and_post_loop() {
    let lvls = [UniformityLevel::Varying];
    let mut body = prism::Block::new();
    body.push(if_stmt(expr_h(0), prism::Statement::Break), prism::Span::UNDEFINED);
    let (hdr, cont_c, ex) = loop_uniformity_header(
        &body,
        &prism::Block::new(),
        None,
        &lvls,
        UniformityLevel::Uniform,
        &BTreeMap::new(),
    );
    assert_eq!(hdr, UniformityLevel::Varying);
    assert_eq!(cont_c, UniformityLevel::Varying);
    assert_eq!(ex.brk, Some(UniformityLevel::Varying));

    let src = "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { var acc = vec4<f32>(0.0); loop { acc = acc + textureSample(tex, samp, uv); if (uv.x > 0.5) { break; } } return acc + textureSample(tex, samp, uv * 0.5); }";
    let mut m = prism::front::wgsl::parse_str(src).unwrap();
    let err = verify_no_nonuniform_implicit_samples(&m).unwrap_err();
    assert!(matches!(err, UniformityError::RemainingNonUniformSample { .. }));
    let report =
        analyze_and_lower_uniformity(&mut m, UniformityStrategy::HoistDerivativesToSampleGrad)
            .unwrap();
    assert_eq!(report.rewritten_samples.len(), 2);
    verify_no_nonuniform_implicit_samples(&m).unwrap();
    prism::valid::Validator::new(
        prism::valid::ValidationFlags::all(),
        prism::valid::Capabilities::all(),
    )
    .validate(&m)
    .unwrap();
}

#[cfg(feature = "prism-validate")]
#[test]
fn loop_with_subgroup_uniform_break_if_propagates_subgroup_uniform() {
    let lvls = [UniformityLevel::SubgroupUniform];
    let (hdr, cont_c, ex) = loop_uniformity_header(
        &prism::Block::new(),
        &prism::Block::new(),
        Some(expr_h(0)),
        &lvls,
        UniformityLevel::Uniform,
        &BTreeMap::new(),
    );
    assert_eq!(hdr, UniformityLevel::SubgroupUniform);
    assert_eq!(cont_c, UniformityLevel::SubgroupUniform);
    assert_eq!(ex.brk, Some(UniformityLevel::SubgroupUniform));

    let src = "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @fragment fn fs_main(@location(0) uv: vec2<f32>, @builtin(subgroup_size) sg_size: u32) -> @location(0) vec4<f32> { var acc = vec4<f32>(0.0); loop { acc = acc + vec4<f32>(1.0); continuing { break if sg_size > 16u; } } return acc + textureSample(tex, samp, uv); }";
    let mut m = prism::front::wgsl::parse_str(src).unwrap();
    let err = verify_no_nonuniform_implicit_samples(&m).unwrap_err();
    assert!(matches!(err, UniformityError::RemainingNonUniformSample { .. }));
    let report =
        analyze_and_lower_uniformity(&mut m, UniformityStrategy::HoistDerivativesToSampleGrad)
            .unwrap();
    assert_eq!(report.rewritten_samples.len(), 1);
    let sg_cond_idx = m.entry_points[0]
        .function
        .expressions
        .iter()
        .find_map(|(h, e)| {
            matches!(e, prism::Expression::Binary { op: prism::BinaryOperator::Greater, .. })
                .then_some(h.index())
        })
        .unwrap();
    assert_eq!(
        report.expression_levels.get(&(m.functions.len(), sg_cond_idx)),
        Some(&UniformityLevel::SubgroupUniform)
    );
    verify_no_nonuniform_implicit_samples(&m).unwrap();
    prism::valid::Validator::new(
        prism::valid::ValidationFlags::all(),
        prism::valid::Capabilities::all(),
    )
    .validate(&m)
    .unwrap();
}

#[cfg(feature = "prism-validate")]
#[test]
fn loop_with_varying_break_if_taints_header_and_post_loop() {
    let src = "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { loop { continuing { break if uv.x > 0.5; } } return textureSample(tex, samp, uv); }";
    let mut m = prism::front::wgsl::parse_str(src).unwrap();
    assert!(matches!(
        verify_no_nonuniform_implicit_samples(&m),
        Err(UniformityError::RemainingNonUniformSample { .. })
    ));
    let report =
        analyze_and_lower_uniformity(&mut m, UniformityStrategy::HoistDerivativesToSampleGrad)
            .unwrap();
    assert_eq!(report.rewritten_samples.len(), 1);
    verify_no_nonuniform_implicit_samples(&m).unwrap();
    prism::valid::Validator::new(
        prism::valid::ValidationFlags::all(),
        prism::valid::Capabilities::all(),
    )
    .validate(&m)
    .unwrap();
}

#[cfg(feature = "prism-validate")]
#[test]
fn nested_loop_inner_break_and_continue_do_not_leak() {
    let lvls = [UniformityLevel::Uniform, UniformityLevel::Varying];
    let mut inner_body = prism::Block::new();
    inner_body.push(if_stmt(expr_h(1), prism::Statement::Break), prism::Span::UNDEFINED);
    inner_body.push(if_stmt(expr_h(1), prism::Statement::Continue), prism::Span::UNDEFINED);
    let inner_loop = prism::Statement::Loop {
        body: inner_body.clone(),
        continuing: prism::Block::new(),
        break_if: None,
    };

    let mut outer_only_inner = prism::Block::new();
    outer_only_inner.push(inner_loop.clone(), prism::Span::UNDEFINED);
    let (ex_none, taint_none) = block_exit_uniformity(
        &outer_only_inner,
        &lvls,
        UniformityLevel::Uniform,
        &BTreeMap::new(),
    );
    assert_eq!(
        ex_none,
        ExitUniformity {
            ret: None,
            kill: Some(UniformityLevel::Varying),
            brk: None,
            cont: None,
        }
    );
    assert_eq!(taint_none, UniformityLevel::Varying);

    let mut outer_with_uniform_break = prism::Block::new();
    outer_with_uniform_break.push(if_stmt(expr_h(0), prism::Statement::Break), prism::Span::UNDEFINED);
    outer_with_uniform_break.push(inner_loop, prism::Span::UNDEFINED);
    let (ex_uniform, taint_uniform) = block_exit_uniformity(
        &outer_with_uniform_break,
        &lvls,
        UniformityLevel::Uniform,
        &BTreeMap::new(),
    );
    assert_eq!(ex_uniform.brk, Some(UniformityLevel::Uniform));
    assert_eq!(ex_uniform.cont, None);
    assert_eq!(taint_uniform, UniformityLevel::Varying);

    let src = "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @group(0) @binding(2) var<uniform> flag: u32; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { var acc = vec4<f32>(0.0); loop { if (flag > 0u) { break; } loop { if (uv.x > 0.5) { break; } break; } acc = acc + textureSample(tex, samp, uv); } return acc; }";
    let mut m = prism::front::wgsl::parse_str(src).unwrap();
    assert!(matches!(
        verify_no_nonuniform_implicit_samples(&m),
        Err(UniformityError::RemainingNonUniformSample { .. })
    ));
    let report =
        analyze_and_lower_uniformity(&mut m, UniformityStrategy::HoistDerivativesToSampleGrad)
            .unwrap();
    assert_eq!(report.rewritten_samples.len(), 1);
    verify_no_nonuniform_implicit_samples(&m).unwrap();
    prism::valid::Validator::new(
        prism::valid::ValidationFlags::all(),
        prism::valid::Capabilities::all(),
    )
    .validate(&m)
    .unwrap();
}

#[cfg(feature = "prism-validate")]
#[test]
fn repro_a_nested_divergent_loop_taints_outer_continuing_and_post_loop() {
    let src = "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @group(0) @binding(2) var<uniform> flag: u32; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { var acc = vec4<f32>(0.0); loop { if (flag > 0u) { break; } loop { if (uv.x > 0.5) { break; } break; } continuing { acc = acc + textureSample(tex, samp, uv); } } return acc + textureSample(tex, samp, uv * 0.5); }";
    let mut m = prism::front::wgsl::parse_str(src).unwrap();
    assert!(matches!(
        verify_no_nonuniform_implicit_samples(&m),
        Err(UniformityError::RemainingNonUniformSample { .. })
    ));
    let report =
        analyze_and_lower_uniformity(&mut m, UniformityStrategy::HoistDerivativesToSampleGrad)
            .unwrap();
    assert_eq!(report.rewritten_samples.len(), 2);
    verify_no_nonuniform_implicit_samples(&m).unwrap();
    prism::valid::Validator::new(
        prism::valid::ValidationFlags::all(),
        prism::valid::Capabilities::all(),
    )
    .validate(&m)
    .unwrap();
}

#[cfg(feature = "prism-validate")]
#[test]
fn repro_b_continuing_nested_divergent_loop_taints_uniform_break_if_and_post_loop() {
    let src = "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @group(0) @binding(2) var<uniform> flag: u32; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { loop { continuing { loop { if (uv.x > 0.5) { break; } break; } break if flag > 0u; } } return textureSample(tex, samp, uv); }";
    let mut m = prism::front::wgsl::parse_str(src).unwrap();
    assert!(matches!(
        verify_no_nonuniform_implicit_samples(&m),
        Err(UniformityError::RemainingNonUniformSample { .. })
    ));
    let report =
        analyze_and_lower_uniformity(&mut m, UniformityStrategy::HoistDerivativesToSampleGrad)
            .unwrap();
    assert_eq!(report.rewritten_samples.len(), 1);
    verify_no_nonuniform_implicit_samples(&m).unwrap();
    prism::valid::Validator::new(
        prism::valid::ValidationFlags::all(),
        prism::valid::Capabilities::all(),
    )
    .validate(&m)
    .unwrap();
}

#[cfg(feature = "prism-validate")]
#[test]
fn wrapped_in_if_switch_block_nested_divergent_loop_taints_continuing_and_post_loop() {
    let cases = [
        ("@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @group(0) @binding(2) var<uniform> flag: u32; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { var acc = vec4<f32>(0.0); loop { if (flag > 0u) { break; } if (flag > 1u) { loop { if (uv.x > 0.5) { break; } break; } } continuing { acc = acc + textureSample(tex, samp, uv); } } return acc + textureSample(tex, samp, uv * 0.5); }", 2),
        ("@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @group(0) @binding(2) var<uniform> flag: u32; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { var acc = vec4<f32>(0.0); loop { if (flag > 0u) { break; } switch (flag) { case 2u: { loop { if (uv.x > 0.5) { break; } break; } } default: {} } continuing { acc = acc + textureSample(tex, samp, uv); } } return acc + textureSample(tex, samp, uv * 0.5); }", 2),
        ("@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @group(0) @binding(2) var<uniform> flag: u32; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { var acc = vec4<f32>(0.0); loop { if (flag > 0u) { break; } { loop { if (uv.x > 0.5) { break; } break; } } continuing { acc = acc + textureSample(tex, samp, uv); } } return acc + textureSample(tex, samp, uv * 0.5); }", 2),
        ("@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @group(0) @binding(2) var<uniform> flag: u32; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { if (flag > 0u) { loop { if (uv.x > 0.5) { break; } break; } } return textureSample(tex, samp, uv); }", 1),
    ];
    for (src, expected_rewrites) in cases {
        let mut m = prism::front::wgsl::parse_str(src).unwrap();
        assert!(matches!(
            verify_no_nonuniform_implicit_samples(&m),
            Err(UniformityError::RemainingNonUniformSample { .. })
        ));
        let report =
            analyze_and_lower_uniformity(&mut m, UniformityStrategy::HoistDerivativesToSampleGrad)
                .unwrap();
        assert_eq!(report.rewritten_samples.len(), expected_rewrites);
        verify_no_nonuniform_implicit_samples(&m).unwrap();
        prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        )
        .validate(&m)
        .unwrap();
    }
}

#[cfg(feature = "prism-validate")]
#[test]
fn reconverging_divergent_if_keeps_post_sample_uniform() {
    let src = "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { var c = vec4<f32>(0.0); if (uv.x > 0.5) { c = vec4<f32>(1.0); } return c + textureSample(tex, samp, uv); }";
    let mut m = prism::front::wgsl::parse_str(src).unwrap();
    let report =
        analyze_and_lower_uniformity(&mut m, UniformityStrategy::HoistDerivativesToSampleGrad)
            .unwrap();
    assert!(report.rewritten_samples.is_empty());
    verify_no_nonuniform_implicit_samples(&m).unwrap();
    prism::valid::Validator::new(
        prism::valid::ValidationFlags::all(),
        prism::valid::Capabilities::all(),
    )
    .validate(&m)
    .unwrap();
}

#[cfg(feature = "prism-validate")]
#[test]
fn exitless_non_uniform_loops_propagate_header_taint() {
    let cases = [
        ("@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { if (uv.x > 0.5) { loop {} } return textureSample(tex, samp, uv); }", 1),
        ("@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @group(0) @binding(2) var<uniform> flag: u32; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { var acc = vec4<f32>(0.0); loop { if (flag > 0u) { break; } loop { if (uv.x > 0.5) { continue; } } continuing { acc = acc + textureSample(tex, samp, uv); } } return acc + textureSample(tex, samp, uv * 0.5); }", 2),
        ("@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @group(0) @binding(2) var<uniform> flag: u32; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { loop { continuing { if (uv.x > 0.5) { loop {} } break if flag > 0u; } } return textureSample(tex, samp, uv); }", 1),
    ];
    for (src, expected_rewrites) in cases {
        let mut m = prism::front::wgsl::parse_str(src).unwrap();
        assert!(matches!(
            verify_no_nonuniform_implicit_samples(&m),
            Err(UniformityError::RemainingNonUniformSample { .. })
        ));
        let report =
            analyze_and_lower_uniformity(&mut m, UniformityStrategy::HoistDerivativesToSampleGrad)
                .unwrap();
        assert_eq!(report.rewritten_samples.len(), expected_rewrites);
        verify_no_nonuniform_implicit_samples(&m).unwrap();
        prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        )
        .validate(&m)
        .unwrap();
    }
}

#[cfg(feature = "prism-validate")]
#[test]
fn uniform_exitless_loop_stays_uniform() {
    let src = "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { loop {} return textureSample(tex, samp, uv); }";
    let mut m = prism::front::wgsl::parse_str(src).unwrap();
    let report =
        analyze_and_lower_uniformity(&mut m, UniformityStrategy::HoistDerivativesToSampleGrad)
            .unwrap();
    assert_eq!(report.divergent_branch_count, 0);
    assert!(report.rewritten_samples.is_empty());
    verify_no_nonuniform_implicit_samples(&m).unwrap();
    prism::valid::Validator::new(
        prism::valid::ValidationFlags::all(),
        prism::valid::Capabilities::all(),
    )
    .validate(&m)
    .unwrap();
}

#[cfg(feature = "prism-validate")]
#[test]
fn helper_loop_kill_and_image_sample_level_uniformity() {
    let must_lower = [
        "fn spin() { loop {} } @group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { if (uv.x > 0.5) { spin(); } return textureSample(tex, samp, uv); }",
        "fn spin_if(x: f32) { if (x > 0.5) { loop {} } } @group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { spin_if(uv.x); return textureSample(tex, samp, uv); }",
        "fn maybe_spin(x: f32) { loop { if (x > 0.5) { break; } } } @group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { maybe_spin(uv.x); return textureSample(tex, samp, uv); }",
        "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { let s = textureSampleLevel(tex, samp, vec2<f32>(0.5), uv.x); if (s.x > 0.5) { return vec4<f32>(0.0); } return textureSample(tex, samp, uv); }",
    ];
    for src in must_lower {
        let mut m = prism::front::wgsl::parse_str(src).unwrap();
        assert!(matches!(verify_no_nonuniform_implicit_samples(&m), Err(UniformityError::RemainingNonUniformSample { .. })));
        let r = analyze_and_lower_uniformity(&mut m, UniformityStrategy::HoistDerivativesToSampleGrad).unwrap();
        assert_eq!(r.rewritten_samples.len(), 1);
        verify_no_nonuniform_implicit_samples(&m).unwrap();
        prism::valid::Validator::new(prism::valid::ValidationFlags::all(), prism::valid::Capabilities::all()).validate(&m).unwrap();
    }
    let must_stay_uniform = [
        "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @group(0) @binding(2) var<uniform> flag: u32; fn finite() { loop { if (flag > 0u) { break; } } } @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { finite(); return textureSample(tex, samp, uv); }",
        "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; fn early_ret(x: f32) { if (x > 0.5) { return; } } @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { early_ret(uv.x); return textureSample(tex, samp, uv); }",
    ];
    for src in must_stay_uniform {
        let mut m = prism::front::wgsl::parse_str(src).unwrap();
        let r = analyze_and_lower_uniformity(&mut m, UniformityStrategy::HoistDerivativesToSampleGrad).unwrap();
        assert!(r.rewritten_samples.is_empty());
        verify_no_nonuniform_implicit_samples(&m).unwrap();
        prism::valid::Validator::new(prism::valid::ValidationFlags::all(), prism::valid::Capabilities::all()).validate(&m).unwrap();
    }
}

#[cfg(feature = "prism-validate")]
#[test]
fn image_query_size_level_taints_expression_uniformity() {
    let src = "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { let dims = textureDimensions(tex, i32(uv.x * 4.0)); if (dims.x > 4u) { return vec4<f32>(0.0); } return textureSample(tex, samp, uv); }";
    let mut m = prism::front::wgsl::parse_str(src).unwrap();
    assert!(matches!(verify_no_nonuniform_implicit_samples(&m), Err(UniformityError::RemainingNonUniformSample { .. })));
    let r = analyze_and_lower_uniformity(&mut m, UniformityStrategy::HoistDerivativesToSampleGrad).unwrap();
    assert_eq!(r.rewritten_samples.len(), 1);
    verify_no_nonuniform_implicit_samples(&m).unwrap();
    prism::valid::Validator::new(prism::valid::ValidationFlags::all(), prism::valid::Capabilities::all()).validate(&m).unwrap();
}

#[cfg(feature = "prism-validate")]
#[test]
fn hoisting_remaps_image_sample_offsets_in_and_after_branch() {
    let src = "@group(0) @binding(0) var tex: texture_2d<f32>; @group(0) @binding(1) var samp: sampler; @group(0) @binding(2) var dtex: texture_depth_2d; @group(0) @binding(3) var csamp: sampler_comparison; @fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { var c = vec4<f32>(0.0); if (uv.x > 0.5) { c = textureSample(tex, samp, uv, vec2<i32>(1, 0)); c = c + vec4<f32>(textureSampleCompare(dtex, csamp, uv, 0.5, vec2<i32>(1, 0))); c = c + textureGather(0, tex, samp, uv, vec2<i32>(1, 0)); } let tail = textureSample(tex, samp, uv, vec2<i32>(1, 0)) + vec4<f32>(textureSampleCompare(dtex, csamp, uv, 0.5, vec2<i32>(1, 0))) + textureGather(0, tex, samp, uv, vec2<i32>(1, 0)); return c + tail; }";
    let mut m = prism::front::wgsl::parse_str(src).unwrap();
    let r = analyze_and_lower_uniformity(&mut m, UniformityStrategy::HoistDerivativesToSampleGrad).unwrap();
    assert!(r.rewritten_samples.iter().any(|k| matches!(k, UniformityTransformKind::HoistedGrad { .. })));
    verify_no_nonuniform_implicit_samples(&m).unwrap();
    prism::valid::Validator::new(prism::valid::ValidationFlags::all(), prism::valid::Capabilities::all()).validate(&m).unwrap();
}
