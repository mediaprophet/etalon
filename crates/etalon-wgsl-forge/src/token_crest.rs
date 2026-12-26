// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

//! Loop-free bounded WGSL token-crest certification (Prism IR call-graph, op-count, Lipschitz `K <= 1.0`)
//! and 3D Symplectic Cubic Hermite Hamiltonian + 8-band `Q42EMF64` thin-film templates.

#![forbid(unsafe_code)]

use crate::ir::ForgeError;

pub const CREST_STEPS_H0_COMPACT: u32 = 24;
pub const CREST_STEPS_H2_STANDARD: u32 = 64;
pub const CREST_STEPS_H4_EXTENDED: u32 = 128;
pub const CREST_LIPSCHITZ_Q8_8_MAX: u16 = 256;
pub const CREST_MAX_CALL_DEPTH: u32 = 16;
pub const CREST_MAX_EXPANDED_OPS: u64 = 4_096;

pub const TOKEN_CREST_HAMILTONIAN_WGSL: &str = concat!(
    "struct CrestUniforms{time_sec:f32,branch_q:u32,calm_reduced_motion:u32,max_steps:u32,iridescence_weight:f32,tilt_x:f32,tilt_y:f32,anchor128_enabled:u32,anchor_seed:u32,pad0:u32,pad1:u32,pad2:u32};",
    "@group(0)@binding(0)var<uniform> u:CrestUniforms;",
    "fn hamiltonian_hermite_3d(t:f32,q:u32,calm:u32,max_steps:u32)->vec3<f32>{",
    "if(calm!=0u){return vec3<f32>(0.0,0.0,0.0);}",
    "let steps=f32(clamp(max_steps,1u,128u));let dt=1.0/steps;let w=select(1.8,0.85,q>0u);let s=fract(t*0.25);",
    "let s2=s*s;let s3=s2*s;let h00=2.0*s3-3.0*s2+1.0;let h10=s3-2.0*s2+s;let h01=-2.0*s3+3.0*s2;let h11=s3-s2;",
    "let q0=cos(w*(t-dt));let p0=-w*sin(w*(t-dt));let ph=p0-0.5*dt*w*w*q0;let q1=q0+dt*ph;let p1=ph-0.5*dt*w*w*q1;",
    "let damp=exp(-0.15*clamp(s,0.0,1.0));",
    "let hx=(h00*q0+h10*dt*p0+h01*q1+h11*dt*p1)*damp;",
    "let hy=(h00*p0-h10*dt*w*w*q0+h01*p1-h11*dt*w*w*q1)*damp*0.25;",
    "let hz=(q1*p0-p1*q0)*damp;return vec3<f32>(hx,hy,hz);}",
    "fn q42_emf64_thin_film(opd:f32,cos_t:f32)->vec3<f32>{",
    "let k=6.2831853*opd*max(cos_t,0.15);",
    "let b0=0.5+0.5*cos(k/0.400);let b1=0.5+0.5*cos(k/0.443);let b2=0.5+0.5*cos(k/0.486);let b3=0.5+0.5*cos(k/0.529);",
    "let b4=0.5+0.5*cos(k/0.571);let b5=0.5+0.5*cos(k/0.614);let b6=0.5+0.5*cos(k/0.657);let b7=0.5+0.5*cos(k/0.700);",
    "let r=0.25*b0+0.10*b1+0.15*b4+0.45*b5+0.55*b6+0.40*b7;",
    "let g=0.05*b1+0.30*b2+0.55*b3+0.50*b4+0.20*b5;",
    "let b=0.55*b0+0.60*b1+0.40*b2+0.10*b3;",
    "return vec3<f32>(r,g,b)*0.5;}",
    "fn sdf_hamiltonian_crest(p:vec3<f32>,osc:f32)->f32{return abs(length(p)-0.60)-0.08+osc*0.04;}",
    "@fragment fn fs_main(@location(0) uv:vec2<f32>)->@location(0) vec4<f32>{",
    "let p=uv*2.0-vec2<f32>(1.0,1.0);let osc=hamiltonian_hermite_3d(u.time_sec,u.branch_q,u.calm_reduced_motion,u.max_steps);",
    "let p3=vec3<f32>(p.x,p.y,osc.z*0.25+clamp(u.tilt_x+u.tilt_y,-0.5,0.5)*0.2);",
    "let d=sdf_hamiltonian_crest(p3,osc.x);let soft=0.015+0.02/f32(clamp(u.max_steps,1u,128u));",
    "let body=1.0-smoothstep(-soft,soft,d);",
    "let anchor_ring=select(0.0,1.0-smoothstep(-0.015,0.015,abs(length(p)-0.84)-0.02),u.anchor128_enabled!=0u);",
    "let mask=max(body,anchor_ring);let matte=select(1.0,0.15,u.branch_q>=2u);",
    "let a=select(0.0,f32(u.anchor_seed&15u)*0.02,u.anchor128_enabled!=0u);",
    "let film=q42_emf64_thin_film(0.55+0.25*(osc.y+u.tilt_x+u.tilt_y)+a,clamp(1.0-length(p)*0.5,0.15,1.0));",
    "let col=vec3<f32>(0.18,0.44,0.62)+film*u.iridescence_weight*matte*0.42+vec3<f32>(0.35,0.42,0.50)*anchor_ring*0.45;",
    "return vec4<f32>(col*mask,mask);}"
);

pub const TOKEN_CREST_OPEN_MEDICINE_HELIX_WGSL: &str = concat!(
    "struct CrestUniforms{time_sec:f32,branch_q:u32,calm_reduced_motion:u32,max_steps:u32,iridescence_weight:f32,tilt_x:f32,tilt_y:f32,anchor128_enabled:u32,anchor_seed:u32,pad0:u32,pad1:u32,pad2:u32};",
    "@group(0)@binding(0)var<uniform> u:CrestUniforms;",
    "fn hamiltonian_hermite_3d(t:f32,q:u32,calm:u32,max_steps:u32)->vec3<f32>{",
    "if(calm!=0u){return vec3<f32>(0.0,0.0,0.0);}",
    "let steps=f32(clamp(max_steps,1u,128u));let dt=1.0/steps;let w=select(1.6,0.75,q>0u);let s=fract(t*0.25);",
    "let s2=s*s;let s3=s2*s;let h00=2.0*s3-3.0*s2+1.0;let h10=s3-2.0*s2+s;let h01=-2.0*s3+3.0*s2;let h11=s3-s2;",
    "let q0=cos(w*(t-dt));let p0=-w*sin(w*(t-dt));let ph=p0-0.5*dt*w*w*q0;let q1=q0+dt*ph;let p1=ph-0.5*dt*w*w*q1;",
    "let damp=exp(-0.15*clamp(s,0.0,1.0));",
    "let hx=(h00*q0+h10*dt*p0+h01*q1+h11*dt*p1)*damp;",
    "let hy=(h00*p0-h10*dt*w*w*q0+h01*p1-h11*dt*w*w*q1)*damp*0.25;",
    "let hz=(q1*p0-p1*q0)*damp;return vec3<f32>(hx,hy,hz);}",
    "fn q42_emf64_thin_film(opd:f32,cos_t:f32)->vec3<f32>{",
    "let k=6.2831853*opd*max(cos_t,0.15);",
    "let b0=0.5+0.5*cos(k/0.400);let b1=0.5+0.5*cos(k/0.443);let b2=0.5+0.5*cos(k/0.486);let b3=0.5+0.5*cos(k/0.529);",
    "let b4=0.5+0.5*cos(k/0.571);let b5=0.5+0.5*cos(k/0.614);let b6=0.5+0.5*cos(k/0.657);let b7=0.5+0.5*cos(k/0.700);",
    "let r=0.25*b0+0.10*b1+0.15*b4+0.45*b5+0.55*b6+0.40*b7;",
    "let g=0.05*b1+0.30*b2+0.55*b3+0.50*b4+0.20*b5;",
    "let b=0.55*b0+0.60*b1+0.40*b2+0.10*b3;",
    "return vec3<f32>(r,g,b)*0.5;}",
    "fn sdf_open_medicine_helix(p:vec3<f32>,osc:f32)->f32{",
    "let sx=0.12*sin(p.y*3.0+osc);let sz=0.12*cos(p.y*3.0+osc);",
    "let s1=(length(vec2<f32>(p.x-sx,p.z-sz))-0.05)*0.50;",
    "let s2=(length(vec2<f32>(p.x+sx,p.z+sz))-0.05)*0.50;",
    "let helix=max(min(s1,s2),abs(p.y)-0.62);let ring=abs(length(p)-0.78)-0.04;return min(helix,ring);}",
    "@fragment fn fs_main(@location(0) uv:vec2<f32>)->@location(0) vec4<f32>{",
    "let p=uv*2.0-vec2<f32>(1.0,1.0);let osc=hamiltonian_hermite_3d(u.time_sec,u.branch_q,u.calm_reduced_motion,u.max_steps);",
    "let p3=vec3<f32>(p.x,p.y,osc.z*0.25+clamp(u.tilt_x+u.tilt_y,-0.5,0.5)*0.2);",
    "let d=sdf_open_medicine_helix(p3,osc.x);let soft=0.015+0.02/f32(clamp(u.max_steps,1u,128u));",
    "let body=1.0-smoothstep(-soft,soft,d);",
    "let anchor_ring=select(0.0,1.0-smoothstep(-0.015,0.015,abs(length(p)-0.88)-0.02),u.anchor128_enabled!=0u);",
    "let mask=max(body,anchor_ring);let matte=select(1.0,0.12,u.branch_q>=2u);",
    "let a=select(0.0,f32(u.anchor_seed&15u)*0.02,u.anchor128_enabled!=0u);",
    "let film=q42_emf64_thin_film(0.60+0.25*(p.y+osc.y+u.tilt_x+u.tilt_y)+a,clamp(1.0-length(p)*0.45,0.15,1.0));",
    "let col=vec3<f32>(0.10,0.52,0.68)+film*u.iridescence_weight*matte*0.48+vec3<f32>(0.32,0.48,0.52)*anchor_ring*0.42;",
    "return vec4<f32>(col*mask,mask);}"
);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrestValidationSummary {
    pub entry_points: usize,
    pub loop_free: bool,
    pub prism_validated: bool,
    pub expanded_op_count: u64,
    pub max_call_depth: u32,
    pub lipschitz_checked: bool,
}

#[inline]
pub const fn crest_step_cap_for_tier(hw_tier: u8) -> Option<u32> {
    match hw_tier {
        0 | 1 => Some(CREST_STEPS_H0_COMPACT),
        2 | 3 => Some(CREST_STEPS_H2_STANDARD),
        4 | 5 => Some(CREST_STEPS_H4_EXTENDED),
        _ => None,
    }
}

/// Validates an explicit Q8.8 Lipschitz constant against `CREST_LIPSCHITZ_Q8_8_MAX` (`256` == `1.0`).
#[inline]
pub fn validate_crest_lipschitz_q8_8(k_q8_8: u16) -> Result<(), ForgeError> {
    if k_q8_8 > CREST_LIPSCHITZ_Q8_8_MAX {
        return Err(ForgeError::WgslValidation("Lipschitz bound exceeds 1.0 (256 Q8.8)".to_string()));
    }
    Ok(())
}

/// ASCII identifier token scanner skipping `//` and `/* ... */` comments,
/// rejecting `for`, `while`, `loop`, `continuing`, and `discard`.
pub fn contains_forbidden_wgsl_keyword(src: &str) -> bool {
    let b = src.as_bytes();
    let (len, mut i, mut block_depth) = (b.len(), 0usize, 0usize);
    while i < len {
        if block_depth > 0 {
            if i + 1 < len && b[i] == b'/' && b[i + 1] == b'*' { block_depth += 1; i += 2; }
            else if i + 1 < len && b[i] == b'*' && b[i + 1] == b'/' { block_depth -= 1; i += 2; }
            else { i += 1; }
        } else if i + 1 < len && b[i] == b'/' && b[i + 1] == b'/' {
            i += 2;
            while i < len && b[i] != b'\n' { i += 1; }
        } else if i + 1 < len && b[i] == b'/' && b[i + 1] == b'*' {
            block_depth = 1; i += 2;
        } else if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            let start = i; i += 1;
            while i < len && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
            if matches!(&b[start..i], b"for" | b"while" | b"loop" | b"continuing" | b"discard") { return true; }
        } else if b[i].is_ascii_alphanumeric() {
            while i < len && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
        } else {
            i += 1;
        }
    }
    false
}

#[cfg(feature = "prism-validate")]
pub fn block_has_loop(block: &prism::Block) -> bool {
    for stmt in block.iter() {
        let hit = match stmt {
            prism::Statement::Loop { .. } => true,
            prism::Statement::Block(inner) => block_has_loop(inner),
            prism::Statement::If { accept, reject, .. } => block_has_loop(accept) || block_has_loop(reject),
            prism::Statement::Switch { cases, .. } => cases.iter().any(|c| block_has_loop(&c.body)),
            _ => false,
        };
        if hit { return true; }
    }
    false
}

#[cfg(feature = "prism-validate")]
fn collect_block_calls(block: &prism::Block, calls: &mut Vec<prism::Handle<prism::Function>>, stmts: &mut u64) {
    for stmt in block.iter() {
        *stmts = stmts.saturating_add(1);
        match stmt {
            prism::Statement::Call { function, .. } => calls.push(*function),
            prism::Statement::Block(inner) => collect_block_calls(inner, calls, stmts),
            prism::Statement::If { accept, reject, .. } => {
                collect_block_calls(accept, calls, stmts);
                collect_block_calls(reject, calls, stmts);
            }
            prism::Statement::Switch { cases, .. } => {
                for c in cases { collect_block_calls(&c.body, calls, stmts); }
            }
            prism::Statement::Loop { body, continuing, .. } => {
                collect_block_calls(body, calls, stmts);
                collect_block_calls(continuing, calls, stmts);
            }
            _ => {}
        }
    }
}

#[cfg(feature = "prism-validate")]
fn dfs_call_budget(
    func_handle: prism::Handle<prism::Function>,
    module: &prism::Module,
    colors: &mut hashbrown::HashMap<usize, u8>,
    memo: &mut hashbrown::HashMap<usize, (u64, u32)>,
) -> Result<(u64, u32), ForgeError> {
    let key = func_handle.index();
    match colors.get(&key).copied().unwrap_or(0) {
        1 => return Err(ForgeError::WgslValidation("Recursive call cycle detected in token-crest WGSL".to_string())),
        2 => return Ok(*memo.get(&key).unwrap_or(&(0, 0))),
        _ => {}
    }
    colors.insert(key, 1);
    let func = &module.functions[func_handle];
    let (mut calls, mut stmts) = (Vec::new(), 0u64);
    collect_block_calls(&func.body, &mut calls, &mut stmts);
    let mut total_ops = stmts.saturating_add(func.expressions.len() as u64);
    let mut max_depth = 1u32;
    for callee in calls {
        let (c_ops, c_depth) = dfs_call_budget(callee, module, colors, memo)?;
        total_ops = total_ops.saturating_add(c_ops);
        max_depth = max_depth.max(c_depth.saturating_add(1));
        if max_depth > CREST_MAX_CALL_DEPTH {
            return Err(ForgeError::WgslValidation("Token-crest call depth exceeds limit".to_string()));
        }
        if total_ops > CREST_MAX_EXPANDED_OPS {
            return Err(ForgeError::WgslValidation("Expanded token-crest op count exceeds budget".to_string()));
        }
    }
    colors.insert(key, 2);
    memo.insert(key, (total_ops, max_depth));
    Ok((total_ops, max_depth))
}

#[cfg(feature = "prism-validate")]
fn check_call_graph_bounds(module: &prism::Module) -> Result<(u64, u32), ForgeError> {
    let mut colors = hashbrown::HashMap::new();
    let mut memo = hashbrown::HashMap::new();
    for (handle, _) in module.functions.iter() {
        let _ = dfs_call_budget(handle, module, &mut colors, &mut memo)?;
    }
    let (mut worst_ops, mut worst_depth) = (0u64, 0u32);
    for ep in &module.entry_points {
        let (mut calls, mut stmts) = (Vec::new(), 0u64);
        collect_block_calls(&ep.function.body, &mut calls, &mut stmts);
        let mut ops = stmts.saturating_add(ep.function.expressions.len() as u64);
        let mut depth = 0u32;
        for callee in calls {
            let (c_ops, c_depth) = dfs_call_budget(callee, module, &mut colors, &mut memo)?;
            ops = ops.saturating_add(c_ops);
            depth = depth.max(c_depth);
        }
        if depth > CREST_MAX_CALL_DEPTH || ops > CREST_MAX_EXPANDED_OPS {
            return Err(ForgeError::WgslValidation("Entry point expanded call-graph exceeds budget".to_string()));
        }
        worst_ops = worst_ops.max(ops);
        worst_depth = worst_depth.max(depth);
    }
    Ok((worst_ops, worst_depth))
}

#[cfg(feature = "prism-validate")]
fn literal_f64(expr: &prism::Expression, module: &prism::Module) -> Option<f64> {
    match expr {
        prism::Expression::Literal(prism::Literal::F32(v)) => Some(*v as f64),
        prism::Expression::Literal(prism::Literal::F64(v)) => Some(*v),
        prism::Expression::Constant(ch) => literal_f64(&module.global_expressions[module.constants[*ch].init], module),
        _ => None,
    }
}

#[cfg(feature = "prism-validate")]
fn expr_lipschitz(
    expr_h: prism::Handle<prism::Expression>,
    func: &prism::Function,
    module: &prism::Module,
    memo: &mut hashbrown::HashMap<usize, f64>,
) -> Result<f64, ForgeError> {
    let key = expr_h.index();
    if let Some(&v) = memo.get(&key) { return Ok(v); }
    let val = match &func.expressions[expr_h] {
        prism::Expression::Literal(_) | prism::Expression::Constant(_) | prism::Expression::Override(_)
        | prism::Expression::ZeroValue(_) | prism::Expression::GlobalVariable(_) => 0.0,
        prism::Expression::FunctionArgument(0) => 1.0,
        prism::Expression::FunctionArgument(_) => 0.0,
        prism::Expression::AccessIndex { base, .. } => expr_lipschitz(*base, func, module, memo)?,
        prism::Expression::Swizzle { vector, .. } => expr_lipschitz(*vector, func, module, memo)?,
        prism::Expression::Splat { value, .. } => expr_lipschitz(*value, func, module, memo)?,
        prism::Expression::Compose { components, .. } => {
            let mut sum_sq = 0.0f64;
            for &c in components { let lc = expr_lipschitz(c, func, module, memo)?; sum_sq += lc * lc; }
            sum_sq.sqrt()
        }
        prism::Expression::Unary { op: prism::UnaryOperator::Negate, expr } => expr_lipschitz(*expr, func, module, memo)?,
        prism::Expression::Binary { op: prism::BinaryOperator::Add | prism::BinaryOperator::Subtract, left, right } => {
            expr_lipschitz(*left, func, module, memo)? + expr_lipschitz(*right, func, module, memo)?
        }
        prism::Expression::Binary { op: prism::BinaryOperator::Multiply, left, right } => {
            if let Some(c) = literal_f64(&func.expressions[*left], module) {
                c.abs() * expr_lipschitz(*right, func, module, memo)?
            } else if let Some(c) = literal_f64(&func.expressions[*right], module) {
                c.abs() * expr_lipschitz(*left, func, module, memo)?
            } else {
                return Err(ForgeError::WgslValidation("Non-constant product in sdf_* breaks static Lipschitz proof".to_string()));
            }
        }
        prism::Expression::Binary { op: prism::BinaryOperator::Divide, left, right } => {
            match literal_f64(&func.expressions[*right], module) {
                Some(c) if c.abs() > 0.0 => expr_lipschitz(*left, func, module, memo)? / c.abs(),
                _ => return Err(ForgeError::WgslValidation("Non-constant or zero division in sdf_* breaks Lipschitz proof".to_string())),
            }
        }
        prism::Expression::Math { fun: prism::MathFunction::Abs | prism::MathFunction::Sin | prism::MathFunction::Cos | prism::MathFunction::Tanh | prism::MathFunction::Asinh | prism::MathFunction::Length, arg, .. } => {
            expr_lipschitz(*arg, func, module, memo)?
        }
        prism::Expression::Math { fun: prism::MathFunction::Min | prism::MathFunction::Max | prism::MathFunction::Distance, arg, arg1: Some(a1), .. } => {
            expr_lipschitz(*arg, func, module, memo)?.max(expr_lipschitz(*a1, func, module, memo)?)
        }
        _ => return Err(ForgeError::WgslValidation("Unsupported expression in sdf_* Lipschitz proof".to_string())),
    };
    memo.insert(key, val);
    Ok(val)
}

#[cfg(feature = "prism-validate")]
fn check_lipschitz_in_block(block: &prism::Block, func: &prism::Function, module: &prism::Module, memo: &mut hashbrown::HashMap<usize, f64>) -> Result<(), ForgeError> {
    for stmt in block.iter() {
        match stmt {
            prism::Statement::Return { value: Some(v) } => {
                let k = expr_lipschitz(*v, func, module, memo)?;
                if !k.is_finite() || k > 1.0 + 1e-6 {
                    return Err(ForgeError::WgslValidation(format!("SDF Lipschitz constant {k:.4} exceeds 1.0 (256 Q8.8)")));
                }
            }
            prism::Statement::Block(b) => check_lipschitz_in_block(b, func, module, memo)?,
            prism::Statement::If { accept, reject, .. } => {
                check_lipschitz_in_block(accept, func, module, memo)?;
                check_lipschitz_in_block(reject, func, module, memo)?;
            }
            prism::Statement::Switch { cases, .. } => {
                for c in cases { check_lipschitz_in_block(&c.body, func, module, memo)?; }
            }
            _ => {}
        }
    }
    Ok(())
}

#[cfg(feature = "prism-validate")]
fn check_lipschitz_module(module: &prism::Module) -> Result<(), ForgeError> {
    let inspect_exprs = |func: &prism::Function| -> Result<(), ForgeError> {
        for (_, expr) in func.expressions.iter() {
            match expr {
                prism::Expression::Literal(prism::Literal::F32(v)) if !v.is_finite() => {
                    return Err(ForgeError::WgslValidation("Non-finite f32 literal in token-crest WGSL".to_string()));
                }
                prism::Expression::Literal(prism::Literal::F64(v)) if !v.is_finite() => {
                    return Err(ForgeError::WgslValidation("Non-finite f64 literal in token-crest WGSL".to_string()));
                }
                prism::Expression::Math { fun: prism::MathFunction::Tan | prism::MathFunction::Sinh | prism::MathFunction::Cosh | prism::MathFunction::Atanh | prism::MathFunction::Acosh, .. } => {
                    return Err(ForgeError::WgslValidation("Unbounded-derivative trig/hyperbolic op forbidden in token-crest WGSL".to_string()));
                }
                prism::Expression::Binary { op: prism::BinaryOperator::Divide, right, .. } => {
                    match &func.expressions[*right] {
                        prism::Expression::Derivative { .. } => return Err(ForgeError::WgslValidation("Division by screen-space derivative forbidden".to_string())),
                        prism::Expression::Literal(prism::Literal::F32(v)) if *v == 0.0 => return Err(ForgeError::WgslValidation("Division by zero literal".to_string())),
                        prism::Expression::Literal(prism::Literal::U32(0) | prism::Literal::I32(0)) => return Err(ForgeError::WgslValidation("Division by zero integer literal".to_string())),
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        Ok(())
    };
    for (_, f) in module.functions.iter() {
        inspect_exprs(f)?;
        if f.name.as_deref().is_some_and(|n| n.to_ascii_lowercase().contains("sdf")) {
            let mut memo = hashbrown::HashMap::new();
            check_lipschitz_in_block(&f.body, f, module, &mut memo)?;
        }
    }
    for ep in &module.entry_points { inspect_exprs(&ep.function)?; }
    Ok(())
}

/// Validates token-crest WGSL via Prism (`Capabilities::empty()`), rejecting loops, recursion,
/// exponential call-graph expansion, and Lipschitz `K > 1.0` violations. Fails closed without `prism-validate`.
pub fn validate_token_crest_wgsl(src: &str) -> Result<CrestValidationSummary, ForgeError> {
    if src.trim().is_empty() {
        return Err(ForgeError::WgslValidation("Empty token-crest WGSL source".to_string()));
    }
    if contains_forbidden_wgsl_keyword(src) {
        return Err(ForgeError::WgslValidation("Forbidden WGSL loop or discard keyword".to_string()));
    }
    #[cfg(feature = "prism-validate")]
    {
        let module = prism::front::wgsl::parse_str(src).map_err(|e| ForgeError::WgslParse(e.emit_to_string(src)))?;
        if module.entry_points.is_empty() {
            return Err(ForgeError::WgslValidation("Missing WGSL entry point".to_string()));
        }
        if module.functions.iter().any(|(_, f)| block_has_loop(&f.body))
            || module.entry_points.iter().any(|ep| block_has_loop(&ep.function.body))
        {
            return Err(ForgeError::WgslValidation("Unbounded loop detected in Prism IR".to_string()));
        }
        let (expanded_op_count, max_call_depth) = check_call_graph_bounds(&module)?;
        check_lipschitz_module(&module)?;
        let mut validator = prism::valid::Validator::new(prism::valid::ValidationFlags::all(), prism::valid::Capabilities::empty());
        validator.validate(&module).map_err(|e| ForgeError::WgslValidation(format!("{e:?}")))?;
        Ok(CrestValidationSummary {
            entry_points: module.entry_points.len(),
            loop_free: true,
            prism_validated: true,
            expanded_op_count,
            max_call_depth,
            lipschitz_checked: true,
        })
    }
    #[cfg(not(feature = "prism-validate"))]
    {
        Err(ForgeError::WgslValidation("prism-validate feature is required for certified token-crest validation".to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upgraded_crest_shaders_validate_and_reject_recursion_dag_blowup_and_bad_lipschitz() {
        assert_eq!(crest_step_cap_for_tier(5), Some(128));
        assert_eq!(crest_step_cap_for_tier(6), None);
        assert!(validate_crest_lipschitz_q8_8(256).is_ok());
        assert!(validate_crest_lipschitz_q8_8(257).is_err());
        for src in [TOKEN_CREST_HAMILTONIAN_WGSL, TOKEN_CREST_OPEN_MEDICINE_HELIX_WGSL] {
            assert!(src.contains("u.max_steps") && src.contains("u.branch_q") && src.contains("u.calm_reduced_motion") && src.contains("u.anchor128_enabled"));
            let res = validate_token_crest_wgsl(src);
            #[cfg(feature = "prism-validate")]
            {
                let summary = res.expect("crest shader validates with prism");
                assert!(summary.loop_free && summary.prism_validated && summary.lipschitz_checked);
                assert!(summary.expanded_op_count <= CREST_MAX_EXPANDED_OPS);
            }
            #[cfg(not(feature = "prism-validate"))]
            assert!(res.is_err());
        }
        #[cfg(feature = "prism-validate")]
        {
            let rec = "fn f(x: f32) -> f32 { return f(x); }\n@fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { return vec4<f32>(f(uv.x)); }";
            assert!(validate_token_crest_wgsl(rec).is_err());
            let mut dag = String::from("fn f0(x: f32) -> f32 { return x + 0.1; }\n");
            for k in 1..=13 { dag.push_str(&format!("fn f{k}(x: f32) -> f32 {{ return f{}(x) + f{}(x); }}\n", k - 1, k - 1)); }
            dag.push_str("@fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { return vec4<f32>(f13(uv.x)); }");
            assert!(validate_token_crest_wgsl(&dag).is_err());
            let bad_lip = "fn sdf_bad(p: vec3<f32>) -> f32 { return length(p) * 2.0; }\n@fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { return vec4<f32>(sdf_bad(vec3<f32>(uv, 0.0))); }";
            assert!(validate_token_crest_wgsl(bad_lip).is_err());
            let bad_tan = "@fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { return vec4<f32>(tan(uv.x)); }";
            assert!(validate_token_crest_wgsl(bad_tan).is_err());
            let sw = "@group(0) @binding(0) var<uniform> k: u32;\n@fragment fn fs_main() -> @location(0) vec4<f32> { switch (k) { default: { loop { break; } } } return vec4<f32>(0.0); }";
            let module = prism::front::wgsl::parse_str(sw).expect("parse switch+loop");
            assert!(block_has_loop(&module.entry_points[0].function.body));
        }
    }
}
