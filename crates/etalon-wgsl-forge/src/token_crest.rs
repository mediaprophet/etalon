// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

//! Loop-free bounded WGSL token-crest certification and `PATCH-VOL3` templates.

use crate::ir::ForgeError;

pub const CREST_STEPS_H0_COMPACT: u32 = 24;
pub const CREST_STEPS_H2_STANDARD: u32 = 64;
pub const CREST_STEPS_H4_EXTENDED: u32 = 128;
pub const CREST_LIPSCHITZ_Q8_8_MAX: u16 = 256;

pub const TOKEN_CREST_HAMILTONIAN_WGSL: &str = concat!(
    "struct CrestUniforms{time_sec:f32,branch_q:u32,calm_reduced_motion:u32,max_steps:u32,iridescence_weight:f32,tilt_x:f32,tilt_y:f32,anchor_seed:u32};",
    "@group(0)@binding(0)var<uniform> u:CrestUniforms;",
    "fn emf_spectrum(ph:f32)->vec3<f32>{return vec3<f32>(0.5)+vec3<f32>(0.5)*cos(vec3<f32>(ph)+vec3<f32>(0.0,2.0944,4.1888));}",
    "fn hamiltonian_spline(t:f32,q:u32,calm:u32)->f32{if(calm!=0u){return 0.0;}let s=fract(t);let h=3.0*s*s-2.0*s*s*s;return exp(-0.15*s)*cos(select(1.8,0.8,q>0u)*t)+0.1*h;}",
    "@fragment fn fs_main(@location(0) uv:vec2<f32>)->@location(0) vec4<f32>{",
    "let p=uv*2.0-vec2<f32>(1.0,1.0);let osc=hamiltonian_spline(u.time_sec,u.branch_q,u.calm_reduced_motion);",
    "let d=abs(length(p)-0.60)-0.08;let mask=1.0-smoothstep(-0.02,0.02,d);",
    "let matte=select(1.0,0.15,u.branch_q>=2u);let a=f32(u.anchor_seed&15u)*0.02;",
    "let col=vec3<f32>(0.18,0.44,0.62)+emf_spectrum(atan2(p.y,p.x)*2.0+osc+u.tilt_x+u.tilt_y+a)*u.iridescence_weight*matte*0.42;",
    "return vec4<f32>(col*mask,mask);}"
);

pub const TOKEN_CREST_OPEN_MEDICINE_HELIX_WGSL: &str = concat!(
    "struct CrestUniforms{time_sec:f32,branch_q:u32,calm_reduced_motion:u32,max_steps:u32,iridescence_weight:f32,tilt_x:f32,tilt_y:f32,anchor_seed:u32};",
    "@group(0)@binding(0)var<uniform> u:CrestUniforms;",
    "fn emf_spectrum(ph:f32)->vec3<f32>{return vec3<f32>(0.5)+vec3<f32>(0.5)*cos(vec3<f32>(ph)+vec3<f32>(0.0,2.0944,4.1888));}",
    "fn hamiltonian_osc(t:f32,q:u32,calm:u32)->f32{if(calm!=0u){return 0.0;}return exp(-0.15*fract(t))*cos(select(1.6,0.75,q>0u)*t);}",
    "@fragment fn fs_main(@location(0) uv:vec2<f32>)->@location(0) vec4<f32>{",
    "let p=uv*2.0-vec2<f32>(1.0,1.0);let osc=hamiltonian_osc(u.time_sec,u.branch_q,u.calm_reduced_motion);",
    "let sx=0.16*sin(p.y*4.5+osc);let s1=abs(p.x-sx)*0.78-0.05;let s2=abs(p.x+sx)*0.78-0.05;",
    "let helix=max(min(s1,s2),abs(p.y)-0.62);let ring=abs(length(p)-0.78)-0.04;",
    "let mask=1.0-smoothstep(-0.02,0.02,min(helix,ring));let matte=select(1.0,0.12,u.branch_q>=2u);",
    "let col=vec3<f32>(0.10,0.52,0.68)+emf_spectrum(p.y*3.2+osc+u.tilt_x+u.tilt_y+f32(u.anchor_seed&15u)*0.02)*u.iridescence_weight*matte*0.48;",
    "return vec4<f32>(col*mask,mask);}"
);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrestValidationSummary {
    pub entry_points: usize,
    pub loop_free: bool,
    pub naga_validated: bool,
}

#[inline]
pub const fn crest_step_cap_for_tier(hw_tier: u8) -> u32 {
    match hw_tier {
        0 | 1 => CREST_STEPS_H0_COMPACT,
        2 | 3 => CREST_STEPS_H2_STANDARD,
        _ => CREST_STEPS_H4_EXTENDED,
    }
}

/// ASCII identifier token scanner skipping `//` and `/* ... */` comments,
/// rejecting `for`, `while`, `loop`, `continuing`, and `discard`.
pub fn contains_forbidden_wgsl_keyword(src: &str) -> bool {
    let b = src.as_bytes();
    let (len, mut i, mut block_depth) = (b.len(), 0usize, 0usize);
    while i < len {
        if block_depth > 0 {
            if i + 1 < len && b[i] == b'/' && b[i + 1] == b'*' {
                block_depth += 1;
                i += 2;
            } else if i + 1 < len && b[i] == b'*' && b[i + 1] == b'/' {
                block_depth -= 1;
                i += 2;
            } else {
                i += 1;
            }
        } else if i + 1 < len && b[i] == b'/' && b[i + 1] == b'/' {
            i += 2;
            while i < len && b[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < len && b[i] == b'/' && b[i + 1] == b'*' {
            block_depth = 1;
            i += 2;
        } else if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            let start = i;
            i += 1;
            while i < len && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            if matches!(&b[start..i], b"for" | b"while" | b"loop" | b"continuing" | b"discard") {
                return true;
            }
        } else if b[i].is_ascii_alphanumeric() {
            while i < len && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    false
}

#[cfg(feature = "naga-validate")]
pub fn block_has_loop(block: &naga::Block) -> bool {
    for stmt in block.iter() {
        let hit = match stmt {
            naga::Statement::Loop { .. } => true,
            naga::Statement::Block(inner) => block_has_loop(inner),
            naga::Statement::If { accept, reject, .. } => {
                block_has_loop(accept) || block_has_loop(reject)
            }
            naga::Statement::Switch { cases, .. } => cases.iter().any(|c| block_has_loop(&c.body)),
            _ => false,
        };
        if hit {
            return true;
        }
    }
    false
}

pub fn validate_token_crest_wgsl(src: &str) -> Result<CrestValidationSummary, ForgeError> {
    if src.trim().is_empty() {
        return Err(ForgeError::WgslValidation("Empty token-crest WGSL source".to_string()));
    }
    if contains_forbidden_wgsl_keyword(src) {
        return Err(ForgeError::WgslValidation("Forbidden WGSL loop or discard keyword".to_string()));
    }
    #[cfg(feature = "naga-validate")]
    {
        let module = naga::front::wgsl::parse_str(src)
            .map_err(|e| ForgeError::WgslParse(e.emit_to_string(src)))?;
        if module.entry_points.is_empty() {
            return Err(ForgeError::WgslValidation("Missing WGSL entry point".to_string()));
        }
        if module.functions.iter().any(|(_, f)| block_has_loop(&f.body))
            || module.entry_points.iter().any(|ep| block_has_loop(&ep.function.body))
        {
            return Err(ForgeError::WgslValidation("Unbounded loop detected in Naga IR".to_string()));
        }
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator.validate(&module).map_err(|e| ForgeError::WgslValidation(format!("{e:?}")))?;
        return Ok(CrestValidationSummary {
            entry_points: module.entry_points.len(),
            loop_free: true,
            naga_validated: true,
        });
    }
    #[cfg(not(feature = "naga-validate"))]
    Ok(CrestValidationSummary { entry_points: 0, loop_free: true, naga_validated: false })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_crest_shaders_validate_and_reject_loops() {
        for src in [TOKEN_CREST_HAMILTONIAN_WGSL, TOKEN_CREST_OPEN_MEDICINE_HELIX_WGSL] {
            let summary = validate_token_crest_wgsl(src).expect("crest shader validates");
            assert!(summary.loop_free);
            assert_eq!(summary.naga_validated, cfg!(feature = "naga-validate"));
        }
        for bad in ["for(var i=0;i<9;i++){}", "loop\n{}", "while(true){}", "continuing{}", "discard;"] {
            assert!(contains_forbidden_wgsl_keyword(bad));
            assert!(validate_token_crest_wgsl(bad).is_err());
        }
        assert!(!contains_forbidden_wgsl_keyword("// loop for while discard\nlet loop_count = 0u;"));
        #[cfg(feature = "naga-validate")]
        {
            let sw = "@group(0) @binding(0) var<uniform> k: u32;\n@fragment fn fs_main() -> @location(0) vec4<f32> { switch (k) { default: { loop { break; } } } return vec4<f32>(0.0); }";
            let module = naga::front::wgsl::parse_str(sw).expect("parse switch+loop");
            assert!(block_has_loop(&module.entry_points[0].function.body));
        }
    }
}
