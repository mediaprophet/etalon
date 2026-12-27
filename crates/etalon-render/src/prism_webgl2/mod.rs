//! Prism IR sanitizer and WGSL → GLSL ES 300 bridge for WebGL2 compatibility.

pub mod bridge;
mod depth_load;
pub mod runtime;
pub mod sanitize;

pub use bridge::*;
pub use runtime::*;
pub use sanitize::*;

#[cfg(test)]
mod sota01a_shader_tests;
