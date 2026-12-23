//! Portable render-pass mip generation for resident RGBA8 material textures.
//!
//! Mips are generated on-GPU from the preceding level. sRGB reads decode to linear and sRGB
//! render targets encode the averaged result; normal maps average decoded vectors and renormalize.

use etalon::util::DeviceExt;

#[path = "alpha_coverage.rs"]
mod alpha_coverage;
use alpha_coverage::alpha_coverage_plan as build_alpha_coverage_plan;
pub use alpha_coverage::AlphaCoveragePlan;

/// `alpha_coverage_plan`.
pub fn alpha_coverage_plan(
    rgba8: &[u8],
    width: u32,
    height: u32,
    cutoff: f32,
) -> AlphaCoveragePlan {
    build_alpha_coverage_plan(rgba8, width, height, cutoff)
}

/// Builds a complete RGBA8 mip pyramid (`0..=N`, down to `1x1`) while rescaling alpha on mips
/// `1..=N` so the fraction of texels `>= alpha_cutoff` matches mip `0`.
pub fn generate_rgba8_mip_chain_alpha_coverage(
    base_rgba: &[u8],
    width: u32,
    height: u32,
    alpha_cutoff: f32,
) -> Vec<(u32, u32, Vec<u8>)> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let Some(base_pixels) = (width as usize).checked_mul(height as usize) else {
        return Vec::new();
    };
    let Some(base_bytes) = base_pixels.checked_mul(4) else {
        return Vec::new();
    };
    if base_rgba.len() != base_bytes {
        return Vec::new();
    }
    let cutoff = if alpha_cutoff.is_finite() {
        alpha_cutoff.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let base_covered = base_rgba
        .chunks_exact(4)
        .filter(|px| f32::from(px[3]) / 255.0 >= cutoff)
        .count();
    let base_coverage = base_covered as f64 / base_pixels as f64;

    let max_dim = width.max(height);
    let est_levels = (32 - max_dim.leading_zeros()) as usize;
    let mut chain = Vec::with_capacity(est_levels.max(1));
    chain.push((width, height, base_rgba.to_vec()));

    let mut cur_w = width;
    let mut cur_h = height;
    while cur_w > 1 || cur_h > 1 {
        let next_w = (cur_w / 2).max(1);
        let next_h = (cur_h / 2).max(1);
        let Some(next_pixels) = (next_w as usize).checked_mul(next_h as usize) else {
            break;
        };
        let Some(next_bytes) = next_pixels.checked_mul(4) else {
            break;
        };
        let mut next_rgba = vec![0u8; next_bytes];
        let prev_rgba = &chain[chain.len() - 1].2;
        if crate::texture_codec::cpu_mips::downsample_rgba8_level_into(
            prev_rgba,
            cur_w,
            cur_h,
            crate::texture_codec::cpu_mips::CpuTextureMipSemantic::Color,
            &mut next_rgba,
        )
        .is_err()
        {
            break;
        }
        if cutoff > 0.0 && base_covered > 0 {
            let raw_alpha = area_filter_alpha(prev_rgba, cur_w, cur_h, next_w, next_h);
            let max_raw = raw_alpha.iter().copied().fold(0.0_f32, f32::max);
            if max_raw > 0.0 {
                let target_covered = (base_coverage * next_pixels as f64).max(1.0);
                let mut low = 0.0_f32;
                let mut high = raw_alpha
                    .iter()
                    .copied()
                    .filter(|&a| a > 0.0)
                    .map(|a| cutoff / a)
                    .fold(1.0_f32, f32::max)
                    .min(1.0e6);
                let count_at = |scale: f32| -> usize {
                    raw_alpha
                        .iter()
                        .filter(|&&a| {
                            let q = ((a * scale).clamp(0.0, 1.0) * 255.0).round() as u8;
                            f32::from(q) / 255.0 >= cutoff
                        })
                        .count()
                };
                for _ in 0..24 {
                    let mid = (low + high) * 0.5;
                    if (count_at(mid) as f64) > target_covered {
                        high = mid;
                    } else {
                        low = mid;
                    }
                }
                let low_cov = count_at(low);
                let high_cov = count_at(high);
                let scale = if low_cov == 0 && high_cov > 0 {
                    high
                } else {
                    let low_err = (low_cov as f64 - target_covered).abs();
                    let high_err = (high_cov as f64 - target_covered).abs();
                    if low_err < high_err {
                        low
                    } else if high_err < low_err {
                        high
                    } else if (low - 1.0).abs() <= (high - 1.0).abs() {
                        low
                    } else {
                        high
                    }
                };
                for (i, &a) in raw_alpha.iter().enumerate() {
                    next_rgba[i * 4 + 3] = ((a * scale).clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }
        chain.push((next_w, next_h, next_rgba));
        cur_w = next_w;
        cur_h = next_h;
    }
    chain
}

fn area_filter_alpha(
    source_rgba: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<f32> {
    let mut out = Vec::with_capacity((dst_w as usize) * (dst_h as usize));
    let scale_x = src_w as f32 / dst_w as f32;
    let scale_y = src_h as f32 / dst_h as f32;
    for dy in 0..dst_h {
        for dx in 0..dst_w {
            let begin_x = dx as f32 * scale_x;
            let end_x = (dx + 1) as f32 * scale_x;
            let begin_y = dy as f32 * scale_y;
            let end_y = (dy + 1) as f32 * scale_y;
            let mut sum = 0.0_f32;
            let mut weight_sum = 0.0_f32;
            let y_end = (end_y.ceil() as u32).min(src_h);
            let x_end = (end_x.ceil() as u32).min(src_w);
            for sy in (begin_y.floor() as u32)..y_end {
                for sx in (begin_x.floor() as u32)..x_end {
                    let ox = (end_x.min((sx + 1) as f32) - begin_x.max(sx as f32)).max(0.0);
                    let oy = (end_y.min((sy + 1) as f32) - begin_y.max(sy as f32)).max(0.0);
                    let w = ox * oy;
                    let idx = ((sy as usize * src_w as usize) + sx as usize) * 4 + 3;
                    sum += (f32::from(source_rgba[idx]) / 255.0) * w;
                    weight_sum += w;
                }
            }
            out.push(if weight_sum > 0.0 {
                sum / weight_sum
            } else {
                0.0
            });
        }
    }
    out
}

/// Bounded prediction for cutoff coverage after RGBA8 quantization of each generated mip.
///
/// The residual is measured against the uncorrected base level. It is computed by the CPU
/// reference filter and is not a GPU readback measurement; hardware sampling and rasterization
/// still require pixel qualification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AlphaCoverageDiagnostics {
    pub base_coverage: f32,
    pub level_count: usize,
    pub signed_residuals: [f32; 32],
}

impl From<alpha_coverage::AlphaCoveragePlan> for AlphaCoverageDiagnostics {
    fn from(plan: alpha_coverage::AlphaCoveragePlan) -> Self {
        Self {
            base_coverage: plan.base_coverage,
            level_count: plan.level_count,
            signed_residuals: plan.residuals,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum TextureMipSemantic {
    Color,
    /// sRGB colour mips whose alpha is corrected to retain coverage at this cutoff.
    AlphaMask {
        cutoff_bits: u32,
    },
    LinearData,
    Normal,
}

impl TextureMipSemantic {
    /// Alpha mask of the texture.
    pub fn alpha_mask(cutoff: f32) -> Option<Self> {
        (cutoff.is_finite() && (0.0..=1.0).contains(&cutoff)).then_some(Self::AlphaMask {
            cutoff_bits: if cutoff == 0.0 {
                0.0f32.to_bits()
            } else {
                cutoff.to_bits()
            },
        })
    }

    /// `alpha_cutoff`.
    pub fn alpha_cutoff(self) -> Option<f32> {
        match self {
            Self::AlphaMask { cutoff_bits } => {
                let cutoff = f32::from_bits(cutoff_bits);
                (cutoff.is_finite() && (0.0..=1.0).contains(&cutoff)).then_some(cutoff)
            }
            _ => None,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MipParams {
    values: [f32; 4],
}

pub struct MipGenerator {
    bind_layout: etalon::BindGroupLayout,
    srgb_pipeline: etalon::RenderPipeline,
    linear_pipeline: etalon::RenderPipeline,
    normal_pipeline: etalon::RenderPipeline,
}

impl MipGenerator {
    /// Creates a default `MipGenerator`.
    pub fn new(device: &etalon::Device) -> Self {
        let bind_layout = device.create_bind_group_layout(&etalon::BindGroupLayoutDescriptor {
            label: Some("qualia-texture-mip-source-layout"),
            entries: &[
                etalon::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: etalon::ShaderStages::FRAGMENT,
                    ty: etalon::BindingType::Texture {
                        sample_type: etalon::TextureSampleType::Float { filterable: true },
                        view_dimension: etalon::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                etalon::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: etalon::ShaderStages::FRAGMENT,
                    ty: etalon::BindingType::Buffer {
                        ty: etalon::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(16),
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&etalon::PipelineLayoutDescriptor {
            label: Some("qualia-texture-mip-pipeline-layout"),
            bind_group_layouts: &[Some(&bind_layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(etalon::ShaderModuleDescriptor {
            label: Some("qualia-texture-mip-shader"),
            source: etalon::ShaderSource::Wgsl(include_str!("shaders/mip_generate.wgsl").into()),
        });
        let create_pipeline = |label, entry_point, format| {
            device.create_render_pipeline(&etalon::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: etalon::VertexState {
                    module: &shader,
                    entry_point: Some("vertex_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(etalon::FragmentState {
                    module: &shader,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    targets: &[Some(etalon::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: etalon::ColorWrites::ALL,
                    })],
                }),
                primitive: etalon::PrimitiveState {
                    topology: etalon::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: etalon::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        Self {
            bind_layout,
            srgb_pipeline: create_pipeline(
                "qualia-texture-mip-srgb",
                "fragment_color",
                etalon::TextureFormat::Rgba8UnormSrgb,
            ),
            linear_pipeline: create_pipeline(
                "qualia-texture-mip-linear",
                "fragment_linear_data",
                etalon::TextureFormat::Rgba8Unorm,
            ),
            normal_pipeline: create_pipeline(
                "qualia-texture-mip-normal",
                "fragment_normal",
                etalon::TextureFormat::Rgba8Unorm,
            ),
        }
    }

    /// Generates mip levels.
    pub fn generate(
        &self,
        device: &etalon::Device,
        queue: &etalon::Queue,
        texture: &etalon::Texture,
        mip_level_count: u32,
        semantic: TextureMipSemantic,
        alpha_plan: Option<&alpha_coverage::AlphaCoveragePlan>,
    ) {
        if mip_level_count <= 1 {
            queue.submit(std::iter::empty());
            return;
        }
        let pipeline = match semantic {
            TextureMipSemantic::Color | TextureMipSemantic::AlphaMask { .. } => &self.srgb_pipeline,
            TextureMipSemantic::LinearData => &self.linear_pipeline,
            TextureMipSemantic::Normal => &self.normal_pipeline,
        };
        let mut encoder = device.create_command_encoder(&etalon::CommandEncoderDescriptor {
            label: Some("qualia-texture-mip-encoder"),
        });
        for mip_level in 1..mip_level_count {
            let source = texture.create_view(&etalon::TextureViewDescriptor {
                label: Some("qualia-texture-mip-source"),
                base_mip_level: mip_level - 1,
                mip_level_count: Some(1),
                ..Default::default()
            });
            let destination = texture.create_view(&etalon::TextureViewDescriptor {
                label: Some("qualia-texture-mip-destination"),
                base_mip_level: mip_level,
                mip_level_count: Some(1),
                ..Default::default()
            });
            let alpha_buffer = device.create_buffer_init(&etalon::util::BufferInitDescriptor {
                label: Some("qualia-texture-mip-alpha-coverage"),
                contents: bytemuck::bytes_of(&MipParams {
                    values: [
                        alpha_plan.map_or(1.0, |plan| plan.scales[mip_level as usize]),
                        alpha_plan.map_or(0.0, |plan| plan.rounding_biases[mip_level as usize]),
                        if matches!(semantic, TextureMipSemantic::AlphaMask { .. })
                            && alpha_plan.is_some()
                        {
                            1.0
                        } else {
                            0.0
                        },
                        0.0,
                    ],
                }),
                usage: etalon::BufferUsages::UNIFORM,
            });
            let bind_group = device.create_bind_group(&etalon::BindGroupDescriptor {
                label: Some("qualia-texture-mip-source-bind"),
                layout: &self.bind_layout,
                entries: &[
                    etalon::BindGroupEntry {
                        binding: 0,
                        resource: etalon::BindingResource::TextureView(&source),
                    },
                    etalon::BindGroupEntry {
                        binding: 1,
                        resource: alpha_buffer.as_entire_binding(),
                    },
                ],
            });
            let mut pass = encoder.begin_render_pass(&etalon::RenderPassDescriptor {
                label: Some("qualia-texture-mip-level"),
                color_attachments: &[Some(etalon::RenderPassColorAttachment {
                    view: &destination,
                    depth_slice: None,
                    resolve_target: None,
                    ops: etalon::Operations {
                        load: etalon::LoadOp::Clear(etalon::Color::TRANSPARENT),
                        store: etalon::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit(Some(encoder.finish()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn covered_fraction(rgba: &[u8], cutoff: f32) -> f32 {
        let total = rgba.len() / 4;
        if total == 0 {
            return 0.0;
        }
        let covered = rgba
            .chunks_exact(4)
            .filter(|px| f32::from(px[3]) / 255.0 >= cutoff)
            .count();
        covered as f32 / total as f32
    }

    #[test]
    fn generate_rgba8_mip_chain_alpha_coverage_retains_sparse_foliage_mask() {
        // Sparse 1-pixel leaf pattern (25% coverage at cutoff = 0.5) that would vanish at mip 1
        // under naive box-averaged alpha (64/255 = 0.251 < 0.5).
        let (w, h) = (16u32, 16u32);
        let cutoff = 0.5f32;
        let mut base = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                base[idx] = 74;
                base[idx + 1] = 138;
                base[idx + 2] = 56;
                base[idx + 3] = if x % 2 == 0 && y % 2 == 0 { 255 } else { 0 };
            }
        }
        let chain = generate_rgba8_mip_chain_alpha_coverage(&base, w, h, cutoff);
        assert_eq!(chain.len(), 5);
        assert_eq!((chain[0].0, chain[0].1), (16, 16));
        assert_eq!((chain[1].0, chain[1].1), (8, 8));
        assert_eq!((chain[2].0, chain[2].1), (4, 4));
        assert_eq!((chain[3].0, chain[3].1), (2, 2));
        assert_eq!((chain[4].0, chain[4].1), (1, 1));

        let base_cov = covered_fraction(&chain[0].2, cutoff);
        assert!((base_cov - 0.25).abs() < 1e-6);
        for (level, (mw, mh, rgba)) in chain.iter().enumerate().skip(1) {
            assert_eq!(rgba.len(), (*mw as usize) * (*mh as usize) * 4);
            let cov = covered_fraction(rgba, cutoff);
            assert!(
                cov > 0.0,
                "mip {level} ({mw}x{mh}) lost all foliage alpha coverage"
            );
        }
    }

    #[test]
    fn generate_rgba8_mip_chain_alpha_coverage_matches_base_leaf_fraction() {
        let (w, h) = (16u32, 16u32);
        let cutoff = 0.5f32;
        let mut base = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                let dx = (x as f32 - 7.2).abs();
                let dy = (y as f32 - 7.7).abs();
                let dist = (dx * 1.35 + dy * 0.52) / 10.5;
                let alpha = ((1.0 - dist).clamp(0.0, 1.0) * 255.0).round() as u8;
                base[idx] = 82;
                base[idx + 1] = 144;
                base[idx + 2] = 61;
                base[idx + 3] = alpha;
            }
        }
        let chain = generate_rgba8_mip_chain_alpha_coverage(&base, w, h, cutoff);
        let base_cov = covered_fraction(&chain[0].2, cutoff);
        assert!(base_cov > 0.15 && base_cov < 0.50, "base_cov={base_cov}");
        for &(mw, mh, ref rgba) in &chain[1..4] {
            let cov = covered_fraction(rgba, cutoff);
            let max_quant_step = 2.0 / ((mw * mh) as f32);
            assert!(
                (cov - base_cov).abs() <= max_quant_step + 1e-4,
                "{mw}x{mh}: cov={cov} vs base_cov={base_cov}"
            );
        }
        assert!(covered_fraction(&chain[4].2, cutoff) > 0.0);
    }

    #[test]
    fn generate_rgba8_mip_chain_alpha_coverage_handles_invalid_inputs_safely() {
        assert!(generate_rgba8_mip_chain_alpha_coverage(&[], 0, 4, 0.5).is_empty());
        assert!(generate_rgba8_mip_chain_alpha_coverage(&[0u8; 8], 2, 2, 0.5).is_empty());
    }

    #[test]
    fn generate_rgba8_mip_chain_alpha_coverage_handles_npot_ceil_rounding() {
        let (w, h) = (55u32, 55u32);
        let cutoff = 0.5f32;
        let mut base = vec![0u8; (w * h * 4) as usize];
        for (i, px) in base.chunks_exact_mut(4).enumerate() {
            px[0] = 68;
            px[1] = 132;
            px[2] = 52;
            px[3] = if i % 3 == 0 { 255 } else { 0 };
        }
        let chain = generate_rgba8_mip_chain_alpha_coverage(&base, w, h, cutoff);
        assert_eq!(chain.len(), 6);
        assert_eq!((chain[1].0, chain[1].1), (27, 27));
        assert_eq!((chain[5].0, chain[5].1), (1, 1));
        for (mw, mh, rgba) in &chain[1..] {
            assert_eq!(rgba.len(), (*mw as usize) * (*mh as usize) * 4);
            assert!(covered_fraction(rgba, cutoff) > 0.0);
        }
    }
}
