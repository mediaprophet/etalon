//! Portable 4-cascade CSM sun shadow array and local spot/point shadow atlas resources.

use crate::shadow_math::{
    SpotPointShadowAtlasSlot, CSM_4_CASCADE_COUNT, CSM_4_RESOLUTION_CANDIDATES,
    LOCAL_SHADOW_ATLAS_GRID_DIM, LOCAL_SHADOW_ATLAS_RESOLUTION_CANDIDATES, MAX_LOCAL_SHADOW_SLOTS,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ShadowUniform {
    pub light_view_projection: [[[f32; 4]; 4]; SHADOW_CASCADE_COUNT],
    /// enabled, inverse resolution, bounded fallback receiver bias, camera split depth
    pub params: [f32; 4],
}

pub const SHADOW_CASCADE_COUNT: usize = 2;

/// 256-byte-aligned dynamic uniform stride for local shadow atlas pass matrices (holds a 288-byte `Csm4ShadowUniform`).
pub const LOCAL_SHADOW_UNIFORM_STRIDE: u64 = 512;

/// 4-Cascade Cascaded Shadow Map (CSM) GPU uniform block (288 bytes) with practical split distances
/// and smooth inter-cascade blend band parameters.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Csm4ShadowUniform {
    pub light_view_projection: [[[f32; 4]; 4]; CSM_4_CASCADE_COUNT],
    /// Split distances `[z0, z1, z2, z3]` in camera view space.
    pub cascade_splits: [f32; CSM_4_CASCADE_COUNT],
    /// `[enabled, inv_resolution, receiver_bias, blend_band_fraction]`
    pub params: [f32; 4],
}

const _: [(); 288] = [(); std::mem::size_of::<Csm4ShadowUniform>()];

/// 800-byte uniform block (`<= 16 KiB` WebGL2 UBO limit) carrying local spot/point shadow atlas slots
/// and extra 4-cascade CSM / PCSS configuration without expanding `Csm4ShadowUniform`'s 288-byte ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LocalShadowAtlasUniform {
    /// `[active_slot_count, inv_atlas_resolution, pcf_radius_texels, normal_bias]`
    pub atlas_params: [f32; 4],
    /// `[active_cascades, pcss_light_size, camera_near, pcss_enabled]`
    pub sun_extra: [f32; 4],
    pub slots: [SpotPointShadowAtlasSlot; MAX_LOCAL_SHADOW_SLOTS],
}

const _: [(); 800] = [(); std::mem::size_of::<LocalShadowAtlasUniform>()];

/// 4-layer `Depth32Float` `texture_depth_2d_array` target for 4-cascade CSM sun shadows.
/// Consumes only 1 combined WebGL2 texture unit (`sampler2DArrayShadow`).
pub struct ShadowTarget<R> {
    pub _texture: etalon::Texture,
    /// Full 4-layer `D2Array` view bound into `mesh.wgsl` at `@group(0) @binding(2)`.
    pub array_view: etalon::TextureView,
    /// Per-layer 2D render-attachment views for cascades `0..4`.
    pub views: [etalon::TextureView; CSM_4_CASCADE_COUNT],
    pub _reservation: R,
    pub resolution: u32,
    /// Active cascade count (`4` on desktop H2–H3; degrades cleanly to `2` under tight VRAM budgets).
    pub active_cascades: usize,
}

impl<R> ShadowTarget<R> {
    /// Try 4-cascade quality tiers from high (`2048²`) to low (`512²`). If even the smallest
    /// 4-layer allocation is refused, return `None` so the material shader uses its unshadowed fallback.
    pub fn try_new(
        device: &etalon::Device,
        mut reserve: impl FnMut(u64) -> Option<R>,
    ) -> Option<Self> {
        let max_dim = device.limits().max_texture_dimension_2d;
        for resolution in CSM_4_RESOLUTION_CANDIDATES {
            if resolution > max_dim {
                continue;
            }
            let bytes = u64::from(resolution)
                .checked_mul(u64::from(resolution))?
                .checked_mul(4)?
                .checked_mul(CSM_4_CASCADE_COUNT as u64)?;
            let Some(reservation) = reserve(bytes) else {
                continue;
            };
            let texture = device.create_texture(&etalon::TextureDescriptor {
                label: Some("qualia-sun-shadow-csm4-depth-array"),
                size: etalon::Extent3d {
                    width: resolution,
                    height: resolution,
                    depth_or_array_layers: CSM_4_CASCADE_COUNT as u32,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: etalon::TextureDimension::D2,
                format: etalon::TextureFormat::Depth32Float,
                usage: etalon::TextureUsages::RENDER_ATTACHMENT
                    | etalon::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let array_view = texture.create_view(&etalon::TextureViewDescriptor {
                label: Some("qualia-sun-shadow-csm4-array-view"),
                format: Some(etalon::TextureFormat::Depth32Float),
                dimension: Some(etalon::TextureViewDimension::D2Array),
                aspect: etalon::TextureAspect::DepthOnly,
                base_mip_level: 0,
                mip_level_count: Some(1),
                base_array_layer: 0,
                array_layer_count: Some(CSM_4_CASCADE_COUNT as u32),
                ..Default::default()
            });
            let views = std::array::from_fn(|cascade| {
                texture.create_view(&etalon::TextureViewDescriptor {
                    label: Some("qualia-sun-shadow-csm-layer-view"),
                    format: Some(etalon::TextureFormat::Depth32Float),
                    dimension: Some(etalon::TextureViewDimension::D2),
                    aspect: etalon::TextureAspect::DepthOnly,
                    base_mip_level: 0,
                    mip_level_count: Some(1),
                    base_array_layer: cascade as u32,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            });
            let active_cascades = if resolution >= 1024 {
                CSM_4_CASCADE_COUNT
            } else {
                SHADOW_CASCADE_COUNT
            };
            return Some(Self {
                _texture: texture,
                array_view,
                views,
                _reservation: reservation,
                resolution,
                active_cascades,
            });
        }
        None
    }
}

/// Square `Depth32Float` shadow atlas for local spot and point light shadow casters.
/// Bound at `@group(0) @binding(3)` in `mesh.wgsl` (reusing the former `sun_shadow_far` TU).
pub struct LocalShadowAtlasTarget<R> {
    pub _texture: etalon::Texture,
    pub view: etalon::TextureView,
    pub _reservation: R,
    pub resolution: u32,
    pub grid_dim: u32,
}

impl<R> LocalShadowAtlasTarget<R> {
    pub fn try_new(
        device: &etalon::Device,
        mut reserve: impl FnMut(u64) -> Option<R>,
    ) -> Option<Self> {
        let max_dim = device.limits().max_texture_dimension_2d;
        for resolution in LOCAL_SHADOW_ATLAS_RESOLUTION_CANDIDATES {
            if resolution > max_dim {
                continue;
            }
            let bytes = u64::from(resolution)
                .checked_mul(u64::from(resolution))?
                .checked_mul(4)?;
            let Some(reservation) = reserve(bytes) else {
                continue;
            };
            let texture = device.create_texture(&etalon::TextureDescriptor {
                label: Some("qualia-local-shadow-atlas-depth"),
                size: etalon::Extent3d {
                    width: resolution,
                    height: resolution,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: etalon::TextureDimension::D2,
                format: etalon::TextureFormat::Depth32Float,
                usage: etalon::TextureUsages::RENDER_ATTACHMENT
                    | etalon::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&etalon::TextureViewDescriptor {
                label: Some("qualia-local-shadow-atlas-view"),
                format: Some(etalon::TextureFormat::Depth32Float),
                dimension: Some(etalon::TextureViewDimension::D2),
                aspect: etalon::TextureAspect::DepthOnly,
                base_mip_level: 0,
                mip_level_count: Some(1),
                base_array_layer: 0,
                array_layer_count: Some(1),
                ..Default::default()
            });
            return Some(Self {
                _texture: texture,
                view,
                _reservation: reservation,
                resolution,
                grid_dim: LOCAL_SHADOW_ATLAS_GRID_DIM,
            });
        }
        None
    }
}

/// Creates a tiny 1×1×4 `Depth32Float` fallback texture plus both a `D2Array` view (for CSM) and
/// a `D2` layer-0 view (for local shadow atlas fallback without aliasing `scene_depth`).
pub fn create_fallback_csm_array_texture(
    device: &etalon::Device,
) -> (etalon::Texture, etalon::TextureView, etalon::TextureView) {
    let texture = device.create_texture(&etalon::TextureDescriptor {
        label: Some("qualia-sun-shadow-csm4-fallback"),
        size: etalon::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: CSM_4_CASCADE_COUNT as u32,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: etalon::TextureDimension::D2,
        format: etalon::TextureFormat::Depth32Float,
        usage: etalon::TextureUsages::RENDER_ATTACHMENT | etalon::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let array_view = texture.create_view(&etalon::TextureViewDescriptor {
        label: Some("qualia-sun-shadow-csm4-fallback-view"),
        format: Some(etalon::TextureFormat::Depth32Float),
        dimension: Some(etalon::TextureViewDimension::D2Array),
        aspect: etalon::TextureAspect::DepthOnly,
        base_mip_level: 0,
        mip_level_count: Some(1),
        base_array_layer: 0,
        array_layer_count: Some(CSM_4_CASCADE_COUNT as u32),
        ..Default::default()
    });
    let d2_view = texture.create_view(&etalon::TextureViewDescriptor {
        label: Some("qualia-local-shadow-atlas-fallback-view"),
        format: Some(etalon::TextureFormat::Depth32Float),
        dimension: Some(etalon::TextureViewDimension::D2),
        aspect: etalon::TextureAspect::DepthOnly,
        base_mip_level: 0,
        mip_level_count: Some(1),
        base_array_layer: 0,
        array_layer_count: Some(1),
        ..Default::default()
    });
    (texture, array_view, d2_view)
}

/// `compare_sampler`.
pub fn compare_sampler(device: &etalon::Device) -> etalon::Sampler {
    device.create_sampler(&etalon::SamplerDescriptor {
        label: Some("qualia-sun-shadow-compare"),
        address_mode_u: etalon::AddressMode::ClampToEdge,
        address_mode_v: etalon::AddressMode::ClampToEdge,
        address_mode_w: etalon::AddressMode::ClampToEdge,
        mag_filter: etalon::FilterMode::Linear,
        min_filter: etalon::FilterMode::Linear,
        mipmap_filter: etalon::MipmapFilterMode::Nearest,
        compare: Some(etalon::CompareFunction::LessEqual),
        ..Default::default()
    })
}

/// Bind group layout for `sun_shadow.wgsl` `@group(0) @binding(0)` (`Csm4ShadowUniform`).
pub fn matrix_layout(device: &etalon::Device) -> etalon::BindGroupLayout {
    device.create_bind_group_layout(&etalon::BindGroupLayoutDescriptor {
        label: Some("qualia-sun-shadow-matrix-layout"),
        entries: &[etalon::BindGroupLayoutEntry {
            binding: 0,
            visibility: etalon::ShaderStages::VERTEX,
            ty: etalon::BindingType::Buffer {
                ty: etalon::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: std::num::NonZeroU64::new(
                    std::mem::size_of::<Csm4ShadowUniform>() as u64,
                ),
            },
            count: None,
        }],
    })
}

/// Dynamic-offset bind group layout for rendering local shadow atlas tiles via `sun_shadow.wgsl`.
pub fn local_shadow_matrix_layout(device: &etalon::Device) -> etalon::BindGroupLayout {
    device.create_bind_group_layout(&etalon::BindGroupLayoutDescriptor {
        label: Some("qualia-local-shadow-matrix-layout"),
        entries: &[etalon::BindGroupLayoutEntry {
            binding: 0,
            visibility: etalon::ShaderStages::VERTEX,
            ty: etalon::BindingType::Buffer {
                ty: etalon::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: std::num::NonZeroU64::new(
                    std::mem::size_of::<Csm4ShadowUniform>() as u64,
                ),
            },
            count: None,
        }],
    })
}

pub fn record_cascades(
    encoder: &mut etalon::CommandEncoder,
    views: &[etalon::TextureView],
    mut draw: impl FnMut(usize, &mut etalon::RenderPass<'_>),
) {
    const LABELS: [&str; 4] = [
        "portal-sun-shadow-csm-0",
        "portal-sun-shadow-csm-1",
        "portal-sun-shadow-csm-2",
        "portal-sun-shadow-csm-3",
    ];
    for (cascade, view) in views.iter().enumerate() {
        let mut pass = encoder.begin_render_pass(&etalon::RenderPassDescriptor {
            label: Some(LABELS[cascade.min(3)]),
            color_attachments: &[],
            depth_stencil_attachment: Some(etalon::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(etalon::Operations {
                    load: etalon::LoadOp::Clear(1.0),
                    store: etalon::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            occlusion_query_set: None,
            multiview_mask: None,
            timestamp_writes: None,
        });
        draw(cascade, &mut pass);
    }
}
