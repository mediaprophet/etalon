//! Resident native/WASM mesh buffers uploaded on an embedding-owned device.
use crate::skeletal::GpuSkinMorphVertex;
use etalon::util::DeviceExt;

pub struct MeshBuffers<R> {
    pub vertex_buf: etalon::Buffer,
    pub color_buf: etalon::Buffer,
    pub normal_buf: etalon::Buffer,
    pub tangent_buf: etalon::Buffer,
    pub uv_buf: etalon::Buffer,
    pub skin_morph_buf: etalon::Buffer,
    pub index_buf: etalon::Buffer,
    pub index_format: etalon::IndexFormat,
    pub vertex_count: u32,
    _reservation: R,
}

impl<R> MeshBuffers<R> {
    pub fn upload(
        device: &etalon::Device,
        positions: &[[f32; 3]],
        colors: &[[f32; 4]],
        normals: &[[f32; 3]],
        tangents: &[[f32; 4]],
        uvs: &[[f32; 2]],
        indices: &[u32],
        reservation: R,
    ) -> Result<Self, String> {
        let neutral = vec![GpuSkinMorphVertex::static_neutral(); positions.len()];
        Self::upload_with_skin_morph(
            device,
            positions,
            colors,
            normals,
            tangents,
            uvs,
            &neutral,
            indices,
            reservation,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_with_skin_morph(
        device: &etalon::Device,
        positions: &[[f32; 3]],
        colors: &[[f32; 4]],
        normals: &[[f32; 3]],
        tangents: &[[f32; 4]],
        uvs: &[[f32; 2]],
        skin_morph: &[GpuSkinMorphVertex],
        indices: &[u32],
        reservation: R,
    ) -> Result<Self, String> {
        let vertex_count =
            u32::try_from(positions.len()).map_err(|_| "Mesh vertex count exceeds GPU ABI")?;
        if colors.len() != positions.len()
            || normals.len() != positions.len()
            || tangents.len() != positions.len()
            || uvs.len() != positions.len()
            || skin_morph.len() != positions.len()
            || indices.iter().any(|&i| i >= vertex_count)
        {
            return Err("Mesh upload streams do not match the vertex/index ABI".into());
        }
        let storage_flag = if device.limits().max_storage_buffer_binding_size > 0 {
            etalon::BufferUsages::STORAGE
        } else {
            etalon::BufferUsages::empty()
        };
        let vertex_ro = |label, contents, allow_storage| {
            let mut usage = etalon::BufferUsages::VERTEX | etalon::BufferUsages::COPY_DST;
            if allow_storage && !storage_flag.is_empty() {
                usage |= storage_flag | etalon::BufferUsages::COPY_SRC;
            }
            device.create_buffer_init(&etalon::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let use_u16 = vertex_count <= 65_536 && indices.iter().all(|&i| i <= u16::MAX as u32);
        let (index_format, index_buf) = if use_u16 {
            let mut packed_u16: Vec<u16> = Vec::with_capacity(indices.len() + (indices.len() & 1));
            for &i in indices {
                packed_u16.push(i as u16);
            }
            if packed_u16.len() % 2 == 1 {
                packed_u16.push(0);
            }
            let buf = device.create_buffer_init(&etalon::util::BufferInitDescriptor {
                label: Some("portal-mesh-indices-u16"),
                contents: bytemuck::cast_slice(&packed_u16),
                usage: etalon::BufferUsages::INDEX | etalon::BufferUsages::COPY_DST,
            });
            (etalon::IndexFormat::Uint16, buf)
        } else {
            let buf = device.create_buffer_init(&etalon::util::BufferInitDescriptor {
                label: Some("portal-mesh-indices"),
                contents: bytemuck::cast_slice(indices),
                usage: etalon::BufferUsages::INDEX | etalon::BufferUsages::COPY_DST,
            });
            (etalon::IndexFormat::Uint32, buf)
        };
        Ok(Self {
            vertex_buf: vertex_ro("portal-mesh-verts", bytemuck::cast_slice(positions), true),
            color_buf: vertex_ro("portal-mesh-colors", bytemuck::cast_slice(colors), false),
            normal_buf: vertex_ro("portal-mesh-normals", bytemuck::cast_slice(normals), true),
            tangent_buf: vertex_ro(
                "portal-mesh-tangents",
                bytemuck::cast_slice(tangents),
                false,
            ),
            uv_buf: vertex_ro("portal-mesh-uv0", bytemuck::cast_slice(uvs), false),
            skin_morph_buf: vertex_ro(
                "portal-mesh-skin-morph",
                bytemuck::cast_slice(skin_morph),
                true,
            ),
            index_buf,
            index_format,
            vertex_count,
            _reservation: reservation,
        })
    }
}
