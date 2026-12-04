//! Sparse 8x8x8 block-hashed Colored TSDF fusion with graph-colored multi-instance channels,
//! depth-jump border guards, cross-volume free-space carving, 26-neighbor micro-gap closing,
//! and QualiaDB `.10d` `SDFB` v2 export.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use crate::camera::Aabb;
use crate::error::ReconstructError;
use crate::mesh::TriangleMesh;
use std::collections::{BTreeMap, BTreeSet};

pub const TSDF_BRICK_DIM: usize = 8;
pub const TSDF_BRICK_VOXELS: usize = TSDF_BRICK_DIM * TSDF_BRICK_DIM * TSDF_BRICK_DIM;
pub const SDFB_MAGIC: [u8; 4] = *b"SDFB";
pub const SDFB_HEADER_BYTES: usize = 64;
pub const SDFB_RECORD_BYTES: usize = 1152;
pub const SDFB_VERSION_V2: u16 = 2;

/// Dense-block spatial coordinate in brick-lattice units (`voxel = brick * 8 + local`).
pub type BlockCoord = [i32; 3];

/// Quantized encoding mode matching QualiaDB `SDFB` v2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SdfBrickEncoding {
    ScaledI16 = 1,
    F16 = 2,
}

/// Exact 64-byte QualiaDB `SDFB` v2 header mirror.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdfBrickHeader {
    pub magic: [u8; 4],
    pub version: u16,
    pub encoding: SdfBrickEncoding,
    pub brick_count: u32,
    pub origin_m: [f32; 3],
    pub voxel_spacing_m: [f32; 3],
    pub meters_per_i16: f32,
    pub base_bricks: [u32; 3],
    pub payload_crc32c: u32,
}

impl SdfBrickHeader {
    /// Encode this 64-byte `SDFB` header in little-endian layout.
    pub fn to_le_bytes(&self) -> [u8; SDFB_HEADER_BYTES] {
        let mut out = [0u8; SDFB_HEADER_BYTES];
        out[0..4].copy_from_slice(&self.magic);
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6] = self.encoding as u8;
        out[7] = 0;
        out[8..12].copy_from_slice(&self.brick_count.to_le_bytes());
        for axis in 0..3 {
            out[12 + axis * 4..16 + axis * 4].copy_from_slice(&self.origin_m[axis].to_le_bytes());
            out[24 + axis * 4..28 + axis * 4]
                .copy_from_slice(&self.voxel_spacing_m[axis].to_le_bytes());
            out[40 + axis * 4..44 + axis * 4]
                .copy_from_slice(&self.base_bricks[axis].to_le_bytes());
        }
        out[36..40].copy_from_slice(&self.meters_per_i16.to_le_bytes());
        out[52..56].copy_from_slice(&self.payload_crc32c.to_le_bytes());
        out
    }
}

/// Directory metadata describing each exported `SDFB` brick record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SdfBrickDirectoryEntry {
    pub channel_id: u16,
    pub refinement_level: u8,
    pub coordinate: [u32; 3],
    pub byte_offset: u64,
    pub wall_semantic_id: u64,
    pub lumen_semantic_id: u64,
    pub occupied_voxels: u32,
}

/// Camera projection model for depth/normal/RGB TSDF integration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DepthProjection {
    Pinhole {
        fx: f32,
        fy: f32,
        cx: f32,
        cy: f32,
    },
    Orthographic {
        half_width_m: f32,
        half_height_m: f32,
    },
}

/// Calibrated RGB-D + normal observation frame.
/// Camera local coordinates follow right-handed Y-up, viewing along `-camera_forward` or explicit basis:
/// `camera_from_world(p) = [dot(p - eye, right), dot(p - eye, up), dot(p - eye, forward)]`
/// where `forward` points along increasing camera depth `+Z_cam > 0`.
#[derive(Clone, Debug)]
pub struct DepthNormalRgbFrame {
    pub width: u32,
    pub height: u32,
    pub eye_m: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub forward: [f32; 3],
    pub projection: DepthProjection,
    /// Depth along `forward` in metres. Non-positive or non-finite values indicate missing depth.
    pub depth_m: Vec<f32>,
    /// World-space unit surface normals per pixel.
    pub normals: Vec<[f32; 3]>,
    /// Linear RGB radiance in `[0.0, 1.0]` per pixel.
    pub linear_rgb: Vec<[f32; 3]>,
}

impl DepthNormalRgbFrame {
    pub fn look_at(
        width: u32,
        height: u32,
        eye_m: [f32; 3],
        target_m: [f32; 3],
        up_hint: [f32; 3],
        projection: DepthProjection,
        depth_m: Vec<f32>,
        normals: Vec<[f32; 3]>,
        linear_rgb: Vec<[f32; 3]>,
    ) -> Result<Self, ReconstructError> {
        let pixels = (width as usize).saturating_mul(height as usize);
        if width == 0
            || height == 0
            || depth_m.len() != pixels
            || normals.len() != pixels
            || linear_rgb.len() != pixels
        {
            return Err(ReconstructError::InvalidInput);
        }
        let fwd = normalize3(sub3(target_m, eye_m));
        if dot3(fwd, fwd) < 1e-8 {
            return Err(ReconstructError::InvalidInput);
        }
        let r_raw = cross3(fwd, up_hint);
        let right = if dot3(r_raw, r_raw) > 1e-8 {
            normalize3(r_raw)
        } else {
            normalize3(cross3(fwd, [0.0, 0.0, 1.0]))
        };
        let up = normalize3(cross3(right, fwd));
        Ok(Self {
            width,
            height,
            eye_m,
            right,
            up,
            forward: fwd,
            projection,
            depth_m,
            normals,
            linear_rgb,
        })
    }

    fn world_to_camera(&self, p: [f32; 3]) -> [f32; 3] {
        let d = sub3(p, self.eye_m);
        [dot3(d, self.right), dot3(d, self.up), dot3(d, self.forward)]
    }

    fn project_pixel(&self, p_cam: [f32; 3]) -> Option<(f32, f32, f32)> {
        if p_cam[2] <= 1e-5 {
            return None;
        }
        let (u, v) = match self.projection {
            DepthProjection::Pinhole { fx, fy, cx, cy } => {
                (fx * (p_cam[0] / p_cam[2]) + cx, cy - fy * (p_cam[1] / p_cam[2]))
            }
            DepthProjection::Orthographic {
                half_width_m,
                half_height_m,
            } => {
                if half_width_m <= 0.0 || half_height_m <= 0.0 {
                    return None;
                }
                let nx = p_cam[0] / half_width_m;
                let ny = p_cam[1] / half_height_m;
                (
                    (nx * 0.5 + 0.5) * self.width as f32 - 0.5,
                    (0.5 - ny * 0.5) * self.height as f32 - 0.5,
                )
            }
        };
        if u < -0.5 || v < -0.5 || u > self.width as f32 - 0.5 || v > self.height as f32 - 0.5 {
            return None;
        }
        Some((u, v, p_cam[2]))
    }

    fn has_depth_jump(&self, ix: i32, iy: i32, center_depth: f32, jump_threshold_m: f32) -> bool {
        for dy in -1..=1 {
            for dx in -1..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx = ix + dx;
                let ny = iy + dy;
                if nx < 0 || ny < 0 || nx >= self.width as i32 || ny >= self.height as i32 {
                    return true;
                }
                let idx = (ny as u32 * self.width + nx as u32) as usize;
                let nd = self.depth_m[idx];
                if !nd.is_finite() || nd <= 0.0 || (nd - center_depth).abs() > jump_threshold_m {
                    return true;
                }
            }
        }
        false
    }
}

/// One sparse `8x8x8` X-fastest voxel brick (`idx = lx + 8*ly + 64*lz`).
#[derive(Clone, Debug)]
pub struct TsdfBlock8x8x8 {
    pub sdf_m: [f32; TSDF_BRICK_VOXELS],
    pub weight: [f32; TSDF_BRICK_VOXELS],
    pub linear_rgb: [[f32; 3]; TSDF_BRICK_VOXELS],
    pub normal: [[f32; 3]; TSDF_BRICK_VOXELS],
    pub max_color_weight: [f32; TSDF_BRICK_VOXELS],
}

impl TsdfBlock8x8x8 {
    pub fn new(truncation_m: f32) -> Self {
        Self {
            sdf_m: [truncation_m; TSDF_BRICK_VOXELS],
            weight: [0.0; TSDF_BRICK_VOXELS],
            linear_rgb: [[0.5, 0.5, 0.5]; TSDF_BRICK_VOXELS],
            normal: [[0.0, 0.0, 0.0]; TSDF_BRICK_VOXELS],
            max_color_weight: [0.0; TSDF_BRICK_VOXELS],
        }
    }

    #[inline]
    pub const fn local_index(lx: usize, ly: usize, lz: usize) -> usize {
        lx + TSDF_BRICK_DIM * (ly + TSDF_BRICK_DIM * lz)
    }
}

/// Configuration for sparse block-hashed Colored TSDF fusion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparseTsdfConfig {
    pub voxel_size_m: f32,
    pub truncation_m: f32,
    pub max_weight: f32,
    pub depth_jump_threshold_m: f32,
    pub min_grazing_cos: f32,
    pub max_integration_blocks_per_frame: usize,
}

impl Default for SparseTsdfConfig {
    fn default() -> Self {
        Self {
            voxel_size_m: 0.01,
            truncation_m: 0.04,
            max_weight: 64.0,
            depth_jump_threshold_m: 0.03,
            min_grazing_cos: 0.12,
            max_integration_blocks_per_frame: 131_072,
        }
    }
}

/// Assign deterministic graph-colored channel IDs over 3D AABB proximity so
/// adjacent parts / protrusions never share a channel and never blur together.
pub fn graph_color_volumes(bounds: &[Aabb], proximity_margin_m: f32) -> Vec<u16> {
    let n = bounds.len();
    let margin = proximity_margin_m.max(0.0);
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        for j in (i + 1)..n {
            if aabb_distance_sq(bounds[i], bounds[j]) <= margin * margin {
                adj[i].push(j);
                adj[j].push(i);
            }
        }
    }
    // Order highest-degree nodes first (Welsh-Powell, ties broken by index) for tight coloring.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| adj[b].len().cmp(&adj[a].len()).then_with(|| a.cmp(&b)));

    let mut colors = vec![u16::MAX; n];
    for idx in order {
        let mut used = BTreeSet::new();
        for &nb in &adj[idx] {
            if colors[nb] != u16::MAX {
                used.insert(colors[nb]);
            }
        }
        let mut c = 0u16;
        while used.contains(&c) {
            c = c.saturating_add(1);
        }
        colors[idx] = c;
    }
    colors
}

/// Sparse $8^3$ block-hashed Colored TSDF volume supporting multi-instance channels.
#[derive(Clone, Debug)]
pub struct SparseColoredTsdfVolume {
    pub config: SparseTsdfConfig,
    /// Keyed deterministically by `(channel_id, brick_coord)`.
    pub blocks: BTreeMap<(u16, BlockCoord), TsdfBlock8x8x8>,
    /// Optional spatial AABBs assigned per channel for bounded multi-volume fusion.
    pub channel_bounds: BTreeMap<u16, Vec<Aabb>>,
}

impl SparseColoredTsdfVolume {
    pub fn new(config: SparseTsdfConfig) -> Result<Self, ReconstructError> {
        if !config.voxel_size_m.is_finite()
            || config.voxel_size_m <= 0.0
            || !config.truncation_m.is_finite()
            || config.truncation_m < config.voxel_size_m
            || !config.max_weight.is_finite()
            || config.max_weight <= 0.0
        {
            return Err(ReconstructError::InvalidInput);
        }
        Ok(Self {
            config,
            blocks: BTreeMap::new(),
            channel_bounds: BTreeMap::new(),
        })
    }

    pub fn brick_world_size_m(&self) -> f32 {
        self.config.voxel_size_m * TSDF_BRICK_DIM as f32
    }

    pub fn active_brick_count(&self) -> usize {
        self.blocks.len()
    }

    pub fn channel_count(&self) -> usize {
        self.blocks
            .keys()
            .map(|(ch, _)| *ch)
            .collect::<BTreeSet<_>>()
            .len()
    }

    pub fn world_to_voxel(&self, p: [f32; 3]) -> [i32; 3] {
        let inv = 1.0 / self.config.voxel_size_m;
        [
            (p[0] * inv).floor() as i32,
            (p[1] * inv).floor() as i32,
            (p[2] * inv).floor() as i32,
        ]
    }

    pub fn voxel_center_world(&self, v: [i32; 3]) -> [f32; 3] {
        let s = self.config.voxel_size_m;
        [
            (v[0] as f32 + 0.5) * s,
            (v[1] as f32 + 0.5) * s,
            (v[2] as f32 + 0.5) * s,
        ]
    }

    pub fn split_voxel(v: [i32; 3]) -> (BlockCoord, [usize; 3]) {
        let d = TSDF_BRICK_DIM as i32;
        let bx = v[0].div_euclid(d);
        let by = v[1].div_euclid(d);
        let bz = v[2].div_euclid(d);
        let lx = v[0].rem_euclid(d) as usize;
        let ly = v[1].rem_euclid(d) as usize;
        let lz = v[2].rem_euclid(d) as usize;
        ([bx, by, bz], [lx, ly, lz])
    }

    /// Assign graph-colored channel IDs for a list of instance AABBs by proximity.
    pub fn register_instance_channels(
        &mut self,
        part_bounds: &[Aabb],
        proximity_margin_m: f32,
    ) -> Vec<u16> {
        let colors = graph_color_volumes(part_bounds, proximity_margin_m);
        for (&ch, &aabb) in colors.iter().zip(part_bounds.iter()) {
            self.channel_bounds.entry(ch).or_default().push(aabb);
        }
        colors
    }

    /// Sample fused SDF and normal at global voxel coordinates `(vx, vy, vz)` for a channel.
    pub fn sample_voxel(&self, channel: u16, v: [i32; 3]) -> Option<(f32, f32, [f32; 3], [f32; 3])> {
        let (bc, lc) = Self::split_voxel(v);
        let block = self.blocks.get(&(channel, bc))?;
        let idx = TsdfBlock8x8x8::local_index(lc[0], lc[1], lc[2]);
        let w = block.weight[idx];
        if w <= 0.0 {
            return None;
        }
        Some((
            block.sdf_m[idx],
            w,
            block.linear_rgb[idx],
            normalize3(block.normal[idx]),
        ))
    }

    /// Sample composite signed distance across all channels (exact CSG union `min_c sdf_c`)
    /// or a specific channel, returning `(sdf_m, best_channel, normal, rgb)`.
    pub fn sample_composite_voxel(
        &self,
        channel: Option<u16>,
        v: [i32; 3],
    ) -> (f32, u16, [f32; 3], [f32; 3]) {
        if let Some(ch) = channel {
            return match self.sample_voxel(ch, v) {
                Some((s, _, rgb, n)) => (s, ch, n, rgb),
                None => (self.config.truncation_m, ch, [0.0, 1.0, 0.0], [0.5, 0.5, 0.5]),
            };
        }
        let (bc, lc) = Self::split_voxel(v);
        let idx = TsdfBlock8x8x8::local_index(lc[0], lc[1], lc[2]);
        let mut best_sdf = self.config.truncation_m;
        let mut best_ch = 0u16;
        let mut best_n = [0.0, 1.0, 0.0];
        let mut best_rgb = [0.5, 0.5, 0.5];
        let mut found = false;
        for (&(ch, key_bc), block) in &self.blocks {
            if key_bc != bc || block.weight[idx] <= 0.0 {
                continue;
            }
            let s = block.sdf_m[idx];
            if !found || s < best_sdf {
                found = true;
                best_sdf = s;
                best_ch = ch;
                best_n = normalize3(block.normal[idx]);
                best_rgb = block.linear_rgb[idx];
            }
        }
        (best_sdf, best_ch, best_n, best_rgb)
    }

    /// Integrate a calibrated depth/normal/RGB frame into `channel`, optionally restricted to `region_bounds`.
    /// Allocates sparse $8^3$ blocks near observed truncated bands and applies depth-jump border guards.
    pub fn integrate_frame(
        &mut self,
        channel: u16,
        frame: &DepthNormalRgbFrame,
        region_bounds: Option<Aabb>,
    ) -> Result<usize, ReconstructError> {
        let tau = self.config.truncation_m;
        let vs = self.config.voxel_size_m;
        let brick_size = self.brick_world_size_m();
        let mut candidate_blocks: BTreeSet<BlockCoord> = BTreeSet::new();

        // Step 1: Discover sparse 8^3 blocks touched by observed depth points within truncation band.
        let w = frame.width as usize;
        let h = frame.height as usize;
        for py in 0..h {
            for px in 0..w {
                let idx = py * w + px;
                let d = frame.depth_m[idx];
                if !d.is_finite() || d <= 0.0 {
                    continue;
                }
                let ray_dir_cam = match frame.projection {
                    DepthProjection::Pinhole { fx, fy, cx, cy } => {
                        let x = ((px as f32) - cx) / fx;
                        let y = (cy - (py as f32)) / fy;
                        [x, y, 1.0]
                    }
                    DepthProjection::Orthographic {
                        half_width_m,
                        half_height_m,
                    } => {
                        let nx = ((px as f32 + 0.5) / frame.width as f32) * 2.0 - 1.0;
                        let ny = 1.0 - ((py as f32 + 0.5) / frame.height as f32) * 2.0;
                        return_ortho_point(nx * half_width_m, ny * half_height_m)
                    }
                };
                let p_surf = match frame.projection {
                    DepthProjection::Pinhole { .. } => add3(
                        frame.eye_m,
                        add3(
                            add3(
                                scale3(frame.right, ray_dir_cam[0] * d),
                                scale3(frame.up, ray_dir_cam[1] * d),
                            ),
                            scale3(frame.forward, d),
                        ),
                    ),
                    DepthProjection::Orthographic { .. } => add3(
                        frame.eye_m,
                        add3(
                            add3(
                                scale3(frame.right, ray_dir_cam[0]),
                                scale3(frame.up, ray_dir_cam[1]),
                            ),
                            scale3(frame.forward, d),
                        ),
                    ),
                };
                if let Some(bounds) = region_bounds {
                    if !point_in_inflated_aabb(p_surf, bounds, tau + vs) {
                        continue;
                    }
                }
                // Include bricks around `[p_surf - tau, p_surf + tau]`.
                let pad = tau + brick_size * 0.5;
                let vmin = self.world_to_voxel([p_surf[0] - pad, p_surf[1] - pad, p_surf[2] - pad]);
                let vmax = self.world_to_voxel([p_surf[0] + pad, p_surf[1] + pad, p_surf[2] + pad]);
                let bmin = Self::split_voxel(vmin).0;
                let bmax = Self::split_voxel(vmax).0;
                for bz in bmin[2]..=bmax[2] {
                    for by in bmin[1]..=bmax[1] {
                        for bx in bmin[0]..=bmax[0] {
                            let bc = [bx, by, bz];
                            if candidate_blocks.len() < self.config.max_integration_blocks_per_frame
                            {
                                candidate_blocks.insert(bc);
                            }
                        }
                    }
                }
            }
        }

        // Step 2: Project every voxel in active sparse bricks back into the frame and fuse.
        let mut updated_bricks = 0usize;
        for bc in candidate_blocks {
            let mut block_touched = false;
            let mut block = self
                .blocks
                .remove(&(channel, bc))
                .unwrap_or_else(|| TsdfBlock8x8x8::new(tau));
            let base_vx = bc[0] * TSDF_BRICK_DIM as i32;
            let base_vy = bc[1] * TSDF_BRICK_DIM as i32;
            let base_vz = bc[2] * TSDF_BRICK_DIM as i32;

            for lz in 0..TSDF_BRICK_DIM {
                for ly in 0..TSDF_BRICK_DIM {
                    for lx in 0..TSDF_BRICK_DIM {
                        let p_world = self.voxel_center_world([
                            base_vx + lx as i32,
                            base_vy + ly as i32,
                            base_vz + lz as i32,
                        ]);
                        if let Some(bounds) = region_bounds {
                            if !point_in_inflated_aabb(p_world, bounds, tau) {
                                continue;
                            }
                        }
                        let p_cam = frame.world_to_camera(p_world);
                        let Some((u, v, z_voxel)) = frame.project_pixel(p_cam) else {
                            continue;
                        };
                        let ix = u.round() as i32;
                        let iy = v.round() as i32;
                        if ix < 0
                            || iy < 0
                            || ix >= frame.width as i32
                            || iy >= frame.height as i32
                        {
                            continue;
                        }
                        let pix = (iy as u32 * frame.width + ix as u32) as usize;
                        let d_obs = frame.depth_m[pix];
                        if !d_obs.is_finite() || d_obs <= 0.0 {
                            continue;
                        }

                        let sdf_raw = d_obs - z_voxel;
                        if sdf_raw < -tau {
                            continue;
                        }

                        // Depth-jump border guard: reject interior bleed across sharp depth edges.
                        let near_jump = frame.has_depth_jump(
                            ix,
                            iy,
                            d_obs,
                            self.config.depth_jump_threshold_m,
                        );
                        if near_jump && sdf_raw < 0.0 {
                            continue;
                        }

                        let obs_n = normalize3(frame.normals[pix]);
                        let view_dir = normalize3(sub3(frame.eye_m, p_world));
                        let grazing = dot3(obs_n, view_dir).abs();
                        if dot3(obs_n, obs_n) > 0.5 && grazing < self.config.min_grazing_cos {
                            continue;
                        }

                        let lidx = TsdfBlock8x8x8::local_index(lx, ly, lz);
                        let sdf_trunc = sdf_raw.clamp(-tau, tau);

                        // Sample weight decays cleanly near grazing edges.
                        let w_inc = if sdf_raw > tau * 0.5 {
                            0.5
                        } else if near_jump {
                            0.35
                        } else {
                            (0.5 + 0.5 * grazing).min(1.0)
                        };

                        let w_old = block.weight[lidx];
                        let w_new = (w_old + w_inc).min(self.config.max_weight);
                        block.sdf_m[lidx] = (block.sdf_m[lidx] * w_old + sdf_trunc * w_inc) / w_new;
                        block.weight[lidx] = w_new;

                        // Fuse normal & color only inside surface truncation band, away from depth jumps.
                        if sdf_raw <= tau && !near_jump {
                            let n_old = block.normal[lidx];
                            let n_sum = [
                                n_old[0] * w_old + obs_n[0] * w_inc,
                                n_old[1] * w_old + obs_n[1] * w_inc,
                                n_old[2] * w_old + obs_n[2] * w_inc,
                            ];
                            block.normal[lidx] = if dot3(n_sum, n_sum) > 1e-12 {
                                normalize3(n_sum)
                            } else {
                                obs_n
                            };

                            let col_w = grazing.max(0.1);
                            let rgb = frame.linear_rgb[pix];
                            if w_old <= 0.0 || col_w >= block.max_color_weight[lidx] * 0.5 {
                                let blend = (col_w / (w_old + col_w)).clamp(0.05, 1.0);
                                for c in 0..3 {
                                    block.linear_rgb[lidx][c] = (block.linear_rgb[lidx][c]
                                        * (1.0 - blend)
                                        + rgb[c] * blend)
                                        .clamp(0.0, 1.0);
                                }
                                block.max_color_weight[lidx] =
                                    block.max_color_weight[lidx].max(col_w);
                            }
                        }
                        block_touched = true;
                    }
                }
            }

            if block.weight.iter().any(|&w| w > 0.0) {
                self.blocks.insert((channel, bc), block);
                if block_touched {
                    updated_bricks += 1;
                }
            }
        }
        Ok(updated_bricks)
    }

    /// Cross-volume free-space carving across graph-colored channels:
    /// when channel `c` strongly observes empty free space (`sdf > 0.5 * tau`), any overlapping
    /// voxel from a different channel `other != c` whose confidence is strictly weaker and lacks
    /// an independent solid backing is carved open (`sdf = tau`, weight attenuated).
    pub fn carve_cross_volume_free_space(&mut self) -> usize {
        let tau = self.config.truncation_m;
        let mut shared_coords: BTreeMap<BlockCoord, Vec<u16>> = BTreeMap::new();
        for &(ch, bc) in self.blocks.keys() {
            shared_coords.entry(bc).or_default().push(ch);
        }

        let mut carved = 0usize;
        for (bc, channels) in shared_coords {
            if channels.len() < 2 {
                continue;
            }
            for idx in 0..TSDF_BRICK_VOXELS {
                // Find the strongest empty-space observation at this voxel across channels.
                let mut best_empty_w = 0.0f32;
                let mut best_empty_ch = u16::MAX;
                for &ch in &channels {
                    let b = &self.blocks[&(ch, bc)];
                    if b.weight[idx] > best_empty_w && b.sdf_m[idx] >= tau * 0.45 {
                        best_empty_w = b.weight[idx];
                        best_empty_ch = ch;
                    }
                }
                if best_empty_ch == u16::MAX {
                    continue;
                }
                for &ch in &channels {
                    if ch == best_empty_ch {
                        continue;
                    }
                    let Some(block) = self.blocks.get_mut(&(ch, bc)) else {
                        continue;
                    };
                    if block.weight[idx] > 0.0
                        && block.sdf_m[idx] <= 0.0
                        && block.weight[idx] < best_empty_w * 0.75
                    {
                        block.sdf_m[idx] = tau;
                        block.weight[idx] *= 0.25;
                        carved += 1;
                    }
                }
            }
        }
        carved
    }

    /// 1-pass opposing-axis 26-neighbor micro-gap closing within a single channel.
    /// Evaluates 13 opposing direction pairs `(+d, -d)` on every non-solid voxel inside active
    /// bricks; fills isolated 1-voxel pinholes without crossing into other graph-colored channels.
    pub fn close_micro_gaps_26_neighbor(&mut self, channel: u16) -> usize {
        const OPPOSING_DIRS: [[i32; 3]; 13] = [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 1, 0],
            [1, -1, 0],
            [1, 0, 1],
            [1, 0, -1],
            [0, 1, 1],
            [0, 1, -1],
            [1, 1, 1],
            [1, 1, -1],
            [1, -1, 1],
            [1, -1, -1],
        ];

        let tau = self.config.truncation_m;
        let vs = self.config.voxel_size_m;
        let coords: Vec<BlockCoord> = self
            .blocks
            .keys()
            .filter_map(|&(ch, bc)| if ch == channel { Some(bc) } else { None })
            .collect();

        let mut patches: Vec<([i32; 3], f32, f32, [f32; 3], [f32; 3])> = Vec::new();
        for bc in coords {
            let base = [
                bc[0] * TSDF_BRICK_DIM as i32,
                bc[1] * TSDF_BRICK_DIM as i32,
                bc[2] * TSDF_BRICK_DIM as i32,
            ];
            for lz in 0..TSDF_BRICK_DIM {
                for ly in 0..TSDF_BRICK_DIM {
                    for lx in 0..TSDF_BRICK_DIM {
                        let v = [
                            base[0] + lx as i32,
                            base[1] + ly as i32,
                            base[2] + lz as i32,
                        ];
                        let cur = self.sample_voxel(channel, v);
                        if cur.is_some_and(|(s, w, _, _)| w > 0.0 && s <= 0.0) {
                            continue;
                        }
                        let mut pair_hits = 0usize;
                        let mut sdf_acc = 0.0f32;
                        let mut w_acc = 0.0f32;
                        let mut rgb_acc = [0.0f32; 3];
                        let mut n_acc = [0.0f32; 3];
                        let mut sample_cnt = 0.0f32;
                        for d in OPPOSING_DIRS {
                            let vp = [v[0] + d[0], v[1] + d[1], v[2] + d[2]];
                            let vn = [v[0] - d[0], v[1] - d[1], v[2] - d[2]];
                            if let (
                                Some((sp, wp, rgbp, np)),
                                Some((sn, wn, rgbn, nn)),
                            ) = (
                                self.sample_voxel(channel, vp),
                                self.sample_voxel(channel, vn),
                            ) {
                                if wp > 0.0 && wn > 0.0 && sp <= 0.0 && sn <= 0.0 {
                                    pair_hits += 1;
                                    sdf_acc += (sp + sn).clamp(-tau, 0.0);
                                    w_acc += wp + wn;
                                    for c in 0..3 {
                                        rgb_acc[c] += rgbp[c] + rgbn[c];
                                        n_acc[c] += np[c] + nn[c];
                                    }
                                    sample_cnt += 2.0;
                                }
                            }
                        }
                        if pair_hits >= 2 {
                            let new_sdf = (sdf_acc / pair_hits as f32).min(-0.25 * vs);
                            let new_w = (w_acc / sample_cnt) * 0.5;
                            let new_rgb = [
                                (rgb_acc[0] / sample_cnt).clamp(0.0, 1.0),
                                (rgb_acc[1] / sample_cnt).clamp(0.0, 1.0),
                                (rgb_acc[2] / sample_cnt).clamp(0.0, 1.0),
                            ];
                            let new_n = normalize3(n_acc);
                            patches.push((v, new_sdf, new_w, new_rgb, new_n));
                        }
                    }
                }
            }
        }

        let filled = patches.len();
        for (v, sdf, w, rgb, n) in patches {
            let (bc, lc) = Self::split_voxel(v);
            let block = self
                .blocks
                .entry((channel, bc))
                .or_insert_with(|| TsdfBlock8x8x8::new(tau));
            let idx = TsdfBlock8x8x8::local_index(lc[0], lc[1], lc[2]);
            block.sdf_m[idx] = sdf;
            block.weight[idx] = w;
            block.linear_rgb[idx] = rgb;
            block.normal[idx] = n;
        }
        filled
    }

    /// Extract a sharp-feature-preserving triangle mesh using zero-heap Hermite QEF vertex
    /// placement + Dual Contouring over active sparse bricks.
    pub fn extract_hermite_dual_contouring_mesh(
        &self,
        channel: Option<u16>,
    ) -> Result<TriangleMesh, ReconstructError> {
        let mut active_cells: BTreeSet<[i32; 3]> = BTreeSet::new();
        for (&(ch, bc), block) in &self.blocks {
            if channel.is_some_and(|want| want != ch) {
                continue;
            }
            if !block.weight.iter().any(|&w| w > 0.0) {
                continue;
            }
            let bx = bc[0] * TSDF_BRICK_DIM as i32;
            let by = bc[1] * TSDF_BRICK_DIM as i32;
            let bz = bc[2] * TSDF_BRICK_DIM as i32;
            // Include 1-voxel halo around block boundaries so faces stitched across bricks never tear.
            for z in -1..=(TSDF_BRICK_DIM as i32) {
                for y in -1..=(TSDF_BRICK_DIM as i32) {
                    for x in -1..=(TSDF_BRICK_DIM as i32) {
                        active_cells.insert([bx + x, by + y, bz + z]);
                    }
                }
            }
        }

        let vs = self.config.voxel_size_m as f64;
        let mut cell_to_vert: BTreeMap<(u16, [i32; 3]), u32> = BTreeMap::new();
        let mut positions: Vec<[f32; 3]> = Vec::new();
        let mut normals: Vec<[f32; 3]> = Vec::new();
        let mut colors: Vec<[u8; 4]> = Vec::new();

        const CUBE_OFFSETS: [[i32; 3]; 8] = [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ];
        const CUBE_EDGES: [[usize; 2]; 12] = [
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 0],
            [4, 5],
            [5, 6],
            [6, 7],
            [7, 4],
            [0, 4],
            [1, 5],
            [2, 6],
            [3, 7],
        ];

        // Evaluate per-channel so adjacent graph-colored parts stay topologically clean and sharp.
        let mut channels_to_extract: Vec<u16> = if let Some(ch) = channel {
            vec![ch]
        } else {
            self.blocks
                .keys()
                .map(|(ch, _)| *ch)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect()
        };
        if channels_to_extract.is_empty() {
            return Err(ReconstructError::EmptyMesh);
        }

        let mut indices: Vec<u32> = Vec::new();
        for ch in channels_to_extract.drain(..) {
            for &cell in &active_cells {
                let mut corner_s = [0.0f32; 8];
                let mut corner_n = [[0.0f32; 3]; 8];
                let mut corner_c = [[0.5f32; 3]; 8];
                let mut has_neg = false;
                let mut has_pos = false;
                for c in 0..8 {
                    let vc = [
                        cell[0] + CUBE_OFFSETS[c][0],
                        cell[1] + CUBE_OFFSETS[c][1],
                        cell[2] + CUBE_OFFSETS[c][2],
                    ];
                    let (s, _, n, rgb) = self.sample_composite_voxel(Some(ch), vc);
                    corner_s[c] = s;
                    corner_n[c] = n;
                    corner_c[c] = rgb;
                    if s < 0.0 {
                        has_neg = true;
                    } else {
                        has_pos = true;
                    }
                }
                if !has_neg || !has_pos {
                    continue;
                }

                // Gather Hermite edge intersections `(p_i, n_i)` inside this cell.
                let mut hermite_p = [[0.0f64; 3]; 12];
                let mut hermite_n = [[0.0f64; 3]; 12];
                let mut hermite_count = 0usize;
                let mut rgb_acc = [0.0f32; 3];
                let mut nrm_acc = [0.0f32; 3];
                for [a, b] in CUBE_EDGES {
                    let sa = corner_s[a];
                    let sb = corner_s[b];
                    if (sa < 0.0) == (sb < 0.0) {
                        continue;
                    }
                    let denom = sa - sb;
                    let t = if denom.abs() > 1e-8 {
                        (sa / denom).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    let pa = self.voxel_center_world([
                        cell[0] + CUBE_OFFSETS[a][0],
                        cell[1] + CUBE_OFFSETS[a][1],
                        cell[2] + CUBE_OFFSETS[a][2],
                    ]);
                    let pb = self.voxel_center_world([
                        cell[0] + CUBE_OFFSETS[b][0],
                        cell[1] + CUBE_OFFSETS[b][1],
                        cell[2] + CUBE_OFFSETS[b][2],
                    ]);
                    let p_edge = [
                        (pa[0] * (1.0 - t) + pb[0] * t) as f64,
                        (pa[1] * (1.0 - t) + pb[1] * t) as f64,
                        (pa[2] * (1.0 - t) + pb[2] * t) as f64,
                    ];
                    let mut n_edge = [
                        (corner_n[a][0] * (1.0 - t) + corner_n[b][0] * t) as f64,
                        (corner_n[a][1] * (1.0 - t) + corner_n[b][1] * t) as f64,
                        (corner_n[a][2] * (1.0 - t) + corner_n[b][2] * t) as f64,
                    ];
                    let n_len = (n_edge[0] * n_edge[0] + n_edge[1] * n_edge[1] + n_edge[2] * n_edge[2]).sqrt();
                    if n_len < 1e-6 {
                        // Fall back to central finite-difference gradient inside voxel cell.
                        let fd = self.finite_diff_normal(ch, cell);
                        n_edge = [fd[0] as f64, fd[1] as f64, fd[2] as f64];
                    } else {
                        n_edge[0] /= n_len;
                        n_edge[1] /= n_len;
                        n_edge[2] /= n_len;
                    }
                    hermite_p[hermite_count] = p_edge;
                    hermite_n[hermite_count] = n_edge;
                    hermite_count += 1;
                    for c_idx in 0..3 {
                        rgb_acc[c_idx] += corner_c[a][c_idx] * (1.0 - t) + corner_c[b][c_idx] * t;
                        nrm_acc[c_idx] += n_edge[c_idx] as f32;
                    }
                }
                if hermite_count == 0 {
                    continue;
                }
                let qef_p = solve_hermite_qef_local(
                    &hermite_p[..hermite_count],
                    &hermite_n[..hermite_count],
                    self.voxel_center_world(cell),
                    vs,
                );
                let inv_h = 1.0 / hermite_count as f32;
                let rgb = [
                    ((rgb_acc[0] * inv_h).clamp(0.0, 1.0) * 255.0).round() as u8,
                    ((rgb_acc[1] * inv_h).clamp(0.0, 1.0) * 255.0).round() as u8,
                    ((rgb_acc[2] * inv_h).clamp(0.0, 1.0) * 255.0).round() as u8,
                    255,
                ];
                let v_idx = positions.len() as u32;
                cell_to_vert.insert((ch, cell), v_idx);
                positions.push([qef_p[0] as f32, qef_p[1] as f32, qef_p[2] as f32]);
                normals.push(normalize3(nrm_acc));
                colors.push(rgb);
            }

            // Emit dual quads across internal grid edges that cross zero.
            let channel_cells: Vec<[i32; 3]> = cell_to_vert
                .keys()
                .filter_map(|&(c, cell)| if c == ch { Some(cell) } else { None })
                .collect();
            for cell in channel_cells {
                let [x, y, z] = cell;
                // X-aligned edge from (x, y, z) to (x+1, y, z) shared by cells (x, y-1..=y, z-1..=z).
                let s0 = self.sample_composite_voxel(Some(ch), [x, y, z]).0;
                let sx = self.sample_composite_voxel(Some(ch), [x + 1, y, z]).0;
                if (s0 < 0.0) != (sx < 0.0) {
                    emit_dc_quad(
                        &cell_to_vert,
                        ch,
                        [
                            [x, y - 1, z - 1],
                            [x, y, z - 1],
                            [x, y, z],
                            [x, y - 1, z],
                        ],
                        s0 < 0.0,
                        &mut indices,
                    );
                }
                let sy = self.sample_composite_voxel(Some(ch), [x, y + 1, z]).0;
                if (s0 < 0.0) != (sy < 0.0) {
                    emit_dc_quad(
                        &cell_to_vert,
                        ch,
                        [
                            [x - 1, y, z - 1],
                            [x - 1, y, z],
                            [x, y, z],
                            [x, y, z - 1],
                        ],
                        s0 < 0.0,
                        &mut indices,
                    );
                }
                let sz = self.sample_composite_voxel(Some(ch), [x, y, z + 1]).0;
                if (s0 < 0.0) != (sz < 0.0) {
                    emit_dc_quad(
                        &cell_to_vert,
                        ch,
                        [
                            [x - 1, y - 1, z],
                            [x, y - 1, z],
                            [x, y, z],
                            [x - 1, y, z],
                        ],
                        s0 < 0.0,
                        &mut indices,
                    );
                }
            }
        }

        if positions.is_empty() || indices.is_empty() {
            return Err(ReconstructError::EmptyMesh);
        }
        Ok(TriangleMesh {
            positions,
            normals,
            colors,
            indices,
        })
    }

    fn finite_diff_normal(&self, ch: u16, cell: [i32; 3]) -> [f32; 3] {
        let sxp = self.sample_composite_voxel(Some(ch), [cell[0] + 1, cell[1], cell[2]]).0;
        let sxn = self.sample_composite_voxel(Some(ch), [cell[0] - 1, cell[1], cell[2]]).0;
        let syp = self.sample_composite_voxel(Some(ch), [cell[0], cell[1] + 1, cell[2]]).0;
        let syn = self.sample_composite_voxel(Some(ch), [cell[0], cell[1] - 1, cell[2]]).0;
        let szp = self.sample_composite_voxel(Some(ch), [cell[0], cell[1], cell[2] + 1]).0;
        let szn = self.sample_composite_voxel(Some(ch), [cell[0], cell[1], cell[2] - 1]).0;
        let g = [sxp - sxn, syp - syn, szp - szn];
        if dot3(g, g) > 1e-12 {
            normalize3(g)
        } else {
            [0.0, 1.0, 0.0]
        }
    }

    /// Export active sparse bricks into a byte-compatible QualiaDB `.10d` `SDFB` v2 payload
    /// (`SdfBrickHeader`, sorted 1,152-byte records, Castagnoli CRC-32C, and directory entries).
    pub fn export_sdfb_v2(
        &self,
        wall_semantic_id: u64,
        lumen_semantic_id: u64,
        encoding: SdfBrickEncoding,
    ) -> Result<(Vec<u8>, SdfBrickHeader, Vec<SdfBrickDirectoryEntry>), ReconstructError> {
        if wall_semantic_id == 0
            || lumen_semantic_id == 0
            || wall_semantic_id == lumen_semantic_id
            || self.blocks.is_empty()
        {
            return Err(ReconstructError::InvalidInput);
        }
        let mut min_bc = [i32::MAX; 3];
        let mut max_bc = [i32::MIN; 3];
        for &(_, bc) in self.blocks.keys() {
            for axis in 0..3 {
                min_bc[axis] = min_bc[axis].min(bc[axis]);
                max_bc[axis] = max_bc[axis].max(bc[axis]);
            }
        }
        let base_bricks = [
            (max_bc[0] - min_bc[0] + 1).max(1) as u32,
            (max_bc[1] - min_bc[1] + 1).max(1) as u32,
            (max_bc[2] - min_bc[2] + 1).max(1) as u32,
        ];
        let vs = self.config.voxel_size_m;
        let brick_span_m = self.brick_world_size_m();
        let origin_m = [
            min_bc[0] as f32 * brick_span_m + 0.5 * vs,
            min_bc[1] as f32 * brick_span_m + 0.5 * vs,
            min_bc[2] as f32 * brick_span_m + 0.5 * vs,
        ];
        let meters_per_i16 = (self.config.truncation_m / 16_384.0).max(1.0e-6);

        // QualiaDB SDFB requires strictly ascending `(refinement_level, coordinate)` keys.
        // Deduplicate shared physical brick coordinates across channels via CSG union (`min sdf`).
        let mut dedup: BTreeMap<[u32; 3], (u16, [f32; TSDF_BRICK_VOXELS], [f32; TSDF_BRICK_VOXELS])> =
            BTreeMap::new();
        for (&(ch, bc), block) in &self.blocks {
            let coord = [
                (bc[0] - min_bc[0]) as u32,
                (bc[1] - min_bc[1]) as u32,
                (bc[2] - min_bc[2]) as u32,
            ];
            let entry = dedup.entry(coord).or_insert_with(|| {
                (ch, [self.config.truncation_m; TSDF_BRICK_VOXELS], [0.0; TSDF_BRICK_VOXELS])
            });
            for i in 0..TSDF_BRICK_VOXELS {
                if block.weight[i] > 0.0 && (entry.2[i] <= 0.0 || block.sdf_m[i] < entry.1[i]) {
                    entry.1[i] = block.sdf_m[i];
                    entry.2[i] = block.weight[i];
                    entry.0 = ch;
                }
            }
        }

        let brick_count = dedup.len();
        let mut bytes = vec![0u8; SDFB_HEADER_BYTES + brick_count * SDFB_RECORD_BYTES];
        let mut directory = Vec::with_capacity(brick_count);

        for (index, (coord, (ch, sdf_samples, _weights))) in dedup.into_iter().enumerate() {
            let start = SDFB_HEADER_BYTES + index * SDFB_RECORD_BYTES;
            let rec = &mut bytes[start..start + SDFB_RECORD_BYTES];
            for axis in 0..3 {
                rec[axis * 4..axis * 4 + 4].copy_from_slice(&coord[axis].to_le_bytes());
            }
            rec[12] = 0; // refinement_level = 0
            rec[16..24].copy_from_slice(&wall_semantic_id.to_le_bytes());
            rec[24..32].copy_from_slice(&lumen_semantic_id.to_le_bytes());

            let mut occupied_voxels = 0u32;
            for i in 0..TSDF_BRICK_VOXELS {
                let d = sdf_samples[i];
                let sample_bits = match encoding {
                    SdfBrickEncoding::ScaledI16 => {
                        let q = (d / meters_per_i16)
                            .round()
                            .clamp(i16::MIN as f32, i16::MAX as f32)
                            as i16;
                        q as u16
                    }
                    SdfBrickEncoding::F16 => f32_to_f16_bits(d),
                };
                let s_off = 64 + i * 2;
                rec[s_off..s_off + 2].copy_from_slice(&sample_bits.to_le_bytes());
                if d < 0.0 {
                    rec[1088 + i / 8] |= 1 << (i % 8);
                    occupied_voxels += 1;
                }
            }

            directory.push(SdfBrickDirectoryEntry {
                channel_id: ch,
                refinement_level: 0,
                coordinate: coord,
                byte_offset: start as u64,
                wall_semantic_id,
                lumen_semantic_id,
                occupied_voxels,
            });
        }

        let payload_crc32c = crc32c_castagnoli(&bytes[SDFB_HEADER_BYTES..]);
        let header = SdfBrickHeader {
            magic: SDFB_MAGIC,
            version: SDFB_VERSION_V2,
            encoding,
            brick_count: brick_count as u32,
            origin_m,
            voxel_spacing_m: [vs, vs, vs],
            meters_per_i16,
            base_bricks,
            payload_crc32c,
        };
        bytes[..SDFB_HEADER_BYTES].copy_from_slice(&header.to_le_bytes());
        Ok((bytes, header, directory))
    }
}

fn emit_dc_quad(
    cell_to_vert: &BTreeMap<(u16, [i32; 3]), u32>,
    channel: u16,
    quad_cells: [[i32; 3]; 4],
    flip: bool,
    indices: &mut Vec<u32>,
) {
    let (Some(&v0), Some(&v1), Some(&v2), Some(&v3)) = (
        cell_to_vert.get(&(channel, quad_cells[0])),
        cell_to_vert.get(&(channel, quad_cells[1])),
        cell_to_vert.get(&(channel, quad_cells[2])),
        cell_to_vert.get(&(channel, quad_cells[3])),
    ) else {
        return;
    };
    if flip {
        indices.extend_from_slice(&[v0, v1, v2, v0, v2, v3]);
    } else {
        indices.extend_from_slice(&[v0, v2, v1, v0, v3, v2]);
    }
}

/// Zero-allocation regularized 3x3 Hermite QEF solver using symmetric Jacobi eigendecomposition
/// clamped to the tight AABB of edge intersections.
fn solve_hermite_qef_local(
    points: &[[f64; 3]],
    normals: &[[f64; 3]],
    cell_origin: [f32; 3],
    voxel_size: f64,
) -> [f64; 3] {
    let n = points.len().max(1) as f64;
    let mut mass_point = [0.0f64; 3];
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    for p in points {
        for a in 0..3 {
            mass_point[a] += p[a];
            bmin[a] = bmin[a].min(p[a]);
            bmax[a] = bmax[a].max(p[a]);
        }
    }
    for a in 0..3 {
        mass_point[a] /= n;
    }

    let mut ata = [0.0f64; 9];
    let mut rhs = [0.0f64; 3];
    for (p, nr) in points.iter().zip(normals.iter()) {
        let dp = [
            p[0] - mass_point[0],
            p[1] - mass_point[1],
            p[2] - mass_point[2],
        ];
        let d = nr[0] * dp[0] + nr[1] * dp[1] + nr[2] * dp[2];
        for r in 0..3 {
            rhs[r] += nr[r] * d;
            for c in 0..3 {
                ata[r * 3 + c] += nr[r] * nr[c];
            }
        }
    }

    // Jacobi eigendecomposition of symmetric 3x3 matrix `A^T A`.
    let mut v = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let mut d = ata;
    for _ in 0..24 {
        for p in 0..3 {
            for q in (p + 1)..3 {
                let apq = d[p * 3 + q];
                if apq.abs() < 1e-14 {
                    continue;
                }
                let app = d[p * 3 + p];
                let aqq = d[q * 3 + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                d[p * 3 + p] = app - t * apq;
                d[q * 3 + q] = aqq + t * apq;
                d[p * 3 + q] = 0.0;
                d[q * 3 + p] = 0.0;
                let r = 3 - p - q;
                let drp = d[r * 3 + p];
                let drq = d[r * 3 + q];
                d[r * 3 + p] = c * drp - s * drq;
                d[p * 3 + r] = d[r * 3 + p];
                d[r * 3 + q] = s * drp + c * drq;
                d[q * 3 + r] = d[r * 3 + q];
                for k in 0..3 {
                    let vkp = v[k * 3 + p];
                    let vkq = v[k * 3 + q];
                    v[k * 3 + p] = c * vkp - s * vkq;
                    v[k * 3 + q] = s * vkp + c * vkq;
                }
            }
        }
    }

    // Tikhonov + singular-value truncated pseudoinverse around `mass_point`.
    let max_ev = d[0].max(d[4]).max(d[8]).max(1e-12);
    let reg = 1e-4 * max_ev;
    let mut dx = [0.0f64; 3];
    for j in 0..3 {
        let ev = d[j * 3 + j];
        if ev > 1e-3 * max_ev {
            let proj = v[j] * rhs[0] + v[3 + j] * rhs[1] + v[6 + j] * rhs[2];
            let coeff = proj / (ev + reg);
            dx[0] += coeff * v[j];
            dx[1] += coeff * v[3 + j];
            dx[2] += coeff * v[6 + j];
        }
    }

    let mut solved = [
        mass_point[0] + dx[0],
        mass_point[1] + dx[1],
        mass_point[2] + dx[2],
    ];
    let pad = voxel_size * 0.25;
    let cell_lo = [
        cell_origin[0] as f64 - 0.5 * voxel_size,
        cell_origin[1] as f64 - 0.5 * voxel_size,
        cell_origin[2] as f64 - 0.5 * voxel_size,
    ];
    let cell_hi = [
        cell_lo[0] + voxel_size,
        cell_lo[1] + voxel_size,
        cell_lo[2] + voxel_size,
    ];
    for a in 0..3 {
        let lo = (bmin[a] - pad).max(cell_lo[a]);
        let hi = (bmax[a] + pad).min(cell_hi[a]);
        if lo <= hi {
            solved[a] = solved[a].clamp(lo, hi);
        } else {
            solved[a] = mass_point[a];
        }
    }
    solved
}

#[inline]
fn return_ortho_point(x: f32, y: f32) -> [f32; 3] {
    [x, y, 0.0]
}

fn aabb_distance_sq(a: Aabb, b: Aabb) -> f32 {
    let mut dist_sq = 0.0f32;
    for axis in 0..3 {
        if a.max[axis] < b.min[axis] {
            let d = b.min[axis] - a.max[axis];
            dist_sq += d * d;
        } else if b.max[axis] < a.min[axis] {
            let d = a.min[axis] - b.max[axis];
            dist_sq += d * d;
        }
    }
    dist_sq
}

fn point_in_inflated_aabb(p: [f32; 3], b: Aabb, margin: f32) -> bool {
    p[0] >= b.min[0] - margin
        && p[0] <= b.max[0] + margin
        && p[1] >= b.min[1] - margin
        && p[1] <= b.max[1] + margin
        && p[2] >= b.min[2] - margin
        && p[2] <= b.max[2] + margin
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize3(a: [f32; 3]) -> [f32; 3] {
    let l = dot3(a, a).sqrt();
    if l > 1e-8 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 1.0, 0.0]
    }
}

fn crc32c_castagnoli(data: &[u8]) -> u32 {
    const POLY: u32 = 0x82F6_3B78;
    let mut crc = !0u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (POLY & mask);
        }
    }
    !crc
}

fn f32_to_f16_bits(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7F_FFFF;
    if exp == 0xFF {
        return sign | 0x7C00 | if mant == 0 { 0 } else { 0x0200 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 0x1F {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = 14 - new_exp;
        let hm = (m >> shift) as u16;
        let rem = m & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        if rem > half || (rem == half && (hm & 1) != 0) {
            return sign | (hm + 1);
        }
        return sign | hm;
    }
    let hm = (mant >> 13) as u16;
    let rem = mant & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (hm & 1) != 0) {
        let rounded = hm + 1;
        if rounded >= 0x400 {
            return sign | (((new_exp as u16) + 1) << 10);
        }
        return sign | ((new_exp as u16) << 10) | rounded;
    }
    sign | ((new_exp as u16) << 10) | hm
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_box_depth_frame(
        eye: [f32; 3],
        target: [f32; 3],
        up: [f32; 3],
        bmin: [f32; 3],
        bmax: [f32; 3],
        rgb: [f32; 3],
        size: u32,
        half_ext: f32,
    ) -> DepthNormalRgbFrame {
        let fwd = normalize3(sub3(target, eye));
        let right = normalize3(cross3(fwd, up));
        let true_up = normalize3(cross3(right, fwd));
        let n_pix = (size * size) as usize;
        let mut depth_m = vec![0.0f32; n_pix];
        let mut normals = vec![[0.0, 1.0, 0.0]; n_pix];
        let mut linear_rgb = vec![[0.0, 0.0, 0.0]; n_pix];

        for py in 0..size {
            let ny = 1.0 - ((py as f32 + 0.5) / size as f32) * 2.0;
            for px in 0..size {
                let nx = ((px as f32 + 0.5) / size as f32) * 2.0 - 1.0;
                let ray_o = add3(
                    eye,
                    add3(scale3(right, nx * half_ext), scale3(true_up, ny * half_ext)),
                );
                let mut tmin = 0.0f32;
                let mut tmax = 100.0f32;
                let mut hit_axis = 0usize;
                let mut hit_sign = 1.0f32;
                let mut hit = true;
                for axis in 0..3 {
                    if fwd[axis].abs() < 1e-6 {
                        if ray_o[axis] < bmin[axis] || ray_o[axis] > bmax[axis] {
                            hit = false;
                            break;
                        }
                    } else {
                        let inv = 1.0 / fwd[axis];
                        let mut t0 = (bmin[axis] - ray_o[axis]) * inv;
                        let mut t1 = (bmax[axis] - ray_o[axis]) * inv;
                        let mut sgn = -1.0f32;
                        if t0 > t1 {
                            core::mem::swap(&mut t0, &mut t1);
                            sgn = 1.0;
                        }
                        if t0 > tmin {
                            tmin = t0;
                            hit_axis = axis;
                            hit_sign = sgn;
                        }
                        tmax = tmax.min(t1);
                        if tmin > tmax {
                            hit = false;
                            break;
                        }
                    }
                }
                if hit && tmin > 0.0 {
                    let i = (py * size + px) as usize;
                    depth_m[i] = tmin;
                    let mut n = [0.0f32; 3];
                    n[hit_axis] = hit_sign;
                    normals[i] = n;
                    linear_rgb[i] = rgb;
                }
            }
        }

        DepthNormalRgbFrame::look_at(
            size,
            size,
            eye,
            target,
            up,
            DepthProjection::Orthographic {
                half_width_m: half_ext,
                half_height_m: half_ext,
            },
            depth_m,
            normals,
            linear_rgb,
        )
        .unwrap()
    }

    #[test]
    fn graph_coloring_separates_adjacent_protrusions_without_cross_bleed() {
        let part_a = Aabb::new([-0.10, 0.0, -0.05], [-0.015, 0.12, 0.05]);
        let part_b = Aabb::new([0.015, 0.0, -0.05], [0.10, 0.12, 0.05]);
        let far_c = Aabb::new([0.50, 0.0, -0.05], [0.60, 0.12, 0.05]);

        let cfg = SparseTsdfConfig {
            voxel_size_m: 0.01,
            truncation_m: 0.03,
            depth_jump_threshold_m: 0.05,
            ..SparseTsdfConfig::default()
        };
        let mut vol = SparseColoredTsdfVolume::new(cfg).unwrap();
        let channels = vol.register_instance_channels(&[part_a, part_b, far_c], 0.04);
        assert_ne!(
            channels[0], channels[1],
            "proximate protrusions within 3cm gap must receive distinct graph colors"
        );

        let f_a = synthetic_box_depth_frame(
            [0.0, 0.06, 0.40],
            [0.0, 0.06, 0.0],
            [0.0, 1.0, 0.0],
            part_a.min,
            part_a.max,
            [0.9, 0.1, 0.1],
            48,
            0.16,
        );
        let f_b = synthetic_box_depth_frame(
            [0.0, 0.06, 0.40],
            [0.0, 0.06, 0.0],
            [0.0, 1.0, 0.0],
            part_b.min,
            part_b.max,
            [0.1, 0.2, 0.9],
            48,
            0.16,
        );
        vol.integrate_frame(channels[0], &f_a, Some(part_a)).unwrap();
        vol.integrate_frame(channels[1], &f_b, Some(part_b)).unwrap();
        vol.carve_cross_volume_free_space();

        // Mid-gap voxel at x = 0.005 must remain empty (positive SDF) in both channels!
        let mid_v = vol.world_to_voxel([0.005, 0.06, 0.04]);
        let (sdf_0, _, _, _) = vol.sample_composite_voxel(Some(channels[0]), mid_v);
        let (sdf_1, _, _, _) = vol.sample_composite_voxel(Some(channels[1]), mid_v);
        assert!(sdf_0 > 0.0, "channel 0 bridged gap: {sdf_0}");
        assert!(sdf_1 > 0.0, "channel 1 bridged gap: {sdf_1}");

        // Export SDFB v2 payload and verify binary structure + checksum.
        let (sdfb, header, dir) = vol.export_sdfb_v2(11, 22, SdfBrickEncoding::ScaledI16).unwrap();
        assert_eq!(&sdfb[0..4], b"SDFB");
        assert_eq!(header.brick_count as usize, dir.len());
        assert!(dir.len() > 0);
        assert_eq!(
            crc32c_castagnoli(&sdfb[SDFB_HEADER_BYTES..]),
            header.payload_crc32c
        );
    }

    #[test]
    fn micro_gap_closing_and_hermite_qef_recover_sharp_box_corners() {
        let cfg = SparseTsdfConfig {
            voxel_size_m: 0.02,
            truncation_m: 0.08,
            depth_jump_threshold_m: 0.10,
            ..SparseTsdfConfig::default()
        };
        let mut vol = SparseColoredTsdfVolume::new(cfg).unwrap();
        let bmin = [-0.08, -0.08, -0.08];
        let bmax = [0.08, 0.08, 0.08];
        let views = [
            ([0.0, 0.0, 0.5], [0.0, 1.0, 0.0]),
            ([0.0, 0.0, -0.5], [0.0, 1.0, 0.0]),
            ([0.5, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([-0.5, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([0.0, 0.5, 0.0], [0.0, 0.0, -1.0]),
            ([0.0, -0.5, 0.0], [0.0, 0.0, 1.0]),
        ];
        for (eye, up) in views {
            let f = synthetic_box_depth_frame(
                eye,
                [0.0, 0.0, 0.0],
                up,
                bmin,
                bmax,
                [0.7, 0.6, 0.2],
                64,
                0.15,
            );
            vol.integrate_frame(0, &f, None).unwrap();
        }

        // Punch a 1-voxel pinhole inside the integrated negative band away from silhouette jump borders and confirm 26-neighbor closing restores it.
        let center_v = vol.world_to_voxel([0.05, 0.0, 0.0]);
        let (bc, lc) = SparseColoredTsdfVolume::split_voxel(center_v);
        if let Some(blk) = vol.blocks.get_mut(&(0, bc)) {
            let idx = TsdfBlock8x8x8::local_index(lc[0], lc[1], lc[2]);
            blk.sdf_m[idx] = 0.02;
            blk.weight[idx] = 0.0;
        }
        let healed = vol.close_micro_gaps_26_neighbor(0);
        assert!(healed >= 1, "expected pinhole micro-gap to close");

        let mesh = vol.extract_hermite_dual_contouring_mesh(Some(0)).unwrap();
        assert!(mesh.triangle_count() >= 12);
        // Hermite QEF preserves sharp corner proximity to [0.08, 0.08, 0.08].
        let corner_dist = mesh
            .positions
            .iter()
            .map(|p| {
                ((p[0] - 0.08).powi(2) + (p[1] - 0.08).powi(2) + (p[2] - 0.08).powi(2)).sqrt()
            })
            .fold(f32::INFINITY, f32::min);
        assert!(
            corner_dist < 0.025,
            "Hermite QEF corner error too large: {corner_dist}"
        );
    }
}
