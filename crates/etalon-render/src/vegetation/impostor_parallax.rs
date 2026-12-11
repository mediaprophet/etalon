//! Band 1 Stochastic Foliage Cards (`@location(4) cover`, `IOVR` Deltas & IGN Dissolve)
//! and Band 2 Hemi-Octahedral 4-Slab Morton Parallax Ray-Marcher & Wind Motion Vectors.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use bytemuck::{Pod, Zeroable};

/// Band 1 foliage card minimum transition range in meters (`25–150 m`).
pub const BAND1_MIN_DISTANCE_M: f32 = 25.0;
/// Band 1 foliage card maximum transition range in meters (`25–150 m`).
pub const BAND1_MAX_DISTANCE_M: f32 = 150.0;
/// Default Band 1 <-> Band 2 stochastic cross-fade start distance in meters.
pub const BAND_CROSSFADE_START_M: f32 = 120.0;
/// Default Band 1 <-> Band 2 stochastic cross-fade end distance in meters.
pub const BAND_CROSSFADE_END_M: f32 = 150.0;
/// Bounded step budget for Band 2 `G0` parallax ray-marching.
pub const PARALLAX_RAYMARCH_STEPS: usize = 8;

/// `IOVR` flags bit indicating physiological modulation is explicitly active.
pub const IOVR_FLAG_ACTIVE: u8 = 1 << 0;
/// `IOVR` flags bit enabling per-instance wind oscillation.
pub const IOVR_FLAG_WIND_ENABLED: u8 = 1 << 1;

/// Band 2 uniform flag bit indicating `G0` stores radial depth in `.a` (`FLAG_DEPTH_IN_ALPHA`).
pub const IMPOSTOR_FLAG_G0_DEPTH_IN_ALPHA: u32 = 1 << 0;
/// Band 2 uniform flag bit indicating reverse-Z `[1, 0]` clip depth (`1.0` near, `0.0` far).
pub const IMPOSTOR_FLAG_REVERSE_Z: u32 = 1 << 1;

/// Unpacked 8-byte `IOVR` physiological per-instance override:
/// `[chl_u8, ewt_u8, car_u8, ant_u8, temp_i8, char_u8, wind_phase_u8, flags_u8]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysiologicalShaderOverride {
    /// Normalized chlorophyll concentration `[0.0, 1.0]`.
    pub chlorophyll: f32,
    /// Normalized equivalent water thickness / turgor hydration `[0.0, 1.0]`.
    pub water_ewt: f32,
    /// Normalized carotenoid yellowing `[0.0, 1.0]`.
    pub carotenoid: f32,
    /// Normalized anthocyanin senescence `[0.0, 1.0]`.
    pub anthocyanin: f32,
    /// Leaf temperature anomaly in degrees Celsius `[-128.0, 127.0]`.
    pub temp_offset_c: f32,
    /// Normalized fire scorch / char fraction `[0.0, 1.0]`.
    pub fire_char: f32,
    /// Per-instance wind gust phase offset in `[0.0, 2*PI)`.
    pub wind_phase_rad: f32,
    /// Raw bit flags (`IOVR_FLAG_*`).
    pub flags: u8,
}

impl Default for PhysiologicalShaderOverride {
    #[inline]
    fn default() -> Self {
        Self::neutral()
    }
}

impl PhysiologicalShaderOverride {
    /// Healthy baseline physiological state (`chl = 1.0`, `ewt = 1.0`, zero stress/char).
    #[inline]
    pub const fn neutral() -> Self {
        Self {
            chlorophyll: 1.0,
            water_ewt: 1.0,
            carotenoid: 0.0,
            anthocyanin: 0.0,
            temp_offset_c: 0.0,
            fire_char: 0.0,
            wind_phase_rad: 0.0,
            flags: 0,
        }
    }
}

/// Packs a [`PhysiologicalShaderOverride`] into little-endian `(lo, hi)` `u32` words matching
/// the 8-byte `[chl_u8, ewt_u8, car_u8, ant_u8, temp_i8, char_u8, wind_phase_u8, flags_u8]` payload.
#[inline]
pub fn pack_physiological_iovr_words(ovr: &PhysiologicalShaderOverride) -> [u32; 2] {
    let q_u8 = |v: f32| -> u32 { (v.clamp(0.0, 1.0) * 255.0).round() as u32 };
    let chl = q_u8(ovr.chlorophyll);
    let ewt = q_u8(ovr.water_ewt);
    let car = q_u8(ovr.carotenoid);
    let ant = q_u8(ovr.anthocyanin);

    let temp_i8 = ovr.temp_offset_c.round().clamp(-128.0, 127.0) as i8;
    let temp_u8 = (temp_i8 as u8) as u32;
    let char_u8 = q_u8(ovr.fire_char);
    let phase_norm = ovr.wind_phase_rad.rem_euclid(core::f32::consts::TAU) / core::f32::consts::TAU;
    let wind_phase_u8 = (phase_norm * 255.0).round().clamp(0.0, 255.0) as u32;
    let flags_u8 = u32::from(ovr.flags);

    let lo = chl | (ewt << 8) | (car << 16) | (ant << 24);
    let hi = temp_u8 | (char_u8 << 8) | (wind_phase_u8 << 16) | (flags_u8 << 24);
    [lo, hi]
}

/// Unpacks `(lo, hi)` little-endian `u32` words from the 8-byte `IOVR` payload
/// `[chl_u8, ewt_u8, car_u8, ant_u8, temp_i8, char_u8, wind_phase_u8, flags_u8]`.
#[inline]
pub fn unpack_physiological_iovr_words(lo: u32, hi: u32) -> PhysiologicalShaderOverride {
    let chl = ((lo & 0xFF) as f32) / 255.0;
    let ewt = (((lo >> 8) & 0xFF) as f32) / 255.0;
    let car = (((lo >> 16) & 0xFF) as f32) / 255.0;
    let ant = (((lo >> 24) & 0xFF) as f32) / 255.0;

    let temp_i8 = ((hi & 0xFF) as u8) as i8;
    let char_f = (((hi >> 8) & 0xFF) as f32) / 255.0;
    let wind_phase_rad = ((((hi >> 16) & 0xFF) as f32) / 255.0) * core::f32::consts::TAU;
    let flags = ((hi >> 24) & 0xFF) as u8;

    PhysiologicalShaderOverride {
        chlorophyll: chl,
        water_ewt: ewt,
        carotenoid: car,
        anthocyanin: ant,
        temp_offset_c: f32::from(temp_i8),
        fire_char: char_f,
        wind_phase_rad,
        flags,
    }
}

/// Modulates shared foliage RGB albedo and PAR transmittance using unpacked `IOVR` physiological deltas
/// for drought yellowing, autumn senescence, and fire char without mutating shared leaf textures.
#[inline]
pub fn modulate_foliage_albedo_transmittance(
    base_rgb: [f32; 3],
    base_transmittance: f32,
    ovr: &PhysiologicalShaderOverride,
) -> ([f32; 3], f32) {
    let chl = ovr.chlorophyll.clamp(0.0, 1.0);
    let ewt = ovr.water_ewt.clamp(0.0, 1.0);
    let car = ovr.carotenoid.clamp(0.0, 1.0);
    let ant = ovr.anthocyanin.clamp(0.0, 1.0);
    let char_f = ovr.fire_char.clamp(0.0, 1.0);

    let chl_loss = (1.0 - chl).clamp(0.0, 1.0);
    let drought = (1.0 - ewt).clamp(0.0, 1.0);
    let yellow_w = (car * 0.65 + drought * 0.35 * (0.4 + 0.6 * chl_loss)).clamp(0.0, 1.0);
    let autumn_w = (ant * (1.0 - 0.5 * char_f)).clamp(0.0, 1.0);

    let safe = [
        base_rgb[0].max(0.0),
        base_rgb[1].max(0.0),
        base_rgb[2].max(0.0),
    ];
    let luma = safe[0] * 0.2126 + safe[1] * 0.7152 + safe[2] * 0.0722;
    let drought_target = [luma * 1.45 + 0.04, luma * 1.05 + 0.02, luma * 0.28];
    let antho_target = [luma * 1.55 + 0.03, luma * 0.38, luma * 0.26];
    let char_target = [0.02, 0.018, 0.017];

    let mix3 = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ]
    };

    let c1 = mix3(safe, drought_target, yellow_w);
    let c2 = mix3(c1, antho_target, autumn_w);
    let c_final = mix3(c2, char_target, char_f);

    let trans_final = (base_transmittance.clamp(0.0, 1.0)
        * (1.0 + 0.20 * drought)
        * (1.0 - 0.30 * autumn_w)
        * (1.0 - 0.96 * char_f))
        .clamp(0.0, 0.95);

    (c_final, trans_final)
}

/// Deterministic Interleaved Gradient Noise (Jimenez 2014) in `[0.0, 1.0)` with temporal frame offset.
#[inline]
pub fn ign_noise_2d(pixel_xy: [f32; 2], frame_index: u32) -> f32 {
    let shift = ((frame_index & 63) as f32) * 5.588_238;
    let px = pixel_xy[0] + shift;
    let py = pixel_xy[1] + shift;
    let inner = (px * 0.067_110_56 + py * 0.005_837_15).rem_euclid(1.0);
    (52.982_918_9 * inner).rem_euclid(1.0)
}

/// Band 1 silhouette-preserving alpha compensation using `@location(4) cover`.
#[inline]
pub fn compensate_cover_alpha(alpha: f32, cover: f32) -> f32 {
    (alpha.max(0.0) * cover.max(0.0)).clamp(0.0, 1.0)
}

/// Complementary stochastic cross-fade evaluation between Band 1 cards and Band 2 parallax impostors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BandCrossfadeMask {
    pub band1_weight: f32,
    pub band2_weight: f32,
    pub noise: f32,
    pub keep_band1: bool,
    pub keep_band2: bool,
}

/// Evaluates continuous Band 1 <-> Band 2 stochastic dissolve weights and complementary pixel masks.
#[inline]
pub fn evaluate_band_crossfade_dither(
    distance_m: f32,
    fade_start_m: f32,
    fade_end_m: f32,
    pixel_xy: [f32; 2],
    frame_index: u32,
) -> BandCrossfadeMask {
    let noise = ign_noise_2d(pixel_xy, frame_index);
    if fade_end_m <= fade_start_m {
        let in_band2 = distance_m >= fade_start_m;
        return BandCrossfadeMask {
            band1_weight: if in_band2 { 0.0 } else { 1.0 },
            band2_weight: if in_band2 { 1.0 } else { 0.0 },
            noise,
            keep_band1: !in_band2,
            keep_band2: in_band2,
        };
    }

    let t = ((distance_m - fade_start_m) / (fade_end_m - fade_start_m)).clamp(0.0, 1.0);
    let band2_weight = t * t * (3.0 - 2.0 * t);
    let band1_weight = 1.0 - band2_weight;
    let keep_band1 = noise < band1_weight;
    let keep_band2 = !keep_band1;

    BandCrossfadeMask {
        band1_weight,
        band2_weight,
        noise,
        keep_band1,
        keep_band2,
    }
}

/// Evaluates full Band 1 stochastic card coverage (`compensated_alpha = clamp(alpha * cover, 0.0, 1.0)`
/// + IGN blue-noise alpha test + complementary Band 1 <-> Band 2 dissolve).
#[inline]
pub fn evaluate_band1_stochastic_fragment(
    base_alpha: f32,
    cover: f32,
    distance_m: f32,
    fade_start_m: f32,
    fade_end_m: f32,
    pixel_xy: [f32; 2],
    frame_index: u32,
) -> Option<f32> {
    let mask =
        evaluate_band_crossfade_dither(distance_m, fade_start_m, fade_end_m, pixel_xy, frame_index);
    if !mask.keep_band1 {
        return None;
    }
    let compensated_alpha = compensate_cover_alpha(base_alpha, cover);
    if compensated_alpha <= 0.001 || compensated_alpha < mask.noise {
        return None;
    }
    Some(compensated_alpha)
}

/// Maps a Y-up world view direction `[x, y, z]` into Z-up upper-hemisphere octahedral coordinates `[x, z, max(y, 0)]`.
#[inline]
pub fn world_dir_to_hemi_oct_dir(dir: [f32; 3]) -> [f32; 3] {
    let hx = dir[0];
    let hy = dir[2];
    let hz = dir[1].max(0.0);
    let len = (hx * hx + hy * hy + hz * hz).sqrt();
    if len < 1e-6 || !len.is_finite() {
        [0.0, 0.0, 1.0]
    } else {
        [hx / len, hy / len, hz / len]
    }
}

/// Encodes an upper-hemisphere direction (`z >= 0`) to `[0.0, 1.0]^2` hemi-octahedral UV coordinates.
#[inline]
pub fn hemi_octahedral_encode(dir: [f32; 3]) -> [f32; 2] {
    let l1 = dir[0].abs() + dir[1].abs() + dir[2].max(0.0);
    if l1 < 1e-7 || !l1.is_finite() {
        return [0.5, 0.5];
    }
    let inv_l1 = 1.0 / l1;
    let u = (dir[0] - dir[1]) * inv_l1 * 0.5 + 0.5;
    let v = (dir[0] + dir[1]) * inv_l1 * 0.5 + 0.5;
    [u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)]
}

/// 3 nearest octahedral grid views and their barycentric weights (`w0 + w1 + w2 == 1.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HemiOctahedralBlend {
    pub coords: [[u32; 2]; 3],
    pub weights: [f32; 3],
}

/// Computes the 3 closest octahedral grid viewpoints and barycentric blend weights `(w0, w1, w2)`.
#[inline]
pub fn sample_hemi_octahedral_blend(view_dir_hemi: [f32; 3], grid_dim: u32) -> HemiOctahedralBlend {
    if grid_dim < 2 {
        return HemiOctahedralBlend {
            coords: [[0, 0]; 3],
            weights: [1.0, 0.0, 0.0],
        };
    }
    let oct = hemi_octahedral_encode(view_dir_hemi);
    let n = (grid_dim - 1) as f32;
    let gx = (oct[0] * n).clamp(0.0, n);
    let gy = (oct[1] * n).clamp(0.0, n);

    let x0 = (gx.floor() as u32).min(grid_dim - 1);
    let y0 = (gy.floor() as u32).min(grid_dim - 1);
    let x1 = (x0 + 1).min(grid_dim - 1);
    let y1 = (y0 + 1).min(grid_dim - 1);

    let fx = gx - (x0 as f32);
    let fy = gy - (y0 as f32);

    if fx + fy <= 1.0 {
        HemiOctahedralBlend {
            coords: [[x0, y0], [x1, y0], [x0, y1]],
            weights: [1.0 - fx - fy, fx, fy],
        }
    } else {
        HemiOctahedralBlend {
            coords: [[x1, y1], [x1, y0], [x0, y1]],
            weights: [fx + fy - 1.0, 1.0 - fy, 1.0 - fx],
        }
    }
}

#[inline]
const fn morton_part1_by1(n_in: u32) -> u32 {
    let mut n = n_in & 0x0000_FFFF;
    n = (n | (n << 8)) & 0x00FF_00FF;
    n = (n | (n << 4)) & 0x0F0F_0F0F;
    n = (n | (n << 2)) & 0x3333_3333;
    (n | (n << 1)) & 0x5555_5555
}

#[inline]
const fn morton_compact1_by1(n_in: u32) -> u32 {
    let mut n = n_in & 0x5555_5555;
    n = (n ^ (n >> 1)) & 0x3333_3333;
    n = (n ^ (n >> 2)) & 0x0F0F_0F0F;
    n = (n ^ (n >> 4)) & 0x00FF_00FF;
    (n ^ (n >> 8)) & 0x0000_FFFF
}

/// Encodes 2D tile coordinates `(x, y)` into a 2D Morton (Z-order) index.
#[inline]
pub const fn morton_encode_2d(x: u32, y: u32) -> u32 {
    morton_part1_by1(x) | (morton_part1_by1(y) << 1)
}

/// Decodes a 2D Morton (Z-order) index back into `[x, y]`.
#[inline]
pub const fn morton_decode_2d(code: u32) -> [u32; 2] {
    [morton_compact1_by1(code), morton_compact1_by1(code >> 1)]
}

/// Computes atlas UV coordinates for a Morton-indexed octahedral view tile `[tx, ty]` and local tile UV `[0, 1]^2`.
#[inline]
pub fn morton_tile_uv(
    tile_xy: [u32; 2],
    local_uv: [f32; 2],
    grid_dim: u32,
    atlas_uv_offset_scale: [f32; 4],
) -> [f32; 2] {
    let g = grid_dim.max(1);
    let tx = tile_xy[0].min(g - 1);
    let ty = tile_xy[1].min(g - 1);
    let tile_idx = if g.is_power_of_two() {
        morton_encode_2d(tx, ty)
    } else {
        ty * g + tx
    };
    let atlas_col = tile_idx % g;
    let atlas_row = tile_idx / g;
    let safe_u = local_uv[0].clamp(0.002, 0.998);
    let safe_v = local_uv[1].clamp(0.002, 0.998);
    let tile_u = ((atlas_col as f32) + safe_u) / (g as f32);
    let tile_v = ((atlas_row as f32) + safe_v) / (g as f32);
    [
        atlas_uv_offset_scale[0] + tile_u * atlas_uv_offset_scale[2],
        atlas_uv_offset_scale[1] + tile_v * atlas_uv_offset_scale[3],
    ]
}

/// 256-byte (`16 * vec4`) uniform buffer matching `ImpostorParallaxUniforms` in `IMPOSTOR_PARALLAX_BAND2_WGSL`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ImpostorParallaxUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub prev_view_proj: [[f32; 4]; 4],
    pub camera_pos_and_frame: [f32; 4],
    pub prev_camera_pos_and_dt: [f32; 4],
    pub viewport_and_inv: [f32; 4],
    pub wind_curr_and_strength: [f32; 4],
    pub wind_phase_and_crossfade: [f32; 4],
    pub depth_and_atlas_params: [f32; 4],
    pub sun_dir_and_intensity: [f32; 4],
    pub sky_ambient_and_flags: [f32; 4],
}

const _: [(); 256] = [(); std::mem::size_of::<ImpostorParallaxUniforms>()];

impl Default for ImpostorParallaxUniforms {
    fn default() -> Self {
        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        Self {
            view_proj: identity,
            prev_view_proj: identity,
            camera_pos_and_frame: [0.0, 0.0, 0.0, 0.0],
            prev_camera_pos_and_dt: [0.0, 0.0, 0.0, 1.0 / 60.0],
            viewport_and_inv: [1280.0, 720.0, 1.0 / 1280.0, 1.0 / 720.0],
            wind_curr_and_strength: [1.0, 0.5, 0.0, 0.0],
            wind_phase_and_crossfade: [0.0, 0.0, BAND_CROSSFADE_START_M, BAND_CROSSFADE_END_M],
            depth_and_atlas_params: [0.015, 0.0, 0.15, 2.0],
            sun_dir_and_intensity: [0.45, 0.80, 0.40, 3.0],
            sky_ambient_and_flags: [0.18, 0.24, 0.32, 0.0],
        }
    }
}

/// 64-byte (`4 * vec4`) per-instance impostor record matching `ImpostorInstanceGpu` in `IMPOSTOR_PARALLAX_BAND2_WGSL`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ImpostorInstanceGpu {
    pub center_and_radius: [f32; 4],
    pub atlas_uv_offset_scale: [f32; 4],
    pub wind_and_stiffness: [f32; 4],
    pub packed_meta: [u32; 4],
}

const _: [(); 64] = [(); std::mem::size_of::<ImpostorInstanceGpu>()];

impl Default for ImpostorInstanceGpu {
    fn default() -> Self {
        Self {
            center_and_radius: [0.0, 0.0, 0.0, 1.0],
            atlas_uv_offset_scale: [0.0, 0.0, 1.0, 1.0],
            wind_and_stiffness: [1.0, 0.25, 0.0, 0.0],
            packed_meta: [8, 0x0000_FFFF, 0, 16384],
        }
    }
}

/// Evaluates quadratic trunk-cantilever wind deflection in world-space meters at normalized height `h in [0, 1]`.
#[inline]
pub fn evaluate_cantilever_wind_deflection(
    height_norm: f32,
    wind_dir_xz: [f32; 2],
    wind_strength: f32,
    wind_phase: f32,
    stiffness: f32,
    bend_amplitude: f32,
    radius_m: f32,
) -> [f32; 3] {
    let h = height_norm.clamp(0.0, 1.0);
    let dir_len = (wind_dir_xz[0] * wind_dir_xz[0] + wind_dir_xz[1] * wind_dir_xz[1]).sqrt();
    if dir_len < 1e-6 || wind_strength <= 0.0 || bend_amplitude <= 0.0 {
        return [0.0, 0.0, 0.0];
    }
    let dir_n = [wind_dir_xz[0] / dir_len, wind_dir_xz[1] / dir_len];
    let gust = 0.65 + 0.35 * wind_phase.sin();
    let flex = (1.0 / stiffness.max(0.25)).clamp(0.1, 2.0);
    let raw_disp = wind_strength * gust * (h * h) * bend_amplitude * flex;
    let clamped_disp = raw_disp.min(radius_m.max(0.01) * 0.35);
    [dir_n[0] * clamped_disp, 0.0, dir_n[1] * clamped_disp]
}

/// Applies ray-origin counter-deflection in normalized local crown space so parallax depth slabs
/// sway coherently with trunk-cantilever wind shear without clipping off the billboard quad.
#[inline]
pub fn ray_origin_counter_deflected(
    world_entry: [f32; 3],
    crown_center: [f32; 3],
    radius_m: f32,
    wind_dir_xz: [f32; 2],
    wind_strength: f32,
    wind_phase: f32,
    stiffness: f32,
    bend_amplitude: f32,
) -> [f32; 3] {
    let r = radius_m.max(0.01);
    let ro_norm = [
        (world_entry[0] - crown_center[0]) / r,
        (world_entry[1] - crown_center[1]) / r,
        (world_entry[2] - crown_center[2]) / r,
    ];
    let h_entry = (ro_norm[1] * 0.5 + 0.5).clamp(0.0, 1.0);
    let disp = evaluate_cantilever_wind_deflection(
        h_entry,
        wind_dir_xz,
        wind_strength,
        wind_phase,
        stiffness,
        bend_amplitude,
        r,
    );
    [
        ro_norm[0] - disp[0] / r,
        ro_norm[1] - disp[1] / r,
        ro_norm[2] - disp[2] / r,
    ]
}

/// CPU reference result from 8-step Band 2 `G0` parallax ray-marching.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImpostorParallaxHit {
    pub hit_t: f32,
    pub hit_local_pos: [f32; 3],
    pub hit_world_pos: [f32; 3],
    pub hit_alpha: f32,
    pub frag_depth: f32,
    pub soft_fade: f32,
}

#[inline]
fn mul_mat4_vec4(m: &[[f32; 4]; 4], v: [f32; 4]) -> [f32; 4] {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2] + m[3][0] * v[3],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2] + m[3][1] * v[3],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2] + m[3][2] * v[3],
        m[0][3] * v[0] + m[1][3] * v[1] + m[2][3] * v[2] + m[3][3] * v[3],
    ]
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
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len < 1e-7 || !len.is_finite() {
        [0.0, 0.0, 1.0]
    } else {
        [v[0] / len, v[1] / len, v[2] / len]
    }
}

/// Evaluates analytical per-pixel motion vector `prev_ndc - curr_ndc` incorporating both
/// camera motion (`prev_view_proj` vs `view_proj`) and previous-vs-current wind deflection.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn compute_analytical_impostor_motion_vector(
    hit_local_pos: [f32; 3],
    crown_center: [f32; 3],
    radius_m: f32,
    curr_view_proj: &[[f32; 4]; 4],
    prev_view_proj: &[[f32; 4]; 4],
    wind_dir_xz: [f32; 2],
    wind_strength: f32,
    curr_wind_phase: f32,
    prev_wind_phase: f32,
    stiffness: f32,
    bend_amplitude: f32,
) -> [f32; 2] {
    let r = radius_m.max(0.01);
    let hit_h = (hit_local_pos[1] * 0.5 + 0.5).clamp(0.0, 1.0);
    let curr_disp = evaluate_cantilever_wind_deflection(
        hit_h,
        wind_dir_xz,
        wind_strength,
        curr_wind_phase,
        stiffness,
        bend_amplitude,
        r,
    );
    let prev_disp = evaluate_cantilever_wind_deflection(
        hit_h,
        wind_dir_xz,
        wind_strength,
        prev_wind_phase,
        stiffness,
        bend_amplitude,
        r,
    );
    let curr_world = [
        crown_center[0] + hit_local_pos[0] * r + curr_disp[0],
        crown_center[1] + hit_local_pos[1] * r + curr_disp[1],
        crown_center[2] + hit_local_pos[2] * r + curr_disp[2],
        1.0,
    ];
    let prev_world = [
        crown_center[0] + hit_local_pos[0] * r + prev_disp[0],
        crown_center[1] + hit_local_pos[1] * r + prev_disp[1],
        crown_center[2] + hit_local_pos[2] * r + prev_disp[2],
        1.0,
    ];
    let curr_clip = mul_mat4_vec4(curr_view_proj, curr_world);
    let prev_clip = mul_mat4_vec4(prev_view_proj, prev_world);
    let curr_w = curr_clip[3].max(1e-6);
    let prev_w = prev_clip[3].max(1e-6);
    [
        prev_clip[0] / prev_w - curr_clip[0] / curr_w,
        prev_clip[1] / prev_w - curr_clip[1] / curr_w,
    ]
}

/// CPU reference oracle executing the bounded 8-step `G0` parallax ray-march with ray-origin
/// counter-deflection, soft `depth_before` fade, and conservative `[0, 1]` clip depth output.
#[allow(clippy::too_many_arguments)]
pub fn raymarch_impostor_g0_parallax(
    world_entry: [f32; 3],
    camera_pos: [f32; 3],
    crown_center: [f32; 3],
    radius_m: f32,
    view_proj: &[[f32; 4]; 4],
    wind_dir_xz: [f32; 2],
    wind_strength: f32,
    curr_wind_phase: f32,
    stiffness: f32,
    bend_amplitude: f32,
    parallax_depth_scale: f32,
    alpha_cutoff: f32,
    scene_depth_before: f32,
    soft_depth_range: f32,
    reverse_z: bool,
    g0_depth_in_alpha: bool,
    sample_g0_local: impl Fn([f32; 2]) -> [f32; 4],
) -> Option<ImpostorParallaxHit> {
    let r = radius_m.max(0.01);
    let to_cam = normalize3([
        camera_pos[0] - crown_center[0],
        camera_pos[1] - crown_center[1],
        camera_pos[2] - crown_center[2],
    ]);
    let ref_up = if to_cam[1].abs() > 0.995 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let view_right = normalize3(cross3(ref_up, to_cam));
    let view_up = cross3(to_cam, view_right);

    let rd_world = normalize3([
        world_entry[0] - camera_pos[0],
        world_entry[1] - camera_pos[1],
        world_entry[2] - camera_pos[2],
    ]);
    let ro_norm = [
        (world_entry[0] - crown_center[0]) / r,
        (world_entry[1] - crown_center[1]) / r,
        (world_entry[2] - crown_center[2]) / r,
    ];
    let h_entry = (ro_norm[1] * 0.5 + 0.5).clamp(0.0, 1.0);
    let wind_entry = evaluate_cantilever_wind_deflection(
        h_entry,
        wind_dir_xz,
        wind_strength,
        curr_wind_phase,
        stiffness,
        bend_amplitude,
        r,
    );
    let wind_entry_norm = [wind_entry[0] / r, wind_entry[1] / r, wind_entry[2] / r];
    let ro_counter = [
        ro_norm[0] - wind_entry_norm[0],
        ro_norm[1] - wind_entry_norm[1],
        ro_norm[2] - wind_entry_norm[2],
    ];

    let depth_scale = parallax_depth_scale.max(0.05);
    let mut prev_t = 0.0f32;
    let mut prev_gap = 0.0f32;
    let mut has_prev = false;

    for step_i in 0..PARALLAX_RAYMARCH_STEPS {
        let t_ray = (step_i as f32) / ((PARALLAX_RAYMARCH_STEPS - 1) as f32);
        let p_step = [
            ro_counter[0] + rd_world[0] * (t_ray * depth_scale),
            ro_counter[1] + rd_world[1] * (t_ray * depth_scale),
            ro_counter[2] + rd_world[2] * (t_ray * depth_scale),
        ];
        let h_step = (p_step[1] * 0.5 + 0.5).clamp(0.0, 1.0);
        let wind_step = evaluate_cantilever_wind_deflection(
            h_step,
            wind_dir_xz,
            wind_strength,
            curr_wind_phase,
            stiffness,
            bend_amplitude,
            r,
        );
        let p_undeformed = [
            p_step[0] - (wind_step[0] / r - wind_entry_norm[0]),
            p_step[1] - (wind_step[1] / r - wind_entry_norm[1]),
            p_step[2] - (wind_step[2] / r - wind_entry_norm[2]),
        ];
        let local_u = (p_undeformed[0] * view_right[0]
            + p_undeformed[1] * view_right[1]
            + p_undeformed[2] * view_right[2])
            * 0.5
            + 0.5;
        let local_v = (p_undeformed[0] * view_up[0]
            + p_undeformed[1] * view_up[1]
            + p_undeformed[2] * view_up[2])
            * 0.5
            + 0.5;
        if !(0.0..=1.0).contains(&local_u) || !(0.0..=1.0).contains(&local_v) {
            continue;
        }

        let g0 = sample_g0_local([local_u, local_v]);
        let (slab_depth, slab_alpha) = if g0_depth_in_alpha {
            (g0[3], g0[0])
        } else {
            (g0[0], g0[1])
        };

        let gap = slab_depth - t_ray;
        if slab_alpha >= alpha_cutoff && t_ray >= slab_depth {
            let refined_t = if has_prev && (prev_gap - gap).abs() > 1e-5 {
                let frac = (prev_gap / (prev_gap - gap)).clamp(0.0, 1.0);
                prev_t + (t_ray - prev_t) * frac
            } else {
                t_ray
            };
            let p_ref = [
                ro_counter[0] + rd_world[0] * (refined_t * depth_scale),
                ro_counter[1] + rd_world[1] * (refined_t * depth_scale),
                ro_counter[2] + rd_world[2] * (refined_t * depth_scale),
            ];
            let h_ref = (p_ref[1] * 0.5 + 0.5).clamp(0.0, 1.0);
            let wind_ref = evaluate_cantilever_wind_deflection(
                h_ref,
                wind_dir_xz,
                wind_strength,
                curr_wind_phase,
                stiffness,
                bend_amplitude,
                r,
            );
            let hit_local = [
                p_ref[0] - (wind_ref[0] / r - wind_entry_norm[0]),
                p_ref[1] - (wind_ref[1] / r - wind_entry_norm[1]),
                p_ref[2] - (wind_ref[2] / r - wind_entry_norm[2]),
            ];
            let hit_h = (hit_local[1] * 0.5 + 0.5).clamp(0.0, 1.0);
            let hit_disp = evaluate_cantilever_wind_deflection(
                hit_h,
                wind_dir_xz,
                wind_strength,
                curr_wind_phase,
                stiffness,
                bend_amplitude,
                r,
            );
            let hit_world = [
                crown_center[0] + hit_local[0] * r + hit_disp[0],
                crown_center[1] + hit_local[1] * r + hit_disp[1],
                crown_center[2] + hit_local[2] * r + hit_disp[2],
            ];
            let clip = mul_mat4_vec4(view_proj, [hit_world[0], hit_world[1], hit_world[2], 1.0]);
            let frag_depth = (clip[2] / clip[3].max(1e-6)).clamp(0.0, 1.0);
            let sr = soft_depth_range.max(1e-5);
            let soft_fade = if reverse_z {
                if scene_depth_before <= 1e-6 {
                    1.0
                } else {
                    ((frag_depth - scene_depth_before) / sr).clamp(0.0, 1.0)
                }
            } else if scene_depth_before >= (1.0 - 1e-6) {
                1.0
            } else {
                ((scene_depth_before - frag_depth) / sr).clamp(0.0, 1.0)
            };
            if soft_fade <= 0.001 {
                return None;
            }
            return Some(ImpostorParallaxHit {
                hit_t: refined_t,
                hit_local_pos: hit_local,
                hit_world_pos: hit_world,
                hit_alpha: slab_alpha,
                frag_depth,
                soft_fade,
            });
        }

        prev_t = t_ray;
        prev_gap = gap;
        has_prev = true;
    }

    None
}

/// Band 1 foliage aggregate card vertex + fragment shader (`@location(4) cover`, `IOVR` deltas,
/// Interleaved Gradient Noise alpha-to-coverage, and Band 1 <-> Band 2 dissolve).
///
/// Compatible with Vulkan, WebGPU, and WebGL2 GLSL ES 300 (1 combined texture unit).
pub const BAND1_FOLIAGE_CARD_WGSL: &str = r#"
// Band 1 Foliage Aggregate Card Shader (@location(4) cover, IOVR Deltas, IGN Dissolve)
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

struct Band1CardUniforms {
    view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    camera_pos_and_frame: vec4<f32>,      // xyz = camera world pos, w = frame_index f32
    wind_curr_and_strength: vec4<f32>,    // xz = wind_dir, y = gust_freq_hz, w = wind_strength
    wind_phase_and_crossfade: vec4<f32>,  // x = curr_phase, y = prev_phase, z = fade_start_m, w = fade_end_m
    sun_dir_and_intensity: vec4<f32>,     // xyz = sun_dir, w = sun_intensity
    sky_ambient_and_cutoff: vec4<f32>,    // rgb = sky_ambient, w = alpha_cutoff
};

@group(0) @binding(0) var<uniform> u_band1: Band1CardUniforms;
@group(0) @binding(1) var card_albedo_map: texture_2d<f32>;
@group(0) @binding(2) var card_sampler: sampler;

struct Band1VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv0: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) cover: f32,
    @location(5) iovr_words: vec2<u32>,
};

struct Band1VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv0: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) cover: f32,
    @interpolate(flat) @location(5) iovr_words: vec2<u32>,
    @location(6) prev_clip_pos: vec4<f32>,
};

struct Band1FragmentOutput {
    @location(0) color: vec4<f32>,
    @location(1) motion_vec: vec2<f32>,
};

fn band1_ign_noise_2d(pixel_xy: vec2<f32>, frame_index: u32) -> f32 {
    let shift = f32(frame_index & 63u) * 5.588238;
    let p = pixel_xy + vec2<f32>(shift, shift);
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn band1_unpack_iovr_rgb_trans(
    lo: u32,
    hi: u32,
    base_rgb: vec3<f32>,
    base_transmittance: f32,
) -> vec4<f32> {
    let chl = f32(lo & 0xFFu) / 255.0;
    let ewt = f32((lo >> 8u) & 0xFFu) / 255.0;
    let car = f32((lo >> 16u) & 0xFFu) / 255.0;
    let ant = f32((lo >> 24u) & 0xFFu) / 255.0;
    let char_f = f32((hi >> 8u) & 0xFFu) / 255.0;

    let chl_loss = clamp(1.0 - chl, 0.0, 1.0);
    let drought = clamp(1.0 - ewt, 0.0, 1.0);
    let yellow_w = clamp(car * 0.65 + drought * 0.35 * (0.4 + 0.6 * chl_loss), 0.0, 1.0);
    let autumn_w = clamp(ant * (1.0 - 0.5 * char_f), 0.0, 1.0);

    let safe_rgb = max(base_rgb, vec3<f32>(0.0));
    let luma = dot(safe_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let drought_target = vec3<f32>(luma * 1.45 + 0.04, luma * 1.05 + 0.02, luma * 0.28);
    let antho_target = vec3<f32>(luma * 1.55 + 0.03, luma * 0.38, luma * 0.26);
    let char_target = vec3<f32>(0.02, 0.018, 0.017);

    let c1 = mix(safe_rgb, drought_target, yellow_w);
    let c2 = mix(c1, antho_target, autumn_w);
    let c_final = mix(c2, char_target, char_f);

    let trans_final = clamp(
        clamp(base_transmittance, 0.0, 1.0)
            * (1.0 + 0.20 * drought)
            * (1.0 - 0.30 * autumn_w)
            * (1.0 - 0.96 * char_f),
        0.0,
        0.95,
    );
    return vec4<f32>(c_final, trans_final);
}

fn band1_wind_disp(pos: vec3<f32>, phase: f32, inst_phase_u8: u32) -> vec3<f32> {
    let inst_phase = (f32(inst_phase_u8) / 255.0) * 6.2831853;
    let h = clamp(pos.y * 0.15, 0.0, 1.0);
    let gust = 0.65 + 0.35 * sin(phase + inst_phase);
    let amp = u_band1.wind_curr_and_strength.w * gust * h * h * 0.35;
    return vec3<f32>(u_band1.wind_curr_and_strength.x * amp, 0.0, u_band1.wind_curr_and_strength.z * amp);
}

@vertex
fn vs_band1(vert: Band1VertexInput) -> Band1VertexOutput {
    let inst_phase_u8 = (vert.iovr_words.y >> 16u) & 0xFFu;
    let curr_world = vert.position + band1_wind_disp(vert.position, u_band1.wind_phase_and_crossfade.x, inst_phase_u8);
    let prev_world = vert.position + band1_wind_disp(vert.position, u_band1.wind_phase_and_crossfade.y, inst_phase_u8);
    let nl2 = dot(vert.normal, vert.normal);

    var out_v: Band1VertexOutput;
    out_v.clip_pos = u_band1.view_proj * vec4<f32>(curr_world, 1.0);
    out_v.prev_clip_pos = u_band1.prev_view_proj * vec4<f32>(prev_world, 1.0);
    out_v.world_pos = curr_world;
    out_v.world_normal = select(vec3<f32>(0.0, 1.0, 0.0), vert.normal * inverseSqrt(max(nl2, 1e-12)), nl2 > 1e-12);
    out_v.uv0 = vert.uv0;
    out_v.color = vert.color;
    out_v.cover = vert.cover;
    out_v.iovr_words = vert.iovr_words;
    return out_v;
}

@fragment
fn fs_band1(frag_in: Band1VertexOutput) -> Band1FragmentOutput {
    let texel = textureSampleLevel(card_albedo_map, card_sampler, frag_in.uv0, 0.0);
    let base_alpha = texel.a * frag_in.color.a;
    let compensated_alpha = clamp(base_alpha * max(frag_in.cover, 0.0), 0.0, 1.0);

    let frame_idx = u32(max(u_band1.camera_pos_and_frame.w, 0.0));
    let ign = band1_ign_noise_2d(frag_in.clip_pos.xy, frame_idx);
    let dist_m = length(u_band1.camera_pos_and_frame.xyz - frag_in.world_pos);
    let fade_start = u_band1.wind_phase_and_crossfade.z;
    let fade_end = u_band1.wind_phase_and_crossfade.w;

    var keep_band1 = true;
    if (fade_end > fade_start && dist_m > fade_start) {
        let t = clamp((dist_m - fade_start) / (fade_end - fade_start), 0.0, 1.0);
        let w2 = t * t * (3.0 - 2.0 * t);
        let w1 = 1.0 - w2;
        keep_band1 = ign < w1;
    } else if (fade_end <= fade_start && dist_m >= fade_start) {
        keep_band1 = false;
    }

    if (!keep_band1 || compensated_alpha < max(u_band1.sky_ambient_and_cutoff.w, 0.01) || compensated_alpha < ign) {
        discard;
        return Band1FragmentOutput(vec4<f32>(0.0, 0.0, 0.0, 0.0), vec2<f32>(0.0, 0.0));
    }

    let phys = band1_unpack_iovr_rgb_trans(
        frag_in.iovr_words.x,
        frag_in.iovr_words.y,
        texel.rgb * frag_in.color.rgb,
        0.32,
    );
    let nl2 = dot(frag_in.world_normal, frag_in.world_normal);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), frag_in.world_normal * inverseSqrt(max(nl2, 1e-12)), nl2 > 1e-12);
    let sun_raw = u_band1.sun_dir_and_intensity.xyz;
    let sl2 = dot(sun_raw, sun_raw);
    let sun_dir = select(vec3<f32>(0.0, 1.0, 0.0), sun_raw * inverseSqrt(max(sl2, 1e-12)), sl2 > 1e-12);
    let view_raw = u_band1.camera_pos_and_frame.xyz - frag_in.world_pos;
    let vl2 = dot(view_raw, view_raw);
    let view_dir = select(vec3<f32>(0.0, 0.0, 1.0), view_raw * inverseSqrt(max(vl2, 1e-12)), vl2 > 1e-12);
    let ndotl = max(abs(dot(n, sun_dir)), 0.0);
    let backlit = pow(max(dot(-view_dir, sun_dir), 0.0), 3.0) * phys.w;
    let lit_rgb = phys.rgb * (u_band1.sky_ambient_and_cutoff.rgb + (ndotl + backlit) * u_band1.sun_dir_and_intensity.w);

    let curr_clip = u_band1.view_proj * vec4<f32>(frag_in.world_pos, 1.0);
    let curr_ndc = curr_clip.xy / max(curr_clip.w, 1e-6);
    let prev_ndc = frag_in.prev_clip_pos.xy / max(frag_in.prev_clip_pos.w, 1e-6);
    let motion_vec = prev_ndc - curr_ndc;
    return Band1FragmentOutput(vec4<f32>(lit_rgb, compensated_alpha), motion_vec);
}
"#;

/// Band 2 Hemi-Octahedral 4-Slab Morton Parallax Ray-Marcher & Wind Motion Vector WGSL Shader.
///
/// - Compatible with Vulkan, WebGPU, and WebGL2 GLSL ES 300 (6 combined texture units total).
/// - No `@compute` and no storage writes (`var<storage, read>` lowers to `RGBA32UI` `usampler2D` in WebGL2).
/// - Evaluates 3-view hemi-octahedral barycentric weights + Morton 2D tile UVs.
/// - Applies coherent trunk-cantilever wind box-shear + ray-origin counter-deflection.
/// - Performs an 8-step bounded parallax ray-march on `slab_g0` with `depth_before` soft intersection
///   and conservative `[0, 1]` `@builtin(frag_depth)` output (both standard-Z and reverse-Z).
/// - Emits analytical `@location(1) motion_vec: vec2<f32>` (`prev_ndc - curr_ndc`).
pub const IMPOSTOR_PARALLAX_BAND2_WGSL: &str = r#"
// Band 2 Hemi-Octahedral 4-Slab Morton Parallax Impostor & Wind Motion Vector Shader
// Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

struct ImpostorParallaxUniforms {
    view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    camera_pos_and_frame: vec4<f32>,
    prev_camera_pos_and_dt: vec4<f32>,
    viewport_and_inv: vec4<f32>,
    wind_curr_and_strength: vec4<f32>,
    wind_phase_and_crossfade: vec4<f32>,
    depth_and_atlas_params: vec4<f32>,
    sun_dir_and_intensity: vec4<f32>,
    sky_ambient_and_flags: vec4<f32>,
};

struct ImpostorInstanceGpu {
    center_and_radius: vec4<f32>,
    atlas_uv_offset_scale: vec4<f32>,
    wind_and_stiffness: vec4<f32>,
    packed_meta: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u_impostor: ImpostorParallaxUniforms;
@group(0) @binding(1) var<storage, read> instances: array<ImpostorInstanceGpu>;
@group(0) @binding(2) var slab_g0: texture_2d_array<f32>;
@group(0) @binding(3) var slab_g1: texture_2d_array<f32>;
@group(0) @binding(4) var slab_g2: texture_2d_array<f32>;
@group(0) @binding(5) var slab_e0: texture_2d_array<f32>;
@group(0) @binding(6) var depth_before: texture_2d<f32>;
@group(0) @binding(7) var atlas_sampler: sampler;
@group(0) @binding(8) var depth_sampler: sampler;

struct ImpostorVertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_entry: vec3<f32>,
    @location(1) view_dir_hemi: vec3<f32>,
    @location(2) center_and_radius: vec4<f32>,
    @location(3) atlas_uv_offset_scale: vec4<f32>,
    @location(4) wind_and_stiffness: vec4<f32>,
    @interpolate(flat) @location(5) packed_meta: vec4<u32>,
};

struct ImpostorFragmentOutput {
    @location(0) color: vec4<f32>,
    @location(1) motion_vec: vec2<f32>,
    @builtin(frag_depth) depth: f32,
};

fn safe_normalize3(v: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    return select(vec3<f32>(0.0, 0.0, 1.0), v * inverseSqrt(max(l2, 1e-12)), l2 > 1e-12);
}

fn ign_noise_2d(pixel_xy: vec2<f32>, frame_index: u32) -> f32 {
    let shift = f32(frame_index & 63u) * 5.588238;
    let p = pixel_xy + vec2<f32>(shift, shift);
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn eval_cantilever_wind_deflection(
    height_norm: f32,
    wind_dir_xz: vec2<f32>,
    wind_strength: f32,
    wind_phase: f32,
    stiffness: f32,
    bend_amplitude: f32,
    radius_m: f32,
) -> vec3<f32> {
    let h = clamp(height_norm, 0.0, 1.0);
    let d2 = dot(wind_dir_xz, wind_dir_xz);
    if (d2 < 1e-10 || wind_strength <= 0.0 || bend_amplitude <= 0.0) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let dir_n = wind_dir_xz * inverseSqrt(d2);
    let gust = 0.65 + 0.35 * sin(wind_phase);
    let flex = clamp(1.0 / max(stiffness, 0.25), 0.1, 2.0);
    let disp = min(wind_strength * gust * (h * h) * bend_amplitude * flex, max(radius_m, 0.01) * 0.35);
    return vec3<f32>(dir_n.x * disp, 0.0, dir_n.y * disp);
}

fn hemi_octahedral_encode(dir: vec3<f32>) -> vec2<f32> {
    let l1 = abs(dir.x) + abs(dir.y) + max(dir.z, 0.0);
    if (l1 < 1e-7) {
        return vec2<f32>(0.5, 0.5);
    }
    let inv_l1 = 1.0 / l1;
    let u = (dir.x - dir.y) * inv_l1 * 0.5 + 0.5;
    let v = (dir.x + dir.y) * inv_l1 * 0.5 + 0.5;
    return clamp(vec2<f32>(u, v), vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0));
}

fn morton_part1_by1(n_in: u32) -> u32 {
    var n = n_in & 0x0000FFFFu;
    n = (n | (n << 8u)) & 0x00FF00FFu;
    n = (n | (n << 4u)) & 0x0F0F0F0Fu;
    n = (n | (n << 2u)) & 0x33333333u;
    n = (n | (n << 1u)) & 0x55555555u;
    return n;
}

fn morton_encode_2d(x: u32, y: u32) -> u32 {
    return morton_part1_by1(x) | (morton_part1_by1(y) << 1u);
}

fn morton_tile_uv(
    tile_xy: vec2<u32>,
    local_uv: vec2<f32>,
    grid_dim: u32,
    atlas_uv_offset_scale: vec4<f32>,
) -> vec2<f32> {
    let g = max(grid_dim, 1u);
    let tx = min(tile_xy.x, g - 1u);
    let ty = min(tile_xy.y, g - 1u);
    let is_pow2 = (g & (g - 1u)) == 0u;
    let tile_idx = select(ty * g + tx, morton_encode_2d(tx, ty), is_pow2);
    let atlas_col = tile_idx % g;
    let atlas_row = tile_idx / g;
    let safe_local = clamp(local_uv, vec2<f32>(0.002, 0.002), vec2<f32>(0.998, 0.998));
    let tile_uv = (vec2<f32>(f32(atlas_col), f32(atlas_row)) + safe_local) / f32(g);
    return atlas_uv_offset_scale.xy + tile_uv * atlas_uv_offset_scale.zw;
}

fn decode_oct16_unit(oct: vec2<f32>) -> vec3<f32> {
    let p = oct * 2.0 - vec2<f32>(1.0, 1.0);
    var n = vec3<f32>(p.x, p.y, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) {
        let old_x = n.x;
        let sx = select(-1.0, 1.0, old_x >= 0.0);
        let sy = select(-1.0, 1.0, n.y >= 0.0);
        n.x = (1.0 - abs(n.y)) * sx;
        n.y = (1.0 - abs(old_x)) * sy;
    }
    return safe_normalize3(n);
}

fn unpack_and_modulate_iovr(
    lo: u32,
    hi: u32,
    base_rgb: vec3<f32>,
    base_transmittance: f32,
) -> vec4<f32> {
    let chl = f32(lo & 0xFFu) / 255.0;
    let ewt = f32((lo >> 8u) & 0xFFu) / 255.0;
    let car = f32((lo >> 16u) & 0xFFu) / 255.0;
    let ant = f32((lo >> 24u) & 0xFFu) / 255.0;
    let char_f = f32((hi >> 8u) & 0xFFu) / 255.0;

    let chl_loss = clamp(1.0 - chl, 0.0, 1.0);
    let drought = clamp(1.0 - ewt, 0.0, 1.0);
    let yellow_w = clamp(car * 0.65 + drought * 0.35 * (0.4 + 0.6 * chl_loss), 0.0, 1.0);
    let autumn_w = clamp(ant * (1.0 - 0.5 * char_f), 0.0, 1.0);

    let safe_rgb = max(base_rgb, vec3<f32>(0.0));
    let luma = dot(safe_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let drought_target = vec3<f32>(luma * 1.45 + 0.04, luma * 1.05 + 0.02, luma * 0.28);
    let antho_target = vec3<f32>(luma * 1.55 + 0.03, luma * 0.38, luma * 0.26);
    let char_target = vec3<f32>(0.02, 0.018, 0.017);

    let c1 = mix(safe_rgb, drought_target, yellow_w);
    let c2 = mix(c1, antho_target, autumn_w);
    let c_final = mix(c2, char_target, char_f);

    let trans_final = clamp(
        clamp(base_transmittance, 0.0, 1.0)
            * (1.0 + 0.20 * drought)
            * (1.0 - 0.30 * autumn_w)
            * (1.0 - 0.96 * char_f),
        0.0,
        0.95,
    );
    return vec4<f32>(c_final, trans_final);
}

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_idx: u32,
    @builtin(instance_index) instance_idx: u32,
) -> ImpostorVertexOutput {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0)
    );
    let q = corners[vertex_idx % 6u];
    let inst = instances[instance_idx];
    let center = inst.center_and_radius.xyz;
    let radius = max(inst.center_and_radius.w, 0.01);

    let cam_delta = u_impostor.camera_pos_and_frame.xyz - center;
    let cam_dist = max(length(cam_delta), 1e-4);
    let to_cam = cam_delta / cam_dist;
    var ref_up = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(to_cam.y) > 0.995) {
        ref_up = vec3<f32>(0.0, 0.0, 1.0);
    }
    let right = safe_normalize3(cross(ref_up, to_cam));
    let bb_up = cross(to_cam, right);

    let pad = 1.35;
    let front_offset = to_cam * min(radius, max(cam_dist - 0.15, 0.0));
    let local_rest = front_offset + (right * q.x + bb_up * q.y) * (radius * pad);
    let h_vert = clamp(local_rest.y / (2.0 * radius) + 0.5, 0.0, 1.0);
    let curr_phase = u_impostor.wind_phase_and_crossfade.x + inst.wind_and_stiffness.w;
    let curr_disp = eval_cantilever_wind_deflection(
        h_vert,
        u_impostor.wind_curr_and_strength.xz,
        u_impostor.wind_curr_and_strength.w,
        curr_phase,
        inst.wind_and_stiffness.x,
        inst.wind_and_stiffness.y,
        radius,
    );
    let world_entry = center + local_rest + curr_disp;

    var out_v: ImpostorVertexOutput;
    out_v.clip_pos = u_impostor.view_proj * vec4<f32>(world_entry, 1.0);
    out_v.world_entry = world_entry;
    out_v.view_dir_hemi = vec3<f32>(to_cam.x, to_cam.z, max(to_cam.y, 0.0));
    out_v.center_and_radius = inst.center_and_radius;
    out_v.atlas_uv_offset_scale = inst.atlas_uv_offset_scale;
    out_v.wind_and_stiffness = inst.wind_and_stiffness;
    out_v.packed_meta = inst.packed_meta;
    return out_v;
}

@fragment
fn fs_main(frag_in: ImpostorVertexOutput) -> ImpostorFragmentOutput {
    let center = frag_in.center_and_radius.xyz;
    let radius = max(frag_in.center_and_radius.w, 0.01);
    let cam_pos = u_impostor.camera_pos_and_frame.xyz;
    let frame_idx = u32(max(u_impostor.camera_pos_and_frame.w, 0.0));

    let grid_dim = max(frag_in.packed_meta.x & 0xFFFFu, 2u);
    let atlas_layer = i32((frag_in.packed_meta.x >> 16u) & 0xFFFFu);
    let cover = clamp(f32(frag_in.packed_meta.w & 0xFFFFu) / 16383.75, 0.0, 4.0);

    let flags_u = u32(max(u_impostor.sky_ambient_and_flags.w, 0.0));
    let g0_depth_in_alpha = (flags_u & 1u) != 0u;
    let reverse_z = u_impostor.depth_and_atlas_params.y > 0.5;
    let alpha_cutoff = max(u_impostor.depth_and_atlas_params.z, 0.01);
    let depth_scale = max(u_impostor.depth_and_atlas_params.w, 0.05);

    let cam_dist = length(cam_pos - center);
    let fade_start = u_impostor.wind_phase_and_crossfade.z;
    let fade_end = u_impostor.wind_phase_and_crossfade.w;
    let ign = ign_noise_2d(frag_in.clip_pos.xy, frame_idx);
    var keep_band2 = true;
    if (fade_end > fade_start && cam_dist < fade_end) {
        let t_fade = clamp((cam_dist - fade_start) / (fade_end - fade_start), 0.0, 1.0);
        let w2_fade = t_fade * t_fade * (3.0 - 2.0 * t_fade);
        let w1_fade = 1.0 - w2_fade;
        keep_band2 = ign >= w1_fade;
    } else if (fade_end <= fade_start && cam_dist < fade_start) {
        keep_band2 = false;
    }
    if (!keep_band2) {
        discard;
        return ImpostorFragmentOutput(vec4<f32>(0.0, 0.0, 0.0, 0.0), vec2<f32>(0.0, 0.0), 1.0);
    }

    let oct = hemi_octahedral_encode(safe_normalize3(frag_in.view_dir_hemi));
    let n_grid = f32(grid_dim - 1u);
    let gx = clamp(oct.x * n_grid, 0.0, n_grid);
    let gy = clamp(oct.y * n_grid, 0.0, n_grid);
    let x0 = min(u32(floor(gx)), grid_dim - 1u);
    let y0 = min(u32(floor(gy)), grid_dim - 1u);
    let x1 = min(x0 + 1u, grid_dim - 1u);
    let y1 = min(y0 + 1u, grid_dim - 1u);
    let fx = gx - f32(x0);
    let fy = gy - f32(y0);
    let lower_tri = (fx + fy) <= 1.0;

    let c0 = select(vec2<u32>(x1, y1), vec2<u32>(x0, y0), lower_tri);
    let c1 = vec2<u32>(x1, y0);
    let c2 = vec2<u32>(x0, y1);
    let w0 = select(fx + fy - 1.0, 1.0 - fx - fy, lower_tri);
    let w1 = select(1.0 - fy, fx, lower_tri);
    let w2 = select(1.0 - fx, fy, lower_tri);

    let to_cam = safe_normalize3(cam_pos - center);
    var ref_up = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(to_cam.y) > 0.995) {
        ref_up = vec3<f32>(0.0, 0.0, 1.0);
    }
    let view_right = safe_normalize3(cross(ref_up, to_cam));
    let view_up = cross(to_cam, view_right);

    let wind_dir_xz = u_impostor.wind_curr_and_strength.xz;
    let wind_strength = u_impostor.wind_curr_and_strength.w;
    let stiffness = frag_in.wind_and_stiffness.x;
    let bend_amp = frag_in.wind_and_stiffness.y;
    let prev_phase = u_impostor.wind_phase_and_crossfade.y + frag_in.wind_and_stiffness.z;
    let curr_phase = u_impostor.wind_phase_and_crossfade.x + frag_in.wind_and_stiffness.w;

    let rd_world = safe_normalize3(frag_in.world_entry - cam_pos);
    let ro_norm = (frag_in.world_entry - center) / radius;
    let h_entry = clamp(ro_norm.y * 0.5 + 0.5, 0.0, 1.0);
    let wind_entry_norm = eval_cantilever_wind_deflection(
        h_entry,
        wind_dir_xz,
        wind_strength,
        curr_phase,
        stiffness,
        bend_amp,
        radius,
    ) / radius;
    let ro_counter = ro_norm - wind_entry_norm;

    var hit = false;
    var hit_alpha = 0.0;
    var hit_local = ro_counter;
    var hit_uv0 = vec2<f32>(0.0, 0.0);
    var hit_uv1 = vec2<f32>(0.0, 0.0);
    var hit_uv2 = vec2<f32>(0.0, 0.0);
    var prev_t = 0.0;
    var prev_gap = 0.0;
    var has_prev = false;

    for (var step_i: u32 = 0u; step_i < 8u; step_i = step_i + 1u) {
        let t_ray = f32(step_i) / 7.0;
        let p_step = ro_counter + rd_world * (t_ray * depth_scale);
        let h_step = clamp(p_step.y * 0.5 + 0.5, 0.0, 1.0);
        let wind_step_norm = eval_cantilever_wind_deflection(
            h_step,
            wind_dir_xz,
            wind_strength,
            curr_phase,
            stiffness,
            bend_amp,
            radius,
        ) / radius;
        let p_undeformed = p_step - (wind_step_norm - wind_entry_norm);
        let local_uv = vec2<f32>(
            dot(p_undeformed, view_right),
            dot(p_undeformed, view_up),
        ) * 0.5 + vec2<f32>(0.5, 0.5);

        if (local_uv.x >= 0.0 && local_uv.x <= 1.0 && local_uv.y >= 0.0 && local_uv.y <= 1.0) {
            let uv0 = morton_tile_uv(c0, local_uv, grid_dim, frag_in.atlas_uv_offset_scale);
            let uv1 = morton_tile_uv(c1, local_uv, grid_dim, frag_in.atlas_uv_offset_scale);
            let uv2 = morton_tile_uv(c2, local_uv, grid_dim, frag_in.atlas_uv_offset_scale);

            let g0_0 = textureSampleLevel(slab_g0, atlas_sampler, uv0, atlas_layer, 0.0);
            let g0_1 = textureSampleLevel(slab_g0, atlas_sampler, uv1, atlas_layer, 0.0);
            let g0_2 = textureSampleLevel(slab_g0, atlas_sampler, uv2, atlas_layer, 0.0);

            let d0 = select(g0_0.r, g0_0.a, g0_depth_in_alpha);
            let d1 = select(g0_1.r, g0_1.a, g0_depth_in_alpha);
            let d2 = select(g0_2.r, g0_2.a, g0_depth_in_alpha);
            let a0 = select(g0_0.g, g0_0.r, g0_depth_in_alpha);
            let a1 = select(g0_1.g, g0_1.r, g0_depth_in_alpha);
            let a2 = select(g0_2.g, g0_2.r, g0_depth_in_alpha);

            let slab_depth = w0 * d0 + w1 * d1 + w2 * d2;
            let slab_alpha = w0 * a0 + w1 * a1 + w2 * a2;
            let gap = slab_depth - t_ray;

            if (slab_alpha >= alpha_cutoff && t_ray >= slab_depth) {
                var refined_t = t_ray;
                if (has_prev && abs(prev_gap - gap) > 1e-5) {
                    let frac = clamp(prev_gap / (prev_gap - gap), 0.0, 1.0);
                    refined_t = prev_t + (t_ray - prev_t) * frac;
                }
                let p_ref = ro_counter + rd_world * (refined_t * depth_scale);
                let h_ref = clamp(p_ref.y * 0.5 + 0.5, 0.0, 1.0);
                let wind_ref_norm = eval_cantilever_wind_deflection(
                    h_ref,
                    wind_dir_xz,
                    wind_strength,
                    curr_phase,
                    stiffness,
                    bend_amp,
                    radius,
                ) / radius;
                hit_local = p_ref - (wind_ref_norm - wind_entry_norm);
                let hit_local_uv = clamp(
                    vec2<f32>(dot(hit_local, view_right), dot(hit_local, view_up)) * 0.5 + vec2<f32>(0.5, 0.5),
                    vec2<f32>(0.0, 0.0),
                    vec2<f32>(1.0, 1.0),
                );
                hit_uv0 = morton_tile_uv(c0, hit_local_uv, grid_dim, frag_in.atlas_uv_offset_scale);
                hit_uv1 = morton_tile_uv(c1, hit_local_uv, grid_dim, frag_in.atlas_uv_offset_scale);
                hit_uv2 = morton_tile_uv(c2, hit_local_uv, grid_dim, frag_in.atlas_uv_offset_scale);
                hit_alpha = slab_alpha;
                hit = true;
                break;
            }

            prev_t = t_ray;
            prev_gap = gap;
            has_prev = true;
        }
    }

    if (!hit) {
        discard;
        return ImpostorFragmentOutput(vec4<f32>(0.0, 0.0, 0.0, 0.0), vec2<f32>(0.0, 0.0), 1.0);
    }

    let g1_sample = textureSampleLevel(slab_g1, atlas_sampler, hit_uv0, atlas_layer, 0.0) * w0
        + textureSampleLevel(slab_g1, atlas_sampler, hit_uv1, atlas_layer, 0.0) * w1
        + textureSampleLevel(slab_g1, atlas_sampler, hit_uv2, atlas_layer, 0.0) * w2;
    let g2_sample = textureSampleLevel(slab_g2, atlas_sampler, hit_uv0, atlas_layer, 0.0) * w0
        + textureSampleLevel(slab_g2, atlas_sampler, hit_uv1, atlas_layer, 0.0) * w1
        + textureSampleLevel(slab_g2, atlas_sampler, hit_uv2, atlas_layer, 0.0) * w2;
    let e0_sample = textureSampleLevel(slab_e0, atlas_sampler, hit_uv0, atlas_layer, 0.0) * w0
        + textureSampleLevel(slab_e0, atlas_sampler, hit_uv1, atlas_layer, 0.0) * w1
        + textureSampleLevel(slab_e0, atlas_sampler, hit_uv2, atlas_layer, 0.0) * w2;

    let world_normal = decode_oct16_unit(g1_sample.xy);
    let ao = clamp(g2_sample.x, 0.0, 1.0);
    let sun_vis = clamp(g2_sample.y, 0.0, 1.0);
    let phys = unpack_and_modulate_iovr(
        frag_in.packed_meta.y,
        frag_in.packed_meta.z,
        e0_sample.rgb,
        e0_sample.a,
    );

    let sun_dir = safe_normalize3(u_impostor.sun_dir_and_intensity.xyz);
    let ndotl = max(dot(world_normal, sun_dir), 0.0);
    let backlit = pow(max(dot(-rd_world, sun_dir), 0.0), 3.0) * phys.w;
    let direct_light = (ndotl * sun_vis + backlit) * u_impostor.sun_dir_and_intensity.w;
    let ambient_light = u_impostor.sky_ambient_and_flags.rgb * ao;
    let shaded_rgb = phys.rgb * (ambient_light + vec3<f32>(direct_light));

    let hit_h = clamp(hit_local.y * 0.5 + 0.5, 0.0, 1.0);
    let curr_disp_hit = eval_cantilever_wind_deflection(
        hit_h,
        wind_dir_xz,
        wind_strength,
        curr_phase,
        stiffness,
        bend_amp,
        radius,
    );
    let prev_disp_hit = eval_cantilever_wind_deflection(
        hit_h,
        wind_dir_xz,
        wind_strength,
        prev_phase,
        stiffness,
        bend_amp,
        radius,
    );
    let hit_world = center + hit_local * radius + curr_disp_hit;
    let prev_world = center + hit_local * radius + prev_disp_hit;

    let curr_clip = u_impostor.view_proj * vec4<f32>(hit_world, 1.0);
    let prev_clip = u_impostor.prev_view_proj * vec4<f32>(prev_world, 1.0);
    let curr_ndc = curr_clip.xy / max(curr_clip.w, 1e-6);
    let prev_ndc = prev_clip.xy / max(prev_clip.w, 1e-6);
    let motion_vec = prev_ndc - curr_ndc;
    let out_depth = clamp(curr_clip.z / max(curr_clip.w, 1e-6), 0.0, 1.0);

    let screen_uv = clamp(
        frag_in.clip_pos.xy * u_impostor.viewport_and_inv.zw,
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 1.0),
    );
    let scene_depth = textureSampleLevel(depth_before, depth_sampler, screen_uv, 0.0).r;
    let soft_range = max(u_impostor.depth_and_atlas_params.x, 1e-5);
    var soft_fade = 1.0;
    if (reverse_z) {
        if (scene_depth > 1e-6) {
            soft_fade = clamp((out_depth - scene_depth) / soft_range, 0.0, 1.0);
        }
    } else {
        if (scene_depth < (1.0 - 1e-6)) {
            soft_fade = clamp((scene_depth - out_depth) / soft_range, 0.0, 1.0);
        }
    }

    let final_alpha = clamp(hit_alpha * cover * soft_fade, 0.0, 1.0);
    if (final_alpha <= 0.001) {
        discard;
        return ImpostorFragmentOutput(vec4<f32>(0.0, 0.0, 0.0, 0.0), vec2<f32>(0.0, 0.0), 1.0);
    }

    return ImpostorFragmentOutput(vec4<f32>(shaded_rgb, final_alpha), motion_vec, out_depth);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_vp() -> [[f32; 4]; 4] {
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }

    fn perspective_vp() -> [[f32; 4]; 4] {
        const NEAR: f32 = 0.1;
        const FAR: f32 = 100.0;
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, FAR / (NEAR - FAR), -1.0],
            [0.0, 0.0, NEAR * FAR / (NEAR - FAR), 0.0],
        ]
    }

    #[test]
    fn wgsl_band2_and_band1_validate_and_compile_to_webgl2_es300() {
        for (name, src, max_units) in [
            (
                "IMPOSTOR_PARALLAX_BAND2_WGSL",
                IMPOSTOR_PARALLAX_BAND2_WGSL,
                12usize,
            ),
            ("BAND1_FOLIAGE_CARD_WGSL", BAND1_FOLIAGE_CARD_WGSL, 12usize),
        ] {
            let module = prism::front::wgsl::parse_str(src)
                .unwrap_or_else(|e| panic!("{name} failed WGSL parse: {e}"));
            let mut validator = prism::valid::Validator::new(
                prism::valid::ValidationFlags::all(),
                prism::valid::Capabilities::all(),
            );
            validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name} failed prism validation: {e}"));

            let compiled = crate::prism_webgl2::compile_all_entry_points(src)
                .unwrap_or_else(|e| panic!("{name} failed WebGL2 GLSL ES 300 compile: {e:?}"));
            assert_eq!(
                compiled.len(),
                2,
                "{name} should compile vertex and fragment stages"
            );
            for glsl in &compiled {
                assert!(
                    glsl.source.contains("#version 300 es"),
                    "{name} GLSL missing #version 300 es"
                );
                assert!(
                    !glsl.source.contains("layout(std430"),
                    "{name} emitted unsupported std430 SSBO block"
                );
                let sanitized =
                    crate::prism_webgl2::sanitize(&module, &glsl.entry_point, glsl.stage)
                        .unwrap_or_else(|e| panic!("{name} sanitization failed: {e}"));
                assert!(
                    sanitized.combined_texture_units <= max_units,
                    "{name} combined texture units {} > {max_units}",
                    sanitized.combined_texture_units
                );
            }
        }

        let foliage_module = prism::front::wgsl::parse_str(crate::shaders::FOLIAGE_LOD_WGSL)
            .expect("FOLIAGE_LOD_WGSL must parse");
        prism::valid::Validator::new(
            prism::valid::ValidationFlags::all(),
            prism::valid::Capabilities::all(),
        )
        .validate(&foliage_module)
        .expect("FOLIAGE_LOD_WGSL must validate");
    }

    #[test]
    fn wgsl_impostor_uniform_and_instance_layouts_match_rust() {
        let module = prism::front::wgsl::parse_str(IMPOSTOR_PARALLAX_BAND2_WGSL).unwrap();
        let mut layouter = prism::proc::Layouter::default();
        layouter.update(module.to_ctx()).unwrap();

        let (u_handle, u_ty) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("ImpostorParallaxUniforms"))
            .unwrap();
        assert_eq!(layouter[u_handle].size, 256);
        assert_eq!(std::mem::size_of::<ImpostorParallaxUniforms>(), 256);
        let prism::TypeInner::Struct { members, .. } = &u_ty.inner else {
            panic!("expected struct");
        };
        assert_eq!(
            members[0].offset as usize,
            std::mem::offset_of!(ImpostorParallaxUniforms, view_proj)
        );
        assert_eq!(
            members[9].offset as usize,
            std::mem::offset_of!(ImpostorParallaxUniforms, sky_ambient_and_flags)
        );

        let (i_handle, i_ty) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("ImpostorInstanceGpu"))
            .unwrap();
        assert_eq!(layouter[i_handle].size, 64);
        assert_eq!(std::mem::size_of::<ImpostorInstanceGpu>(), 64);
        let prism::TypeInner::Struct { members: im, .. } = &i_ty.inner else {
            panic!("expected struct");
        };
        assert_eq!(
            im[0].offset as usize,
            std::mem::offset_of!(ImpostorInstanceGpu, center_and_radius)
        );
        assert_eq!(
            im[3].offset as usize,
            std::mem::offset_of!(ImpostorInstanceGpu, packed_meta)
        );
    }

    #[test]
    fn unpack_physiological_iovr_drought_autumn_and_fire_char() {
        let base_green = [0.10, 0.28, 0.07];
        let base_trans = 0.35;

        let neutral = PhysiologicalShaderOverride::neutral();
        let [n_lo, n_hi] = pack_physiological_iovr_words(&neutral);
        let unpacked_neutral = unpack_physiological_iovr_words(n_lo, n_hi);
        let (n_rgb, n_trans) =
            modulate_foliage_albedo_transmittance(base_green, base_trans, &unpacked_neutral);
        for c in 0..3 {
            assert!((n_rgb[c] - base_green[c]).abs() < 1e-4);
        }
        assert!((n_trans - base_trans).abs() < 1e-4);

        // Drought yellowing: low chlorophyll + low water + high carotenoid + warm leaf
        let drought_lo = 35u32 | (25u32 << 8) | (220u32 << 16) | (0u32 << 24);
        let drought_hi = ((-5i8 as u8) as u32)
            | (0u32 << 8)
            | (128u32 << 16)
            | (u32::from(IOVR_FLAG_ACTIVE) << 24);
        let drought = unpack_physiological_iovr_words(drought_lo, drought_hi);
        assert!((drought.temp_offset_c + 5.0).abs() < 1e-5);
        assert_eq!(drought.flags, IOVR_FLAG_ACTIVE);
        let (d_rgb, d_trans) =
            modulate_foliage_albedo_transmittance(base_green, base_trans, &drought);
        assert!(
            d_rgb[0] > base_green[0] * 2.0,
            "drought must raise red channel: {d_rgb:?}"
        );
        assert!(
            d_rgb[0] > d_rgb[1] && d_rgb[1] > d_rgb[2],
            "drought must yellow: {d_rgb:?}"
        );
        assert!(d_trans > base_trans);

        // Autumn senescence: high anthocyanin
        let autumn_lo = 45u32 | (140u32 << 8) | (80u32 << 16) | (235u32 << 24);
        let autumn = unpack_physiological_iovr_words(autumn_lo, 0);
        let (a_rgb, a_trans) =
            modulate_foliage_albedo_transmittance(base_green, base_trans, &autumn);
        assert!(
            a_rgb[0] > a_rgb[1] * 1.5,
            "autumn must redden foliage: {a_rgb:?}"
        );
        assert!(a_trans < base_trans);

        // Fire char: high char_u8 darkens albedo and collapses transmittance
        let char_lo = 10u32 | (5u32 << 8) | (0u32 << 16) | (0u32 << 24);
        let char_hi = (65i8 as u8 as u32) | (245u32 << 8);
        let scorch = unpack_physiological_iovr_words(char_lo, char_hi);
        let (s_rgb, s_trans) =
            modulate_foliage_albedo_transmittance(base_green, base_trans, &scorch);
        let s_luma = s_rgb[0] * 0.2126 + s_rgb[1] * 0.7152 + s_rgb[2] * 0.0722;
        assert!(s_luma < 0.04, "fire char must darken albedo, luma={s_luma}");
        assert!(
            s_trans < base_trans * 0.15,
            "fire char must collapse transmittance, s_trans={s_trans}"
        );
    }

    #[test]
    fn band1_cover_compensation_and_dual_band_crossfade_complementary() {
        assert!((compensate_cover_alpha(0.35, 2.0) - 0.70).abs() < 1e-6);
        assert!((compensate_cover_alpha(0.60, 4.0) - 1.00).abs() < 1e-6);

        for y in 0..8 {
            for x in 0..8 {
                let px = [x as f32 + 0.5, y as f32 + 0.5];
                let n = ign_noise_2d(px, x + y * 3);
                assert!((0.0..1.0).contains(&n));

                let pre = evaluate_band_crossfade_dither(100.0, 120.0, 150.0, px, 1);
                assert!(pre.keep_band1 && !pre.keep_band2);

                let post = evaluate_band_crossfade_dither(160.0, 120.0, 150.0, px, 1);
                assert!(!post.keep_band1 && post.keep_band2);

                let mid = evaluate_band_crossfade_dither(135.0, 120.0, 150.0, px, 7);
                assert_ne!(
                    mid.keep_band1, mid.keep_band2,
                    "Band 1 and Band 2 dissolve must partition pixels without overlap or holes"
                );
            }
        }
    }

    #[test]
    fn hemi_octahedral_weights_partition_of_unity_and_morton_roundtrip() {
        for grid_dim in [8u32, 12u32, 16u32] {
            for az_idx in 0..12 {
                let az = (az_idx as f32) * 0.523_598_8;
                for el_idx in 0..6 {
                    let el = 0.05 + (el_idx as f32) * 0.28;
                    let dir = [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()];
                    let blend = sample_hemi_octahedral_blend(dir, grid_dim);
                    let sum = blend.weights[0] + blend.weights[1] + blend.weights[2];
                    assert!(
                        blend.weights.iter().all(|&w| w >= -1e-6 && w <= 1.0 + 1e-6),
                        "negative or out-of-range weight: {:?}",
                        blend.weights
                    );
                    assert!((sum - 1.0).abs() < 1e-5, "weights sum={sum} != 1.0");
                }
            }
        }

        for y in 0..16u32 {
            for x in 0..16u32 {
                let code = morton_encode_2d(x, y);
                assert!(code < 256);
                assert_eq!(morton_decode_2d(code), [x, y]);
                let uv = morton_tile_uv([x, y], [0.5, 0.5], 16, [0.25, 0.5, 0.5, 0.25]);
                assert!((0.25..=0.75).contains(&uv[0]));
                assert!((0.50..=0.75).contains(&uv[1]));
            }
        }
    }

    #[test]
    fn parallax_raymarch_depth_hit_closer_on_crown_front_vs_periphery() {
        let vp = perspective_vp();
        let crown_center = [0.0, 2.0, -30.0];
        let camera_pos = [0.0, 2.0, 0.0];
        let radius = 3.0;

        // Convex crown slab: front center (r=0) has depth=0.05, periphery (r->1) curves deeper to depth=0.95.
        let sample_convex_crown = |uv: [f32; 2]| -> [f32; 4] {
            let dx = (uv[0] - 0.5) * 2.0;
            let dy = (uv[1] - 0.5) * 2.0;
            let r2 = dx * dx + dy * dy;
            if r2 > 0.96 {
                return [1.0, 0.0, 0.0, 1.0];
            }
            let z_sphere = (1.0 - r2).max(0.0).sqrt();
            let depth = (1.0 - z_sphere).clamp(0.02, 0.98);
            [depth, 1.0, 0.6, 1.0]
        };

        let hit_front = raymarch_impostor_g0_parallax(
            [0.0, 2.0, -27.0],
            camera_pos,
            crown_center,
            radius,
            &vp,
            [1.0, 0.0],
            0.0,
            0.0,
            1.0,
            0.25,
            2.0,
            0.15,
            1.0,
            0.02,
            false,
            false,
            sample_convex_crown,
        )
        .expect("crown front center must hit");

        let hit_mid = raymarch_impostor_g0_parallax(
            [1.3, 2.0, -27.0],
            camera_pos,
            crown_center,
            radius,
            &vp,
            [1.0, 0.0],
            0.0,
            0.0,
            1.0,
            0.25,
            2.0,
            0.15,
            1.0,
            0.02,
            false,
            false,
            sample_convex_crown,
        )
        .expect("crown mid radius must hit");

        let hit_periphery = raymarch_impostor_g0_parallax(
            [2.4, 2.0, -27.0],
            camera_pos,
            crown_center,
            radius,
            &vp,
            [1.0, 0.0],
            0.0,
            0.0,
            1.0,
            0.25,
            2.0,
            0.15,
            1.0,
            0.02,
            false,
            false,
            sample_convex_crown,
        )
        .expect("crown periphery must hit");

        assert!(
            hit_front.hit_t < hit_mid.hit_t && hit_mid.hit_t < hit_periphery.hit_t,
            "parallax hit_t must increase from crown front ({}) -> mid ({}) -> periphery ({})",
            hit_front.hit_t,
            hit_mid.hit_t,
            hit_periphery.hit_t
        );
        assert!(
            hit_front.frag_depth < hit_mid.frag_depth
                && hit_mid.frag_depth < hit_periphery.frag_depth,
            "standard-Z frag_depth must be monotonically closer on front vs periphery"
        );
        assert!(
            (0.0..=1.0).contains(&hit_front.frag_depth)
                && (0.0..=1.0).contains(&hit_periphery.frag_depth)
        );
    }

    #[test]
    fn analytical_wind_motion_vector_nonzero_on_stationary_camera_gust() {
        let vp = identity_vp();
        let crown_center = [0.0, 0.0, 0.0];
        let hit_local = [0.1, 0.8, 0.0];

        let mv_still = compute_analytical_impostor_motion_vector(
            hit_local,
            crown_center,
            2.0,
            &vp,
            &vp,
            [1.0, 0.0],
            1.5,
            0.8,
            0.8,
            1.0,
            0.25,
        );
        assert!(mv_still[0].abs() < 1e-6 && mv_still[1].abs() < 1e-6);

        let mv_gust = compute_analytical_impostor_motion_vector(
            hit_local,
            crown_center,
            2.0,
            &vp,
            &vp,
            [1.0, 0.0],
            1.5,
            1.1,
            0.2,
            1.0,
            0.25,
        );
        assert!(
            mv_gust[0].abs() > 1e-3,
            "stationary camera with changing wind phase must emit non-zero X motion vector, got {mv_gust:?}"
        );
    }
}
