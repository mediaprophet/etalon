//! Cold resident allocation and allocation-free visual playback lifecycle.

use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlayerError {
    InvalidInput,
    BudgetExceeded,
    UnknownClip,
    Kernel(SkeletalError),
    Tangents,
}

impl From<SkeletalError> for PlayerError {
    fn from(e: SkeletalError) -> Self {
        Self::Kernel(e)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlaybackReceipt {
    pub clip_id: u64,
    pub time: f64,
    pub vertices: usize,
    pub joints: usize,
    pub reduced_motion: bool,
}

/// Metadata record describing an animation clip span in caller-owned track/key tables.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipRecord {
    pub id: u64,
    pub duration: f64,
    pub first_track: u32,
    pub track_count: u32,
    pub looping: bool,
}

/// Build a runtime [`Clip`] view after loading the section into caller-owned arrays.
pub fn clip_view<'a>(record: ClipRecord, tracks: &'a [Track], keys: &'a [Key]) -> Option<Clip<'a>> {
    let end = (record.first_track as usize).checked_add(record.track_count as usize)?;
    Some(Clip {
        duration: record.duration,
        looping: record.looping,
        tracks: tracks.get(record.first_track as usize..end)?,
        keys,
    })
}

/// Validated element counts and encoded payload size for skeletal admission budgeting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SkeletalCounts {
    pub joints: usize,
    pub vertices: usize,
    pub clips: usize,
    pub tracks: usize,
    pub keys: usize,
    pub encoded_bytes: Option<usize>,
}

/// Zero-copy section source abstraction so [`SkeletalPlayer`] can be constructed from
/// `.10d` `SkeletalSection` payloads or direct in-memory slice descriptors without
/// introducing reverse crate dependencies.
pub trait SkeletalSectionSource {
    /// Returns the element counts and encoded byte size for budget admission.
    fn section_counts(&self) -> SkeletalCounts;

    /// Copies the validated rig, skin weights, clips, tracks, and keys into caller-owned slices.
    fn decode_section_into(
        &self,
        joints: &mut [Joint],
        joint_ids: &mut [u64],
        skin: &mut [SkinWeight],
        clips: &mut [ClipRecord],
        tracks: &mut [Track],
        keys: &mut [Key],
    ) -> Result<(), PlayerError>;
}

/// Direct borrowed rig descriptor implementing [`SkeletalSectionSource`].
#[derive(Debug, Clone, Copy)]
pub struct SkeletalRigDescriptor<'a> {
    pub joints: &'a [Joint],
    pub joint_ids: &'a [u64],
    pub skin: &'a [SkinWeight],
    pub clips: &'a [ClipRecord],
    pub tracks: &'a [Track],
    pub keys: &'a [Key],
}

impl SkeletalSectionSource for SkeletalRigDescriptor<'_> {
    fn section_counts(&self) -> SkeletalCounts {
        let valid_counts = !self.joints.is_empty()
            && self.joints.len() <= MAX_JOINTS
            && self.joint_ids.len() == self.joints.len()
            && !self.skin.is_empty()
            && self.skin.len() <= MAX_VERTICES
            && !self.clips.is_empty()
            && self.clips.len() <= 32
            && !self.tracks.is_empty()
            && self.tracks.len() <= 4096
            && !self.keys.is_empty()
            && self.keys.len() <= MAX_KEYS;
        let encoded_bytes = valid_counts.then_some(
            32 + self.joints.len() * 144
                + self.clips.len() * 32
                + self.tracks.len() * 8
                + self.keys.len() * 72
                + self.skin.len() * 24,
        );
        SkeletalCounts {
            joints: self.joints.len(),
            vertices: self.skin.len(),
            clips: self.clips.len(),
            tracks: self.tracks.len(),
            keys: self.keys.len(),
            encoded_bytes,
        }
    }

    fn decode_section_into(
        &self,
        joints: &mut [Joint],
        joint_ids: &mut [u64],
        skin: &mut [SkinWeight],
        clips: &mut [ClipRecord],
        tracks: &mut [Track],
        keys: &mut [Key],
    ) -> Result<(), PlayerError> {
        if joints.len() < self.joints.len()
            || joint_ids.len() < self.joint_ids.len()
            || self.joint_ids.len() != self.joints.len()
            || skin.len() < self.skin.len()
            || clips.len() < self.clips.len()
            || tracks.len() < self.tracks.len()
            || keys.len() < self.keys.len()
        {
            return Err(PlayerError::InvalidInput);
        }
        validate_joints(self.joints).map_err(|_| PlayerError::InvalidInput)?;
        joints[..self.joints.len()].copy_from_slice(self.joints);
        joint_ids[..self.joint_ids.len()].copy_from_slice(self.joint_ids);
        skin[..self.skin.len()].copy_from_slice(self.skin);
        clips[..self.clips.len()].copy_from_slice(self.clips);
        tracks[..self.tracks.len()].copy_from_slice(self.tracks);
        keys[..self.keys.len()].copy_from_slice(self.keys);
        Ok(())
    }
}

/// Neutral body-fit specification applied in bind/CCF space before orbit-frame normalisation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyFitSpec {
    pub stature_scale: f32,
    pub torso_scale_y: f32,
    pub leg_scale_y: f32,
    pub arm_span_scale_x: f32,
    pub shoulder_scale_x: f32,
    pub chest_radial: f32,
    pub waist_radial: f32,
    pub hip_radial: f32,
    pub pregnancy_abdomen: f32,
    pub pelvis_y_norm: f32,
    pub waist_y_norm: f32,
    pub chest_y_norm: f32,
    pub shoulder_y_norm: f32,
    pub hidden_keys_count: usize,
    pub hidden_keys_bytes: usize,
    pub identity: bool,
}

impl Default for BodyFitSpec {
    fn default() -> Self {
        Self {
            stature_scale: 1.0,
            torso_scale_y: 1.0,
            leg_scale_y: 1.0,
            arm_span_scale_x: 1.0,
            shoulder_scale_x: 1.0,
            chest_radial: 1.0,
            waist_radial: 1.0,
            hip_radial: 1.0,
            pregnancy_abdomen: 0.0,
            pelvis_y_norm: 0.42,
            waist_y_norm: 0.52,
            chest_y_norm: 0.68,
            shoulder_y_norm: 0.78,
            hidden_keys_count: 0,
            hidden_keys_bytes: 0,
            identity: true,
        }
    }
}

impl BodyFitSpec {
    /// Transforms a single point by the anatomical fit inside `[gmin, gmax]`.
    pub fn transform_point(&self, p: [f32; 3], gmin: [f32; 3], gmax: [f32; 3]) -> [f32; 3] {
        let span_y = (gmax[1] - gmin[1]).max(1e-6);
        let mid_x = (gmin[0] + gmax[0]) * 0.5;
        let mid_z = (gmin[2] + gmax[2]) * 0.5;
        let y_norm = ((p[1] - gmin[1]) / span_y).clamp(0.0, 1.0);

        let mut x = p[0] - mid_x;
        let mut y = p[1];
        let mut z = p[2] - mid_z;

        let y_seg = if y_norm < self.pelvis_y_norm {
            self.leg_scale_y
        } else {
            self.torso_scale_y
        };
        y = gmin[1] + (y - gmin[1]) * y_seg;

        let radial = if y_norm < self.pelvis_y_norm {
            lerp(
                1.0,
                self.hip_radial,
                smoothstep(0.20, self.pelvis_y_norm, y_norm),
            )
        } else if y_norm < self.waist_y_norm {
            lerp(
                self.hip_radial,
                self.waist_radial,
                smoothstep(self.pelvis_y_norm, self.waist_y_norm, y_norm),
            )
        } else if y_norm < self.chest_y_norm {
            lerp(
                self.waist_radial,
                self.chest_radial,
                smoothstep(self.waist_y_norm, self.chest_y_norm, y_norm),
            )
        } else {
            lerp(
                self.chest_radial,
                self.shoulder_scale_x,
                smoothstep(self.chest_y_norm, self.shoulder_y_norm, y_norm),
            )
        };
        x *= radial * self.arm_span_scale_x;
        z *= radial;

        if self.pregnancy_abdomen > 0.0 {
            let band = bump(y_norm, 0.48, 0.10);
            z += self.pregnancy_abdomen * band * span_y * 0.18;
            x *= 1.0 + self.pregnancy_abdomen * band * 0.12;
        }

        [
            mid_x + x * self.stature_scale,
            gmin[1] + (y - gmin[1]) * self.stature_scale,
            mid_z + z * self.stature_scale,
        ]
    }

    /// Applies the fit deformation in place to `positions`.
    pub fn apply_in_place(&self, positions: &mut [[f32; 3]], gmin: [f32; 3], gmax: [f32; 3]) {
        if self.identity {
            return;
        }
        for p in positions.iter_mut() {
            *p = self.transform_point(*p, gmin, gmax);
        }
    }
}

/// Conversion trait allowing host body-fit descriptors (e.g. `AnatomyBodyFit`) to configure
/// [`SkeletalPlayer::set_body_fit`] without reverse crate dependencies.
pub trait BodyFitSource {
    /// Extracts the neutral numeric fit parameters and hidden-key budget metadata.
    fn to_body_fit_spec(&self) -> BodyFitSpec;
}

impl BodyFitSource for BodyFitSpec {
    fn to_body_fit_spec(&self) -> BodyFitSpec {
        *self
    }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn bump(x: f32, center: f32, width: f32) -> f32 {
    let t = ((x - center) / width).abs();
    if t >= 1.0 {
        0.0
    } else {
        1.0 - t * t
    }
}

/// Buffers are allocated once on validated scene admission, never on advance.
/// Geometry stays in the authored bind frame; output can receive a uniform
/// orbit transform without altering the rig or losing attachment alignment.
pub struct SkeletalPlayer {
    joints: Vec<Joint>,
    joint_ids: Vec<u64>,
    skin: Vec<SkinWeight>,
    clips: Vec<ClipRecord>,
    tracks: Vec<Track>,
    keys: Vec<Key>,
    bind_positions: Vec<[f32; 3]>,
    bind_normals: Vec<[f32; 3]>,
    bind_tangents: Vec<[f32; 4]>,
    uv: Vec<[f32; 2]>,
    indices: Vec<u32>,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    tangents: Vec<[f32; 4]>,
    local: Vec<Motor>,
    previous: Vec<Motor>,
    globals: Vec<Motor>,
    palette: Vec<Motor>,
    prev_skin_motors: Vec<Motor>,
    gpu_palette: Vec<super::gpu_skin::GpuJointMotorPair>,
    joint_deltas: Vec<Motor>,
    controlled_local: Vec<Motor>,
    clip: usize,
    time: f64,
    transition: f64,
    transition_duration: f64,
    root: Motor,
    origin: [f32; 3],
    scale: f32,
    allocated_bytes: usize,
    body_fit: Option<(BodyFitSpec, [f32; 3], [f32; 3])>,
    fit_bytes: usize,
    bind_conservative_bounds: ([f32; 3], [f32; 3]),
}

impl SkeletalPlayer {
    /// Builds a player from a skeletal section + mesh attributes with the default 42 MiB resident budget; validates vertex/index/normal inputs and fails closed (`InvalidInput`/`BudgetExceeded`).
    pub fn from_section<S: SkeletalSectionSource + ?Sized>(
        section: &S,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        uv: &[[f32; 2]],
        indices: &[u32],
    ) -> Result<Self, PlayerError> {
        Self::from_section_with_budget(section, positions, normals, uv, indices, 42 * 1024 * 1024)
    }

    /// As `from_section` with an explicit caller byte budget — the admission pass counts borrowed inputs plus encoded section size and refuses before allocating beyond either bound.
    pub fn from_section_with_budget<S: SkeletalSectionSource + ?Sized>(
        section: &S,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        uv: &[[f32; 2]],
        indices: &[u32],
        resident_budget: usize,
    ) -> Result<Self, PlayerError> {
        let c = section.section_counts();
        let n = c.vertices;
        if positions.len() != n
            || normals.len() != n
            || uv.len() != n
            || indices.is_empty()
            || indices.len() % 3 != 0
            || indices.len() > MAX_VERTICES * 6
            || indices.iter().any(|i| *i as usize >= n)
            || positions
                .iter()
                .flatten()
                .chain(normals.iter().flatten())
                .chain(uv.iter().flatten())
                .any(|v| !v.is_finite() || v.abs() > 1e8)
            || normals
                .iter()
                .any(|v| v.iter().map(|x| x * x).sum::<f32>() < 1e-12)
        {
            return Err(PlayerError::InvalidInput);
        }
        let allocated_bytes = std::mem::size_of::<Self>()
            + n * 112
            + indices.len() * 4
            + c.joints * (std::mem::size_of::<Joint>() + 8 + 8 * 64)
            + c.clips * std::mem::size_of::<ClipRecord>()
            + c.tracks * std::mem::size_of::<Track>()
            + c.keys * std::mem::size_of::<Key>();
        // Include borrowed authoring inputs and the encoded section during the
        // admission pass; refuse before allocating beyond the execution budget.
        if allocated_bytes > resident_budget
            || allocated_bytes + n * 32 + indices.len() * 4 + c.encoded_bytes.unwrap_or(usize::MAX)
                > 42 * 1024 * 1024
        {
            return Err(PlayerError::BudgetExceeded);
        }
        let mut bind_tangents = vec![[0.0; 4]; n];
        {
            let mut init_tangent_scratch = vec![[0.0; 6]; n];
            crate::surface_frames::tangent::tangents_from_uvs_into(
                positions,
                uv,
                normals,
                indices,
                &mut bind_tangents,
                &mut init_tangent_scratch,
            )
            .map_err(|_| PlayerError::Tangents)?;
        }
        let identity = Motor::identity();
        let mut result = Self {
            joints: vec![
                Joint {
                    parent: None,
                    rest_local: identity,
                    inverse_bind: identity
                };
                c.joints
            ],
            joint_ids: vec![0; c.joints],
            skin: vec![
                SkinWeight {
                    joints: [0; 4],
                    weights: [1.0, 0.0, 0.0, 0.0]
                };
                n
            ],
            clips: vec![
                ClipRecord {
                    id: 0,
                    duration: 1.0,
                    first_track: 0,
                    track_count: 0,
                    looping: false
                };
                c.clips
            ],
            tracks: vec![
                Track {
                    joint: 0,
                    first_key: 0,
                    key_count: 0
                };
                c.tracks
            ],
            keys: vec![
                Key {
                    time: 0.0,
                    local: identity
                };
                c.keys
            ],
            bind_positions: positions.to_vec(),
            bind_normals: normals.to_vec(),
            bind_tangents,
            uv: uv.to_vec(),
            indices: indices.to_vec(),
            positions: vec![[0.0; 3]; n],
            normals: vec![[0.0; 3]; n],
            tangents: vec![[0.0; 4]; n],
            local: vec![identity; c.joints],
            previous: vec![identity; c.joints],
            globals: vec![identity; c.joints],
            palette: vec![identity; c.joints],
            prev_skin_motors: vec![identity; c.joints],
            gpu_palette: vec![super::gpu_skin::GpuJointMotorPair::identity(); c.joints],
            joint_deltas: vec![identity; c.joints],
            controlled_local: vec![identity; c.joints],
            clip: 0,
            time: 0.0,
            transition: 0.0,
            transition_duration: 0.0,
            root: identity,
            origin: [0.0; 3],
            scale: 1.0,
            allocated_bytes,
            body_fit: None,
            fit_bytes: 0,
            bind_conservative_bounds: ([0.0; 3], [0.0; 3]),
        };
        section.decode_section_into(
            &mut result.joints,
            &mut result.joint_ids,
            &mut result.skin,
            &mut result.clips,
            &mut result.tracks,
            &mut result.keys,
        )?;
        result.bind_conservative_bounds = compute_bind_conservative_bounds(
            &result.bind_positions,
            &result.skin,
            &result.joints,
            &result.tracks,
            &result.keys,
        );
        result.advance(0.0, false)?;
        Ok(result)
    }

    /// Estimated resident bytes for joints, clips, tracks, keys, fit data — tracked against the 42 MiB budget.
    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }
    /// Vertex positions slice.
    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }
    /// Vertex normals slice.
    pub fn normals(&self) -> &[[f32; 3]] {
        &self.normals
    }

    /// Returns the original positions and normals in authored bind space.
    pub fn bind_geometry(&self) -> (&[[f32; 3]], &[[f32; 3]]) {
        (&self.bind_positions, &self.bind_normals)
    }

    /// Precomputed bind-space vertex tangents (`xyz` unit tangent + `w` handedness).
    pub fn bind_tangents(&self) -> &[[f32; 4]] {
        &self.bind_tangents
    }

    /// Authored UV0 coordinates retained from admission.
    pub fn bind_uvs(&self) -> &[[f32; 2]] {
        &self.uv
    }

    /// Fast conservative `(min, max)` local AABB derived once from bind vertices and joint reach.
    pub fn conservative_local_bounds(&self) -> ([f32; 3], [f32; 3]) {
        let (bmin, bmax) = self.bind_conservative_bounds;
        let corners = [
            [bmin[0], bmin[1], bmin[2]],
            [bmax[0], bmin[1], bmin[2]],
            [bmin[0], bmax[1], bmin[2]],
            [bmax[0], bmax[1], bmin[2]],
            [bmin[0], bmin[1], bmax[2]],
            [bmax[0], bmin[1], bmax[2]],
            [bmin[0], bmax[1], bmax[2]],
            [bmax[0], bmax[1], bmax[2]],
        ];
        let mut rmin = [f32::INFINITY; 3];
        let mut rmax = [f32::NEG_INFINITY; 3];
        for corner in corners {
            let rp = self.root.transform_point(corner.map(f64::from));
            for axis in 0..3 {
                let v = rp[axis] as f32;
                rmin[axis] = rmin[axis].min(v);
                rmax[axis] = rmax[axis].max(v);
            }
        }
        if let Some((fit, fmin, fmax)) = &self.body_fit {
            if !fit.identity {
                let span_y = (fmax[1] - fmin[1]).max(1e-6);
                let mid_x = (fmin[0] + fmax[0]) * 0.5;
                let mid_z = (fmin[2] + fmax[2]) * 0.5;
                let radials = [
                    1.0_f32,
                    fit.hip_radial,
                    fit.waist_radial,
                    fit.chest_radial,
                    fit.shoulder_scale_x,
                ];
                let r_lo = radials.iter().copied().fold(f32::INFINITY, f32::min);
                let r_hi = radials.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let abd = fit.pregnancy_abdomen.max(0.0);
                let sx_a = r_lo * fit.arm_span_scale_x * fit.stature_scale;
                let sx_b = r_hi * fit.arm_span_scale_x * (1.0 + abd * 0.12) * fit.stature_scale;
                let mut xmin = f32::INFINITY;
                let mut xmax = f32::NEG_INFINITY;
                for dx in [rmin[0] - mid_x, rmax[0] - mid_x] {
                    for s in [sx_a, sx_b, r_hi * fit.arm_span_scale_x * fit.stature_scale] {
                        let v = mid_x + dx * s;
                        xmin = xmin.min(v);
                        xmax = xmax.max(v);
                    }
                }
                let sz_a = r_lo * fit.stature_scale;
                let sz_b = r_hi * fit.stature_scale;
                let z_bulge = abd * span_y * 0.18 * fit.stature_scale;
                let mut zmin = f32::INFINITY;
                let mut zmax = f32::NEG_INFINITY;
                for dz in [rmin[2] - mid_z, rmax[2] - mid_z] {
                    for s in [sz_a, sz_b] {
                        for b in [0.0_f32, z_bulge] {
                            let v = mid_z + dz * s + b;
                            zmin = zmin.min(v);
                            zmax = zmax.max(v);
                        }
                    }
                }
                let mut ymin = f32::INFINITY;
                let mut ymax = f32::NEG_INFINITY;
                for dy in [rmin[1] - fmin[1], rmax[1] - fmin[1]] {
                    for seg in [fit.leg_scale_y, fit.torso_scale_y] {
                        let v = fmin[1] + dy * seg * fit.stature_scale;
                        ymin = ymin.min(v);
                        ymax = ymax.max(v);
                    }
                }
                rmin = [xmin, ymin, zmin];
                rmax = [xmax, ymax, zmax];
            }
        }
        let mut out_min = [0.0_f32; 3];
        let mut out_max = [0.0_f32; 3];
        for axis in 0..3 {
            let a = (rmin[axis] - self.origin[axis]) * self.scale;
            let b = (rmax[axis] - self.origin[axis]) * self.scale;
            out_min[axis] = a.min(b);
            out_max[axis] = a.max(b);
        }
        (out_min, out_max)
    }

    /// Vertex tangents slice.
    pub fn tangents(&self) -> &[[f32; 4]] {
        &self.tangents
    }
    /// `true` when a clip with `id` is registered.
    pub fn has_clip(&self, id: u64) -> bool {
        self.clips.iter().any(|c| c.id == id)
    }
    /// Applies a [`BodyFitSource`] inside `[min,max]` bounds; validates all scale fields are finite (≤100) and hidden-key payloads bounded (128 keys / 4 KiB); identity fit clears the override. Fails closed on `BudgetExceeded`.
    pub fn set_body_fit<F: BodyFitSource + ?Sized>(
        &mut self,
        fit: &F,
        min: [f32; 3],
        max: [f32; 3],
    ) -> Result<(), PlayerError> {
        let spec = fit.to_body_fit_spec();
        if min.iter().chain(max.iter()).any(|v| !v.is_finite())
            || (0..3).any(|a| min[a] > max[a])
            || spec.hidden_keys_count > 128
            || spec.hidden_keys_bytes > 4096
            || [
                spec.stature_scale,
                spec.torso_scale_y,
                spec.leg_scale_y,
                spec.arm_span_scale_x,
                spec.shoulder_scale_x,
                spec.chest_radial,
                spec.waist_radial,
                spec.hip_radial,
                spec.pregnancy_abdomen,
                spec.pelvis_y_norm,
                spec.waist_y_norm,
                spec.chest_y_norm,
                spec.shoulder_y_norm,
            ]
            .iter()
            .any(|v| !v.is_finite() || v.abs() > 100.0)
        {
            return Err(PlayerError::InvalidInput);
        }
        let bytes = if spec.identity {
            0
        } else {
            spec.hidden_keys_count * std::mem::size_of::<String>() + spec.hidden_keys_bytes
        };
        let allocated = self.allocated_bytes - self.fit_bytes + bytes;
        if allocated > 42 * 1024 * 1024 {
            return Err(PlayerError::BudgetExceeded);
        }
        self.body_fit = if spec.identity {
            None
        } else {
            Some((spec, min, max))
        };
        self.allocated_bytes = allocated;
        self.fit_bytes = bytes;
        Ok(())
    }
    /// Sets world `origin`/`scale`; rejects non-finite or out-of-range values.
    pub fn set_output_frame(&mut self, origin: [f32; 3], scale: f32) -> Result<(), PlayerError> {
        if origin.iter().any(|v| !v.is_finite() || v.abs() > 1e8)
            || !scale.is_finite()
            || scale <= 0.0
            || scale > 1e8
        {
            return Err(PlayerError::InvalidInput);
        }
        self.origin = origin;
        self.scale = scale;
        Ok(())
    }
    /// Sets the root `Motor` transform; `InvalidInput` on a non-unit/invalid motor.
    pub fn set_root(&mut self, root: Motor) -> Result<(), PlayerError> {
        if !valid_motor(&root) {
            return Err(PlayerError::InvalidInput);
        }
        self.root = root;
        Ok(())
    }
    /// `true` when `id` is a known joint.
    pub fn has_joint(&self, id: u64) -> bool {
        self.joint_ids.contains(&id)
    }
    /// Persistent local control delta, composed after the sampled clip pose.
    /// Wheels, steering and authored constraints use the same skinning path.
    pub fn set_joint_delta(&mut self, id: u64, delta: Motor) -> Result<(), PlayerError> {
        if !valid_motor(&delta) {
            return Err(PlayerError::InvalidInput);
        }
        let joint = self
            .joint_ids
            .iter()
            .position(|key| *key == id)
            .ok_or(PlayerError::InvalidInput)?;
        self.joint_deltas[joint] = delta;
        Ok(())
    }
    /// Switches to clip `id` with `fade_seconds` blend; no-op when already active (still validates fade range); delegates to `restart_clip` otherwise.
    pub fn select_clip(&mut self, id: u64, fade_seconds: f64) -> Result<(), PlayerError> {
        if self.clips[self.clip].id == id {
            if !fade_seconds.is_finite() || !(0.0..=10.0).contains(&fade_seconds) {
                return Err(PlayerError::InvalidInput);
            }
            return Ok(());
        }
        self.restart_clip(id, fade_seconds)
    }
    /// Restarts clip `id` at t=0, snapshotting current pose for the `fade_seconds` transition (≤10 s); `UnknownClip` when `id` is not registered.
    pub fn restart_clip(&mut self, id: u64, fade_seconds: f64) -> Result<(), PlayerError> {
        if !fade_seconds.is_finite() || !(0.0..=10.0).contains(&fade_seconds) {
            return Err(PlayerError::InvalidInput);
        }
        let clip = self
            .clips
            .iter()
            .position(|c| c.id == id)
            .ok_or(PlayerError::UnknownClip)?;
        self.previous.copy_from_slice(&self.local);
        self.clip = clip;
        self.time = 0.0;
        self.transition = 0.0;
        self.transition_duration = fade_seconds;
        Ok(())
    }
    /// Deterministic fixture/replay positioning, without a wall-clock source.
    pub fn seek(&mut self, time: f64) -> Result<(), PlayerError> {
        if !time.is_finite() || time.abs() > 1e12 {
            return Err(PlayerError::InvalidInput);
        }
        self.time = time;
        self.transition_duration = 0.0;
        Ok(())
    }
    /// Evaluates hierarchical joint `Motor`s and updates the GPU dual-quaternion
    /// skinning palette (`current` + `prev` for TAA motion vectors) with zero heap
    /// allocation and without executing the CPU per-vertex skinning loop.
    pub fn advance_pose_only(&mut self, dt_seconds: f64) -> Result<PlaybackReceipt, PlayerError> {
        self.advance_pose_only_with_mode(dt_seconds, false)
    }

    /// As [`Self::advance_pose_only`], with an explicit `reduced_motion` flag.
    pub fn advance_pose_only_with_mode(
        &mut self,
        dt_seconds: f64,
        reduced_motion: bool,
    ) -> Result<PlaybackReceipt, PlayerError> {
        self.advance_pose_only_with_policy(
            dt_seconds,
            reduced_motion,
            PoseTimePolicy::AuthoredLooping,
        )
    }
    /// Explicit closed-interval sampling avoids wrapping a requested final
    /// contact boundary to the first pose. Stored clip metadata is unchanged.
    pub fn advance_pose_only_with_policy(
        &mut self,
        dt_seconds: f64,
        reduced_motion: bool,
        policy: PoseTimePolicy,
    ) -> Result<PlaybackReceipt, PlayerError> {
        if !dt_seconds.is_finite() || !(0.0..=1.0).contains(&dt_seconds) {
            return Err(PlayerError::InvalidInput);
        }
        self.prev_skin_motors.copy_from_slice(&self.palette);
        self.time += dt_seconds;
        self.transition += dt_seconds;
        let clip = self.clips[self.clip];
        if clip.looping && policy == PoseTimePolicy::AuthoredLooping {
            self.time = self.time.rem_euclid(clip.duration);
        } else {
            self.time = self.time.clamp(0.0, clip.duration);
        }
        let blend = if reduced_motion || self.transition_duration == 0.0 {
            1.0
        } else {
            (self.transition / self.transition_duration).clamp(0.0, 1.0)
        };
        let previous = (blend < 1.0).then_some(self.previous.as_slice());
        let mut sampled_clip =
            clip_view(clip, &self.tracks, &self.keys).ok_or(PlayerError::InvalidInput)?;
        // This borrowed invocation view controls sampling only. The admitted
        // ClipRecord and its loop-compatible source remain untouched.
        if policy == PoseTimePolicy::ExactClipInterval {
            sampled_clip.looping = false;
        }
        sample_pose_into(
            &self.joints,
            sampled_clip,
            if reduced_motion { 0.0 } else { self.time },
            previous,
            blend,
            &mut self.local,
        )?;
        self.compose_controlled_palette()?;
        Ok(PlaybackReceipt {
            clip_id: clip.id,
            time: self.time,
            vertices: self.positions.len(),
            joints: self.joints.len(),
            reduced_motion,
        })
    }

    fn compose_controlled_palette(&mut self) -> Result<(), PlayerError> {
        for ((controlled, local), delta) in self
            .controlled_local
            .iter_mut()
            .zip(&self.local)
            .zip(&self.joint_deltas)
        {
            *controlled = local.mul(delta);
        }
        compose_palette_into(
            &self.joints,
            &self.controlled_local,
            self.root,
            &mut self.globals,
            &mut self.palette,
        )?;
        for ((gpu_slot, curr), prev) in self
            .gpu_palette
            .iter_mut()
            .zip(&self.palette)
            .zip(&self.prev_skin_motors)
        {
            *gpu_slot = super::gpu_skin::GpuJointMotorPair::from_motors(curr, prev);
        }
        Ok(())
    }

    /// Samples and deforms from immutable bind data, avoiding accumulated drift.
    /// Reduced motion selects the authored first pose and disables transitions.
    pub fn advance(
        &mut self,
        dt_seconds: f64,
        reduced_motion: bool,
    ) -> Result<PlaybackReceipt, PlayerError> {
        self.advance_with_policy(dt_seconds, reduced_motion, PoseTimePolicy::AuthoredLooping)
    }
    /// The same policy is used for pose evaluation and skinning. Hosts with a
    /// separate contact pass must select it consistently for both phases.
    pub fn advance_with_policy(
        &mut self,
        dt_seconds: f64,
        reduced_motion: bool,
        policy: PoseTimePolicy,
    ) -> Result<PlaybackReceipt, PlayerError> {
        let receipt = self.advance_pose_only_with_policy(dt_seconds, reduced_motion, policy)?;
        self.deform_bind_geometry(None)?;
        Ok(receipt)
    }

    /// Advance from caller-prepared bind-space geometry for this frame.
    /// Skin weights, UVs, topology and the stored bind geometry remain reusable.
    pub fn advance_with_bind_geometry(
        &mut self,
        dt_seconds: f64,
        reduced_motion: bool,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
    ) -> Result<PlaybackReceipt, PlayerError> {
        self.validate_bind_geometry(positions, normals)?;
        let receipt = self.advance_pose_only_with_mode(dt_seconds, reduced_motion)?;
        self.deform_bind_geometry(Some((positions, normals)))?;
        Ok(receipt)
    }

    /// Sample the three resident clips at the supplied authored time, then
    /// compose the barycentric local pose, persistent control deltas and skin.
    /// Optional bind geometry uses the resident skin weights and UV topology.
    pub fn advance_with_clip_blend(
        &mut self,
        sample: BlendSample2D,
        seconds: f64,
        scratch: &mut [[Motor; MAX_JOINTS]; 3],
        geometry: Option<(&[[f32; 3]], &[[f32; 3]])>,
    ) -> Result<(), PlayerError> {
        if !seconds.is_finite()
            || seconds < 0.0
            || sample
                .weights
                .iter()
                .any(|weight| !(0.0..=1.0).contains(weight))
            || (sample.weights.iter().sum::<f32>() - 1.0).abs() > 1e-5
        {
            return Err(PlayerError::InvalidInput);
        }
        if let Some((positions, normals)) = geometry {
            self.validate_bind_geometry(positions, normals)?;
        }
        let count = self.joints.len();
        for (index, pose) in sample.clips.into_iter().zip(scratch.iter_mut()) {
            let record = *self
                .clips
                .get(usize::from(index))
                .ok_or(PlayerError::UnknownClip)?;
            let clip =
                clip_view(record, &self.tracks, &self.keys).ok_or(PlayerError::InvalidInput)?;
            sample_pose_into(&self.joints, clip, seconds, None, 1.0, &mut pose[..count])?;
        }
        let poses = std::array::from_fn(|i| &scratch[i][..count]);
        super::blend_space_2d::blend_sampled_poses(sample, poses, &mut self.local)?;
        self.prev_skin_motors.copy_from_slice(&self.palette);
        self.compose_controlled_palette()?;
        self.deform_bind_geometry(geometry)
    }

    fn validate_bind_geometry(
        &self,
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
    ) -> Result<(), PlayerError> {
        if positions.len() != self.bind_positions.len()
            || normals.len() != self.bind_normals.len()
            || positions
                .iter()
                .chain(normals)
                .flatten()
                .any(|value| !value.is_finite())
        {
            return Err(PlayerError::InvalidInput);
        }
        Ok(())
    }

    fn deform_bind_geometry(
        &mut self,
        geometry: Option<(&[[f32; 3]], &[[f32; 3]])>,
    ) -> Result<(), PlayerError> {
        let (positions, normals) = geometry.unwrap_or((&self.bind_positions, &self.bind_normals));
        skin_vertices_and_tangents_into(
            positions,
            normals,
            &self.bind_tangents,
            &self.skin,
            &self.palette,
            &mut self.positions,
            &mut self.normals,
            &mut self.tangents,
        )?;
        if let Some((fit, min, max)) = &self.body_fit {
            fit.apply_in_place(&mut self.positions, *min, *max);
            crate::surface_frames::surface::vertex_normals_from_indices_into(
                &self.positions,
                &self.indices,
                &mut self.normals,
            )
            .map_err(|_| PlayerError::InvalidInput)?;
            for (tan, nrm) in self.tangents.iter_mut().zip(&self.normals) {
                let [tx, ty, tz] = orthogonal_unit_tangent([tan[0], tan[1], tan[2]], *nrm);
                tan[0] = tx;
                tan[1] = ty;
                tan[2] = tz;
            }
        }
        if self.origin != [0.0; 3] || (self.scale - 1.0).abs() > f32::EPSILON {
            for point in &mut self.positions {
                for (axis, v) in point.iter_mut().enumerate() {
                    *v = (*v - self.origin[axis]) * self.scale;
                }
            }
        }
        Ok(())
    }

    /// Current GPU dual-quaternion skinning motor palette (`current_r/d` + `prev_r/d`).
    pub fn gpu_motor_palette(&self) -> &[super::gpu_skin::GpuJointMotorPair] {
        &self.gpu_palette
    }

    /// Current world-space joint `Motor`s.
    pub fn world_motors(&self) -> &[Motor] {
        &self.globals
    }

    /// Current skinning `Motor` palette ($M_{\text{world}} \circ M_{\text{inv\_bind}}$).
    pub fn skinning_palette(&self) -> &[Motor] {
        &self.palette
    }

    /// Previous frame's skinning `Motor` palette.
    pub fn prev_skinning_palette(&self) -> &[Motor] {
        &self.prev_skin_motors
    }
    /// Attachment globals are in authored world space, as are rig roots.
    pub fn attachment(&self, joint_id: u64) -> Option<Motor> {
        self.joint_ids
            .iter()
            .position(|id| *id == joint_id)
            .map(|i| self.globals[i])
    }
}

#[inline]
fn rotate_vec3_f64(rot_wxyz: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let (rw, rx, ry, rz) = (rot_wxyz[0], rot_wxyz[1], rot_wxyz[2], rot_wxyz[3]);
    let (vx, vy, vz) = (v[0], v[1], v[2]);
    let ix = rw * vx + ry * vz - rz * vy;
    let iy = rw * vy - rx * vz + rz * vx;
    let iz = rw * vz + rx * vy - ry * vx;
    let iw = -rx * vx - ry * vy - rz * vz;
    [
        ix * rw - iw * rx - iy * rz + iz * ry,
        iy * rw - iw * ry - iz * rx + ix * rz,
        iz * rw - iw * rz - ix * ry + iy * rx,
    ]
}

#[inline]
fn orthogonal_unit_tangent(raw_tan: [f32; 3], unit_normal: [f32; 3]) -> [f32; 3] {
    let dot_tn =
        raw_tan[0] * unit_normal[0] + raw_tan[1] * unit_normal[1] + raw_tan[2] * unit_normal[2];
    let mut ortho = [
        raw_tan[0] - dot_tn * unit_normal[0],
        raw_tan[1] - dot_tn * unit_normal[1],
        raw_tan[2] - dot_tn * unit_normal[2],
    ];
    let len_sq = ortho[0] * ortho[0] + ortho[1] * ortho[1] + ortho[2] * ortho[2];
    if len_sq > 1e-12 && len_sq.is_finite() {
        let inv = 1.0 / len_sq.sqrt();
        [ortho[0] * inv, ortho[1] * inv, ortho[2] * inv]
    } else {
        let axis = if unit_normal[0].abs() < 0.8 {
            [1.0_f32, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        ortho = [
            axis[1] * unit_normal[2] - axis[2] * unit_normal[1],
            axis[2] * unit_normal[0] - axis[0] * unit_normal[2],
            axis[0] * unit_normal[1] - axis[1] * unit_normal[0],
        ];
        let inv = (ortho[0] * ortho[0] + ortho[1] * ortho[1] + ortho[2] * ortho[2])
            .max(1e-20)
            .sqrt()
            .recip();
        [ortho[0] * inv, ortho[1] * inv, ortho[2] * inv]
    }
}

#[allow(clippy::too_many_arguments)]
fn skin_vertices_and_tangents_into(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    bind_tangents: &[[f32; 4]],
    skin: &[SkinWeight],
    palette: &[Motor],
    out_positions: &mut [[f32; 3]],
    out_normals: &mut [[f32; 3]],
    out_tangents: &mut [[f32; 4]],
) -> Result<usize, SkeletalError> {
    let count = positions.len();
    if count > MAX_VERTICES || palette.len() > MAX_JOINTS {
        return Err(SkeletalError::BudgetExceeded);
    }
    if count == 0
        || normals.len() != count
        || bind_tangents.len() != count
        || skin.len() != count
        || palette.is_empty()
        || palette.iter().any(|m| !valid_motor(m))
        || positions
            .iter()
            .flatten()
            .chain(normals.iter().flatten())
            .any(|v| !v.is_finite() || v.abs() > 1e8)
        || normals
            .iter()
            .any(|n| n.iter().map(|v| v * v).sum::<f32>() < 1e-12)
        || skin.iter().any(|s| {
            s.weights
                .iter()
                .any(|w| !w.is_finite() || *w < 0.0 || *w > 1.0)
                || (s.weights.iter().sum::<f32>() - 1.0).abs() > 1e-5
                || s.joints
                    .iter()
                    .zip(s.weights)
                    .any(|(j, w)| w > 0.0 && *j as usize >= palette.len())
        })
    {
        return Err(SkeletalError::InvalidInput);
    }
    if out_positions.len() < count || out_normals.len() < count || out_tangents.len() < count {
        return Err(SkeletalError::OutputTooSmall);
    }
    let mut joint_rot = [[0.0_f64; 4]; MAX_JOINTS];
    let mut joint_trans = [[0.0_f64; 3]; MAX_JOINTS];
    for (idx, motor) in palette.iter().enumerate() {
        let (rot, trans) = motor.to_rotation_translation();
        joint_rot[idx] = rot;
        joint_trans[idx] = trans;
    }
    for i in 0..count {
        let mut p = [0.0_f64; 3];
        let mut n = [0.0_f64; 3];
        let mut t = [0.0_f64; 3];
        let pos_i = positions[i].map(f64::from);
        let nrm_i = normals[i].map(f64::from);
        let bt = bind_tangents[i];
        let tan_i = [f64::from(bt[0]), f64::from(bt[1]), f64::from(bt[2])];
        for slot in 0..4 {
            let weight = f64::from(skin[i].weights[slot]);
            if weight == 0.0 {
                continue;
            }
            let joint = skin[i].joints[slot] as usize;
            let rot = joint_rot[joint];
            let trans = joint_trans[joint];
            let rp = rotate_vec3_f64(rot, pos_i);
            let rn = rotate_vec3_f64(rot, nrm_i);
            let rt = rotate_vec3_f64(rot, tan_i);
            for axis in 0..3 {
                p[axis] += weight * (rp[axis] + trans[axis]);
                n[axis] += weight * rn[axis];
                t[axis] += weight * rt[axis];
            }
        }
        out_positions[i] = p.map(|v| v as f32);
        let n_len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        let unit_n = if n_len > 1e-12 {
            [
                (n[0] / n_len) as f32,
                (n[1] / n_len) as f32,
                (n[2] / n_len) as f32,
            ]
        } else {
            let bind = normals[i];
            let blen = (bind[0] * bind[0] + bind[1] * bind[1] + bind[2] * bind[2])
                .max(1e-20)
                .sqrt();
            [bind[0] / blen, bind[1] / blen, bind[2] / blen]
        };
        out_normals[i] = unit_n;
        let ortho_t = orthogonal_unit_tangent([t[0] as f32, t[1] as f32, t[2] as f32], unit_n);
        let handedness = if bt[3] < 0.0 { -1.0 } else { 1.0 };
        out_tangents[i] = [ortho_t[0], ortho_t[1], ortho_t[2], handedness];
    }
    Ok(count)
}

fn compute_bind_conservative_bounds(
    bind_positions: &[[f32; 3]],
    skin: &[SkinWeight],
    joints: &[Joint],
    tracks: &[Track],
    keys: &[Key],
) -> ([f32; 3], [f32; 3]) {
    let mut bmin = [f32::INFINITY; 3];
    let mut bmax = [f32::NEG_INFINITY; 3];
    for p in bind_positions {
        for axis in 0..3 {
            bmin[axis] = bmin[axis].min(p[axis]);
            bmax[axis] = bmax[axis].max(p[axis]);
        }
    }
    if !bmin[0].is_finite() {
        return ([0.0; 3], [0.0; 3]);
    }
    let joint_count = joints.len().min(MAX_JOINTS);
    if joint_count == 0 {
        return (bmin, bmax);
    }

    let mut root_of = [0usize; MAX_JOINTS];
    let mut root_min = [[f64::INFINITY; 3]; MAX_JOINTS];
    let mut root_max = [[f64::NEG_INFINITY; 3]; MAX_JOINTS];
    let mut max_local_len = [0.0_f64; MAX_JOINTS];

    for (j, joint) in joints.iter().take(joint_count).enumerate() {
        let (_, rt) = joint.rest_local.to_rotation_translation();
        if let Some(p) = joint.parent.map(|p| p as usize).filter(|&p| p < j) {
            root_of[j] = root_of[p];
            let len = (rt[0] * rt[0] + rt[1] * rt[1] + rt[2] * rt[2]).sqrt();
            if len.is_finite() {
                max_local_len[j] = len;
            }
        } else {
            root_of[j] = j;
            for axis in 0..3 {
                if rt[axis].is_finite() {
                    root_min[j][axis] = rt[axis];
                    root_max[j][axis] = rt[axis];
                } else {
                    root_min[j][axis] = 0.0;
                    root_max[j][axis] = 0.0;
                }
            }
        }
    }

    for track in tracks {
        let j = track.joint as usize;
        if j >= joint_count {
            continue;
        }
        let start = track.first_key as usize;
        let end = start
            .saturating_add(track.key_count as usize)
            .min(keys.len());
        let is_root = joints[j].parent.is_none();
        for key in &keys[start..end] {
            let (_, kt) = key.local.to_rotation_translation();
            if !kt.iter().all(|v| v.is_finite()) {
                continue;
            }
            if is_root {
                for axis in 0..3 {
                    root_min[j][axis] = root_min[j][axis].min(kt[axis]);
                    root_max[j][axis] = root_max[j][axis].max(kt[axis]);
                }
            } else {
                let len = (kt[0] * kt[0] + kt[1] * kt[1] + kt[2] * kt[2]).sqrt();
                max_local_len[j] = max_local_len[j].max(len);
            }
        }
    }

    let mut child_chain_len = [0.0_f64; MAX_JOINTS];
    for (j, joint) in joints.iter().take(joint_count).enumerate() {
        if let Some(p) = joint.parent.map(|p| p as usize).filter(|&p| p < j) {
            child_chain_len[j] = child_chain_len[p] + max_local_len[j];
        }
    }

    let mut se3_min = bmin;
    let mut se3_max = bmax;
    for (p, sw) in bind_positions.iter().zip(skin) {
        let pf = p.map(f64::from);
        let mut vmin = [0.0_f64; 3];
        let mut vmax = [0.0_f64; 3];
        let mut w_sum = 0.0_f64;
        for slot in 0..4 {
            let w = f64::from(sw.weights[slot]);
            let j = sw.joints[slot] as usize;
            if !w.is_finite() || w <= 0.0 || j >= joint_count {
                continue;
            }
            let local_bind = joints[j].inverse_bind.transform_point(pf);
            let local_r = (local_bind[0] * local_bind[0]
                + local_bind[1] * local_bind[1]
                + local_bind[2] * local_bind[2])
                .sqrt();
            let reach = child_chain_len[j] + if local_r.is_finite() { local_r } else { 0.0 };
            let r_idx = root_of[j];
            for axis in 0..3 {
                vmin[axis] += w * (root_min[r_idx][axis] - reach);
                vmax[axis] += w * (root_max[r_idx][axis] + reach);
            }
            w_sum += w;
        }
        if w_sum > 1e-6 {
            for axis in 0..3 {
                se3_min[axis] = se3_min[axis].min((vmin[axis] / w_sum) as f32);
                se3_max[axis] = se3_max[axis].max((vmax[axis] / w_sum) as f32);
            }
        }
    }
    (se3_min, se3_max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skeletal::assert_zero_alloc;

    #[test]
    fn standalone_player_advances_pose_and_applies_body_fit_zero_heap() {
        let identity = Motor::identity();
        let joints = [Joint {
            parent: None,
            rest_local: identity,
            inverse_bind: identity,
        }];
        let joint_ids = [101u64];
        let skin = [SkinWeight {
            joints: [0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
        }; 3];
        let clips = [
            ClipRecord {
                id: 202,
                duration: 1.0,
                first_track: 0,
                track_count: 1,
                looping: false,
            },
            ClipRecord {
                id: 303,
                duration: 1.0,
                first_track: 1,
                track_count: 1,
                looping: false,
            },
        ];
        let tracks = [
            Track {
                joint: 0,
                first_key: 0,
                key_count: 2,
            },
            Track {
                joint: 0,
                first_key: 2,
                key_count: 1,
            },
        ];
        let keys = [
            Key {
                time: 0.0,
                local: identity,
            },
            Key {
                time: 1.0,
                local: Motor::from_translation(1.0, 0.0, 0.0),
            },
            Key {
                time: 0.0,
                local: Motor::from_translation(0.0, 0.5, 0.0),
            },
        ];
        let rig = SkeletalRigDescriptor {
            joints: &joints,
            joint_ids: &joint_ids,
            skin: &skin,
            clips: &clips,
            tracks: &tracks,
            keys: &keys,
        };
        let mut player = SkeletalPlayer::from_section(
            &rig,
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.8, 0.0]],
            &[[0.0, 0.0, 1.0]; 3],
            &[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            &[0, 1, 2],
        )
        .unwrap();

        let fit = BodyFitSpec {
            stature_scale: 1.2,
            identity: false,
            ..BodyFitSpec::default()
        };
        player
            .set_body_fit(&fit, [0.0, 0.0, 0.0], [1.0, 1.8, 0.3])
            .unwrap();

        assert_zero_alloc("etalon_skeletal_player_advance", || {
            let receipt = player.advance(0.5, false).unwrap();
            assert_eq!(receipt.clip_id, 202);
            assert_eq!(receipt.vertices, 3);
            assert_eq!(receipt.joints, 1);
        });
        assert!((player.positions()[2][1] - 2.16).abs() < 1e-3);

        let morphed = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.5]];
        let normals = [[0.0, 0.0, 1.0]; 3];
        assert_zero_alloc("etalon_skeletal_player_bind_geometry", || {
            player
                .advance_with_bind_geometry(0.0, true, &morphed, &normals)
                .unwrap();
        });
        assert!((player.positions()[2][1] - 2.4).abs() < 1e-3);
        assert!(player.normals()[0][1].abs() > 0.1);
        assert!(player.tangents().iter().flatten().all(|v| v.is_finite()));
        player.advance(0.0, true).unwrap();
        assert!((player.positions()[2][1] - 2.16).abs() < 1e-3);

        let sample = BlendSample2D {
            clips: [0, 1, 1],
            weights: [0.25, 0.75, 0.0],
        };
        let mut blend_scratch = [[identity; MAX_JOINTS]; 3];
        assert_zero_alloc("etalon_skeletal_player_clip_blend", || {
            player
                .advance_with_clip_blend(
                    sample,
                    0.5,
                    &mut blend_scratch,
                    Some((&morphed, &normals)),
                )
                .unwrap();
        });
        assert!((player.positions()[0][1] - 0.45).abs() < 1e-3);
        assert!((player.positions()[2][1] - 2.85).abs() < 1e-3);
        player.advance(0.0, true).unwrap();
        assert!((player.positions()[2][1] - 2.16).abs() < 1e-3);
    }

    #[test]
    fn motor_skinned_tangents_rotate_with_joint_preserve_handedness_and_bounds_cover_pose() {
        let identity = Motor::identity();
        let half = std::f64::consts::FRAC_PI_4;
        let rot_z_90 =
            Motor::from_rotation_translation([half.cos(), 0.0, 0.0, half.sin()], [2.5, -1.0, 0.5]);
        let joints = [Joint {
            parent: None,
            rest_local: identity,
            inverse_bind: identity,
        }];
        let joint_ids = [101u64];
        let skin = [SkinWeight {
            joints: [0; 4],
            weights: [1.0, 0.0, 0.0, 0.0],
        }; 3];
        let clips = [ClipRecord {
            id: 500,
            duration: 1.0,
            first_track: 0,
            track_count: 1,
            looping: false,
        }];
        let tracks = [Track {
            joint: 0,
            first_key: 0,
            key_count: 2,
        }];
        let keys = [
            Key {
                time: 0.0,
                local: identity,
            },
            Key {
                time: 1.0,
                local: rot_z_90,
            },
        ];
        let rig = SkeletalRigDescriptor {
            joints: &joints,
            joint_ids: &joint_ids,
            skin: &skin,
            clips: &clips,
            tracks: &tracks,
            keys: &keys,
        };
        // Mirrored UV chart produces handedness w = -1.0 and bind tangent along +Y.
        let mut player = SkeletalPlayer::from_section(
            &rig,
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            &[[0.0, 0.0, 1.0]; 3],
            &[[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]],
            &[0, 1, 2],
        )
        .unwrap();
        assert_eq!(player.bind_tangents()[0], [0.0, 1.0, 0.0, -1.0]);

        assert_zero_alloc("etalon_skeletal_motor_tangent_skinning", || {
            player.seek(1.0).unwrap();
            player.advance(0.0, false).unwrap();
        });
        // Rotating bind tangent [0, 1, 0] by +90 deg around +Z yields [-1, 0, 0] with w = -1.0 preserved.
        for (tan, nrm) in player.tangents().iter().zip(player.normals()) {
            assert!((tan[0] - (-1.0)).abs() < 1e-5, "tan={tan:?}");
            assert!(tan[1].abs() < 1e-5, "tan={tan:?}");
            assert!(tan[2].abs() < 1e-5, "tan={tan:?}");
            assert_eq!(tan[3], -1.0);
            let dot_tn = tan[0] * nrm[0] + tan[1] * nrm[1] + tan[2] * nrm[2];
            assert!(dot_tn.abs() < 1e-5);
        }

        let (bmin, bmax) = player.conservative_local_bounds();
        for p in player.positions() {
            for axis in 0..3 {
                assert!(
                    p[axis] >= bmin[axis] - 1e-4 && p[axis] <= bmax[axis] + 1e-4,
                    "skinned vertex {p:?} outside conservative bounds ({bmin:?}, {bmax:?})"
                );
            }
        }

        let bulge_fit = BodyFitSpec {
            waist_radial: 1.5,
            pregnancy_abdomen: 0.9,
            identity: false,
            ..BodyFitSpec::default()
        };
        player
            .set_body_fit(&bulge_fit, [-2.0, -2.0, -1.0], [4.0, 2.0, 1.5])
            .unwrap();
        player.advance(0.0, false).unwrap();
        let (fmin, fmax) = player.conservative_local_bounds();
        for axis in 0..3 {
            assert!(fmin[axis] <= fmax[axis]);
        }
        for p in player.positions() {
            for axis in 0..3 {
                assert!(p[axis] >= fmin[axis] - 1e-4 && p[axis] <= fmax[axis] + 1e-4);
            }
        }
    }
}
