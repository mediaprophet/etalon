use bytemuck::{Pod, Zeroable};

use super::{AquaConfigError, GRAVITY_M_S2};

pub const MAX_AQUA_OBSTACLES: usize = 8;
pub const MAX_AQUA_WAKES: usize = 7;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AquaObstacleKind {
    #[default]
    Boulder = 0,
    BridgePier = 1,
    LogOrWeir = 2,
    Piling = 3,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AquaWakeKind {
    #[default]
    RadialSplash = 0,
    KelvinVesselOrSwimmer = 1,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AquaObstacle {
    pub center_xz: [f32; 2],
    pub crown_y: f32,
    pub half_width_m: f32,
    pub half_length_m: f32,
    pub axis_dir_xz: [f32; 2],
    pub kind: AquaObstacleKind,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AquaWake {
    pub origin_xz: [f32; 2],
    pub start_time_s: f32,
    pub radius_m: f32,
    pub velocity_xz: [f32; 2],
    pub amplitude_m: f32,
    pub kind: AquaWakeKind,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
pub struct AquaObstaclePod {
    /// `[center_x, crown_y, center_z, half_width_m]`
    pub pos_crown_width: [f32; 4],
    /// `[half_length_m, axis_x, axis_z, kind_id]`
    pub length_axis_kind: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
pub struct AquaWakePod {
    /// `[origin_x, origin_z, start_time_s, radius_m]`
    pub origin_time_radius: [f32; 4],
    /// `[vel_x, vel_z, amplitude_m, kind_id]`
    pub velocity_amp_kind: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct AquaDynamicsUniform {
    /// `[obstacle_count, wake_count, obstacle_wake_gain, refraction_gain]`
    pub counts_and_gains: [f32; 4],
    /// `[venturi_confinement_gain, bed_manning_n, cascade_air_entrainment, depth_meniscus_scale]`
    pub channel_params: [f32; 4],
    pub obstacles: [AquaObstaclePod; MAX_AQUA_OBSTACLES],
    pub wakes: [AquaWakePod; MAX_AQUA_WAKES],
}

const _: () = {
    assert!(core::mem::size_of::<AquaObstaclePod>() == 32);
    assert!(core::mem::size_of::<AquaWakePod>() == 32);
    assert!(core::mem::size_of::<AquaDynamicsUniform>() == 512);
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObstacleFlowSample {
    pub deflected_velocity_xz: [f32; 2],
    pub surface_elevation_delta_m: f32,
    pub foam_generation: f32,
}

impl AquaObstacle {
    pub fn boulder(
        center_xz: [f32; 2],
        crown_y: f32,
        radius_m: f32,
    ) -> Result<Self, AquaConfigError> {
        Self::new(
            center_xz,
            crown_y,
            radius_m,
            radius_m,
            [1.0, 0.0],
            AquaObstacleKind::Boulder,
        )
    }

    pub fn bridge_pier(
        center_xz: [f32; 2],
        crown_y: f32,
        half_width_m: f32,
        half_length_m: f32,
        axis_dir_xz: [f32; 2],
    ) -> Result<Self, AquaConfigError> {
        Self::new(
            center_xz,
            crown_y,
            half_width_m,
            half_length_m,
            axis_dir_xz,
            AquaObstacleKind::BridgePier,
        )
    }

    pub fn log_or_weir(
        center_xz: [f32; 2],
        crown_y: f32,
        half_thickness_m: f32,
        half_span_m: f32,
        span_dir_xz: [f32; 2],
    ) -> Result<Self, AquaConfigError> {
        Self::new(
            center_xz,
            crown_y,
            half_thickness_m,
            half_span_m,
            span_dir_xz,
            AquaObstacleKind::LogOrWeir,
        )
    }

    pub fn new(
        center_xz: [f32; 2],
        crown_y: f32,
        half_width_m: f32,
        half_length_m: f32,
        axis_dir_xz: [f32; 2],
        kind: AquaObstacleKind,
    ) -> Result<Self, AquaConfigError> {
        if !center_xz[0].is_finite()
            || !center_xz[1].is_finite()
            || !crown_y.is_finite()
            || !half_width_m.is_finite()
            || !half_length_m.is_finite()
            || !axis_dir_xz[0].is_finite()
            || !axis_dir_xz[1].is_finite()
            || half_width_m <= 0.0
            || half_length_m <= 0.0
        {
            return Err(AquaConfigError::NonFiniteParameter);
        }
        let len_sq = axis_dir_xz[0] * axis_dir_xz[0] + axis_dir_xz[1] * axis_dir_xz[1];
        let dir = if len_sq > 1.0e-8 {
            let inv = 1.0 / len_sq.sqrt();
            [axis_dir_xz[0] * inv, axis_dir_xz[1] * inv]
        } else {
            [1.0, 0.0]
        };
        Ok(Self {
            center_xz,
            crown_y,
            half_width_m,
            half_length_m,
            axis_dir_xz: dir,
            kind,
        })
    }

    pub const fn to_pod(self) -> AquaObstaclePod {
        AquaObstaclePod {
            pos_crown_width: [
                self.center_xz[0],
                self.crown_y,
                self.center_xz[1],
                self.half_width_m,
            ],
            length_axis_kind: [
                self.half_length_m,
                self.axis_dir_xz[0],
                self.axis_dir_xz[1],
                (self.kind as u32) as f32,
            ],
        }
    }
}

impl AquaWake {
    pub fn radial_splash(
        origin_xz: [f32; 2],
        start_time_s: f32,
        radius_m: f32,
        amplitude_m: f32,
    ) -> Result<Self, AquaConfigError> {
        if !origin_xz[0].is_finite()
            || !origin_xz[1].is_finite()
            || !start_time_s.is_finite()
            || !radius_m.is_finite()
            || !amplitude_m.is_finite()
            || radius_m <= 0.0
            || amplitude_m < 0.0
        {
            return Err(AquaConfigError::NonFiniteParameter);
        }
        Ok(Self {
            origin_xz,
            start_time_s,
            radius_m,
            velocity_xz: [0.0, 0.0],
            amplitude_m,
            kind: AquaWakeKind::RadialSplash,
        })
    }

    pub fn kelvin_wake(
        origin_xz: [f32; 2],
        velocity_xz: [f32; 2],
        hull_radius_m: f32,
        amplitude_m: f32,
        phase_time_s: f32,
    ) -> Result<Self, AquaConfigError> {
        if !origin_xz[0].is_finite()
            || !origin_xz[1].is_finite()
            || !velocity_xz[0].is_finite()
            || !velocity_xz[1].is_finite()
            || !hull_radius_m.is_finite()
            || !amplitude_m.is_finite()
            || !phase_time_s.is_finite()
            || hull_radius_m <= 0.0
            || amplitude_m < 0.0
        {
            return Err(AquaConfigError::NonFiniteParameter);
        }
        Ok(Self {
            origin_xz,
            start_time_s: phase_time_s,
            radius_m: hull_radius_m,
            velocity_xz,
            amplitude_m,
            kind: AquaWakeKind::KelvinVesselOrSwimmer,
        })
    }

    pub const fn to_pod(self) -> AquaWakePod {
        AquaWakePod {
            origin_time_radius: [
                self.origin_xz[0],
                self.origin_xz[1],
                self.start_time_s,
                self.radius_m,
            ],
            velocity_amp_kind: [
                self.velocity_xz[0],
                self.velocity_xz[1],
                self.amplitude_m,
                (self.kind as u32) as f32,
            ],
        }
    }
}

impl Default for AquaDynamicsUniform {
    fn default() -> Self {
        Self {
            counts_and_gains: [0.0, 0.0, 1.0, 1.0],
            channel_params: [1.0, 0.035, 1.0, 1.0],
            obstacles: [AquaObstaclePod::default(); MAX_AQUA_OBSTACLES],
            wakes: [AquaWakePod::default(); MAX_AQUA_WAKES],
        }
    }
}

impl AquaDynamicsUniform {
    pub fn set_obstacles(&mut self, obstacles: &[AquaObstacle]) {
        let count = obstacles.len().min(MAX_AQUA_OBSTACLES);
        for i in 0..MAX_AQUA_OBSTACLES {
            self.obstacles[i] = if i < count {
                obstacles[i].to_pod()
            } else {
                AquaObstaclePod::default()
            };
        }
        self.counts_and_gains[0] = count as f32;
    }

    pub fn set_wakes(&mut self, wakes: &[AquaWake]) {
        let count = wakes.len().min(MAX_AQUA_WAKES);
        for i in 0..MAX_AQUA_WAKES {
            self.wakes[i] = if i < count {
                wakes[i].to_pod()
            } else {
                AquaWakePod::default()
            };
        }
        self.counts_and_gains[1] = count as f32;
    }
}

/// CPU reference potential-flow deflection, Bernoulli bow cushion, submerged boulder boil,
/// and downstream wake evaluation matching `water.wgsl`.
pub fn evaluate_obstacle_hydrodynamics(
    dynamics: &AquaDynamicsUniform,
    point_xz: [f32; 2],
    water_surface_y: f32,
    ambient_velocity_xz: [f32; 2],
    time_s: f32,
) -> ObstacleFlowSample {
    let speed = (ambient_velocity_xz[0] * ambient_velocity_xz[0]
        + ambient_velocity_xz[1] * ambient_velocity_xz[1])
        .sqrt();
    if speed <= 1.0e-5 {
        return ObstacleFlowSample {
            deflected_velocity_xz: ambient_velocity_xz,
            surface_elevation_delta_m: 0.0,
            foam_generation: 0.0,
        };
    }
    let flow_dir = [
        ambient_velocity_xz[0] / speed,
        ambient_velocity_xz[1] / speed,
    ];
    let count = (dynamics.counts_and_gains[0] as usize).min(MAX_AQUA_OBSTACLES);
    let gain = dynamics.counts_and_gains[2].max(0.0);
    let venturi_gain = dynamics.channel_params[0].max(0.0);

    let mut vel = ambient_velocity_xz;
    let mut dh = 0.0f32;
    let mut foam = 0.0f32;

    for i in 0..count {
        let obs = &dynamics.obstacles[i];
        let rx = obs.pos_crown_width[3].max(0.05);
        let rz = obs.length_axis_kind[0].max(0.05);
        let ax = [obs.length_axis_kind[1], obs.length_axis_kind[2]];
        let perp = [-ax[1], ax[0]];
        let kind = obs.length_axis_kind[3].round() as u32;

        let rel = [
            point_xz[0] - obs.pos_crown_width[0],
            point_xz[1] - obs.pos_crown_width[2],
        ];
        let local_l = rel[0] * ax[0] + rel[1] * ax[1];
        let local_w = rel[0] * perp[0] + rel[1] * perp[1];

        // Oriented signed distance & outward gradient for boulder, pointed pier, or weir.
        let (sdf, grad_local_l, grad_local_w) = if kind == 1 {
            // Lenticular / pointed cutwater bridge pier
            let u = local_l / rz;
            let taper = (1.0 - (u.abs() * 0.75).min(0.95)).max(0.05);
            let w_norm = local_w / (rx * taper);
            let r_ell = (u * u + w_norm * w_norm).sqrt().max(1.0e-4);
            let eff_r = (rx * rz).sqrt();
            ((r_ell - 1.0) * eff_r, u / r_ell, w_norm / r_ell)
        } else if kind == 2 {
            // Transverse log / low-head weir capsule
            let clamped_l = local_l.clamp(-rz, rz);
            let dl = local_l - clamped_l;
            let dist = (dl * dl + local_w * local_w).sqrt().max(1.0e-4);
            (dist - rx, dl / dist, local_w / dist)
        } else {
            let u = local_l / rz;
            let v = local_w / rx;
            let r_ell = (u * u + v * v).sqrt().max(1.0e-4);
            let eff_r = 0.5 * (rx + rz);
            ((r_ell - 1.0) * eff_r, u / r_ell, v / r_ell)
        };

        let n_world_raw = [
            ax[0] * grad_local_l + perp[0] * grad_local_w,
            ax[1] * grad_local_l + perp[1] * grad_local_w,
        ];
        let n_len = (n_world_raw[0] * n_world_raw[0] + n_world_raw[1] * n_world_raw[1])
            .sqrt()
            .max(1.0e-5);
        let n_obs = [n_world_raw[0] / n_len, n_world_raw[1] / n_len];

        let overtopping = water_surface_y - obs.pos_crown_width[1];
        let is_submerged = overtopping > 0.02;
        let blockage = if is_submerged {
            (-overtopping / (rx * 1.4).max(0.1)).exp().clamp(0.12, 0.92)
        } else {
            1.0
        };

        let eff_radius = 0.5 * (rx + rz);
        let r_norm = (sdf.max(0.0) / eff_radius) + 1.0;
        let r2_inv = 1.0 / (r_norm * r_norm);
        let mu = flow_dir[0] * n_obs[0] + flow_dir[1] * n_obs[1];

        // 2D potential-flow cylinder dipole deflection + Venturi shoulder speedup
        let u_dot_n = vel[0] * n_obs[0] + vel[1] * n_obs[1];
        let tang = [vel[0] - u_dot_n * n_obs[0], vel[1] - u_dot_n * n_obs[1]];
        let no_penetration = if is_submerged {
            1.0 - 0.55 * blockage * (-sdf.max(0.0) / eff_radius).exp()
        } else {
            (sdf.max(0.0) / (eff_radius * 0.85)).clamp(0.0, 1.0)
        };
        let shoulder_boost = 1.0 + venturi_gain * blockage * (1.0 - mu * mu) * r2_inv;
        vel = [
            u_dot_n * no_penetration * n_obs[0] + tang[0] * shoulder_boost,
            u_dot_n * no_penetration * n_obs[1] + tang[1] * shoulder_boost,
        ];

        // Bernoulli upstream bow cushion (mu < 0) & submerged crown pillow
        let dyn_head = (speed * speed) / (2.0 * GRAVITY_M_S2);
        let upstream = (-mu).max(0.0);
        let bow_decay = (-sdf.max(0.0) / (eff_radius * 1.15)).exp();
        dh += gain * blockage * dyn_head.min(eff_radius * 0.45) * upstream * upstream * bow_decay;

        if is_submerged && sdf < eff_radius * 0.85 {
            let r_center =
                ((local_l / rz) * (local_l / rz) + (local_w / rx) * (local_w / rx)).sqrt();
            let crown_dome = (-(r_center * r_center) * 1.25).exp();
            dh += gain * blockage * (speed * 0.055).min(0.24) * crown_dome;
        }

        // Downstream lee wake trough, Kelvin/Froude V-wake & von Karman vortex street
        let s_down = rel[0] * flow_dir[0] + rel[1] * flow_dir[1];
        let s_lat = rel[0] * (-flow_dir[1]) + rel[1] * flow_dir[0];
        if s_down > 0.0 {
            let wake_len = (eff_radius * (3.5 + speed * 1.4)).max(0.5);
            let wake_decay = (-s_down / wake_len).exp();
            let wake_half_w = eff_radius * (0.85 + 0.34 * (s_down / eff_radius));
            let center_env = (-((s_lat / wake_half_w) * (s_lat / wake_half_w))).exp();
            let strouhal_omega = 0.21 * speed * core::f32::consts::TAU / (2.0 * rx).max(0.15);
            let karman = (s_down / (rx * 1.8) - strouhal_omega * time_s).sin()
                * (s_lat / wake_half_w.max(0.05)).tanh();
            dh += gain
                * blockage
                * (-0.35 * dyn_head.min(0.18) * center_env
                    + 0.04 * speed.min(3.0) * karman * center_env)
                * wake_decay;
            foam += gain
                * blockage
                * (0.65 * center_env * wake_decay * (speed * 0.35).clamp(0.15, 1.0));
        }

        // Upstream horseshoe foam collar
        foam += gain * blockage * upstream * bow_decay * (speed * 0.28).clamp(0.0, 0.85);
    }

    ObstacleFlowSample {
        deflected_velocity_xz: vel,
        surface_elevation_delta_m: dh,
        foam_generation: foam.clamp(0.0, 1.0),
    }
}
