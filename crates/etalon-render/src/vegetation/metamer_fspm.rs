//! Functional-Structural Plant Model (FSPM) & Metamer Graph Engine.
//!
//! Models whole-plant growth as a connected graph of Metamers operating as a
//! continuous thermodynamic source-sink circuit:
//! - Shinozaki's Pipe Model Theory (active sapwood pipes vs. retired structural heartwood)
//! - Thermal time phenology (Growing Degree Days $GDD$ & winter chilling hours)
//! - Two-pass carbon/water partitioning: Bottom-up assimilation $\to$ Top-down sink allocation
//! - Gravitational fruit point loading ($F = M_{\text{fruit}} g$) and reaction wood thickening

use crate::skeletal::{valid_motor, Motor};

pub const MAX_METAMERS: usize = 128;
pub const AUTHORING_MAX_METAMERS: usize = 65_536;
pub const NO_PARENT_METAMER: u16 = 0xFFFF;
pub const NO_PARENT_CANOPY_NODE: u32 = u32::MAX;
pub const CANOPY_GOLDEN_ANGLE_RAD: f32 = 2.399_963_2;

/// Botanical organ type borne by a metamer node.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetamerOrgan {
    InternodeOnly = 0,
    VegetativeBud = 1,
    Leaf = 2,
    Flower = 3,
    Fruit = 4,
    RootTip = 5,
}

/// The atomic structural and hydraulic unit of a plant graph.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Metamer {
    pub parent_idx: u16,
    pub organ: MetamerOrgan,
    /// Internode cylinder length in meters
    pub length_m: f32,
    /// Active conducting vascular pipes (Sapwood)
    pub active_pipes: u32,
    /// Retired non-conducting structural pipes (Heartwood core)
    pub retired_pipes: u32,
    /// Organ fresh mass in kg (e.g. swelling fruit or leaf biomass)
    pub organ_mass_kg: f32,
    /// Spatial orientation pitch angle in radians
    pub pitch_rad: f32,
    /// Spatial orientation yaw angle in radians
    pub yaw_rad: f32,
    /// Accumulated mechanical torque from gravity and fruit load (N·m)
    pub bending_moment_nm: f32,
    /// Age in thermal time degree-days
    pub age_gdd: f32,
}

impl Default for Metamer {
    fn default() -> Self {
        Self {
            parent_idx: NO_PARENT_METAMER,
            organ: MetamerOrgan::InternodeOnly,
            length_m: 0.1,
            active_pipes: 1,
            retired_pipes: 0,
            organ_mass_kg: 0.005,
            pitch_rad: 0.0,
            yaw_rad: 0.0,
            bending_moment_nm: 0.0,
            age_gdd: 0.0,
        }
    }
}

/// Thermal time phenology tracker.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalPhenology {
    /// Accumulated Growing Degree Days: $\sum \max(0, T_{\text{mean}} - T_{\text{base}})$
    pub accumulated_gdd: f32,
    /// Base physiological threshold temperature in °C (typically 5.0 - 10.0 °C)
    pub t_base_c: f32,
    /// Accumulated winter chilling hours below 7.2 °C (vernalization)
    pub chilling_hours: f32,
    /// Threshold chilling hours required before bud break is permitted
    pub required_chilling_hours: f32,
    /// GDD threshold for floral initiation
    pub flowering_gdd_threshold: f32,
    /// GDD threshold for fruit maturity
    pub fruiting_gdd_threshold: f32,
}

impl Default for ThermalPhenology {
    fn default() -> Self {
        Self {
            accumulated_gdd: 0.0,
            t_base_c: 7.0,
            chilling_hours: 600.0,
            required_chilling_hours: 500.0,
            flowering_gdd_threshold: 450.0,
            fruiting_gdd_threshold: 1200.0,
        }
    }
}

/// Zero-heap whole-plant FSPM solver.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MetamerPlantGraph {
    pub metamers: [Metamer; MAX_METAMERS],
    pub count: usize,
    pub phenology: ThermalPhenology,
    /// Nominal cross-sectional area of a single unit vascular pipe ($m^2$)
    pub unit_pipe_area_m2: f32,
    /// Global carbon assimilate pool Q in kg
    pub carbon_pool_q_kg: f32,
    /// Base wood Young's modulus in MPa
    pub wood_elastic_modulus_mpa: f32,
}

impl MetamerPlantGraph {
    /// Creates a seedling with root collar and apical shoot.
    pub fn new(phenology: ThermalPhenology) -> Self {
        let mut graph = Self {
            metamers: [Metamer::default(); MAX_METAMERS],
            count: 0,
            phenology,
            unit_pipe_area_m2: 1.5e-5, // ~4.37 mm diameter per unit pipe
            carbon_pool_q_kg: 0.05,
            wood_elastic_modulus_mpa: 850.0,
        };

        // Node 0: Root collar / base stem
        graph.metamers[0] = Metamer {
            parent_idx: NO_PARENT_METAMER,
            organ: MetamerOrgan::InternodeOnly,
            length_m: 0.2,
            active_pipes: 2,
            retired_pipes: 1,
            organ_mass_kg: 0.02,
            pitch_rad: 0.0,
            yaw_rad: 0.0,
            bending_moment_nm: 0.0,
            age_gdd: 0.0,
        };
        graph.count = 1;

        // Node 1: Primary shoot with active leaf
        graph.metamers[1] = Metamer {
            parent_idx: 0,
            organ: MetamerOrgan::Leaf,
            length_m: 0.15,
            active_pipes: 1,
            retired_pipes: 0,
            organ_mass_kg: 0.008,
            pitch_rad: 0.1,
            yaw_rad: 0.0,
            bending_moment_nm: 0.0,
            age_gdd: 0.0,
        };
        graph.count = 2;

        graph
    }

    /// Evaluates total radius (meters) of a metamer combining sapwood and heartwood pipes:
    /// $A_{\text{total}} = (P_{\text{active}} + P_{\text{retired}}) \cdot A_{\text{pipe}}$
    #[inline]
    pub fn radius_m(&self, idx: usize) -> f32 {
        if idx >= self.count {
            return 0.005;
        }
        let total_pipes =
            (self.metamers[idx].active_pipes + self.metamers[idx].retired_pipes) as f32;
        let area = total_pipes * self.unit_pipe_area_m2;
        (area / std::f32::consts::PI).sqrt().max(0.001)
    }

    /// Second moment of area: $I = \frac{\pi r^4}{4}$
    #[inline]
    pub fn second_moment_i(&self, idx: usize) -> f32 {
        let r = self.radius_m(idx);
        (std::f32::consts::PI * r.powi(4)) / 4.0
    }

    /// Updates thermal time from daily high/low temperatures.
    pub fn update_thermal_time(&mut self, t_max: f32, t_min: f32, days: f32) {
        let t_mean = (t_max + t_min) * 0.5;
        let delta_gdd = (t_mean - self.phenology.t_base_c).max(0.0) * days;
        self.phenology.accumulated_gdd += delta_gdd;

        for i in 0..self.count {
            self.metamers[i].age_gdd += delta_gdd;
        }

        // Floral transition check: vegetative buds become flowers if vernalized and GDD threshold met
        if self.phenology.chilling_hours >= self.phenology.required_chilling_hours
            && self.phenology.accumulated_gdd >= self.phenology.flowering_gdd_threshold
        {
            for i in 0..self.count {
                if self.metamers[i].organ == MetamerOrgan::VegetativeBud {
                    self.metamers[i].organ = MetamerOrgan::Flower;
                }
            }
        }

        // Fruiting transition check: flowers mature into fruit nodes
        if self.phenology.accumulated_gdd >= self.phenology.fruiting_gdd_threshold {
            for i in 0..self.count {
                if self.metamers[i].organ == MetamerOrgan::Flower {
                    self.metamers[i].organ = MetamerOrgan::Fruit;
                    self.metamers[i].organ_mass_kg = 0.02; // Initial fruit mass
                }
            }
        }
    }

    /// Solves the two-pass Shinozaki pipe model and source-sink allocation cycle.
    pub fn solve_growth_cycle(&mut self, light_intensity: f32, soil_moisture: f32) {
        if self.count == 0 {
            return;
        }

        // ── Pass 1: Bottom-Up Accumulation ────────────────────────────────────
        // Clear active pipe counts before recount
        for i in 0..self.count {
            self.metamers[i].active_pipes = 0;
            self.metamers[i].bending_moment_nm = 0.0;
        }

        // Sum active leaves and fruit gravity torque in reverse topological order
        let mut leaf_count = 0u32;
        for i in (0..self.count).rev() {
            if self.metamers[i].organ == MetamerOrgan::Leaf {
                self.metamers[i].active_pipes += 1;
                leaf_count += 1;
            }

            // Downward point load F = m * g
            let f_down = self.metamers[i].organ_mass_kg * 9.80665;
            let lever_arm = self.metamers[i].length_m * 0.5;
            self.metamers[i].bending_moment_nm += f_down * lever_arm;

            let p_idx = self.metamers[i].parent_idx;
            if p_idx != NO_PARENT_METAMER && (p_idx as usize) < self.count {
                // Pipe model: parent must carry all active pipes of its children
                let child_active = self.metamers[i].active_pipes;
                self.metamers[p_idx as usize].active_pipes += child_active;

                // Propagate torque down the branch
                let child_torque = self.metamers[i].bending_moment_nm;
                self.metamers[p_idx as usize].bending_moment_nm += child_torque;
            }
        }

        // Compute global assimilate production Q = light * moisture * leaf_area
        let leaf_area_total = (leaf_count as f32) * 0.015; // 0.015 m² per leaf
        let net_assimilation = leaf_area_total
            * light_intensity.clamp(0.0, 1.5)
            * soil_moisture.clamp(0.0, 1.0)
            * 0.05;
        self.carbon_pool_q_kg += net_assimilation;

        // ── Pass 2: Top-Down Sink Distribution ────────────────────────────────
        // Organ sink strengths: Fruit has massive priority over vegetative buds
        let mut total_sink_weight = 0.001f32;
        let mut sink_weights = [0.0f32; MAX_METAMERS];

        for i in 0..self.count {
            sink_weights[i] = match self.metamers[i].organ {
                MetamerOrgan::Fruit => 12.0, // Aggressively draws sugar
                MetamerOrgan::VegetativeBud => 2.5,
                MetamerOrgan::Flower => 3.0,
                MetamerOrgan::Leaf => 1.0,
                MetamerOrgan::RootTip => 2.0,
                MetamerOrgan::InternodeOnly => 0.5, // Secondary cambial growth
            };
            total_sink_weight += sink_weights[i];
        }

        let q_available = self.carbon_pool_q_kg * 0.4; // 40% carbon allocated per growth step
        self.carbon_pool_q_kg -= q_available;

        for i in 0..self.count {
            let share = (sink_weights[i] / total_sink_weight) * q_available;

            match self.metamers[i].organ {
                MetamerOrgan::Fruit => {
                    // Swell fruit mass directly
                    self.metamers[i].organ_mass_kg += share * 2.0; // Water hydration multiplier
                }
                MetamerOrgan::VegetativeBud => {
                    // Spawn new leaf metamer if sufficient carbon
                    if share > 0.008 && self.count < MAX_METAMERS {
                        let new_idx = self.count;
                        self.metamers[new_idx] = Metamer {
                            parent_idx: i as u16,
                            organ: MetamerOrgan::Leaf,
                            length_m: 0.12,
                            active_pipes: 1,
                            retired_pipes: 0,
                            organ_mass_kg: 0.006,
                            pitch_rad: self.metamers[i].pitch_rad + 0.35,
                            yaw_rad: self.metamers[i].yaw_rad + 1.25,
                            bending_moment_nm: 0.0,
                            age_gdd: 0.0,
                        };
                        self.count += 1;
                    }
                }
                MetamerOrgan::InternodeOnly => {
                    // Reaction wood thickening under sustained bending torque
                    if self.metamers[i].bending_moment_nm > 0.5 {
                        self.metamers[i].retired_pipes += 1; // Thicken heartwood core
                    }
                }
                _ => {}
            }
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetamerNode {
    pub parent_idx: u32,
    pub first_child_idx: u32,
    pub next_sibling_idx: u32,
    pub organ: MetamerOrgan,
    pub branch_order: u16,
    pub depth: u16,
    pub length_m: f32,
    pub diameter_m: f32,
    pub active_pipes: u32,
    pub retired_pipes: u32,
    pub base_position_m: [f32; 3],
    pub tip_position_m: [f32; 3],
    pub axis: [f32; 3],
    pub phyllotaxis_angle_rad: f32,
    pub divergence_pitch_rad: f32,
    pub organ_mass_kg: f32,
    pub age_gdd: f32,
}

impl Default for MetamerNode {
    fn default() -> Self {
        Self {
            parent_idx: NO_PARENT_CANOPY_NODE,
            first_child_idx: NO_PARENT_CANOPY_NODE,
            next_sibling_idx: NO_PARENT_CANOPY_NODE,
            organ: MetamerOrgan::InternodeOnly,
            branch_order: 0,
            depth: 0,
            length_m: 0.1,
            diameter_m: 0.004,
            active_pipes: 1,
            retired_pipes: 0,
            base_position_m: [0.0, 0.0, 0.0],
            tip_position_m: [0.0, 0.0, 0.1],
            axis: [0.0, 0.0, 1.0],
            phyllotaxis_angle_rad: 0.0,
            divergence_pitch_rad: 0.0,
            organ_mass_kg: 0.005,
            age_gdd: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetamerCanopyConfig {
    pub target_metamers: usize,
    pub max_branch_order: u16,
    pub pipe_exponent_alpha: f32,
    pub terminal_leaf_diameter_m: f32,
    pub internode_length_m: f32,
    pub leaf_length_m: f32,
    pub length_taper_ratio: f32,
    pub lateral_pitch_rad: f32,
    pub phyllotactic_divergence_rad: f32,
    pub apical_dominance: f32,
    pub crown_spread_bias: f32,
    pub up_axis: [f32; 3],
    pub seed: u64,
}

impl Default for MetamerCanopyConfig {
    fn default() -> Self {
        Self {
            target_metamers: 32_768,
            max_branch_order: 5,
            pipe_exponent_alpha: 2.0,
            terminal_leaf_diameter_m: 0.004,
            internode_length_m: 0.36,
            leaf_length_m: 0.08,
            length_taper_ratio: 0.78,
            lateral_pitch_rad: 0.58,
            phyllotactic_divergence_rad: CANOPY_GOLDEN_ANGLE_RAD,
            apical_dominance: 0.62,
            crown_spread_bias: 0.22,
            up_axis: [0.0, 0.0, 1.0],
            seed: 0x4543_4F50_554E_4B01,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CanopyBuilderError {
    InvalidConfig,
    OutputTooSmall { need: usize, have: usize },
    BudgetExceeded { requested: usize, max: usize },
}

impl core::fmt::Display for CanopyBuilderError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidConfig => f.write_str("invalid botanical canopy configuration"),
            Self::OutputTooSmall { need, have } => {
                write!(f, "caller buffer too small: need {need}, have {have}")
            }
            Self::BudgetExceeded { requested, max } => {
                write!(
                    f,
                    "requested metamers {requested} exceed authoring cap {max}"
                )
            }
        }
    }
}

impl std::error::Error for CanopyBuilderError {}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CanopyGrowthReceipt {
    pub node_count: usize,
    pub internode_count: usize,
    pub leaf_count: usize,
    pub max_branch_order: u16,
    pub trunk_base_diameter_m: f32,
    pub max_pipe_conservation_rel_err: f32,
    pub canopy_min_m: [f32; 3],
    pub canopy_max_m: [f32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrganPgaInstance {
    pub node_index: u32,
    pub parent_index: u32,
    pub organ: MetamerOrgan,
    pub branch_order: u16,
    pub uniform_scale: f32,
    pub diameter_m: f32,
    pub length_m: f32,
    pub position_m: [f32; 3],
    /// `[s, e23, e31, e12, e01, e02, e03, e0123]`
    pub local_pga_motor: [f32; 8],
}

impl Default for OrganPgaInstance {
    fn default() -> Self {
        Self {
            node_index: 0,
            parent_index: NO_PARENT_CANOPY_NODE,
            organ: MetamerOrgan::Leaf,
            branch_order: 0,
            uniform_scale: 1.0,
            diameter_m: 0.004,
            length_m: 0.08,
            position_m: [0.0, 0.0, 0.0],
            local_pga_motor: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
    }
}

impl OrganPgaInstance {
    #[inline]
    pub fn to_pga_motor(&self) -> Motor {
        Motor {
            r_w: f64::from(self.local_pga_motor[0]),
            r_x: f64::from(self.local_pga_motor[1]),
            r_y: f64::from(self.local_pga_motor[2]),
            r_z: f64::from(self.local_pga_motor[3]),
            d_w: f64::from(self.local_pga_motor[7]),
            d_x: -f64::from(self.local_pga_motor[4]),
            d_y: -f64::from(self.local_pga_motor[5]),
            d_z: -f64::from(self.local_pga_motor[6]),
        }
    }
}

/// Zero-heap `ColdBounded` canopy FSPM generator operating directly over caller slices.
pub struct MetamerCanopyBuilder;

impl MetamerCanopyBuilder {
    pub fn validate_config(config: &MetamerCanopyConfig) -> Result<(), CanopyBuilderError> {
        if config.target_metamers == 0 {
            return Err(CanopyBuilderError::InvalidConfig);
        }
        if config.target_metamers > AUTHORING_MAX_METAMERS {
            return Err(CanopyBuilderError::BudgetExceeded {
                requested: config.target_metamers,
                max: AUTHORING_MAX_METAMERS,
            });
        }
        if !config.pipe_exponent_alpha.is_finite()
            || !(1.0..=4.0).contains(&config.pipe_exponent_alpha)
            || !config.terminal_leaf_diameter_m.is_finite()
            || config.terminal_leaf_diameter_m <= 0.0
            || !config.internode_length_m.is_finite()
            || config.internode_length_m <= 0.0
            || !config.leaf_length_m.is_finite()
            || config.leaf_length_m <= 0.0
            || !config.length_taper_ratio.is_finite()
            || !(0.2..=1.0).contains(&config.length_taper_ratio)
            || !config.lateral_pitch_rad.is_finite()
            || !(0.05..=1.55).contains(&config.lateral_pitch_rad)
            || !config.phyllotactic_divergence_rad.is_finite()
            || !config.apical_dominance.is_finite()
            || !(0.0..=1.0).contains(&config.apical_dominance)
            || !config.crown_spread_bias.is_finite()
            || !(0.0..=1.0).contains(&config.crown_spread_bias)
            || config.up_axis.iter().any(|c| !c.is_finite())
        {
            return Err(CanopyBuilderError::InvalidConfig);
        }
        let up_sq = config.up_axis[0] * config.up_axis[0]
            + config.up_axis[1] * config.up_axis[1]
            + config.up_axis[2] * config.up_axis[2];
        if up_sq < 1e-6 {
            return Err(CanopyBuilderError::InvalidConfig);
        }
        Ok(())
    }

    /// Grow a deterministic branching crown with phyllotactic spiral divergence and
    /// exact Leonardo pipe-model sapwood conservation into `out[..config.target_metamers]`.
    pub fn grow_canopy_into_slice(
        config: &MetamerCanopyConfig,
        out: &mut [MetamerNode],
    ) -> Result<CanopyGrowthReceipt, CanopyBuilderError> {
        Self::validate_config(config)?;
        let target = config.target_metamers;
        if out.len() < target {
            return Err(CanopyBuilderError::OutputTooSmall {
                need: target,
                have: out.len(),
            });
        }

        let up = normalize3_f32(config.up_axis);
        let root_len = config.internode_length_m;
        out[0] = MetamerNode {
            parent_idx: NO_PARENT_CANOPY_NODE,
            first_child_idx: NO_PARENT_CANOPY_NODE,
            next_sibling_idx: NO_PARENT_CANOPY_NODE,
            organ: MetamerOrgan::InternodeOnly,
            branch_order: 0,
            depth: 0,
            length_m: root_len,
            diameter_m: config.terminal_leaf_diameter_m,
            active_pipes: 1,
            retired_pipes: 0,
            base_position_m: [0.0, 0.0, 0.0],
            tip_position_m: [up[0] * root_len, up[1] * root_len, up[2] * root_len],
            axis: up,
            phyllotaxis_angle_rad: 0.0,
            divergence_pitch_rad: 0.0,
            organ_mass_kg: 0.05,
            age_gdd: 200.0,
        };

        if target == 1 {
            out[0].organ = MetamerOrgan::Leaf;
            out[0].length_m = config.leaf_length_m;
            out[0].tip_position_m = [
                up[0] * config.leaf_length_m,
                up[1] * config.leaf_length_m,
                up[2] * config.leaf_length_m,
            ];
            return Ok(CanopyGrowthReceipt {
                node_count: 1,
                internode_count: 0,
                leaf_count: 1,
                max_branch_order: 0,
                trunk_base_diameter_m: config.terminal_leaf_diameter_m,
                max_pipe_conservation_rel_err: 0.0,
                canopy_min_m: [
                    0.0f32.min(out[0].tip_position_m[0]),
                    0.0f32.min(out[0].tip_position_m[1]),
                    0.0f32.min(out[0].tip_position_m[2]),
                ],
                canopy_max_m: [
                    0.0f32.max(out[0].tip_position_m[0]),
                    0.0f32.max(out[0].tip_position_m[1]),
                    0.0f32.max(out[0].tip_position_m[2]),
                ],
            });
        }

        let mut count = 1usize;
        let mut pending_internodes = 1usize;
        let mut cursor = 0usize;
        let trunk_prefix = if target >= 64 { 3 } else { 1 };

        while count < target && cursor < count {
            let parent = out[cursor];
            if parent.organ != MetamerOrgan::InternodeOnly {
                cursor += 1;
                continue;
            }
            pending_internodes -= 1;
            let rem = target - count;

            let (ideal_internodes, ideal_leaves) = if parent.branch_order == 0
                && parent.depth < trunk_prefix
            {
                (1usize, 0usize)
            } else if parent.branch_order < config.max_branch_order {
                let extra_lateral = usize::from(
                    hash_unit_f32(config.seed, cursor as u64, 1) > config.apical_dominance * 0.4,
                );
                let leaf_burst = if parent.branch_order >= 1 { 2 } else { 0 };
                (2 + extra_lateral, leaf_burst)
            } else {
                let extend = usize::from(rem > pending_internodes + 4);
                (extend, 3)
            };

            let (n_internodes, n_leaves) = if rem <= pending_internodes + 3 {
                if pending_internodes == 0 {
                    if rem <= 4 {
                        (0, rem)
                    } else {
                        (1, (rem - 1).min(ideal_leaves.max(2)))
                    }
                } else {
                    (0, rem.min(ideal_leaves.max(2)))
                }
            } else {
                let mut n_int = ideal_internodes.min(rem);
                if n_int == 0 && pending_internodes == 0 && rem > 4 {
                    n_int = 1;
                }
                let n_lf = ideal_leaves.min(rem - n_int);
                (n_int, n_lf)
            };

            let (t1, t2) = orthonormal_basis_perp(parent.axis);
            let mut last_child = NO_PARENT_CANOPY_NODE;
            let total_children = n_internodes + n_leaves;

            for k in 0..total_children {
                let is_internode = k < n_internodes;
                let child_idx = count;
                let phi = wrap_angle_tau(
                    parent.phyllotaxis_angle_rad
                        + ((k as f32) + 1.0) * config.phyllotactic_divergence_rad
                        + (hash_unit_f32(config.seed, child_idx as u64, 2) - 0.5) * 0.14,
                );
                let is_apical =
                    is_internode && k == 0 && (parent.branch_order == 0 || n_internodes >= 2);

                let (child_order, child_pitch, child_dir, child_len) = if is_internode {
                    let next_order = if is_apical {
                        parent.branch_order
                    } else {
                        parent
                            .branch_order
                            .saturating_add(1)
                            .min(config.max_branch_order)
                    };
                    let pitch = if is_apical {
                        0.08 + hash_unit_f32(config.seed, child_idx as u64, 3) * 0.12
                    } else {
                        config.lateral_pitch_rad
                            * (0.85 + 0.30 * hash_unit_f32(config.seed, child_idx as u64, 4))
                    };
                    let (sp, cp) = pitch.sin_cos();
                    let (sa, ca) = phi.sin_cos();
                    let raw_dir = [
                        parent.axis[0] * cp
                            + sp * (t1[0] * ca + t2[0] * sa)
                            + up[0] * (config.crown_spread_bias * 0.18),
                        parent.axis[1] * cp
                            + sp * (t1[1] * ca + t2[1] * sa)
                            + up[1] * (config.crown_spread_bias * 0.18),
                        parent.axis[2] * cp
                            + sp * (t1[2] * ca + t2[2] * sa)
                            + up[2] * (config.crown_spread_bias * 0.18),
                    ];
                    let taper = config
                        .length_taper_ratio
                        .powi(i32::from(next_order))
                        .max(0.16);
                    let len = (config.internode_length_m * taper).max(0.045);
                    (next_order, pitch, normalize3_f32(raw_dir), len)
                } else {
                    let pitch = (config.lateral_pitch_rad * 1.15
                        + 0.25 * hash_unit_f32(config.seed, child_idx as u64, 5))
                    .clamp(0.25, 1.48);
                    let (sp, cp) = pitch.sin_cos();
                    let (sa, ca) = phi.sin_cos();
                    let raw_dir = [
                        parent.axis[0] * cp + sp * (t1[0] * ca + t2[0] * sa) + up[0] * 0.08,
                        parent.axis[1] * cp + sp * (t1[1] * ca + t2[1] * sa) + up[1] * 0.08,
                        parent.axis[2] * cp + sp * (t1[2] * ca + t2[2] * sa) + up[2] * 0.08,
                    ];
                    let len = config.leaf_length_m
                        * (0.82 + 0.36 * hash_unit_f32(config.seed, child_idx as u64, 6));
                    (parent.branch_order, pitch, normalize3_f32(raw_dir), len)
                };

                let base = if is_apical || is_internode {
                    parent.tip_position_m
                } else {
                    let frac =
                        0.55 + 0.45 * ((k - n_internodes + 1) as f32 / (n_leaves as f32).max(1.0));
                    [
                        parent.base_position_m[0]
                            + (parent.tip_position_m[0] - parent.base_position_m[0]) * frac,
                        parent.base_position_m[1]
                            + (parent.tip_position_m[1] - parent.base_position_m[1]) * frac,
                        parent.base_position_m[2]
                            + (parent.tip_position_m[2] - parent.base_position_m[2]) * frac,
                    ]
                };
                let tip = [
                    base[0] + child_dir[0] * child_len,
                    base[1] + child_dir[1] * child_len,
                    base[2] + child_dir[2] * child_len,
                ];

                out[child_idx] = MetamerNode {
                    parent_idx: cursor as u32,
                    first_child_idx: NO_PARENT_CANOPY_NODE,
                    next_sibling_idx: NO_PARENT_CANOPY_NODE,
                    organ: if is_internode {
                        MetamerOrgan::InternodeOnly
                    } else {
                        MetamerOrgan::Leaf
                    },
                    branch_order: child_order,
                    depth: parent.depth.saturating_add(1),
                    length_m: child_len,
                    diameter_m: config.terminal_leaf_diameter_m,
                    active_pipes: 1,
                    retired_pipes: 0,
                    base_position_m: base,
                    tip_position_m: tip,
                    axis: child_dir,
                    phyllotaxis_angle_rad: phi,
                    divergence_pitch_rad: child_pitch,
                    organ_mass_kg: if is_internode { 0.02 } else { 0.004 },
                    age_gdd: 100.0,
                };

                let child_u32 = child_idx as u32;
                if last_child == NO_PARENT_CANOPY_NODE {
                    out[cursor].first_child_idx = child_u32;
                } else {
                    out[last_child as usize].next_sibling_idx = child_u32;
                }
                last_child = child_u32;
                count += 1;
                if is_internode {
                    pending_internodes += 1;
                }
            }
            cursor += 1;
        }

        // Convert any unexpanded tip internode into a terminal leaf so every internal stem has >= 1 child.
        for node in &mut out[1..count] {
            if node.organ == MetamerOrgan::InternodeOnly
                && node.first_child_idx == NO_PARENT_CANOPY_NODE
            {
                node.organ = MetamerOrgan::Leaf;
                node.length_m = config.leaf_length_m;
                node.organ_mass_kg = 0.004;
                node.tip_position_m = [
                    node.base_position_m[0] + node.axis[0] * config.leaf_length_m,
                    node.base_position_m[1] + node.axis[1] * config.leaf_length_m,
                    node.base_position_m[2] + node.axis[2] * config.leaf_length_m,
                ];
            }
        }

        // Exact zero-heap reverse topological Leonardo pipe-model accumulation.
        let alpha = f64::from(config.pipe_exponent_alpha);
        let inv_alpha = alpha.recip();
        for i in (0..count).rev() {
            if out[i].first_child_idx == NO_PARENT_CANOPY_NODE {
                out[i].active_pipes = 1;
                out[i].diameter_m = config.terminal_leaf_diameter_m;
            } else {
                let mut sum_alpha = 0.0f64;
                let mut sum_pipes = 0u32;
                let mut child = out[i].first_child_idx;
                while child != NO_PARENT_CANOPY_NODE {
                    let cn = out[child as usize];
                    sum_alpha += f64::from(cn.diameter_m).powf(alpha);
                    sum_pipes = sum_pipes.saturating_add(cn.active_pipes);
                    child = cn.next_sibling_idx;
                }
                out[i].active_pipes = sum_pipes.max(1);
                out[i].diameter_m = sum_alpha.powf(inv_alpha) as f32;
            }
        }

        let mut internode_count = 0usize;
        let mut leaf_count = 0usize;
        let mut max_order = 0u16;
        let mut max_pipe_err = 0.0f32;
        let mut min_m = [f32::INFINITY; 3];
        let mut max_m = [f32::NEG_INFINITY; 3];

        for node in &out[..count] {
            match node.organ {
                MetamerOrgan::Leaf => leaf_count += 1,
                _ => internode_count += 1,
            }
            max_order = max_order.max(node.branch_order);
            for p in [node.base_position_m, node.tip_position_m] {
                for a in 0..3 {
                    min_m[a] = min_m[a].min(p[a]);
                    max_m[a] = max_m[a].max(p[a]);
                }
            }
            if node.first_child_idx != NO_PARENT_CANOPY_NODE {
                let mut sum_c = 0.0f64;
                let mut child = node.first_child_idx;
                while child != NO_PARENT_CANOPY_NODE {
                    let cn = out[child as usize];
                    sum_c += f64::from(cn.diameter_m).powf(alpha);
                    child = cn.next_sibling_idx;
                }
                let lhs = f64::from(node.diameter_m).powf(alpha);
                let rel_err = if lhs > 0.0 {
                    ((lhs - sum_c).abs() / lhs) as f32
                } else {
                    0.0
                };
                max_pipe_err = max_pipe_err.max(rel_err);
            }
        }

        Ok(CanopyGrowthReceipt {
            node_count: count,
            internode_count,
            leaf_count,
            max_branch_order: max_order,
            trunk_base_diameter_m: out[0].diameter_m,
            max_pipe_conservation_rel_err: max_pipe_err,
            canopy_min_m: min_m,
            canopy_max_m: max_m,
        })
    }

    /// Emit 3D PGA motors (`[s, e23, e31, e12, e01, e02, e03, e0123]`) for leaves or twigs
    /// into caller-owned `out`. Returns the number of instances written.
    pub fn emit_organ_pga_instances_into(
        nodes: &[MetamerNode],
        organ_filter: Option<MetamerOrgan>,
        out: &mut [OrganPgaInstance],
    ) -> Result<usize, CanopyBuilderError> {
        Self::emit_organ_pga_instances_scaled_into(nodes, organ_filter, 0.08, out)
    }

    pub fn emit_organ_pga_instances_scaled_into(
        nodes: &[MetamerNode],
        organ_filter: Option<MetamerOrgan>,
        nominal_leaf_length_m: f32,
        out: &mut [OrganPgaInstance],
    ) -> Result<usize, CanopyBuilderError> {
        if nodes.len() > AUTHORING_MAX_METAMERS {
            return Err(CanopyBuilderError::BudgetExceeded {
                requested: nodes.len(),
                max: AUTHORING_MAX_METAMERS,
            });
        }
        if !nominal_leaf_length_m.is_finite() || nominal_leaf_length_m <= 0.0 {
            return Err(CanopyBuilderError::InvalidConfig);
        }

        let needed = match organ_filter {
            Some(target) => nodes.iter().filter(|n| n.organ == target).count(),
            None => nodes.len(),
        };
        if out.len() < needed {
            return Err(CanopyBuilderError::OutputTooSmall {
                need: needed,
                have: out.len(),
            });
        }

        let mut written = 0usize;
        for (idx, node) in nodes.iter().enumerate() {
            if let Some(target) = organ_filter {
                if node.organ != target {
                    continue;
                }
            }
            if node.base_position_m.iter().any(|v| !v.is_finite())
                || node.axis.iter().any(|v| !v.is_finite())
                || !node.length_m.is_finite()
                || node.length_m <= 0.0
                || !node.diameter_m.is_finite()
                || node.diameter_m <= 0.0
            {
                return Err(CanopyBuilderError::InvalidConfig);
            }

            let motor_8 = pga_motor_from_axis_and_phi(
                node.base_position_m,
                node.axis,
                node.phyllotaxis_angle_rad,
            );
            let scale = match node.organ {
                MetamerOrgan::Leaf => (node.length_m / nominal_leaf_length_m).clamp(0.25, 4.0),
                _ => node.length_m.max(0.005),
            };
            out[written] = OrganPgaInstance {
                node_index: idx as u32,
                parent_index: node.parent_idx,
                organ: node.organ,
                branch_order: node.branch_order,
                uniform_scale: scale,
                diameter_m: node.diameter_m,
                length_m: node.length_m,
                position_m: node.base_position_m,
                local_pga_motor: motor_8,
            };
            if !valid_motor(&out[written].to_pga_motor()) {
                return Err(CanopyBuilderError::InvalidConfig);
            }
            written += 1;
        }

        Ok(written)
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn hash_unit_f32(seed: u64, index: u64, salt: u64) -> f32 {
    let h = splitmix64(seed ^ index.wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ salt);
    ((h >> 40) as f32) * (1.0 / 16_777_216.0)
}

#[inline]
fn wrap_angle_tau(theta: f32) -> f32 {
    theta.rem_euclid(core::f32::consts::TAU)
}

#[inline]
fn normalize3_f32(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-6 && len.is_finite() {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[inline]
fn orthonormal_basis_perp(w: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let w = normalize3_f32(w);
    let ref_v = if w[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let dot_rw = ref_v[0] * w[0] + ref_v[1] * w[1] + ref_v[2] * w[2];
    let t1 = normalize3_f32([
        ref_v[0] - dot_rw * w[0],
        ref_v[1] - dot_rw * w[1],
        ref_v[2] - dot_rw * w[2],
    ]);
    let t2 = [
        w[1] * t1[2] - w[2] * t1[1],
        w[2] * t1[0] - w[0] * t1[2],
        w[0] * t1[1] - w[1] * t1[0],
    ];
    (t1, t2)
}

fn pga_motor_from_axis_and_phi(pos: [f32; 3], axis: [f32; 3], phi_rad: f32) -> [f32; 8] {
    let w_f = normalize3_f32(axis);
    let (b1, b2) = orthonormal_basis_perp(w_f);
    let (sp, cp) = phi_rad.sin_cos();
    let u = [
        f64::from(b1[0] * cp + b2[0] * sp),
        f64::from(b1[1] * cp + b2[1] * sp),
        f64::from(b1[2] * cp + b2[2] * sp),
    ];
    let w = [f64::from(w_f[0]), f64::from(w_f[1]), f64::from(w_f[2])];
    let v = [
        w[1] * u[2] - w[2] * u[1],
        w[2] * u[0] - w[0] * u[2],
        w[0] * u[1] - w[1] * u[0],
    ];

    let rot = quat_from_basis_columns(u, v, w);
    let motor = Motor::from_rotation_translation(
        rot,
        [f64::from(pos[0]), f64::from(pos[1]), f64::from(pos[2])],
    );
    [
        motor.r_w as f32,
        motor.r_x as f32,
        motor.r_y as f32,
        motor.r_z as f32,
        -motor.d_x as f32,
        -motor.d_y as f32,
        -motor.d_z as f32,
        motor.d_w as f32,
    ]
}

fn quat_from_basis_columns(u: [f64; 3], v: [f64; 3], w: [f64; 3]) -> [f64; 4] {
    let (m00, m01, m02) = (u[0], v[0], w[0]);
    let (m10, m11, m12) = (u[1], v[1], w[1]);
    let (m20, m21, m22) = (u[2], v[2], w[2]);
    let trace = m00 + m11 + m22;
    let q = if trace > 0.0 {
        let s = (1.0 + trace).sqrt() * 2.0;
        [0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s]
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        [(m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s]
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        [(m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s]
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        [(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s]
    };
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n > 1e-12 {
        [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pipe_model_basal_taper() {
        let phenology = ThermalPhenology::default();
        let mut tree = MetamerPlantGraph::new(phenology);

        // Add 3 branched leaf nodes
        tree.metamers[tree.count] = Metamer {
            parent_idx: 1,
            organ: MetamerOrgan::Leaf,
            length_m: 0.1,
            ..Default::default()
        };
        tree.count += 1;

        tree.solve_growth_cycle(1.0, 0.8);

        let r_base = tree.radius_m(0);
        let r_apex = tree.radius_m(tree.count - 1);

        // Pipe model demands trunk base radius exceeds branch apex
        assert!(
            r_base > r_apex,
            "Trunk base {} must exceed apex {}",
            r_base,
            r_apex
        );
    }

    #[test]
    fn test_fruit_loading_and_reaction_wood() {
        let phenology = ThermalPhenology::default();
        let mut tree = MetamerPlantGraph::new(phenology);

        // Transition node to fruit with heavy mass
        tree.metamers[1].organ = MetamerOrgan::Fruit;
        tree.metamers[1].organ_mass_kg = 0.85; // 850g heavy fruit

        tree.solve_growth_cycle(1.0, 0.8);

        // Torque should be registered at base
        assert!(tree.metamers[0].bending_moment_nm > 0.5);

        // Base should have acquired secondary reaction wood
        assert!(tree.metamers[0].retired_pipes > 0);
    }

    #[test]
    fn test_canopy_builder_4096_pipe_model_and_pga_motors() {
        let config = MetamerCanopyConfig {
            target_metamers: 4_096,
            pipe_exponent_alpha: 2.0,
            ..Default::default()
        };
        let mut nodes = vec![MetamerNode::default(); config.target_metamers];
        let receipt = MetamerCanopyBuilder::grow_canopy_into_slice(&config, &mut nodes)
            .expect("4096-metamer canopy must succeed");
        assert_eq!(receipt.node_count, 4_096);
        assert!(
            receipt.leaf_count >= 2_000,
            "leaf_count={}",
            receipt.leaf_count
        );
        assert!(receipt.internode_count >= 100);
        assert!(receipt.max_branch_order >= 3);
        assert!(
            receipt.max_pipe_conservation_rel_err < 1e-4,
            "pipe conservation rel err {} too high",
            receipt.max_pipe_conservation_rel_err
        );

        let alpha = f64::from(config.pipe_exponent_alpha);
        for (i, node) in nodes[..receipt.node_count].iter().enumerate() {
            if node.first_child_idx == NO_PARENT_CANOPY_NODE {
                assert_eq!(node.organ, MetamerOrgan::Leaf);
                assert_eq!(node.active_pipes, 1);
                continue;
            }
            let mut sum_child_alpha = 0.0f64;
            let mut sum_pipes = 0u32;
            let mut child = node.first_child_idx;
            while child != NO_PARENT_CANOPY_NODE {
                assert!(
                    (child as usize) > i,
                    "topological parent ordering violated at {i} -> {child}"
                );
                let cn = nodes[child as usize];
                sum_child_alpha += f64::from(cn.diameter_m).powf(alpha);
                sum_pipes += cn.active_pipes;
                child = cn.next_sibling_idx;
            }
            let parent_alpha = f64::from(node.diameter_m).powf(alpha);
            let rel_err = (parent_alpha - sum_child_alpha).abs() / parent_alpha.max(1e-12);
            assert!(rel_err < 1e-4, "node {i} pipe rel_err {rel_err}");
            assert_eq!(node.active_pipes, sum_pipes);
        }

        let mut leaf_instances = vec![OrganPgaInstance::default(); receipt.leaf_count];
        let emitted = MetamerCanopyBuilder::emit_organ_pga_instances_into(
            &nodes[..receipt.node_count],
            Some(MetamerOrgan::Leaf),
            &mut leaf_instances,
        )
        .expect("leaf PGA emission must succeed");
        assert_eq!(emitted, receipt.leaf_count);
        for inst in &leaf_instances[..emitted] {
            assert_eq!(inst.organ, MetamerOrgan::Leaf);
            assert!(inst.uniform_scale > 0.0 && inst.uniform_scale.is_finite());
            let motor = inst.to_pga_motor();
            assert!(valid_motor(&motor), "invalid emitted PGA motor: {motor:?}");
        }
    }

    #[test]
    fn test_canopy_builder_mature_32768_crown_and_bounds_checks() {
        let config = MetamerCanopyConfig {
            target_metamers: 32_768,
            max_branch_order: 5,
            pipe_exponent_alpha: 2.49,
            ..Default::default()
        };
        let mut nodes = vec![MetamerNode::default(); 32_768];
        let receipt = MetamerCanopyBuilder::grow_canopy_into_slice(&config, &mut nodes)
            .expect("32768-metamer mature canopy must succeed");
        assert_eq!(receipt.node_count, 32_768);
        assert!(
            receipt.leaf_count >= 16_000,
            "leaf_count={}",
            receipt.leaf_count
        );
        assert!(receipt.max_pipe_conservation_rel_err < 1e-4);
        assert!(receipt.trunk_base_diameter_m > config.terminal_leaf_diameter_m * 10.0);
        let span_z = receipt.canopy_max_m[2] - receipt.canopy_min_m[2];
        assert!(
            span_z > 2.0,
            "mature canopy vertical span {span_z}m too small"
        );

        // Verify caller-slice error guards.
        let mut too_small = [MetamerNode::default(); 8];
        assert_eq!(
            MetamerCanopyBuilder::grow_canopy_into_slice(&config, &mut too_small),
            Err(CanopyBuilderError::OutputTooSmall {
                need: 32_768,
                have: 8
            })
        );
        let over_cap = MetamerCanopyConfig {
            target_metamers: AUTHORING_MAX_METAMERS + 1,
            ..config
        };
        assert_eq!(
            MetamerCanopyBuilder::grow_canopy_into_slice(&over_cap, &mut too_small),
            Err(CanopyBuilderError::BudgetExceeded {
                requested: AUTHORING_MAX_METAMERS + 1,
                max: AUTHORING_MAX_METAMERS,
            })
        );
    }
}
