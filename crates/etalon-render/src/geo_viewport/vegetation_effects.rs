//! Deterministic, fixed-capacity ambient vegetation/effects support.
//!
//! The pool is deliberately independent of a graphics device. It owns the
//! cold-path seed generation and event admission policy; the renderer can hand
//! its GPU-facing particle slice to a backend without allocating in the frame
//! loop. GPU wind is evaluated from the same seed and world frame.

use bytemuck::{Pod, Zeroable};

pub const MAX_AMBIENT_PARTICLES: usize = 50_000;
pub const MAX_EFFECT_EVENTS: usize = 256;
pub const DEFAULT_WORLD_SEED: u32 = 0x6d2b_79f5;

/// System telemetry metrics for ambient visualization (48-byte WGSL-aligned uniform struct).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SystemTelemetry {
    pub memory_pressure: f32,
    pub network_ripple: f32,
    pub baking_crystallization: f32,
    pub logic_flashes: f32,
    pub llm_heat: f32,
    pub quantum_activity: f32,
    pub spectral_shift: f32,
    pub temporal_pulse: f32,
    pub epistemic_density: f32,
    pub manifold_pressure: f32,
    pub _padding: [f32; 2],
}

impl SystemTelemetry {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn ambient_wind_strength(&self) -> f32 {
        (self.network_ripple * 0.7 + self.temporal_pulse * 0.2 + self.manifold_pressure * 0.1)
            .clamp(0.0, 1.0)
    }

    #[inline]
    pub fn ambient_world_frame(time_seconds: f32) -> u32 {
        let time_seconds = if time_seconds.is_finite() {
            time_seconds.max(0.0)
        } else {
            0.0
        };
        (time_seconds * 60.0).floor().min(u32::MAX as f32) as u32
    }

    #[inline]
    pub fn to_bytes(&self) -> &[u8] {
        bytemuck::bytes_of(self)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, PartialEq)]
pub struct GpuParticle {
    pub position: [f32; 3],
    pub seed: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WorldFrame {
    pub index: u32,
    pub time_seconds: f32,
    pub delta_seconds: f32,
    pub seed: u32,
}

impl WorldFrame {
    #[inline]
    /// Constructs from time.
    pub fn from_time(time_seconds: f32, seed: u32) -> Self {
        let time_seconds = if time_seconds.is_finite() {
            time_seconds.max(0.0)
        } else {
            0.0
        };
        let index = (time_seconds * 60.0).floor().min(u32::MAX as f32) as u32;
        Self {
            index,
            time_seconds,
            delta_seconds: 1.0 / 60.0,
            seed,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WindField {
    pub direction: [f32; 2],
    pub speed: f32,
    pub strength: f32,
}

impl WindField {
    #[inline]
    /// Constructs from telemetry.
    pub fn from_telemetry(telemetry: &SystemTelemetry) -> Self {
        let strength = telemetry.ambient_wind_strength();
        Self {
            direction: [0.94, 0.34],
            speed: 0.8 + telemetry.baking_crystallization * 0.4,
            strength,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EffectEvent {
    pub origin: [f32; 3],
    pub energy: f32,
    pub seed: u32,
    pub priority: u8,
}

impl Default for EffectEvent {
    fn default() -> Self {
        Self {
            origin: [0.0; 3],
            energy: 0.0,
            seed: 0,
            priority: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpawnOutcome {
    Queued,
    QueueOverflowDropped,
    Disabled,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EffectsMode {
    Disabled,
    CpuDegraded,
    Gpu,
}

#[inline]
/// Selects mode.
pub fn select_mode(enabled: bool, gpu_available: bool) -> EffectsMode {
    if !enabled {
        EffectsMode::Disabled
    } else if gpu_available {
        EffectsMode::Gpu
    } else {
        EffectsMode::CpuDegraded
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct EffectSlot {
    velocity: [f32; 3],
    age: f32,
    lifetime: f32,
    priority: u8,
    active: bool,
}

pub struct EffectPool {
    particles: Vec<GpuParticle>,
    slots: Vec<EffectSlot>,
    events: [EffectEvent; MAX_EFFECT_EVENTS],
    event_len: usize,
    next_slot: usize,
    dropped_events: u32,
    seed: u32,
}

impl EffectPool {
    /// Construct the pool once on renderer creation. Capacity is clamped to a
    /// hard ceiling; callers retain their requested config for diagnostics.
    pub fn new(requested_capacity: usize, seed: u32) -> Self {
        let capacity = requested_capacity.min(MAX_AMBIENT_PARTICLES);
        let mut particles = Vec::with_capacity(capacity);
        let mut slots = Vec::with_capacity(capacity);
        for index in 0..capacity {
            let particle_seed = stable_seed(seed, index as u32);
            particles.push(GpuParticle {
                position: initial_position(particle_seed),
                seed: particle_seed,
            });
            slots.push(EffectSlot {
                active: true,
                lifetime: f32::INFINITY,
                ..EffectSlot::default()
            });
        }
        Self {
            particles,
            slots,
            events: [EffectEvent::default(); MAX_EFFECT_EVENTS],
            event_len: 0,
            next_slot: 0,
            dropped_events: 0,
            seed,
        }
    }

    #[inline]
    /// Capacity.
    pub fn capacity(&self) -> usize {
        self.particles.len()
    }

    #[inline]
    /// Particles.
    pub fn particles(&self) -> &[GpuParticle] {
        &self.particles
    }

    #[inline]
    /// Dropped events.
    pub fn dropped_events(&self) -> u32 {
        self.dropped_events
    }

    /// Queue an event without allocating. If the event queue is full, the
    /// event is dropped deterministically and the caller can degrade quietly.
    pub fn emit(&mut self, event: EffectEvent) -> SpawnOutcome {
        if self.particles.is_empty() {
            return SpawnOutcome::Disabled;
        }
        if self.event_len == self.events.len() {
            self.dropped_events = self.dropped_events.saturating_add(1);
            return SpawnOutcome::QueueOverflowDropped;
        }
        self.events[self.event_len] = event;
        self.event_len += 1;
        SpawnOutcome::Queued
    }

    /// Apply queued events and advance CPU-owned effects. This is intended for
    /// event/cold paths; normal ambient wind remains GPU-side and needs no
    /// per-frame upload.
    pub fn update(&mut self, frame: WorldFrame, wind: WindField) {
        let queued = self.event_len;
        for index in 0..queued {
            let event = self.events[index];
            let slot = self.select_slot(event.priority);
            let seed = stable_seed(self.seed ^ frame.seed ^ event.seed, slot as u32);
            self.particles[slot] = GpuParticle {
                position: event.origin,
                seed,
            };
            let phase = unit_float(seed).mul_add(2.0, -1.0);
            self.slots[slot] = EffectSlot {
                velocity: [
                    wind.direction[0] * wind.speed * event.energy,
                    phase * 0.15 * event.energy,
                    wind.direction[1] * wind.speed * event.energy,
                ],
                age: 0.0,
                lifetime: (0.25 + unit_float(seed.rotate_left(7)) * 1.5).max(0.05),
                priority: event.priority,
                active: true,
            };
        }
        self.event_len = 0;

        let dt = frame.delta_seconds.clamp(0.0, 0.25);
        for slot in 0..self.particles.len() {
            let state = &mut self.slots[slot];
            if !state.active || !state.lifetime.is_finite() {
                continue;
            }
            state.age += dt;
            if state.age >= state.lifetime {
                state.active = false;
                continue;
            }
            let particle = &mut self.particles[slot];
            particle.position[0] += state.velocity[0] * dt;
            particle.position[1] += state.velocity[1] * dt;
            particle.position[2] += state.velocity[2] * dt;
        }
    }

    fn select_slot(&mut self, priority: u8) -> usize {
        let capacity = self.slots.len();
        for offset in 0..capacity {
            let index = (self.next_slot + offset) % capacity;
            if !self.slots[index].active {
                self.next_slot = (index + 1) % capacity;
                return index;
            }
        }

        let mut selected = self.next_slot % capacity;
        for offset in 1..capacity {
            let index = (self.next_slot + offset) % capacity;
            let candidate = self.slots[index];
            let current = self.slots[selected];
            if candidate.priority < current.priority
                || (candidate.priority == current.priority && candidate.age > current.age)
            {
                selected = index;
            }
        }
        if self.slots[selected].priority > priority {
            selected = self.next_slot % capacity;
        }
        self.next_slot = (selected + 1) % capacity;
        selected
    }
}

#[inline]
/// `stable` seed.
pub fn stable_seed(seed: u32, index: u32) -> u32 {
    let mut value = seed.wrapping_add(index.wrapping_mul(0x9e37_79b9));
    value = (value ^ (value >> 16)).wrapping_mul(0x85eb_ca6b);
    value = (value ^ (value >> 13)).wrapping_mul(0xc2b2_ae35);
    value ^ (value >> 16)
}

#[inline]
fn unit_float(value: u32) -> f32 {
    (value as f32) / (u32::MAX as f32)
}

#[inline]
fn initial_position(seed: u32) -> [f32; 3] {
    [
        unit_float(stable_seed(seed, 0)).mul_add(2.0, -1.0),
        unit_float(stable_seed(seed, 1)).mul_add(2.0, -1.0),
        unit_float(stable_seed(seed, 2)).mul_add(2.0, -1.0),
    ]
}

#[inline]
fn sanitize_nonneg(value: f32) -> f32 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        0.0
    }
}

#[inline]
fn sanitize_clamped(value: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(lo, hi)
    } else {
        fallback
    }
}

/// Biophysical `.emf` / `IMPO` v2 canopy parameters for zero-RGBA multi-modal queries (`HotZeroHeap`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct EmfCanopyBiophysicsParams {
    pub ewt_g_cm2: f32,
    pub lma_g_cm2: f32,
    pub chlorophyll_ug_cm2: f32,
    pub lai: f32,
    pub char_fraction: f32,
    pub canopy_height_m: f32,
    pub turgor_mpa: f32,
    pub clumping_omega: f32,
}

const _: [(); 32] = [(); std::mem::size_of::<EmfCanopyBiophysicsParams>()];

impl Default for EmfCanopyBiophysicsParams {
    fn default() -> Self {
        Self {
            ewt_g_cm2: 0.015,
            lma_g_cm2: 0.010,
            chlorophyll_ug_cm2: 45.0,
            lai: 3.5,
            char_fraction: 0.0,
            canopy_height_m: 18.0,
            turgor_mpa: 1.2,
            clumping_omega: 0.85,
        }
    }
}

/// Output of direct zero-RGBA SWIR liquid-water and radiative preheating ignition coupling (`HotZeroHeap`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SwirFireIgnitionCoupling {
    pub absorptance_1600nm: f32,
    pub absorptance_2100nm: f32,
    pub fmc_percent: f32,
    pub char_preheat_absorptance_boost: f32,
    pub rothermel_ignition_delay_multiplier: f32,
}

/// Dual-wavelength (`905 nm` NIR vs `1550 nm` SWIR) 8-bin vertical LiDAR waveform return (`HotZeroHeap`).
///
/// Bin `0` is the uppermost crown octile and bin `7` is the lowest crown octile above ground.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct LidarDualWaveformReturn {
    pub waveform_905nm: [f32; 8],
    pub waveform_1550nm: [f32; 8],
    pub ground_return_ratio_905nm: f32,
    pub ground_return_ratio_1550nm: f32,
    pub total_canopy_return_905nm: f32,
    pub total_canopy_return_1550nm: f32,
    pub ground_transmittance_905nm: f32,
    pub ground_transmittance_1550nm: f32,
}

/// Evaluates `1600 nm` / `2100 nm` SWIR liquid-water absorptance, fuel moisture content, char radiative
/// preheating boost, and normalized Rothermel ignition-delay multiplier directly from `.emf` traits.
#[inline]
pub fn query_emf_swir_fire_ignition_coupling(
    params: &EmfCanopyBiophysicsParams,
) -> SwirFireIgnitionCoupling {
    let ewt = sanitize_nonneg(params.ewt_g_cm2);
    let lma = sanitize_nonneg(params.lma_g_cm2).max(1e-4);
    let lai = sanitize_nonneg(params.lai);
    let char_f = sanitize_clamped(params.char_fraction, 0.0, 1.0, 0.0);

    let fmc_percent = (ewt / lma) * 100.0;
    let path_scale = 1.0 + 0.35 * lai;

    let water_abs_1600 = 1.0 - (-22.0 * ewt * path_scale).exp();
    let water_abs_2100 = 1.0 - (-68.0 * ewt * path_scale).exp();
    let dry_1600 = (0.12 + lma * 8.0).clamp(0.12, 0.38);
    let dry_2100 = (0.20 + lma * 10.0).clamp(0.20, 0.48);

    let base_1600 = dry_1600 + (1.0 - dry_1600) * water_abs_1600;
    let base_2100 = dry_2100 + (1.0 - dry_2100) * water_abs_2100;
    let char_preheat_absorptance_boost = char_f * 0.35;

    let absorptance_1600nm =
        (base_1600 + char_preheat_absorptance_boost * (1.0 - base_1600)).clamp(0.0, 0.995);
    let absorptance_2100nm =
        (base_2100 + char_preheat_absorptance_boost * (1.0 - base_2100)).clamp(0.0, 0.999);

    let moisture_frac = (fmc_percent * 0.01).clamp(0.0, 5.0);
    let rothermel_ignition_delay_multiplier =
        ((1.0 + 4.464 * moisture_frac) * (1.0 - 0.30 * char_f)).max(0.5);

    SwirFireIgnitionCoupling {
        absorptance_1600nm,
        absorptance_2100nm,
        fmc_percent,
        char_preheat_absorptance_boost,
        rothermel_ignition_delay_multiplier,
    }
}

/// Synthesizes dual-wavelength `905 nm` (NIR) vs `1550 nm` (SWIR water-absorption) 8-bin vertical
/// LiDAR return waveforms and ground-return energy ratios directly from `.emf` traits (`HotZeroHeap`).
pub fn query_emf_lidar_waveform_return(
    params: &EmfCanopyBiophysicsParams,
    zenith_angle_rad: f32,
) -> LidarDualWaveformReturn {
    const LAD_BIN_WEIGHTS: [f32; 8] = [0.08, 0.17, 0.22, 0.20, 0.15, 0.10, 0.05, 0.03];

    let ewt = sanitize_nonneg(params.ewt_g_cm2);
    let lai = sanitize_nonneg(params.lai);
    let omega = sanitize_clamped(params.clumping_omega, 0.05, 1.5, 0.85);
    let height_m = sanitize_nonneg(params.canopy_height_m);
    let char_f = sanitize_clamped(params.char_fraction, 0.0, 1.0, 0.0);
    let mu = if zenith_angle_rad.is_finite() {
        zenith_angle_rad.cos().max(0.1)
    } else {
        1.0
    };

    if height_m <= 1e-4 || lai <= 0.0 {
        return LidarDualWaveformReturn {
            waveform_905nm: [0.0; 8],
            waveform_1550nm: [0.0; 8],
            ground_return_ratio_905nm: 1.0,
            ground_return_ratio_1550nm: 1.0,
            total_canopy_return_905nm: 0.0,
            total_canopy_return_1550nm: 0.0,
            ground_transmittance_905nm: 1.0,
            ground_transmittance_1550nm: 1.0,
        };
    }

    let omega_905 = (0.88 - 0.55 * char_f - 0.8 * ewt).clamp(0.20, 0.90);
    let rho_905 = 0.52 * omega_905;
    let atten_905 = 1.0 - 0.28 * omega_905;

    let omega_1550 = (0.80 * (-42.0 * ewt).exp() * (1.0 - 0.55 * char_f)).clamp(0.04, 0.80);
    let rho_1550 = 0.52 * omega_1550;
    let atten_1550 = 1.0 + 18.0 * ewt;

    let height_path_scale = (0.85 + 0.15 * (height_m / 20.0).clamp(0.2, 2.0)).clamp(0.85, 1.15);

    let mut waveform_905nm = [0.0f32; 8];
    let mut waveform_1550nm = [0.0f32; 8];
    let mut t_905 = 1.0f32;
    let mut t_1550 = 1.0f32;
    let mut sum_905 = 0.0f32;
    let mut sum_1550 = 0.0f32;

    for bin in 0..8 {
        let bin_lai = lai * LAD_BIN_WEIGHTS[bin];
        let base_tau = (2.0 * 0.5 * omega * bin_lai * height_path_scale) / mu;

        let surv_905 = (-(base_tau * atten_905)).exp();
        let ret_905 = t_905 * (1.0 - surv_905) * rho_905;
        waveform_905nm[bin] = ret_905;
        sum_905 += ret_905;
        t_905 *= surv_905;

        let surv_1550 = (-(base_tau * atten_1550)).exp();
        let ret_1550 = t_1550 * (1.0 - surv_1550) * rho_1550;
        waveform_1550nm[bin] = ret_1550;
        sum_1550 += ret_1550;
        t_1550 *= surv_1550;
    }

    let ground_905 = t_905 * 0.28;
    let ground_1550 = t_1550 * 0.26;
    let ground_return_ratio_905nm = (ground_905 / (sum_905 + ground_905).max(1e-6)).clamp(0.0, 1.0);
    let ground_return_ratio_1550nm =
        (ground_1550 / (sum_1550 + ground_1550).max(1e-6)).clamp(0.0, 1.0);

    LidarDualWaveformReturn {
        waveform_905nm,
        waveform_1550nm,
        ground_return_ratio_905nm,
        ground_return_ratio_1550nm,
        total_canopy_return_905nm: sum_905,
        total_canopy_return_1550nm: sum_1550,
        ground_transmittance_905nm: t_905,
        ground_transmittance_1550nm: t_1550,
    }
}

/// Evaluates ITU-R P.833-style vegetation specific attenuation over `0.3-40 GHz` modulated by liquid
/// water `ewt_g_cm2` and foliage path length `depth_m`, returning `(excess_loss_db, cross_polar_discrimination_db)`.
#[inline]
pub fn query_emf_rf_vegetation_attenuation_db(
    params: &EmfCanopyBiophysicsParams,
    frequency_ghz: f32,
    depth_m: f32,
) -> (f32, f32) {
    let f_ghz = sanitize_clamped(frequency_ghz, 0.3, 40.0, 2.4);
    let d = sanitize_nonneg(depth_m);
    let ewt = sanitize_nonneg(params.ewt_g_cm2);
    let lma = sanitize_nonneg(params.lma_g_cm2);
    let lai = sanitize_nonneg(params.lai);

    let xpd_clear_db = 32.0f32;
    let xpd_floor_db = 4.0f32;
    if d <= 0.0 {
        return (0.0, xpd_clear_db);
    }

    let water_factor = 0.25 + ewt / 0.015;
    let lai_factor = (0.2 + 0.25 * lai).clamp(0.2, 2.5);
    let dry_factor = 1.0 + (lma / 0.05).clamp(0.0, 0.5);

    let gamma_db_per_m = 0.36 * f_ghz.powf(0.68) * water_factor * lai_factor * dry_factor;
    let a_max_db = (11.5 * f_ghz.powf(0.32) * (0.5 + 0.5 * water_factor).min(2.0)).clamp(6.0, 65.0);
    let excess_loss_db = a_max_db * (1.0 - (-(d * gamma_db_per_m) / a_max_db).exp());

    let depolarization =
        (excess_loss_db * 0.85 + 3.5 * (ewt / 0.02) * (1.0 - (-d / 10.0).exp())).max(0.0);
    let xpd_db = (xpd_floor_db + (xpd_clear_db - xpd_floor_db) * (-depolarization / 14.0).exp())
        .clamp(xpd_floor_db, xpd_clear_db);

    (excess_loss_db, xpd_db)
}

/// Evaluates aero-acoustic dipole leaf-flutter sound power from wind, `lai`, `lma_g_cm2`, and `turgor_mpa`,
/// returning `(spl_db_at_10m, peak_freq_hz, bandwidth_hz)`.
#[inline]
pub fn query_emf_canopy_acoustic_rustle(
    params: &EmfCanopyBiophysicsParams,
    wind: &WindField,
) -> (f32, f32, f32) {
    let ewt = sanitize_nonneg(params.ewt_g_cm2);
    let lma = sanitize_nonneg(params.lma_g_cm2).max(1e-4);
    let lai = sanitize_nonneg(params.lai);
    let turgor = sanitize_nonneg(params.turgor_mpa);

    let wind_speed = sanitize_nonneg(wind.speed);
    let wind_strength = sanitize_clamped(wind.strength, 0.0, 2.0, 1.0);
    let effective_wind = wind_speed * (0.5 + 0.5 * wind_strength);

    let turgor_unit = (turgor / 1.2).clamp(0.0, 1.25).min(1.0);
    let ewt_unit = (ewt / 0.015).clamp(0.0, 1.5).min(1.0);
    let green_hydration = (0.65 * turgor_unit + 0.35 * ewt_unit).clamp(0.0, 1.0);
    let dryness = 1.0 - green_hydration;

    let lma_norm = (lma / 0.012).clamp(0.3, 2.0);
    let wind_norm = (effective_wind / 15.0).clamp(0.0, 1.0);

    let peak_freq_hz =
        (2550.0 + 350.0 * (lma_norm - 1.0).clamp(-0.5, 0.7) + 250.0 * wind_norm + 2850.0 * dryness)
            .clamp(1800.0, 7000.0);

    let bandwidth_hz = (peak_freq_hz
        * (0.38 + 0.14 * dryness + 0.10 * wind_norm + 0.05 * (lai / 6.0).clamp(0.0, 1.0)))
    .clamp(600.0, 4500.0);

    if effective_wind <= 0.05 || lai <= 0.0 {
        return (0.0, peak_freq_hz, bandwidth_hz);
    }

    let dry_crisp_gain = 1.0 + 0.6 * dryness;
    let mass_damping = 1.0 / (0.6 + 0.4 * lma_norm);
    let acoustic_power =
        (lai / 3.5) * (effective_wind / 5.0).powf(5.5) * dry_crisp_gain * mass_damping;

    let spl_db_at_10m = if acoustic_power <= 1e-12 {
        0.0
    } else {
        (44.0 + 10.0 * acoustic_power.log10()).clamp(0.0, 110.0)
    };

    (spl_db_at_10m, peak_freq_hz, bandwidth_hz)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_seeds_and_initial_positions_repeat() {
        let first = EffectPool::new(8, DEFAULT_WORLD_SEED);
        let second = EffectPool::new(8, DEFAULT_WORLD_SEED);
        assert_eq!(first.particles(), second.particles());
        assert_ne!(first.particles()[0].seed, first.particles()[1].seed);
    }

    #[test]
    fn capacity_is_bounded_and_event_overflow_is_explicit() {
        let mut pool = EffectPool::new(2, DEFAULT_WORLD_SEED);
        for index in 0..MAX_EFFECT_EVENTS {
            assert_eq!(
                pool.emit(EffectEvent {
                    seed: index as u32,
                    ..EffectEvent::default()
                }),
                SpawnOutcome::Queued
            );
        }
        assert_eq!(
            pool.emit(EffectEvent::default()),
            SpawnOutcome::QueueOverflowDropped
        );
        assert_eq!(pool.dropped_events(), 1);
        assert_eq!(pool.capacity(), 2);
    }

    #[test]
    fn update_is_deterministic_for_same_event_and_frame() {
        let event = EffectEvent {
            origin: [1.0, 2.0, 3.0],
            energy: 0.8,
            seed: 44,
            priority: 2,
        };
        let frame = WorldFrame::from_time(1.0, DEFAULT_WORLD_SEED);
        let wind = WindField {
            direction: [0.8, 0.6],
            speed: 1.0,
            strength: 1.0,
        };
        let mut first = EffectPool::new(4, DEFAULT_WORLD_SEED);
        let mut second = EffectPool::new(4, DEFAULT_WORLD_SEED);
        assert_eq!(first.emit(event), SpawnOutcome::Queued);
        assert_eq!(second.emit(event), SpawnOutcome::Queued);
        first.update(frame, wind);
        second.update(frame, wind);
        assert_eq!(first.particles(), second.particles());
    }

    #[test]
    fn fallback_selection_is_conservative() {
        assert_eq!(select_mode(false, true), EffectsMode::Disabled);
        assert_eq!(select_mode(true, false), EffectsMode::CpuDegraded);
        assert_eq!(select_mode(true, true), EffectsMode::Gpu);
        assert_eq!(
            EffectPool::new(0, DEFAULT_WORLD_SEED).emit(EffectEvent::default()),
            SpawnOutcome::Disabled
        );
    }

    #[test]
    fn swir_fire_coupling_responds_monotonically_to_ewt_and_char() {
        let mut dry = EmfCanopyBiophysicsParams::default();
        dry.ewt_g_cm2 = 0.002;
        dry.lma_g_cm2 = 0.010;
        dry.char_fraction = 0.0;

        let mut wet = dry;
        wet.ewt_g_cm2 = 0.022;

        let c_dry = query_emf_swir_fire_ignition_coupling(&dry);
        let c_wet = query_emf_swir_fire_ignition_coupling(&wet);

        assert!((c_dry.fmc_percent - 20.0).abs() < 1e-3);
        assert!(c_wet.fmc_percent > c_dry.fmc_percent);
        assert!(c_wet.absorptance_1600nm > c_dry.absorptance_1600nm);
        assert!(c_wet.absorptance_2100nm > c_dry.absorptance_2100nm);
        assert!(c_wet.absorptance_2100nm > c_wet.absorptance_1600nm);
        assert!(
            c_wet.rothermel_ignition_delay_multiplier > c_dry.rothermel_ignition_delay_multiplier
        );

        let mut charred = dry;
        charred.char_fraction = 0.85;
        let c_char = query_emf_swir_fire_ignition_coupling(&charred);
        assert!(c_char.char_preheat_absorptance_boost > c_dry.char_preheat_absorptance_boost);
        assert!(c_char.absorptance_1600nm > c_dry.absorptance_1600nm);
        assert!(
            c_char.rothermel_ignition_delay_multiplier < c_dry.rothermel_ignition_delay_multiplier
        );
    }

    #[test]
    fn lidar_waveform_1550_attenuates_strongly_in_wet_canopy_and_high_lai() {
        let mut drought = EmfCanopyBiophysicsParams::default();
        drought.ewt_g_cm2 = 0.002;
        drought.lai = 3.5;

        let mut wet = drought;
        wet.ewt_g_cm2 = 0.025;

        let r_drought = query_emf_lidar_waveform_return(&drought, 0.0);
        let r_wet = query_emf_lidar_waveform_return(&wet, 0.0);

        assert!(r_wet.total_canopy_return_1550nm < r_drought.total_canopy_return_1550nm);
        assert!(r_wet.ground_transmittance_1550nm < r_drought.ground_transmittance_1550nm);
        assert!(r_wet.total_canopy_return_905nm > r_wet.total_canopy_return_1550nm * 1.4);
        assert!(r_drought.waveform_905nm[2] > r_drought.waveform_905nm[7]);

        let mut dense = wet;
        dense.lai = 6.5;
        let r_dense = query_emf_lidar_waveform_return(&dense, 0.0);
        assert!(r_dense.ground_return_ratio_905nm < r_wet.ground_return_ratio_905nm);
        assert!(r_dense.ground_return_ratio_1550nm < r_wet.ground_return_ratio_1550nm);
    }

    #[test]
    fn rf_vegetation_attenuation_scales_monotonically_with_ewt_depth_frequency_and_lai() {
        let mut dry = EmfCanopyBiophysicsParams::default();
        dry.ewt_g_cm2 = 0.003;
        dry.lai = 2.0;

        let mut wet = dry;
        wet.ewt_g_cm2 = 0.025;

        let (loss_clear, xpd_clear) = query_emf_rf_vegetation_attenuation_db(&wet, 5.0, 0.0);
        assert_eq!(loss_clear, 0.0);
        assert_eq!(xpd_clear, 32.0);

        let (loss_dry, xpd_dry) = query_emf_rf_vegetation_attenuation_db(&dry, 5.0, 20.0);
        let (loss_wet, xpd_wet) = query_emf_rf_vegetation_attenuation_db(&wet, 5.0, 20.0);
        assert!(loss_wet > loss_dry);
        assert!(xpd_wet < xpd_dry);

        let (loss_deep, xpd_deep) = query_emf_rf_vegetation_attenuation_db(&wet, 5.0, 45.0);
        assert!(loss_deep > loss_wet);
        assert!(xpd_deep < xpd_wet);

        let (loss_28g, _) = query_emf_rf_vegetation_attenuation_db(&wet, 28.0, 20.0);
        assert!(loss_28g > loss_wet);

        let mut dense = wet;
        dense.lai = 5.5;
        let (loss_dense, _) = query_emf_rf_vegetation_attenuation_db(&dense, 5.0, 20.0);
        assert!(loss_dense > loss_wet);
    }

    #[test]
    fn canopy_acoustic_rustle_shifts_frequency_when_dry_and_scales_with_wind_and_lai() {
        let green = EmfCanopyBiophysicsParams::default();
        let mut dry = green;
        dry.turgor_mpa = 0.05;
        dry.ewt_g_cm2 = 0.002;

        let calm = WindField {
            direction: [1.0, 0.0],
            speed: 0.0,
            strength: 1.0,
        };
        let breeze = WindField {
            direction: [1.0, 0.0],
            speed: 4.0,
            strength: 1.0,
        };
        let gale = WindField {
            direction: [1.0, 0.0],
            speed: 12.0,
            strength: 1.0,
        };

        let (spl_calm, _, _) = query_emf_canopy_acoustic_rustle(&green, &calm);
        assert_eq!(spl_calm, 0.0);

        let (spl_green, freq_green, bw_green) = query_emf_canopy_acoustic_rustle(&green, &breeze);
        let (spl_dry, freq_dry, bw_dry) = query_emf_canopy_acoustic_rustle(&dry, &breeze);
        assert!((2000.0..=3500.0).contains(&freq_green));
        assert!((4000.0..=7000.0).contains(&freq_dry));
        assert!(freq_dry > freq_green);
        assert!(bw_dry > bw_green);
        assert!(spl_dry > spl_green);

        let (spl_gale, _, _) = query_emf_canopy_acoustic_rustle(&green, &gale);
        assert!(spl_gale > spl_green);

        let mut dense = green;
        dense.lai = 6.0;
        let (spl_dense, _, _) = query_emf_canopy_acoustic_rustle(&dense, &breeze);
        assert!(spl_dense > spl_green);
    }
}
