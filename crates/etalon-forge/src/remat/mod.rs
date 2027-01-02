// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.

pub mod checkmate_dp;
pub mod revolve;

use serde::{Deserialize, Serialize};

pub use checkmate_dp::{
    extract_dace_containers_from_graph, solve_checkmate_dp, solve_checkmate_remat_for_graph,
    CheckmateRematPlan, DaCeMacroContainer, RematError, MAX_DACE_MACRO_CONTAINERS,
    MAX_REMAT_SOLVER_BUDGET_US,
};
pub use revolve::{
    binomial_capacity, minimal_repetition_level, optimal_griewank_walther_advances,
    plan_revolve_wavefield, RevolveAction, RevolveError, RevolveStateMachine, RevolveWavePlan,
};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RematPolicy {
    SaveArena,
    RecomputeFused,
    RevolveBinomial { slots: u16 },
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MacroContainerKind {
    RmsNormView,
    RopeRotation,
    SwiGluActivation,
    Fp8CastView,
    GemmInputActivation,
    FlashAttnLseFp32,
    ChunkedGdnBoundaryState,
    DualLseAccumulator,
    RevolveWaveGrid { slots: u16 },
    GenericIntermediate,
}

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeviceRoofProfile {
    pub compute_gflops: f64,
    pub hbm_bandwidth_gbps: f64,
}

impl DeviceRoofProfile {
    pub const fn new(compute_gflops: f64, hbm_bandwidth_gbps: f64) -> Self {
        Self {
            compute_gflops,
            hbm_bandwidth_gbps,
        }
    }

    pub const fn h2_desktop_igpu() -> Self {
        Self::new(4_500.0, 120.0)
    }

    pub const fn h3_desktop_dgpu() -> Self {
        Self::new(62_000.0, 672.0)
    }

    pub const fn h4_workstation_l4() -> Self {
        Self::new(121_000.0, 300.0)
    }

    pub const fn h5_hopper_blackwell() -> Self {
        Self::new(989_000.0, 3_350.0)
    }

    #[inline]
    pub fn from_calibrated(gemv_gflops: f64, upload_gbps: f64) -> Self {
        Self {
            compute_gflops: gemv_gflops.max(1.0),
            hbm_bandwidth_gbps: upload_gbps.max(1.0),
        }
    }

    #[inline]
    pub fn balance_flop_per_byte(&self) -> f64 {
        self.compute_gflops.max(1.0) / self.hbm_bandwidth_gbps.max(1.0e-3)
    }

    /// Strategy §3.4: tau_remat(u) = max(FLOPs / (GFLOP/s * 1e9), Bytes_HBM / (BW_HBM * 1e9)).
    #[inline]
    pub fn remat_cost_seconds(&self, flops: u64, hbm_bytes: u64) -> f64 {
        let t_comp = (flops as f64) / (self.compute_gflops.max(1.0) * 1.0e9);
        let t_mem = (hbm_bytes as f64) / (self.hbm_bandwidth_gbps.max(1.0e-3) * 1.0e9);
        t_comp.max(t_mem)
    }

    #[inline]
    pub fn remat_cost_nanos(&self, flops: u64, hbm_bytes: u64) -> u64 {
        let ns = (self.remat_cost_seconds(flops, hbm_bytes) * 1.0e9).ceil();
        if !ns.is_finite() || ns <= 0.0 {
            1
        } else if ns >= (u64::MAX as f64) {
            u64::MAX
        } else {
            ns as u64
        }
    }
}
