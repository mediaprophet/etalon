// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use core::fmt;
use serde::{Deserialize, Serialize};

pub const MAX_REVOLVE_SLOTS: usize = 64;
pub const WDDM_WAVE_TEMPLATE_STRIDE: u32 = 16;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RevolveAction {
    SaveSlot { slot: u16, step: u32 },
    RestoreSlot { slot: u16, step: u32 },
    Advance16 { start_step: u32 },
    Advance1 { step: u32 },
    AdjointStep1 { step: u32 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RevolveError {
    ZeroTotalSteps,
    InvalidSlotCount { slots: u16, max_slots: usize },
    ZeroGridDimension,
}

impl fmt::Display for RevolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for RevolveError {}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RevolveWavePlan {
    pub total_steps: u32,
    pub checkpoint_slots: u16,
    pub repetition_level: u32,
    pub uncheckpointed_bytes: u64,
    pub checkpoint_arena_bytes: u64,
    pub compression_ratio: f64,
    pub total_advance_steps: u64,
    pub advance16_launches: u32,
    pub advance1_launches: u32,
    pub adjoint1_launches: u32,
    pub actions: Vec<RevolveAction>,
}

/// Computes Griewank-Walther binomial capacity beta(s, t) = C(s + t, t).
pub fn binomial_capacity(slots: u16, reps: u32) -> u64 {
    let s = u128::from(slots);
    let t = u128::from(reps);
    let k = s.min(t);
    let n = s + t;
    let mut acc: u128 = 1;
    let mut i: u128 = 1;
    while i <= k {
        acc = acc.saturating_mul(n - k + i) / i;
        if acc >= u128::from(u64::MAX) {
            return u64::MAX;
        }
        i += 1;
    }
    acc as u64
}

pub fn minimal_repetition_level(total_steps: u32, slots: u16) -> u32 {
    if total_steps <= 1 {
        return 0;
    }
    let m = u64::from(total_steps);
    let mut t = 1u32;
    while binomial_capacity(slots, t) < m {
        t += 1;
    }
    t
}

/// Exact Griewank & Walther (2000) minimal forward advance count: E*(m, c) = t*m - C(c + t, t - 1).
pub fn optimal_griewank_walther_advances(total_steps: u32, slots: u16) -> u64 {
    if total_steps <= 1 {
        return 0;
    }
    let t = minimal_repetition_level(total_steps, slots);
    let tm = u64::from(t).saturating_mul(u64::from(total_steps));
    let sub = if t == 0 {
        0
    } else {
        binomial_capacity(slots.saturating_add(1), t - 1)
    };
    tm.saturating_sub(sub)
}

fn choose_griewank_walther_delta(remaining_steps: u32, available_slots: u16) -> u32 {
    debug_assert!(remaining_steps >= 2 && available_slots >= 2);
    let m = u64::from(remaining_steps);
    let t = minimal_repetition_level(remaining_steps, available_slots);
    if t <= 1 {
        return 1;
    }
    let bino1 = binomial_capacity(available_slots, t - 1);
    let bino3 = binomial_capacity(available_slots - 1, t - 1);
    let delta = if m <= bino1.saturating_add(bino3) {
        m.saturating_sub(bino3)
    } else {
        bino1
    };
    (delta as u32).clamp(1, remaining_steps - 1)
}

/// Zero-heap streaming state machine driving `G_wave_fwd_16` and `G_wave_adj_1` (`ADV-18`).
#[derive(Clone, Debug)]
pub struct RevolveStateMachine {
    max_slots: u16,
    fine: u32,
    live_step: u32,
    live_valid: bool,
    ckpt_steps: [u32; MAX_REVOLVE_SLOTS],
    ckpt_len: u16,
    pending_target: Option<u32>,
    pending_save_after_advance: bool,
    pending_adjoint_after_advance: bool,
}

impl RevolveStateMachine {
    pub fn new(total_steps: u32, max_slots: u16) -> Result<Self, RevolveError> {
        if total_steps == 0 {
            return Err(RevolveError::ZeroTotalSteps);
        }
        if max_slots == 0 || usize::from(max_slots) > MAX_REVOLVE_SLOTS {
            return Err(RevolveError::InvalidSlotCount {
                slots: max_slots,
                max_slots: MAX_REVOLVE_SLOTS,
            });
        }
        Ok(Self {
            max_slots,
            fine: total_steps,
            live_step: 0,
            live_valid: true,
            ckpt_steps: [0u32; MAX_REVOLVE_SLOTS],
            ckpt_len: 0,
            pending_target: None,
            pending_save_after_advance: false,
            pending_adjoint_after_advance: false,
        })
    }

    pub fn next_action(&mut self) -> Option<RevolveAction> {
        if self.fine == 0 {
            return None;
        }

        if let Some(target) = self.pending_target {
            if self.live_step < target {
                let rem = target - self.live_step;
                if rem >= WDDM_WAVE_TEMPLATE_STRIDE {
                    let start = self.live_step;
                    self.live_step += WDDM_WAVE_TEMPLATE_STRIDE;
                    return Some(RevolveAction::Advance16 { start_step: start });
                }
                let start = self.live_step;
                self.live_step += 1;
                return Some(RevolveAction::Advance1 { step: start });
            }
            self.pending_target = None;
            if self.pending_save_after_advance {
                self.pending_save_after_advance = false;
                let slot = self.ckpt_len;
                self.ckpt_steps[usize::from(slot)] = self.live_step;
                self.ckpt_len += 1;
                return Some(RevolveAction::SaveSlot {
                    slot,
                    step: self.live_step,
                });
            }
            if self.pending_adjoint_after_advance {
                self.pending_adjoint_after_advance = false;
                let adj_step = self.fine - 1;
                self.fine -= 1;
                self.live_valid = false;
                while self.ckpt_len > 0
                    && self.ckpt_steps[usize::from(self.ckpt_len - 1)] >= self.fine
                {
                    self.ckpt_len -= 1;
                }
                return Some(RevolveAction::AdjointStep1 { step: adj_step });
            }
        }

        if self.ckpt_len == 0 {
            if self.fine == 1 {
                self.fine = 0;
                self.live_valid = false;
                return Some(RevolveAction::AdjointStep1 { step: 0 });
            }
            self.ckpt_steps[0] = 0;
            self.ckpt_len = 1;
            return Some(RevolveAction::SaveSlot { slot: 0, step: 0 });
        }

        let top_idx = usize::from(self.ckpt_len - 1);
        let capo = self.ckpt_steps[top_idx];

        if !self.live_valid || self.live_step != capo {
            self.live_step = capo;
            self.live_valid = true;
            return Some(RevolveAction::RestoreSlot {
                slot: (self.ckpt_len - 1),
                step: capo,
            });
        }

        let m = self.fine - capo;
        if m == 1 {
            self.fine -= 1;
            self.ckpt_len -= 1;
            self.live_valid = false;
            return Some(RevolveAction::AdjointStep1 { step: capo });
        }

        let free_slots = self.max_slots - self.ckpt_len;
        let available_slots = free_slots + 1;
        if available_slots == 1 {
            self.pending_target = Some(self.fine - 1);
            self.pending_adjoint_after_advance = true;
            return self.next_action();
        }

        let delta = choose_griewank_walther_delta(m, available_slots);
        let next_ckpt = capo + delta;
        if next_ckpt == self.fine - 1 && free_slots == 0 {
            self.pending_target = Some(next_ckpt);
            self.pending_adjoint_after_advance = true;
        } else {
            self.pending_target = Some(next_ckpt);
            self.pending_save_after_advance = true;
        }
        self.next_action()
    }
}

pub fn plan_revolve_wavefield(
    total_steps: u32,
    checkpoint_slots: u16,
    grid_dim: [u32; 3],
    bytes_per_cell: u32,
) -> Result<RevolveWavePlan, RevolveError> {
    if grid_dim.contains(&0) || bytes_per_cell == 0 {
        return Err(RevolveError::ZeroGridDimension);
    }
    let mut sm = RevolveStateMachine::new(total_steps, checkpoint_slots)?;
    let mut actions = Vec::new();
    let mut advance16_launches = 0u32;
    let mut advance1_launches = 0u32;
    let mut adjoint1_launches = 0u32;

    while let Some(act) = sm.next_action() {
        match act {
            RevolveAction::Advance16 { .. } => advance16_launches += 1,
            RevolveAction::Advance1 { .. } => advance1_launches += 1,
            RevolveAction::AdjointStep1 { .. } => adjoint1_launches += 1,
            RevolveAction::SaveSlot { .. } | RevolveAction::RestoreSlot { .. } => {}
        }
        actions.push(act);
    }

    let cells = u64::from(grid_dim[0]) * u64::from(grid_dim[1]) * u64::from(grid_dim[2]);
    let per_step_bytes = cells.saturating_mul(u64::from(bytes_per_cell));
    let uncheckpointed_bytes = per_step_bytes.saturating_mul(u64::from(total_steps));
    let checkpoint_arena_bytes = per_step_bytes.saturating_mul(u64::from(checkpoint_slots));
    let compression_ratio = (uncheckpointed_bytes as f64) / (checkpoint_arena_bytes.max(1) as f64);
    let total_advance_steps =
        u64::from(advance16_launches) * u64::from(WDDM_WAVE_TEMPLATE_STRIDE) + u64::from(advance1_launches);

    Ok(RevolveWavePlan {
        total_steps,
        checkpoint_slots,
        repetition_level: minimal_repetition_level(total_steps, checkpoint_slots),
        uncheckpointed_bytes,
        checkpoint_arena_bytes,
        compression_ratio,
        total_advance_steps,
        advance16_launches,
        advance1_launches,
        adjoint1_launches,
        actions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn revolve_k16_t2048_achieves_128x_vram_reduction_and_exact_griewank_walther_bound() {
        let plan = plan_revolve_wavefield(2_048, 16, [128, 128, 128], 16).unwrap();
        assert_eq!(plan.uncheckpointed_bytes, 64 * 1024 * 1024 * 1024);
        assert_eq!(plan.checkpoint_arena_bytes, 512 * 1024 * 1024);
        assert!((plan.compression_ratio - 128.0).abs() < 1.0e-9);
        assert_eq!(plan.repetition_level, 4);
        assert_eq!(plan.adjoint1_launches, 2_048);
        assert_eq!(
            plan.total_advance_steps,
            optimal_griewank_walther_advances(2_048, 16)
        );
        assert!(plan.advance16_launches > 100);
        assert_eq!(
            u64::from(plan.advance16_launches) * 16 + u64::from(plan.advance1_launches),
            plan.total_advance_steps
        );

        // Execute the exact two-template schedule over a dissipative state recurrence
        // and verify bit-identical primal state recovery at all 2,048 reverse steps.
        let step_fn = |s: f64, t: u32| -> f64 { 0.9985 * s + ((t as f64) * 0.017).sin() };
        let mut ground_truth = Vec::with_capacity(2_048);
        let mut cur = 1.25f64;
        for t in 0..2_048u32 {
            ground_truth.push(cur);
            cur = step_fn(cur, t);
        }

        let mut slots = [0.0f64; 16];
        let mut live = 1.25f64;
        let mut expected_adj_step = 2_048u32;

        for act in &plan.actions {
            match *act {
                RevolveAction::SaveSlot { slot, .. } => {
                    slots[usize::from(slot)] = live;
                }
                RevolveAction::RestoreSlot { slot, .. } => {
                    live = slots[usize::from(slot)];
                }
                RevolveAction::Advance16 { start_step } => {
                    for offset in 0..16u32 {
                        live = step_fn(live, start_step + offset);
                    }
                }
                RevolveAction::Advance1 { step } => {
                    live = step_fn(live, step);
                }
                RevolveAction::AdjointStep1 { step } => {
                    expected_adj_step -= 1;
                    assert_eq!(step, expected_adj_step);
                    assert_eq!(live.to_bits(), ground_truth[step as usize].to_bits());
                }
            }
        }
        assert_eq!(expected_adj_step, 0);
    }
}
