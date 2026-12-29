// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0

use super::types::{AliasSlot, FrameGraphError, PassNode, ResourceDesc, ResourceLifetime};
use super::{DEFAULT_VRAM_ALIGNMENT, MAX_ALIAS_SLOTS, MAX_PASSES, MAX_RESOURCES};

pub(super) struct AliasingResult {
    pub lifetimes: [Option<ResourceLifetime>; MAX_RESOURCES],
    pub lifetime_count: usize,
    pub slots: [Option<AliasSlot>; MAX_ALIAS_SLOTS],
    pub slot_count: usize,
    pub non_transient_bytes: u64,
    pub unaliased_transient_bytes: u64,
    pub aliased_transient_bytes: u64,
    pub aligned_aliased_transient_bytes: u64,
}

fn align_up(value: u64, alignment: u64) -> Option<u64> {
    if alignment <= 1 {
        return Some(value);
    }
    let rem = value % alignment;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(alignment - rem)
    }
}

/// Compute per-resource lifetime intervals over the topologically sorted schedule and
/// pack strictly non-overlapping transient targets into shared alias slots.
pub(super) fn compute_lifetimes_and_aliasing(
    resources: &[Option<ResourceDesc>; MAX_RESOURCES],
    resource_count: usize,
    passes: &[Option<PassNode>; MAX_PASSES],
    scheduled_pass_indices: &[usize; MAX_PASSES],
    scheduled_count: usize,
) -> Result<AliasingResult, FrameGraphError> {
    let mut lifetimes = [None; MAX_RESOURCES];
    let mut non_transient_bytes = 0u64;
    let mut unaliased_transient_bytes = 0u64;

    let mut transient_indices = [0usize; MAX_RESOURCES];
    let mut transient_count = 0usize;

    for i in 0..resource_count {
        let Some(desc) = resources[i] else {
            continue;
        };
        let byte_size = desc.byte_size().ok_or(FrameGraphError::ArithmeticOverflow)?;
        if !desc.is_transient {
            non_transient_bytes = non_transient_bytes
                .checked_add(byte_size)
                .ok_or(FrameGraphError::ArithmeticOverflow)?;
        }

        let mut first_write = u16::MAX;
        let mut last_read = 0u16;
        let mut start_pass = u16::MAX;
        let mut end_pass = 0u16;
        let mut used = false;

        for (step, &p_idx) in scheduled_pass_indices[..scheduled_count].iter().enumerate() {
            let Some(pass) = passes[p_idx].as_ref() else {
                continue;
            };
            let step_u16 = step as u16;
            let writes = pass.writes[..pass.write_count]
                .iter()
                .flatten()
                .any(|w| *w == desc.id);
            let reads = pass.reads[..pass.read_count]
                .iter()
                .flatten()
                .any(|r| *r == desc.id);
            if writes || reads {
                used = true;
                start_pass = start_pass.min(step_u16);
                end_pass = end_pass.max(step_u16);
            }
            if writes {
                first_write = first_write.min(step_u16);
            }
            if reads {
                last_read = last_read.max(step_u16);
            }
        }

        if used && desc.is_transient {
            unaliased_transient_bytes = unaliased_transient_bytes
                .checked_add(byte_size)
                .ok_or(FrameGraphError::ArithmeticOverflow)?;
            transient_indices[transient_count] = i;
            transient_count += 1;
        }

        lifetimes[i] = Some(ResourceLifetime {
            id: desc.id,
            first_write: if used && first_write != u16::MAX {
                first_write
            } else {
                0
            },
            last_read: if used { last_read } else { 0 },
            start_pass: if used { start_pass } else { 0 },
            end_pass: if used { end_pass } else { 0 },
            byte_size,
            is_transient: desc.is_transient,
            used,
            alias_slot: None,
            alias_offset_bytes: 0,
        });
    }

    // Insertion sort active transient indices by (start_pass ASC, byte_size DESC, index ASC).
    for i in 1..transient_count {
        let key_idx = transient_indices[i];
        let key_lt = lifetimes[key_idx].unwrap();
        let mut j = i;
        while j > 0 {
            let prev_idx = transient_indices[j - 1];
            let prev_lt = lifetimes[prev_idx].unwrap();
            let swap = prev_lt.start_pass > key_lt.start_pass
                || (prev_lt.start_pass == key_lt.start_pass
                    && prev_lt.byte_size < key_lt.byte_size)
                || (prev_lt.start_pass == key_lt.start_pass
                    && prev_lt.byte_size == key_lt.byte_size
                    && prev_idx > key_idx);
            if swap {
                transient_indices[j] = prev_idx;
                j -= 1;
            } else {
                break;
            }
        }
        transient_indices[j] = key_idx;
    }

    let mut slots: [Option<AliasSlot>; MAX_ALIAS_SLOTS] = [None; MAX_ALIAS_SLOTS];
    let mut slot_count = 0usize;

    for &res_idx in &transient_indices[..transient_count] {
        let Some(lt) = lifetimes[res_idx].as_mut() else {
            continue;
        };
        // Pick the best-fit free slot whose lifetime ended strictly before `lt.start_pass`.
        let mut best_fit: Option<(usize, u64)> = None;
        let mut best_grow: Option<(usize, u64)> = None;
        for (s_idx, slot_opt) in slots[..slot_count].iter().enumerate() {
            let Some(slot) = slot_opt else {
                continue;
            };
            if slot.last_end_pass >= lt.start_pass {
                continue;
            }
            if slot.size_bytes >= lt.byte_size {
                let waste = slot.size_bytes - lt.byte_size;
                if best_fit.is_none_or(|(_, best_w)| waste < best_w) {
                    best_fit = Some((s_idx, waste));
                }
            } else {
                let grow = lt.byte_size - slot.size_bytes;
                if best_grow.is_none_or(|(_, best_g)| grow < best_g) {
                    best_grow = Some((s_idx, grow));
                }
            }
        }

        if let Some((s_idx, _)) = best_fit.or(best_grow) {
            let slot = slots[s_idx].as_mut().unwrap();
            slot.size_bytes = slot.size_bytes.max(lt.byte_size);
            slot.last_end_pass = lt.end_pass;
            slot.member_count = slot.member_count.saturating_add(1);
            lt.alias_slot = Some(slot.slot_index);
        } else if slot_count < MAX_ALIAS_SLOTS {
            let s_idx = slot_count;
            slots[s_idx] = Some(AliasSlot {
                slot_index: s_idx as u16,
                offset_bytes: 0,
                size_bytes: lt.byte_size,
                aligned_size_bytes: 0,
                alignment: DEFAULT_VRAM_ALIGNMENT,
                last_end_pass: lt.end_pass,
                member_count: 1,
            });
            lt.alias_slot = Some(s_idx as u16);
            slot_count += 1;
        } else {
            return Err(FrameGraphError::ResourceLimitExceeded);
        }
    }

    let mut aliased_transient_bytes = 0u64;
    let mut aligned_aliased_transient_bytes = 0u64;
    for slot_opt in &mut slots[..slot_count] {
        if let Some(slot) = slot_opt {
            slot.offset_bytes = aligned_aliased_transient_bytes;
            let aligned = align_up(slot.size_bytes, slot.alignment)
                .ok_or(FrameGraphError::ArithmeticOverflow)?;
            slot.aligned_size_bytes = aligned;
            aliased_transient_bytes = aliased_transient_bytes
                .checked_add(slot.size_bytes)
                .ok_or(FrameGraphError::ArithmeticOverflow)?;
            aligned_aliased_transient_bytes = aligned_aliased_transient_bytes
                .checked_add(aligned)
                .ok_or(FrameGraphError::ArithmeticOverflow)?;
        }
    }

    for lt in lifetimes[..resource_count].iter_mut().flatten() {
        if let Some(s_idx) = lt.alias_slot {
            if let Some(slot) = slots[s_idx as usize] {
                lt.alias_offset_bytes = slot.offset_bytes;
            }
        }
    }

    Ok(AliasingResult {
        lifetimes,
        lifetime_count: resource_count,
        slots,
        slot_count,
        non_transient_bytes,
        unaliased_transient_bytes,
        aliased_transient_bytes,
        aligned_aliased_transient_bytes,
    })
}
