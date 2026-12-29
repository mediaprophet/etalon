// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0

use super::aliasing::compute_lifetimes_and_aliasing;
use super::types::{
    CompiledSchedule, FrameGraphError, FrameResourceId, GroupTransactionOutcome, MultiGpuAffinity,
    PassId, PassNode, PruneReason, QueueAffinity, ResourceDesc, TemporalOutputSchedule,
};
use super::{MAX_ANVIL_TIER, MAX_GROUPS, MAX_PASSES, MAX_RESOURCES};

const _: () = assert!(MAX_PASSES <= 64);

#[derive(Clone, Copy)]
struct GroupRecord {
    id: u32,
    fallback_of: Option<u32>,
    required: bool,
}

fn pass_admitted(pass: &PassNode, active_tier: u8) -> Result<(), PruneReason> {
    if !pass.enabled {
        return Err(PruneReason::Disabled);
    }
    if active_tier < pass.min_tier || active_tier > pass.max_tier {
        return Err(PruneReason::TierOutOfRange);
    }
    if !pass.capability_ok {
        return Err(PruneReason::CapabilityUnsupported);
    }
    Ok(())
}

fn resource_is_external(
    resources: &[Option<ResourceDesc>; MAX_RESOURCES],
    resource_count: usize,
    res_id: FrameResourceId,
) -> bool {
    resources[..resource_count]
        .iter()
        .flatten()
        .any(|r| r.id == res_id && !r.is_transient)
}

fn collect_groups(
    passes: &[Option<PassNode>; MAX_PASSES],
    pass_count: usize,
) -> Result<([Option<GroupRecord>; MAX_GROUPS], usize), FrameGraphError> {
    let mut groups: [Option<GroupRecord>; MAX_GROUPS] = [None; MAX_GROUPS];
    let mut group_count = 0usize;

    for pass in passes[..pass_count].iter().flatten() {
        if pass.min_tier > pass.max_tier || pass.max_tier > MAX_ANVIL_TIER {
            return Err(FrameGraphError::InvalidTierRange {
                min_tier: pass.min_tier,
                max_tier: pass.max_tier,
            });
        }
        let Some(gid) = pass.group_id else {
            continue;
        };
        if pass.fallback_of == Some(gid) {
            return Err(FrameGraphError::InvalidGroupConfiguration { group_id: gid });
        }
        if let Some(existing) = groups[..group_count]
            .iter_mut()
            .flatten()
            .find(|g| g.id == gid)
        {
            if existing.fallback_of != pass.fallback_of {
                return Err(FrameGraphError::InvalidGroupConfiguration { group_id: gid });
            }
            existing.required |= pass.required;
        } else {
            if group_count >= MAX_GROUPS {
                return Err(FrameGraphError::GroupLimitExceeded);
            }
            groups[group_count] = Some(GroupRecord {
                id: gid,
                fallback_of: pass.fallback_of,
                required: pass.required,
            });
            group_count += 1;
        }
    }

    Ok((groups, group_count))
}

fn group_members_admitted(
    passes: &[Option<PassNode>; MAX_PASSES],
    pass_count: usize,
    group_id: u32,
    active_tier: u8,
) -> bool {
    let mut saw_member = false;
    for pass in passes[..pass_count].iter().flatten() {
        if pass.group_id == Some(group_id) {
            saw_member = true;
            if pass_admitted(pass, active_tier).is_err() {
                return false;
            }
        }
    }
    saw_member
}

pub(super) fn compile_graph(
    passes: &[Option<PassNode>; MAX_PASSES],
    pass_count: usize,
    resources: &[Option<ResourceDesc>; MAX_RESOURCES],
    resource_count: usize,
    temporal: TemporalOutputSchedule,
    active_tier: u8,
    vram_target_budget: Option<u64>,
) -> Result<CompiledSchedule, FrameGraphError> {
    if active_tier > MAX_ANVIL_TIER {
        return Err(FrameGraphError::InvalidTierRange {
            min_tier: active_tier,
            max_tier: MAX_ANVIL_TIER,
        });
    }

    let (groups, group_count) = collect_groups(passes, pass_count)?;

    let mut pass_active = [false; MAX_PASSES];
    let mut pass_prune_reason: [Option<PruneReason>; MAX_PASSES] = [None; MAX_PASSES];

    // Step 1: admit ungrouped passes directly.
    for i in 0..pass_count {
        let Some(pass) = passes[i].as_ref() else {
            continue;
        };
        if pass.group_id.is_none() && pass.fallback_of.is_none() {
            match pass_admitted(pass, active_tier) {
                Ok(()) => pass_active[i] = true,
                Err(reason) => pass_prune_reason[i] = Some(reason),
            }
        }
    }

    // Step 2: evaluate atomic primary groups and fallback transactions.
    let mut group_outcomes = [None; MAX_GROUPS];
    let mut group_outcome_count = 0usize;

    for g_idx in 0..group_count {
        let Some(primary) = groups[g_idx] else {
            continue;
        };
        if primary.fallback_of.is_some() {
            continue;
        }
        let primary_ok = group_members_admitted(passes, pass_count, primary.id, active_tier);
        if primary_ok {
            for i in 0..pass_count {
                if let Some(pass) = passes[i].as_ref() {
                    if pass.group_id == Some(primary.id) {
                        pass_active[i] = true;
                    } else if pass.fallback_of == Some(primary.id) {
                        pass_active[i] = false;
                        pass_prune_reason[i] = Some(PruneReason::FallbackUnused);
                    }
                }
            }
            group_outcomes[group_outcome_count] = Some(GroupTransactionOutcome::PrimaryCommitted {
                group_id: primary.id,
            });
            group_outcome_count += 1;
        } else {
            for i in 0..pass_count {
                if let Some(pass) = passes[i].as_ref() {
                    if pass.group_id == Some(primary.id) {
                        pass_active[i] = false;
                        pass_prune_reason[i] = Some(PruneReason::GroupRolledBack);
                    }
                }
            }

            let mut committed_fallback: Option<u32> = None;
            // Named fallback groups referencing primary.id.
            for fb_idx in 0..group_count {
                let Some(fb) = groups[fb_idx] else {
                    continue;
                };
                if fb.fallback_of != Some(primary.id) {
                    continue;
                }
                if committed_fallback.is_none()
                    && group_members_admitted(passes, pass_count, fb.id, active_tier)
                {
                    committed_fallback = Some(fb.id);
                    for i in 0..pass_count {
                        if let Some(pass) = passes[i].as_ref() {
                            if pass.group_id == Some(fb.id) {
                                pass_active[i] = true;
                            }
                        }
                    }
                } else {
                    let reason = if committed_fallback.is_some() {
                        PruneReason::FallbackUnused
                    } else {
                        PruneReason::FallbackFailed
                    };
                    for i in 0..pass_count {
                        if let Some(pass) = passes[i].as_ref() {
                            if pass.group_id == Some(fb.id) {
                                pass_active[i] = false;
                                pass_prune_reason[i] = Some(reason);
                            }
                        }
                    }
                }
            }

            // Also support standalone fallback passes with `group_id: None, fallback_of: Some(primary.id)`.
            let mut committed_standalone: Option<PassId> = None;
            if committed_fallback.is_none() {
                for i in 0..pass_count {
                    if let Some(pass) = passes[i].as_ref() {
                        if pass.group_id.is_none() && pass.fallback_of == Some(primary.id) {
                            match pass_admitted(pass, active_tier) {
                                Ok(()) => {
                                    pass_active[i] = true;
                                    committed_standalone = Some(pass.id);
                                    for j in (i + 1)..pass_count {
                                        if let Some(later) = passes[j].as_ref() {
                                            if later.group_id.is_none()
                                                && later.fallback_of == Some(primary.id)
                                            {
                                                pass_active[j] = false;
                                                pass_prune_reason[j] =
                                                    Some(PruneReason::FallbackUnused);
                                            }
                                        }
                                    }
                                    break;
                                }
                                Err(_) => {
                                    pass_prune_reason[i] = Some(PruneReason::FallbackFailed);
                                }
                            }
                        }
                    }
                }
            } else {
                for i in 0..pass_count {
                    if let Some(pass) = passes[i].as_ref() {
                        if pass.group_id.is_none() && pass.fallback_of == Some(primary.id) {
                            pass_active[i] = false;
                            pass_prune_reason[i] = Some(PruneReason::FallbackUnused);
                        }
                    }
                }
            }

            if let Some(fb_id) = committed_fallback {
                group_outcomes[group_outcome_count] =
                    Some(GroupTransactionOutcome::FallbackCommitted {
                        primary_group_id: primary.id,
                        fallback_group_id: fb_id,
                    });
                group_outcome_count += 1;
            } else if let Some(fb_pass) = committed_standalone {
                group_outcomes[group_outcome_count] =
                    Some(GroupTransactionOutcome::StandaloneFallbackCommitted {
                        primary_group_id: primary.id,
                        fallback_pass: fb_pass,
                    });
                group_outcome_count += 1;
            } else if primary.required {
                return Err(FrameGraphError::GroupFallbackFailed {
                    group_id: primary.id,
                });
            } else {
                group_outcomes[group_outcome_count] =
                    Some(GroupTransactionOutcome::PrunedOptional {
                        group_id: primary.id,
                    });
                group_outcome_count += 1;
            }
        }
    }

    // Fail closed if a fallback pass references a non-existent primary group.
    for i in 0..pass_count {
        if let Some(pass) = passes[i].as_ref() {
            if let Some(target_gid) = pass.fallback_of {
                let primary_exists = groups[..group_count]
                    .iter()
                    .flatten()
                    .any(|g| g.id == target_gid && g.fallback_of.is_none());
                if !primary_exists {
                    return Err(FrameGraphError::InvalidGroupConfiguration {
                        group_id: target_gid,
                    });
                }
            }
        }
    }

    // Collect active and pruned pass lists.
    let mut active_indices = [0usize; MAX_PASSES];
    let mut active_count = 0usize;
    let mut pruned_passes = [None; MAX_PASSES];
    let mut pruned_count = 0usize;
    for i in 0..pass_count {
        let Some(pass) = passes[i].as_ref() else {
            continue;
        };
        if pass_active[i] {
            active_indices[active_count] = i;
            active_count += 1;
        } else {
            let reason = pass_prune_reason[i].unwrap_or(PruneReason::Disabled);
            pruned_passes[pruned_count] = Some((pass.id, reason));
            pruned_count += 1;
        }
    }

    // Step 3: fail-closed missing-producer validation across active passes.
    for &p_idx in &active_indices[..active_count] {
        let pass = passes[p_idx].as_ref().unwrap();
        for read_res in pass.reads[..pass.read_count].iter().flatten() {
            let produced = active_indices[..active_count].iter().any(|&other_idx| {
                if other_idx == p_idx {
                    return false;
                }
                let other = passes[other_idx].as_ref().unwrap();
                other.writes[..other.write_count]
                    .iter()
                    .flatten()
                    .any(|w| w == read_res)
            });
            if !produced && !resource_is_external(resources, resource_count, *read_res) {
                return Err(FrameGraphError::UnsatisfiedDependency);
            }
        }
    }

    // Step 4: deterministic Kahn topological sort over active passes.
    // Directed bitmask adjacency deduplicates edges per (src, dst) pair and orders RAW + WAW hazards.
    let mut adj = [0u64; MAX_PASSES];
    // RAW edges: writer -> reader (deduplicated per (writer, reader) pair).
    for (reader_ai, &reader_p_idx) in active_indices[..active_count].iter().enumerate() {
        let reader = passes[reader_p_idx].as_ref().unwrap();
        for read_slot in reader.reads[..reader.read_count].iter().flatten() {
            for (writer_ai, &writer_p_idx) in active_indices[..active_count].iter().enumerate() {
                if writer_ai == reader_ai {
                    continue;
                }
                let writer = passes[writer_p_idx].as_ref().unwrap();
                if writer.writes[..writer.write_count]
                    .iter()
                    .flatten()
                    .any(|w| w == read_slot)
                {
                    adj[writer_ai] |= 1u64 << reader_ai;
                }
            }
        }
    }
    // WAW edges: sequential writers of the same resource in registration order.
    for (curr_ai, &curr_p_idx) in active_indices[..active_count].iter().enumerate() {
        let curr = passes[curr_p_idx].as_ref().unwrap();
        for write_slot in curr.writes[..curr.write_count].iter().flatten() {
            if let Some(prev_ai) = (0..curr_ai).rev().find(|&prev_ai| {
                let prev = passes[active_indices[prev_ai]].as_ref().unwrap();
                prev.writes[..prev.write_count]
                    .iter()
                    .flatten()
                    .any(|w| w == write_slot)
            }) {
                adj[prev_ai] |= 1u64 << curr_ai;
            }
        }
    }

    let mut in_degrees = [0u16; MAX_PASSES];
    for &out_mask in &adj[..active_count] {
        let mut mask = out_mask;
        while mask != 0 {
            let dst = mask.trailing_zeros() as usize;
            in_degrees[dst] = in_degrees[dst].saturating_add(1);
            mask &= mask - 1;
        }
    }

    let mut schedule_passes = [None; MAX_PASSES];
    let mut scheduled_indices = [0usize; MAX_PASSES];
    let mut pass_queues = [QueueAffinity::Graphics; MAX_PASSES];
    let mut pass_gpu_affinity = [MultiGpuAffinity::Primary; MAX_PASSES];
    let mut pass_groups = [None; MAX_PASSES];
    let mut scheduled_count = 0usize;
    let mut visited = [false; MAX_PASSES];

    while scheduled_count < active_count {
        let mut found = false;
        for (ai, &p_idx) in active_indices[..active_count].iter().enumerate() {
            if !visited[ai] && in_degrees[ai] == 0 {
                visited[ai] = true;
                let pass = passes[p_idx].as_ref().unwrap();
                schedule_passes[scheduled_count] = Some(pass.id);
                scheduled_indices[scheduled_count] = p_idx;
                pass_queues[scheduled_count] = pass.queue_affinity;
                pass_gpu_affinity[scheduled_count] = pass.gpu_affinity;
                pass_groups[scheduled_count] = pass.group_id;
                scheduled_count += 1;
                found = true;

                let mut mask = adj[ai];
                while mask != 0 {
                    let dst = mask.trailing_zeros() as usize;
                    in_degrees[dst] = in_degrees[dst].saturating_sub(1);
                    mask &= mask - 1;
                }
                break;
            }
        }
        if !found {
            return Err(FrameGraphError::CyclicDependency);
        }
    }

    // Step 5: transient VRAM lifetime analysis & slot aliasing.
    let aliasing = compute_lifetimes_and_aliasing(
        resources,
        resource_count,
        passes,
        &scheduled_indices,
        scheduled_count,
    )?;

    let total_resource_bytes = aliasing
        .non_transient_bytes
        .checked_add(aliasing.unaliased_transient_bytes)
        .ok_or(FrameGraphError::ArithmeticOverflow)?;
    let effective_budget_bytes = aliasing
        .non_transient_bytes
        .checked_add(aliasing.aligned_aliased_transient_bytes)
        .ok_or(FrameGraphError::ArithmeticOverflow)?;

    if let Some(budget) = vram_target_budget {
        if effective_budget_bytes > budget {
            return Err(FrameGraphError::BudgetExceeded {
                required: effective_budget_bytes,
                budget,
            });
        }
    }

    Ok(CompiledSchedule {
        passes: schedule_passes,
        pass_queues,
        pass_gpu_affinity,
        pass_groups,
        pass_count: scheduled_count,
        pruned_passes,
        pruned_count,
        group_outcomes,
        group_outcome_count,
        resource_lifetimes: aliasing.lifetimes,
        resource_lifetime_count: aliasing.lifetime_count,
        alias_slots: aliasing.slots,
        alias_slot_count: aliasing.slot_count,
        active_tier,
        unaliased_transient_bytes: aliasing.unaliased_transient_bytes,
        aliased_transient_bytes: aliasing.aliased_transient_bytes,
        aligned_aliased_transient_bytes: aliasing.aligned_aliased_transient_bytes,
        peak_transient_bytes: aliasing.aliased_transient_bytes,
        total_resource_bytes,
        temporal,
    })
}
