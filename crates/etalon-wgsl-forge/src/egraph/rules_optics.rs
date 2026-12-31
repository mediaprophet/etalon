//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Optics, Fresnel/Schlick, spectral quadrature FMA, and guarded trig/normalization rules.

use super::arena::{EClassId, EConst, EGraphArena, EGraphStopReason, ENode};
use super::rules_algebra::RewriteLegality;

enum OpticsAction {
    UnionClass { class: EClassId, target: EClassId },
    AddAndUnion { class: EClassId, node: ENode },
}

pub fn apply_optics_rules(
    arena: &mut EGraphArena,
    legality: RewriteLegality,
) -> Result<bool, EGraphStopReason> {
    if !legality.allows_float_consts() {
        return Ok(false);
    }
    let snapshot = arena.snapshot_nodes();
    let mut actions = Vec::new();
    let mut changed = false;

    for &(cid, node) in &snapshot {
        match node {
            ENode::Pow(x, exp) if legality.allows_identities() => {
                if let Some(c) = arena.find_const_in(exp) {
                    if c.is_exact_f32(2.0) {
                        let x2 = arena.add(ENode::Mul(x, x))?;
                        actions.push(OpticsAction::UnionClass {
                            class: cid,
                            target: x2,
                        });
                    } else if legality.allows_reassoc() && c.is_exact_f32(3.0) {
                        let x2 = arena.add(ENode::Mul(x, x))?;
                        let x3 = arena.add(ENode::Mul(x2, x))?;
                        actions.push(OpticsAction::UnionClass {
                            class: cid,
                            target: x3,
                        });
                    } else if legality.allows_reassoc() && c.is_exact_f32(4.0) {
                        let x2 = arena.add(ENode::Mul(x, x))?;
                        let x4 = arena.add(ENode::Mul(x2, x2))?;
                        actions.push(OpticsAction::UnionClass {
                            class: cid,
                            target: x4,
                        });
                    } else if legality.allows_reassoc() && c.is_exact_f32(5.0) {
                        let x2 = arena.add(ENode::Mul(x, x))?;
                        let x4 = arena.add(ENode::Mul(x2, x2))?;
                        let x5 = arena.add(ENode::Mul(x4, x))?;
                        actions.push(OpticsAction::UnionClass {
                            class: cid,
                            target: x5,
                        });
                    }
                }
            }
            ENode::Sub(a, bc) if legality.allows_fma() => {
                let prod_nodes: Vec<ENode> = arena
                    .classes()
                    .get(&arena.find(bc))
                    .map(|s| s.iter().copied().collect())
                    .unwrap_or_default();
                for prod in prod_nodes {
                    if let ENode::Mul(b, c) = prod {
                        let neg_b = arena.add(ENode::Neg(b))?;
                        actions.push(OpticsAction::AddAndUnion {
                            class: cid,
                            node: ENode::Fma(neg_b, c, a),
                        });
                    }
                }
            }
            ENode::Div(num, den) => {
                let is_one = arena.find_const_in(num).is_some_and(EConst::is_one);
                let den_nodes: Vec<ENode> = arena
                    .classes()
                    .get(&arena.find(den))
                    .map(|s| s.iter().copied().collect())
                    .unwrap_or_default();
                for dn in den_nodes {
                    if let ENode::Sqrt(inner) = dn {
                        if is_one && legality.allows_reassoc() && legality.domain_nonzero_finite {
                            actions.push(OpticsAction::AddAndUnion {
                                class: cid,
                                node: ENode::Rsqrt(inner),
                            });
                        } else if legality.allows_reassoc()
                            && legality.domain_nonzero_finite
                            && is_dot_self(arena, inner, num)
                        {
                            actions.push(OpticsAction::AddAndUnion {
                                class: cid,
                                node: ENode::Normalize(num),
                            });
                        }
                    }
                }
            }
            ENode::Mul(a, b) if legality.domain_nonzero_finite && legality.allows_reassoc() => {
                if matches_rsqrt_dot_self(arena, b, a) {
                    actions.push(OpticsAction::AddAndUnion {
                        class: cid,
                        node: ENode::Normalize(a),
                    });
                } else if matches_rsqrt_dot_self(arena, a, b) {
                    actions.push(OpticsAction::AddAndUnion {
                        class: cid,
                        node: ENode::Normalize(b),
                    });
                }
            }
            ENode::Dot(a, b)
                if legality.domain_nonzero_finite
                    && legality.real_algebra_assumed
                    && arena.find(a) == arena.find(b)
                    && is_normalize(arena, a) =>
            {
                actions.push(OpticsAction::AddAndUnion {
                    class: cid,
                    node: ENode::Const(EConst::from_f32(1.0)),
                });
            }
            ENode::Add(a, b) if legality.real_algebra_assumed && legality.allows_reassoc() => {
                if let (Some(sa), Some(sb)) =
                    (match_trig_square(arena, a), match_trig_square(arena, b))
                {
                    if sa.0 == sb.0 && sa.1 != sb.1 {
                        actions.push(OpticsAction::AddAndUnion {
                            class: cid,
                            node: ENode::Const(EConst::from_f32(1.0)),
                        });
                    }
                }
            }
            _ => {}
        }
    }

    for action in actions {
        match action {
            OpticsAction::UnionClass { class, target } => {
                if arena.union(class, target) {
                    changed = true;
                }
            }
            OpticsAction::AddAndUnion { class, node } => {
                if arena.add_and_union(class, node)? {
                    changed = true;
                }
            }
        }
    }
    Ok(changed)
}

fn is_dot_self(arena: &EGraphArena, candidate: EClassId, vec_class: EClassId) -> bool {
    let target = arena.find(vec_class);
    arena
        .classes()
        .get(&arena.find(candidate))
        .is_some_and(|nodes| {
            nodes.iter().any(|n| match *n {
                ENode::Dot(x, y) => arena.find(x) == target && arena.find(y) == target,
                _ => false,
            })
        })
}

fn matches_rsqrt_dot_self(arena: &EGraphArena, rsqrt_class: EClassId, vec_class: EClassId) -> bool {
    arena
        .classes()
        .get(&arena.find(rsqrt_class))
        .is_some_and(|nodes| {
            nodes.iter().any(|n| match *n {
                ENode::Rsqrt(inner) => is_dot_self(arena, inner, vec_class),
                _ => false,
            })
        })
}

fn is_normalize(arena: &EGraphArena, class: EClassId) -> bool {
    arena
        .classes()
        .get(&arena.find(class))
        .is_some_and(|nodes| nodes.iter().any(|n| matches!(n, ENode::Normalize(_))))
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum TrigKind {
    Sin,
    Cos,
}

fn match_trig_square(arena: &EGraphArena, class: EClassId) -> Option<(EClassId, TrigKind)> {
    let nodes = arena.classes().get(&arena.find(class))?;
    for &node in nodes {
        if let ENode::Mul(x, y) = node {
            if arena.find(x) == arena.find(y) {
                if let Some(inners) = arena.classes().get(&arena.find(x)) {
                    for &inner in inners {
                        match inner {
                            ENode::Sin(arg) => return Some((arena.find(arg), TrigKind::Sin)),
                            ENode::Cos(arg) => return Some((arena.find(arg), TrigKind::Cos)),
                            _ => {}
                        }
                    }
                }
            }
        }
    }
    None
}
