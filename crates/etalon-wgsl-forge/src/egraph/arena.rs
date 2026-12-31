//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Fixed-capacity e-graph arena with deterministic union-find, hashcons, and bounded rebuild.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

pub const DEFAULT_MAX_NODES: usize = 4_096;
pub const DEFAULT_MAX_ECLASSES: usize = 2_048;
pub const DEFAULT_MAX_ITERATIONS: usize = 16;

pub const HARD_MAX_NODES: usize = 65_536;
pub const HARD_MAX_ECLASSES: usize = 32_768;
pub const HARD_MAX_ITERATIONS: usize = 64;

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EClassId(pub u32);

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EConst(pub u32);

impl EConst {
    pub fn from_f32(value: f32) -> Self {
        if value.is_nan() {
            Self(0x7fc0_0000)
        } else {
            Self(value.to_bits())
        }
    }

    pub const fn to_f32(self) -> f32 {
        f32::from_bits(self.0)
    }

    pub const fn is_pos_zero(self) -> bool {
        self.0 == 0x0000_0000
    }

    pub const fn is_one(self) -> bool {
        self.0 == 0x3f80_0000
    }

    pub const fn is_exact_f32(self, value: f32) -> bool {
        self.0 == value.to_bits()
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ENode {
    Var(u32),
    Const(EConst),
    Add(EClassId, EClassId),
    Sub(EClassId, EClassId),
    Mul(EClassId, EClassId),
    Div(EClassId, EClassId),
    Neg(EClassId),
    Fma(EClassId, EClassId, EClassId),
    Pow(EClassId, EClassId),
    Sqrt(EClassId),
    Rsqrt(EClassId),
    Dot(EClassId, EClassId),
    MatMul(EClassId, EClassId),
    MatVec(EClassId, EClassId),
    Sin(EClassId),
    Cos(EClassId),
    Normalize(EClassId),
    CallSubroutine {
        id: u32,
        arg: EClassId,
    },
    UnrolledLoop {
        id: u32,
        trips: u32,
        body: EClassId,
    },
    DynamicLoop {
        id: u32,
        trips_override_id: u32,
        body: EClassId,
    },
}

impl ENode {
    pub fn map_children<F: FnMut(EClassId) -> EClassId>(self, mut f: F) -> Self {
        match self {
            Self::Var(v) => Self::Var(v),
            Self::Const(c) => Self::Const(c),
            Self::Add(a, b) => Self::Add(f(a), f(b)),
            Self::Sub(a, b) => Self::Sub(f(a), f(b)),
            Self::Mul(a, b) => Self::Mul(f(a), f(b)),
            Self::Div(a, b) => Self::Div(f(a), f(b)),
            Self::Neg(a) => Self::Neg(f(a)),
            Self::Fma(a, b, c) => Self::Fma(f(a), f(b), f(c)),
            Self::Pow(a, b) => Self::Pow(f(a), f(b)),
            Self::Sqrt(a) => Self::Sqrt(f(a)),
            Self::Rsqrt(a) => Self::Rsqrt(f(a)),
            Self::Dot(a, b) => Self::Dot(f(a), f(b)),
            Self::MatMul(a, b) => Self::MatMul(f(a), f(b)),
            Self::MatVec(a, b) => Self::MatVec(f(a), f(b)),
            Self::Sin(a) => Self::Sin(f(a)),
            Self::Cos(a) => Self::Cos(f(a)),
            Self::Normalize(a) => Self::Normalize(f(a)),
            Self::CallSubroutine { id, arg } => Self::CallSubroutine { id, arg: f(arg) },
            Self::UnrolledLoop { id, trips, body } => Self::UnrolledLoop {
                id,
                trips,
                body: f(body),
            },
            Self::DynamicLoop {
                id,
                trips_override_id,
                body,
            } => Self::DynamicLoop {
                id,
                trips_override_id,
                body: f(body),
            },
        }
    }

    pub fn for_each_child<F: FnMut(EClassId)>(self, mut f: F) {
        let _ = self.map_children(|c| {
            f(c);
            c
        });
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EGraphLimits {
    pub max_nodes: usize,
    pub max_eclasses: usize,
    pub max_iterations: usize,
}

impl Default for EGraphLimits {
    fn default() -> Self {
        Self {
            max_nodes: DEFAULT_MAX_NODES,
            max_eclasses: DEFAULT_MAX_ECLASSES,
            max_iterations: DEFAULT_MAX_ITERATIONS,
        }
    }
}

impl EGraphLimits {
    pub const fn clamped(self) -> Self {
        let max_nodes = if self.max_nodes == 0 {
            1
        } else if self.max_nodes > HARD_MAX_NODES {
            HARD_MAX_NODES
        } else {
            self.max_nodes
        };
        let max_eclasses = if self.max_eclasses == 0 {
            1
        } else if self.max_eclasses > HARD_MAX_ECLASSES {
            HARD_MAX_ECLASSES
        } else {
            self.max_eclasses
        };
        let max_iterations = if self.max_iterations == 0 {
            1
        } else if self.max_iterations > HARD_MAX_ITERATIONS {
            HARD_MAX_ITERATIONS
        } else {
            self.max_iterations
        };
        Self {
            max_nodes,
            max_eclasses,
            max_iterations,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EGraphStopReason {
    Saturated,
    NodeLimit,
    EClassLimit,
    IterationLimit,
}

#[derive(Clone, Debug)]
pub struct EGraphArena {
    limits: EGraphLimits,
    union_find: Vec<EClassId>,
    memo: BTreeMap<ENode, EClassId>,
    classes: BTreeMap<EClassId, BTreeSet<ENode>>,
    pending: Vec<EClassId>,
    live_nodes: usize,
    stop_reason: Option<EGraphStopReason>,
}

impl EGraphArena {
    pub fn new(limits: EGraphLimits) -> Self {
        let limits = limits.clamped();
        Self {
            limits,
            union_find: Vec::new(),
            memo: BTreeMap::new(),
            classes: BTreeMap::new(),
            pending: Vec::new(),
            live_nodes: 0,
            stop_reason: None,
        }
    }

    pub const fn limits(&self) -> EGraphLimits {
        self.limits
    }

    pub fn node_count(&self) -> usize {
        self.live_nodes
    }

    pub fn eclass_count(&self) -> usize {
        self.classes.len()
    }

    pub fn allocated_eclasses(&self) -> usize {
        self.union_find.len()
    }

    pub const fn stop_reason(&self) -> Option<EGraphStopReason> {
        self.stop_reason
    }

    pub fn classes(&self) -> &BTreeMap<EClassId, BTreeSet<ENode>> {
        &self.classes
    }

    pub fn find(&self, mut id: EClassId) -> EClassId {
        loop {
            let parent = self.union_find[id.0 as usize];
            if parent == id {
                return id;
            }
            id = parent;
        }
    }

    pub fn find_mut(&mut self, id: EClassId) -> EClassId {
        let root = self.find(id);
        let mut cur = id;
        while cur != root {
            let next = self.union_find[cur.0 as usize];
            self.union_find[cur.0 as usize] = root;
            cur = next;
        }
        root
    }

    pub fn canonicalize(&mut self, node: ENode) -> ENode {
        node.map_children(|c| self.find_mut(c))
    }

    pub fn canonicalize_readonly(&self, node: ENode) -> ENode {
        node.map_children(|c| self.find(c))
    }

    pub fn lookup(&self, node: ENode) -> Option<EClassId> {
        let canon = self.canonicalize_readonly(node);
        self.memo.get(&canon).map(|&id| self.find(id))
    }

    pub fn add(&mut self, node: ENode) -> Result<EClassId, EGraphStopReason> {
        let canon = self.canonicalize(node);
        if let Some(&existing) = self.memo.get(&canon) {
            return Ok(self.find_mut(existing));
        }
        if self.live_nodes >= self.limits.max_nodes {
            self.stop_reason = Some(EGraphStopReason::NodeLimit);
            return Err(EGraphStopReason::NodeLimit);
        }
        if self.union_find.len() >= self.limits.max_eclasses {
            self.stop_reason = Some(EGraphStopReason::EClassLimit);
            return Err(EGraphStopReason::EClassLimit);
        }
        let id = EClassId(self.union_find.len() as u32);
        self.union_find.push(id);
        self.memo.insert(canon, id);
        let mut set = BTreeSet::new();
        set.insert(canon);
        self.classes.insert(id, set);
        self.live_nodes += 1;
        Ok(id)
    }

    pub fn union(&mut self, a: EClassId, b: EClassId) -> bool {
        let ra = self.find_mut(a);
        let rb = self.find_mut(b);
        if ra == rb {
            return false;
        }
        let (root, absorbed) = if ra.0 < rb.0 { (ra, rb) } else { (rb, ra) };
        self.union_find[absorbed.0 as usize] = root;
        if let Some(absorbed_nodes) = self.classes.remove(&absorbed) {
            let root_nodes = self.classes.entry(root).or_default();
            for node in absorbed_nodes {
                if !root_nodes.insert(node) {
                    self.live_nodes = self.live_nodes.saturating_sub(1);
                }
            }
        }
        self.pending.push(root);
        true
    }

    pub fn add_and_union(&mut self, class: EClassId, node: ENode) -> Result<bool, EGraphStopReason> {
        let target = self.find_mut(class);
        let new_id = self.add(node)?;
        Ok(self.union(target, new_id))
    }

    pub fn rebuild(&mut self) -> Result<(), EGraphStopReason> {
        let max_passes = self.limits.max_iterations.saturating_mul(4).max(8);
        let mut pass = 0usize;
        while !self.pending.is_empty() {
            if pass >= max_passes {
                self.stop_reason = Some(EGraphStopReason::IterationLimit);
                return Err(EGraphStopReason::IterationLimit);
            }
            pass += 1;
            self.pending.clear();

            let old_classes = core::mem::take(&mut self.classes);
            let mut new_memo: BTreeMap<ENode, EClassId> = BTreeMap::new();
            let mut new_classes: BTreeMap<EClassId, BTreeSet<ENode>> = BTreeMap::new();
            let mut merges: Vec<(EClassId, EClassId)> = Vec::new();

            for (raw_id, nodes) in old_classes {
                let id = self.find_mut(raw_id);
                let dst = new_classes.entry(id).or_default();
                for node in nodes {
                    let canon = node.map_children(|c| self.find_mut(c));
                    dst.insert(canon);
                    if let Some(&prev) = new_memo.get(&canon) {
                        let p_root = self.find_mut(prev);
                        if p_root != id {
                            merges.push((p_root, id));
                        }
                    } else {
                        new_memo.insert(canon, id);
                    }
                }
            }

            let total_live: usize = new_classes.values().map(BTreeSet::len).sum();
            self.classes = new_classes;
            self.memo = new_memo;
            self.live_nodes = total_live;

            for (a, b) in merges {
                let _ = self.union(a, b);
            }
        }
        Ok(())
    }

    pub fn snapshot_nodes(&self) -> Vec<(EClassId, ENode)> {
        let mut out = Vec::with_capacity(self.live_nodes);
        for (&cid, nodes) in &self.classes {
            for &node in nodes {
                out.push((cid, node));
            }
        }
        out
    }

    pub fn find_const_in(&self, class: EClassId) -> Option<EConst> {
        let root = self.find(class);
        self.classes.get(&root)?.iter().find_map(|n| match *n {
            ENode::Const(c) => Some(c),
            _ => None,
        })
    }
}
