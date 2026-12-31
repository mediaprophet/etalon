//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Arena handle remapping and derivative hoisting rewriter for `uniformity_lattice`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::{
    block_exit_uniformity, join_opt, loop_uniformity_header, ExitUniformity, ExprH,
    UniformityLevel, UniformityStrategy, UniformityTransformKind,
};

fn hoistable(f: &prism::Function, h: ExprH, u: &BTreeSet<usize>, mut_l: &BTreeSet<usize>, d: usize) -> bool {
    if d > 32 { return false; }
    if u.contains(&h.index()) { return true; }
    match &f.expressions[h] {
        prism::Expression::Literal(_) | prism::Expression::Constant(_) | prism::Expression::Override(_)
        | prism::Expression::ZeroValue(_) | prism::Expression::FunctionArgument(_) | prism::Expression::GlobalVariable(_) => true,
        prism::Expression::LocalVariable(lv) => !mut_l.contains(&lv.index()),
        prism::Expression::Compose { components, .. } => components.iter().all(|c| hoistable(f, *c, u, mut_l, d + 1)),
        prism::Expression::Access { base, index } | prism::Expression::Binary { left: base, right: index, .. } => {
            hoistable(f, *base, u, mut_l, d + 1) && hoistable(f, *index, u, mut_l, d + 1)
        }
        prism::Expression::AccessIndex { base, .. } | prism::Expression::Splat { value: base, .. }
        | prism::Expression::Swizzle { vector: base, .. } | prism::Expression::Unary { expr: base, .. }
        | prism::Expression::As { expr: base, .. } | prism::Expression::Relational { argument: base, .. } => hoistable(f, *base, u, mut_l, d + 1),
        prism::Expression::Select { condition, accept, reject } => [condition, accept, reject].into_iter().all(|x| hoistable(f, *x, u, mut_l, d + 1)),
        prism::Expression::Math { arg, arg1, arg2, arg3, .. } => [Some(*arg), *arg1, *arg2, *arg3].into_iter().flatten().all(|x| hoistable(f, x, u, mut_l, d + 1)),
        _ => false,
    }
}

fn map_expr_handles(expr: &mut prism::Expression, f: &mut dyn FnMut(&mut ExprH)) {
    match expr {
        prism::Expression::Compose { components, .. } => for c in components { f(c); },
        prism::Expression::Access { base, index } | prism::Expression::Binary { left: base, right: index, .. } => { f(base); f(index); }
        prism::Expression::AccessIndex { base, .. } | prism::Expression::Splat { value: base, .. }
        | prism::Expression::Swizzle { vector: base, .. } | prism::Expression::Load { pointer: base }
        | prism::Expression::Unary { expr: base, .. } | prism::Expression::Derivative { expr: base, .. }
        | prism::Expression::Relational { argument: base, .. } | prism::Expression::As { expr: base, .. }
        | prism::Expression::ArrayLength(base) | prism::Expression::RayQueryVertexPositions { query: base, .. }
        | prism::Expression::RayQueryGetIntersection { query: base, .. } => f(base),
        prism::Expression::ImageQuery { image, query } => {
            f(image);
            if let prism::ImageQuery::Size { level: Some(l) } = query { f(l); }
        }
        prism::Expression::Select { condition: a, accept: b, reject: c }
        | prism::Expression::CooperativeMultiplyAdd { a, b, c } => { f(a); f(b); f(c); }
        prism::Expression::CooperativeLoad { data, .. } => { f(&mut data.pointer); f(&mut data.stride); }
        prism::Expression::Math { arg, arg1, arg2, arg3, .. } => { f(arg); for opt in [arg1, arg2, arg3].into_iter().flatten() { f(opt); } }
        prism::Expression::ImageSample { image, sampler, coordinate, array_index, offset, level, depth_ref, .. } => {
            f(image); f(sampler); f(coordinate);
            if let Some(a) = array_index { f(a); }
            if let Some(o) = offset { f(o); }
            if let Some(d) = depth_ref { f(d); }
            match level { prism::SampleLevel::Exact(x) | prism::SampleLevel::Bias(x) => f(x), prism::SampleLevel::Gradient { x, y } => { f(x); f(y); } _ => {} }
        }
        prism::Expression::ImageLoad { image, coordinate, array_index, sample, level } => {
            f(image); f(coordinate);
            for opt in [array_index, sample, level].into_iter().flatten() { f(opt); }
        }
        _ => {}
    }
}

fn map_stmt_handles(stmt: &mut prism::Statement, handles: &[ExprH], insert_at: usize, delta: usize, out: &mut Vec<prism::Statement>) {
    let shift = |h: &mut ExprH| { if h.index() >= insert_at { *h = handles[h.index() + delta]; } };
    let rof = |lo: usize, hi: usize| prism::Range::new_from_bounds(handles[lo], handles[hi]);
    match stmt {
        prism::Statement::Emit(range) => {
            if let Some((first, last)) = range.first_and_last() {
                let (lo, hi) = (first.index(), last.index());
                if hi < insert_at { out.push(stmt.clone()); }
                else if lo >= insert_at { out.push(prism::Statement::Emit(rof(lo + delta, hi + delta))); }
                else { out.push(prism::Statement::Emit(rof(lo, insert_at - 1))); out.push(prism::Statement::Emit(rof(insert_at + delta, hi + delta))); }
            }
            return;
        }
        prism::Statement::Block(b) => rewrite_block(b, handles, insert_at, delta),
        prism::Statement::If { condition, accept, reject } => { shift(condition); rewrite_block(accept, handles, insert_at, delta); rewrite_block(reject, handles, insert_at, delta); }
        prism::Statement::Switch { selector, cases } => { shift(selector); for c in cases { rewrite_block(&mut c.body, handles, insert_at, delta); } }
        prism::Statement::Loop { body, continuing, break_if } => { rewrite_block(body, handles, insert_at, delta); rewrite_block(continuing, handles, insert_at, delta); if let Some(b) = break_if { shift(b); } }
        prism::Statement::Return { value: Some(v) } => shift(v),
        prism::Statement::Store { pointer, value } | prism::Statement::WorkGroupUniformLoad { pointer, result: value } => { shift(pointer); shift(value); }
        prism::Statement::ImageStore { image, coordinate, array_index, value } => { shift(image); shift(coordinate); if let Some(a) = array_index { shift(a); } shift(value); }
        prism::Statement::ImageAtomic { image, coordinate, array_index, fun, value } => {
            shift(image); shift(coordinate); if let Some(a) = array_index { shift(a); }
            if let prism::AtomicFunction::Exchange { compare: Some(cmp) } = fun { shift(cmp); }
            shift(value);
        }
        prism::Statement::Atomic { pointer, fun, value, result } => {
            shift(pointer);
            if let prism::AtomicFunction::Exchange { compare: Some(cmp) } = fun { shift(cmp); }
            shift(value);
            if let Some(r) = result { shift(r); }
        }
        prism::Statement::Call { arguments, result, .. } => { for a in arguments { shift(a); } if let Some(r) = result { shift(r); } }
        prism::Statement::DebugPrintf { arguments, .. } => for a in arguments { shift(a); },
        prism::Statement::SubgroupBallot { result, predicate } => { shift(result); if let Some(p) = predicate { shift(p); } }
        prism::Statement::SubgroupGather { mode, argument, result } => {
            if let prism::GatherMode::Broadcast(h) | prism::GatherMode::Shuffle(h) | prism::GatherMode::ShuffleDown(h)
            | prism::GatherMode::ShuffleUp(h) | prism::GatherMode::ShuffleXor(h) | prism::GatherMode::QuadBroadcast(h) = mode { shift(h); }
            shift(argument); shift(result);
        }
        prism::Statement::SubgroupCollectiveOperation { argument, result, .. } => { shift(argument); shift(result); }
        prism::Statement::CooperativeStore { target, data } => { shift(target); shift(&mut data.pointer); shift(&mut data.stride); }
        prism::Statement::RayQuery { query, fun } => {
            shift(query);
            match fun {
                prism::RayQueryFunction::Initialize { acceleration_structure, descriptor } => { shift(acceleration_structure); shift(descriptor); }
                prism::RayQueryFunction::Proceed { result } => shift(result),
                prism::RayQueryFunction::GenerateIntersection { hit_t } => shift(hit_t),
                _ => {}
            }
        }
        prism::Statement::RayPipelineFunction(prism::RayPipelineFunction::TraceRay { acceleration_structure, descriptor, payload }) => {
            shift(acceleration_structure); shift(descriptor); shift(payload);
        }
        _ => {}
    }
    out.push(stmt.clone());
}

fn rewrite_block(b: &mut prism::Block, handles: &[ExprH], insert_at: usize, delta: usize) {
    let mut rebuilt = Vec::with_capacity(b.len());
    for (mut st, _) in std::mem::take(b).span_into_iter() { map_stmt_handles(&mut st, handles, insert_at, delta, &mut rebuilt); }
    *b = prism::Block::from_vec(rebuilt);
}

fn splice_hoisted(
    f: &mut prism::Function,
    prefix: &mut Vec<prism::Statement>,
    pending: &mut prism::Statement,
    rem: &mut Vec<prism::Statement>,
    insert_at: usize,
    hoisted: &[(prism::Expression, BTreeMap<usize, usize>)],
) -> (Vec<ExprH>, prism::Range<prism::Expression>) {
    let delta = hoisted.len();
    let old: Vec<_> = f.expressions.iter().map(|(h, e)| (e.clone(), f.expressions.get_span(h))).collect();
    let (mut dummy, mut old_h, mut handles, mut out_a) = (prism::Arena::new(), Vec::with_capacity(old.len() + delta), Vec::with_capacity(old.len() + delta), prism::Arena::new());
    for _ in 0..old.len() + delta { old_h.push(dummy.append(prism::Expression::Literal(prism::Literal::U32(0)), prism::Span::UNDEFINED)); }
    for (mut e, s) in old.iter().take(insert_at).cloned() { map_expr_handles(&mut e, &mut |h| if h.index() >= insert_at { *h = old_h[h.index() + delta]; }); handles.push(out_a.append(e, s)); }
    for (e, ov) in hoisted {
        let mut ex = e.clone();
        map_expr_handles(&mut ex, &mut |h| if let Some(&ni) = ov.get(&h.index()) { *h = handles[ni]; } else if h.index() >= insert_at { *h = old_h[h.index() + delta]; });
        handles.push(out_a.append(ex, prism::Span::UNDEFINED));
    }
    for (mut e, s) in old.into_iter().skip(insert_at) { map_expr_handles(&mut e, &mut |h| if h.index() >= insert_at { *h = old_h[h.index() + delta]; }); handles.push(out_a.append(e, s)); }
    f.expressions = out_a;
    for (mut h, name) in std::mem::take(&mut f.named_expressions) { if h.index() >= insert_at { h = handles[h.index() + delta]; } f.named_expressions.insert(h, name); }
    for (_, lv) in f.local_variables.iter_mut() { if let Some(init) = &mut lv.init { if init.index() >= insert_at { *init = handles[init.index() + delta]; } } }
    let rvec = |v: &mut Vec<prism::Statement>| { let mut o = Vec::with_capacity(v.len()); for mut st in std::mem::take(v) { map_stmt_handles(&mut st, &handles, insert_at, delta, &mut o); } *v = o; };
    rvec(prefix); rvec(rem);
    let mut po = Vec::new(); map_stmt_handles(pending, &handles, insert_at, delta, &mut po);
    if let Some(first) = po.into_iter().next() { *pending = first; }
    let er = prism::Range::new_from_bounds(handles[insert_at], handles[insert_at + delta - 1]);
    (handles, er)
}

fn collect_branch(b: &prism::Block, f: &prism::Function, mut_l: &mut BTreeSet<usize>, samples: &mut Vec<usize>) {
    for st in b.iter() {
        match st {
            prism::Statement::Emit(r) => for h in r.clone() {
                if matches!(f.expressions[h], prism::Expression::ImageSample { gather: None, level: prism::SampleLevel::Auto | prism::SampleLevel::Bias(_), .. }) {
                    samples.push(h.index());
                }
            },
            prism::Statement::Store { pointer, .. } => {
                let mut root = *pointer;
                while let Ok(e) = f.expressions.try_get(root) {
                    match e {
                        prism::Expression::Access { base, .. } | prism::Expression::AccessIndex { base, .. } => root = *base,
                        prism::Expression::LocalVariable(lv) => { mut_l.insert(lv.index()); break; }
                        _ => break,
                    }
                }
            }
            prism::Statement::Block(i) => collect_branch(i, f, mut_l, samples),
            prism::Statement::If { accept, reject, .. } => { collect_branch(accept, f, mut_l, samples); collect_branch(reject, f, mut_l, samples); }
            prism::Statement::Switch { cases, .. } => for c in cases { collect_branch(&c.body, f, mut_l, samples); },
            prism::Statement::Loop { body, continuing, .. } => { collect_branch(body, f, mut_l, samples); collect_branch(continuing, f, mut_l, samples); }
            _ => {}
        }
    }
}

fn build_hoisted(f: &prism::Function, coord: ExprH, u: &BTreeSet<usize>, insert_at: usize) -> (Vec<(prism::Expression, BTreeMap<usize, usize>)>, usize, usize, usize) {
    let (mut out, mut map) = (Vec::new(), BTreeMap::new());
    fn visit(f: &prism::Function, h: ExprH, u: &BTreeSet<usize>, ins: usize, map: &mut BTreeMap<usize, usize>, out: &mut Vec<(prism::Expression, BTreeMap<usize, usize>)>) -> usize {
        if u.contains(&h.index()) || f.expressions[h].needs_pre_emit() { return h.index(); }
        if let Some(&ni) = map.get(&h.index()) { return ni; }
        let mut ex = f.expressions[h].clone();
        let mut ov = BTreeMap::new();
        map_expr_handles(&mut ex, &mut |sub| { ov.insert(sub.index(), visit(f, *sub, u, ins, map, out)); });
        let ni = ins + out.len(); map.insert(h.index(), ni); out.push((ex, ov)); ni
    }
    let uc = visit(f, coord, u, insert_at, &mut map, &mut out);
    let dx = insert_at + out.len();
    let mut dov = BTreeMap::new(); dov.insert(coord.index(), uc);
    out.push((prism::Expression::Derivative { axis: prism::DerivativeAxis::X, ctrl: prism::DerivativeControl::None, expr: coord }, dov.clone()));
    let dy = insert_at + out.len();
    out.push((prism::Expression::Derivative { axis: prism::DerivativeAxis::Y, ctrl: prism::DerivativeControl::None, expr: coord }, dov));
    (out, uc, dx, dy)
}

fn lower_nested_blk(
    blk: &prism::Block,
    func: &mut prism::Function,
    levels: &[UniformityLevel],
    ctrl: UniformityLevel,
    fn_idx: usize,
    fn_kill: &BTreeMap<usize, UniformityLevel>,
    rewritten: &mut Vec<UniformityTransformKind>,
) -> (ExitUniformity, UniformityLevel) {
    let g = |x: ExprH| levels.get(x.index()).copied().unwrap_or(UniformityLevel::Varying);
    let (mut exit, mut taint, mut cur) = (ExitUniformity::default(), UniformityLevel::Uniform, ctrl);
    for st in blk.iter() {
        match st {
            prism::Statement::Emit(r) if !cur.is_uniform() => for h in r.clone() {
                if let prism::Expression::ImageSample { gather: None, level: lvl @ (prism::SampleLevel::Auto | prism::SampleLevel::Bias(_)), .. } = &mut func.expressions[h] {
                    *lvl = prism::SampleLevel::Zero;
                    rewritten.push(UniformityTransformKind::ExplicitLevelZero { function_index: fn_idx, sample_expr: h.index() });
                }
            },
            prism::Statement::Block(i) => {
                let (ex, ti) = lower_nested_blk(i, func, levels, cur, fn_idx, fn_kill, rewritten);
                exit = exit.join(ex); taint = taint.join(ti);
                if let Some(t) = join_opt(ex.non_loop_exit(), join_opt(ex.brk, ex.cont)) { taint = taint.join(t); }
                cur = ctrl.join(taint);
            }
            prism::Statement::If { condition, accept, reject } => {
                let nc = cur.join(g(*condition));
                let (ea, ta) = lower_nested_blk(accept, func, levels, nc, fn_idx, fn_kill, rewritten);
                let (er, tr) = lower_nested_blk(reject, func, levels, nc, fn_idx, fn_kill, rewritten);
                let ex = ea.join(er); exit = exit.join(ex); taint = taint.join(ta).join(tr);
                if let Some(t) = join_opt(ex.non_loop_exit(), join_opt(ex.brk, ex.cont)) { taint = taint.join(t); }
                cur = ctrl.join(taint);
            }
            prism::Statement::Switch { selector, cases } => {
                let nc = cur.join(g(*selector));
                let (mut ex, mut fall_taint, mut sw_taint) = (ExitUniformity::default(), UniformityLevel::Uniform, UniformityLevel::Uniform);
                for c in cases {
                    let (ec, tc) = lower_nested_blk(&c.body, func, levels, nc.join(fall_taint), fn_idx, fn_kill, rewritten);
                    ex = ex.join(ec); sw_taint = sw_taint.join(tc);
                    fall_taint = if c.fall_through { join_opt(ec.non_loop_exit(), join_opt(ec.brk, ec.cont)).map_or(fall_taint.join(tc), |t| fall_taint.join(tc).join(t)) } else { UniformityLevel::Uniform };
                }
                exit = exit.join(ExitUniformity { brk: None, ..ex }); taint = taint.join(sw_taint);
                if let Some(t) = join_opt(ex.non_loop_exit(), ex.cont) { taint = taint.join(t); }
                cur = ctrl.join(taint);
            }
            prism::Statement::Loop { body, continuing, break_if } => {
                let (hdr, cont_c, lex) = loop_uniformity_header(body, continuing, *break_if, levels, cur, fn_kill);
                let ex = lower_nested_blk(body, func, levels, hdr, fn_idx, fn_kill, rewritten).0
                    .join(lower_nested_blk(continuing, func, levels, cont_c, fn_idx, fn_kill, rewritten).0);
                exit = exit.join(ex.without_loop());
                taint = taint.join(join_opt(ex.non_loop_exit(), join_opt(ex.brk, lex.brk)).unwrap_or(hdr));
                cur = ctrl.join(taint);
            }
            prism::Statement::Return { .. } => { exit.ret = join_opt(exit.ret, Some(cur)); taint = taint.join(cur); }
            prism::Statement::Kill => { exit.kill = join_opt(exit.kill, Some(cur)); taint = taint.join(cur); }
            prism::Statement::Break => { exit.brk = join_opt(exit.brk, Some(cur)); taint = taint.join(cur); }
            prism::Statement::Continue => { exit.cont = join_opt(exit.cont, Some(cur)); taint = taint.join(cur); }
            prism::Statement::Call { function, .. } => if let Some(&kl) = fn_kill.get(&function.index()) {
                let t = cur.join(kl); exit.kill = join_opt(exit.kill, Some(t)); taint = taint.join(t); cur = ctrl.join(taint);
            },
            _ => {}
        }
    }
    (exit, taint)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn rewrite_fn(
    types: &prism::UniqueArena<prism::Type>,
    globals: &prism::Arena<prism::GlobalVariable>,
    func: &mut prism::Function,
    fn_idx: usize,
    levels: &mut Vec<UniformityLevel>,
    allow_d: bool,
    strategy: UniformityStrategy,
    entry_ctrl: UniformityLevel,
    fn_kill: &BTreeMap<usize, UniformityLevel>,
    rewritten: &mut Vec<UniformityTransformKind>,
) {
    let can_grad = |f: &prism::Function, img: ExprH| matches!(f.expressions[img], prism::Expression::GlobalVariable(gv) if matches!(types[globals[gv].ty].inner, prism::TypeInner::Image { dim: prism::ImageDimension::D2 | prism::ImageDimension::D3 | prism::ImageDimension::Cube, class: prism::ImageClass::Sampled { multi: false, .. }, .. }));
    let (mut u_emit, mut new_stmts, mut ctrl) = (BTreeSet::new(), Vec::with_capacity(func.body.len()), entry_ctrl);
    let mut pq: VecDeque<prism::Statement> = std::mem::take(&mut func.body).span_into_iter().map(|(s, _)| s).collect();
    while let Some(mut stmt) = pq.pop_front() {
        if let prism::Statement::Block(b) = stmt {
            for s in b.span_into_iter().map(|(s, _)| s).collect::<Vec<_>>().into_iter().rev() { pq.push_front(s); }
            continue;
        }
        let g = |x: ExprH| levels.get(x.index()).copied().unwrap_or(UniformityLevel::Varying);
        if let prism::Statement::Call { function, .. } = &stmt {
            if let Some(&kl) = fn_kill.get(&function.index()) { ctrl = ctrl.join(kl); }
            new_stmts.push(stmt);
            continue;
        }
        let (post_taint, bctrl) = match &stmt {
            prism::Statement::If { condition, accept, reject } => {
                let nc = ctrl.join(g(*condition));
                let (ea, ta) = block_exit_uniformity(accept, levels, nc, fn_kill);
                let (er, tr) = block_exit_uniformity(reject, levels, nc, fn_kill);
                let ex = ea.join(er);
                let t = join_opt(ex.non_loop_exit(), join_opt(ex.brk, ex.cont)).map_or(ta.join(tr), |x| ta.join(tr).join(x));
                (Some(t), nc)
            }
            prism::Statement::Switch { selector, cases } => {
                let nc = ctrl.join(g(*selector));
                let (mut ex, mut fall_taint, mut sw_taint) = (ExitUniformity::default(), UniformityLevel::Uniform, UniformityLevel::Uniform);
                for c in cases {
                    let (ec, tc) = block_exit_uniformity(&c.body, levels, nc.join(fall_taint), fn_kill);
                    ex = ex.join(ec); sw_taint = sw_taint.join(tc);
                    fall_taint = if c.fall_through { join_opt(ec.non_loop_exit(), join_opt(ec.brk, ec.cont)).map_or(fall_taint.join(tc), |t| fall_taint.join(tc).join(t)) } else { UniformityLevel::Uniform };
                }
                let t = join_opt(ex.non_loop_exit(), ex.cont).map_or(sw_taint, |x| sw_taint.join(x));
                (Some(t), nc)
            }
            prism::Statement::Loop { body, continuing, break_if } => {
                let (hdr, _, ex) = loop_uniformity_header(body, continuing, *break_if, levels, ctrl, fn_kill);
                (Some(join_opt(ex.non_loop_exit(), ex.brk).unwrap_or(hdr)), hdr)
            }
            _ => (None, ctrl),
        };
        if let prism::Statement::Emit(range) = &stmt {
            for h in range.clone() {
                if ctrl.is_uniform() { u_emit.insert(h.index()); }
                else if let prism::Expression::ImageSample { gather: None, level: lvl @ (prism::SampleLevel::Auto | prism::SampleLevel::Bias(_)), .. } = &mut func.expressions[h] {
                    *lvl = prism::SampleLevel::Zero;
                    rewritten.push(UniformityTransformKind::ExplicitLevelZero { function_index: fn_idx, sample_expr: h.index() });
                }
            }
            new_stmts.push(stmt);
            continue;
        }
        let is_branch = matches!(stmt, prism::Statement::If { .. } | prism::Statement::Switch { .. } | prism::Statement::Loop { .. });
        if is_branch && !bctrl.is_uniform() {
            let (mut mutated, mut targets) = (BTreeSet::new(), Vec::new());
            match &stmt {
                prism::Statement::If { accept, reject, .. } => { collect_branch(accept, func, &mut mutated, &mut targets); collect_branch(reject, func, &mut mutated, &mut targets); }
                prism::Statement::Switch { cases, .. } => for c in cases { collect_branch(&c.body, func, &mut mutated, &mut targets); },
                prism::Statement::Loop { body, continuing, .. } => { collect_branch(body, func, &mut mutated, &mut targets); collect_branch(continuing, func, &mut mutated, &mut targets); },
                _ => {}
            }
            targets.sort_unstable();
            for ti in 0..targets.len() {
                let ins = targets[ti];
                let Some((sh, _)) = func.expressions.iter().nth(ins) else { continue; };
                let prism::Expression::ImageSample { image, coordinate, depth_ref, .. } = func.expressions[sh] else { continue; };
                if ctrl.is_uniform() && allow_d && strategy == UniformityStrategy::HoistDerivativesToSampleGrad && depth_ref.is_none() && can_grad(func, image) && hoistable(func, coordinate, &u_emit, &mutated, 0) {
                    let (hoisted, uc, dx, dy) = build_hoisted(func, coordinate, &u_emit, ins);
                    let delta = hoisted.len();
                    let mut rem: Vec<_> = pq.drain(..).collect();
                    let (handles, er) = splice_hoisted(func, &mut new_stmts, &mut stmt, &mut rem, ins, &hoisted);
                    pq.extend(rem);
                    // Keep expression uniformity levels aligned with the spliced arena indices.
                    levels.splice(ins..ins, std::iter::repeat_n(UniformityLevel::Varying, delta));
                    u_emit = u_emit.iter().map(|&i| if i >= ins { i + delta } else { i }).collect();
                    for h in er.clone() { u_emit.insert(h.index()); }
                    for later in &mut targets[ti + 1..] { if *later >= ins { *later += delta; } }
                    let nsh = handles[ins + delta];
                    if let prism::Expression::ImageSample { level, .. } = &mut func.expressions[nsh] {
                        *level = prism::SampleLevel::Gradient { x: handles[dx], y: handles[dy] };
                    }
                    new_stmts.push(prism::Statement::Emit(er));
                    rewritten.push(UniformityTransformKind::HoistedGrad { function_index: fn_idx, sample_expr: nsh.index(), coord_expr: uc, dpdx_expr: dx, dpdy_expr: dy });
                } else {
                    if let prism::Expression::ImageSample { level, .. } = &mut func.expressions[sh] { *level = prism::SampleLevel::Zero; }
                    rewritten.push(UniformityTransformKind::ExplicitLevelZero { function_index: fn_idx, sample_expr: ins });
                }
            }
            if let Some(t) = post_taint { ctrl = ctrl.join(t); }
        } else if is_branch && bctrl.is_uniform() {
            match &stmt {
                prism::Statement::If { accept, reject, .. } => {
                    let _ = lower_nested_blk(accept, func, levels, bctrl, fn_idx, fn_kill, rewritten);
                    let _ = lower_nested_blk(reject, func, levels, bctrl, fn_idx, fn_kill, rewritten);
                }
                prism::Statement::Switch { cases, .. } => {
                    let mut fall_taint = UniformityLevel::Uniform;
                    for c in cases {
                        let (ec, tc) = lower_nested_blk(&c.body, func, levels, bctrl.join(fall_taint), fn_idx, fn_kill, rewritten);
                        fall_taint = if c.fall_through {
                            join_opt(ec.non_loop_exit(), join_opt(ec.brk, ec.cont))
                                .map_or(fall_taint.join(tc), |t| fall_taint.join(tc).join(t))
                        } else {
                            UniformityLevel::Uniform
                        };
                    }
                }
                prism::Statement::Loop { body, continuing, .. } => {
                    let _ = lower_nested_blk(body, func, levels, bctrl, fn_idx, fn_kill, rewritten);
                    let _ = lower_nested_blk(continuing, func, levels, bctrl, fn_idx, fn_kill, rewritten);
                }
                _ => {}
            }
            if let Some(t) = post_taint { ctrl = ctrl.join(t); }
        }
        new_stmts.push(stmt);
    }
    func.body = prism::Block::from_vec(new_stmts);
}

#[cfg(test)]
mod tests {
    use super::super::{analyze_and_lower_uniformity, verify_no_nonuniform_implicit_samples, UniformityStrategy};

    #[cfg(feature = "prism-validate")]
    #[test]
    fn uniform_switch_fallthrough_divergent_exit_lowers_default_sample() {
        let mut module = prism::Module::default();
        let f32_ty = module.types.insert(prism::Type { name: None, inner: prism::TypeInner::Scalar(prism::Scalar::F32) }, prism::Span::UNDEFINED);
        let u32_ty = module.types.insert(prism::Type { name: None, inner: prism::TypeInner::Scalar(prism::Scalar::U32) }, prism::Span::UNDEFINED);
        let vec2_ty = module.types.insert(prism::Type { name: None, inner: prism::TypeInner::Vector { size: prism::VectorSize::Bi, scalar: prism::Scalar::F32 } }, prism::Span::UNDEFINED);
        let vec4_ty = module.types.insert(prism::Type { name: None, inner: prism::TypeInner::Vector { size: prism::VectorSize::Quad, scalar: prism::Scalar::F32 } }, prism::Span::UNDEFINED);
        let img_ty = module.types.insert(prism::Type { name: None, inner: prism::TypeInner::Image { dim: prism::ImageDimension::D2, arrayed: false, class: prism::ImageClass::Sampled { kind: prism::ScalarKind::Float, multi: false } } }, prism::Span::UNDEFINED);
        let samp_ty = module.types.insert(prism::Type { name: None, inner: prism::TypeInner::Sampler { comparison: false } }, prism::Span::UNDEFINED);

        let sel_gv = module.global_variables.append(prism::GlobalVariable { name: Some("sel".into()), space: prism::AddressSpace::Uniform, binding: Some(prism::ResourceBinding { group: 0, binding: 0 }), ty: u32_ty, init: None, memory_decorations: prism::MemoryDecorations::empty() }, prism::Span::UNDEFINED);
        let tex_gv = module.global_variables.append(prism::GlobalVariable { name: Some("tex".into()), space: prism::AddressSpace::Handle, binding: Some(prism::ResourceBinding { group: 0, binding: 1 }), ty: img_ty, init: None, memory_decorations: prism::MemoryDecorations::empty() }, prism::Span::UNDEFINED);
        let samp_gv = module.global_variables.append(prism::GlobalVariable { name: Some("samp".into()), space: prism::AddressSpace::Handle, binding: Some(prism::ResourceBinding { group: 0, binding: 2 }), ty: samp_ty, init: None, memory_decorations: prism::MemoryDecorations::empty() }, prism::Span::UNDEFINED);

        let mut func = prism::Function {
            name: Some("fs_main".into()),
            arguments: vec![prism::FunctionArgument { name: Some("uv".into()), ty: vec2_ty, binding: Some(prism::Binding::Location { location: 0, interpolation: Some(prism::Interpolation::Perspective), sampling: None, blend_src: None, per_primitive: false }) }],
            result: Some(prism::FunctionResult { ty: vec4_ty, binding: Some(prism::Binding::Location { location: 0, interpolation: None, sampling: None, blend_src: None, per_primitive: false }) }),
            ..Default::default()
        };
        let out_lv = func.local_variables.append(prism::LocalVariable { name: Some("out_c".into()), ty: vec4_ty, init: None }, prism::Span::UNDEFINED);
        let sel_ptr = func.expressions.append(prism::Expression::GlobalVariable(sel_gv), prism::Span::UNDEFINED);
        let tex_e = func.expressions.append(prism::Expression::GlobalVariable(tex_gv), prism::Span::UNDEFINED);
        let samp_e = func.expressions.append(prism::Expression::GlobalVariable(samp_gv), prism::Span::UNDEFINED);
        let uv_e = func.expressions.append(prism::Expression::FunctionArgument(0), prism::Span::UNDEFINED);
        let out_ptr = func.expressions.append(prism::Expression::LocalVariable(out_lv), prism::Span::UNDEFINED);
        let half = func.expressions.append(prism::Expression::Literal(prism::Literal::F32(0.5)), prism::Span::UNDEFINED);
        let sel_val = func.expressions.append(prism::Expression::Load { pointer: sel_ptr }, prism::Span::UNDEFINED);
        let uv_x = func.expressions.append(prism::Expression::AccessIndex { base: uv_e, index: 0 }, prism::Span::UNDEFINED);
        let cond = func.expressions.append(prism::Expression::Binary { op: prism::BinaryOperator::Greater, left: uv_x, right: half }, prism::Span::UNDEFINED);
        let sample = func.expressions.append(prism::Expression::ImageSample { image: tex_e, sampler: samp_e, gather: None, coordinate: uv_e, array_index: None, offset: None, level: prism::SampleLevel::Auto, depth_ref: None, clamp_to_edge: false }, prism::Span::UNDEFINED);
        let loaded_out = func.expressions.append(prism::Expression::Load { pointer: out_ptr }, prism::Span::UNDEFINED);
        let _ = f32_ty;

        let mut case0_body = prism::Block::new();
        case0_body.push(prism::Statement::Emit(prism::Range::new_from_bounds(uv_x, cond)), prism::Span::UNDEFINED);
        let mut kill_blk = prism::Block::new();
        kill_blk.push(prism::Statement::Kill, prism::Span::UNDEFINED);
        case0_body.push(prism::Statement::If { condition: cond, accept: kill_blk, reject: prism::Block::new() }, prism::Span::UNDEFINED);

        let mut def_body = prism::Block::new();
        def_body.push(prism::Statement::Emit(prism::Range::new_from_bounds(sample, sample)), prism::Span::UNDEFINED);
        def_body.push(prism::Statement::Store { pointer: out_ptr, value: sample }, prism::Span::UNDEFINED);

        func.body.push(prism::Statement::Emit(prism::Range::new_from_bounds(sel_val, sel_val)), prism::Span::UNDEFINED);
        func.body.push(prism::Statement::Switch {
            selector: sel_val,
            cases: vec![
                prism::SwitchCase { value: prism::SwitchValue::U32(0), body: case0_body, fall_through: true },
                prism::SwitchCase { value: prism::SwitchValue::Default, body: def_body, fall_through: false },
            ],
        }, prism::Span::UNDEFINED);
        func.body.push(prism::Statement::Emit(prism::Range::new_from_bounds(loaded_out, loaded_out)), prism::Span::UNDEFINED);
        func.body.push(prism::Statement::Return { value: Some(loaded_out) }, prism::Span::UNDEFINED);

        module.entry_points.push(prism::EntryPoint {
            name: "fs_main".into(), stage: prism::ShaderStage::Fragment, function: func,
            workgroup_size: [0; 3], workgroup_size_overrides: None, early_depth_test: None,
            mesh_info: None, task_payload: None, incoming_ray_payload: None,
        });

        let report = analyze_and_lower_uniformity(&mut module, UniformityStrategy::HoistDerivativesToSampleGrad).unwrap();
        assert!(!report.rewritten_samples.is_empty());
        verify_no_nonuniform_implicit_samples(&module).unwrap();
        prism::valid::Validator::new(prism::valid::ValidationFlags::all(), prism::valid::Capabilities::all()).validate(&module).unwrap();
    }
}
