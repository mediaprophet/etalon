//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//! Bidirectional expression-handle to NQuin/Poet debug source map with diagnostics and marker scopes.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SymbolId {
    pub nquin_id: Option<u64>,
    pub poet_symbol: String,
    pub debug_alias: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticSeverity {
    Off,
    Info,
    Warning,
    Error,
}

impl DiagnosticSeverity {
    pub const fn as_wgsl(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Info => "info",
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticAnnotation {
    pub function_index: u32,
    pub expr_index: Option<u32>,
    pub rule: String,
    pub severity: DiagnosticSeverity,
    pub message: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebugMarkerScope {
    pub scope_id: u32,
    pub label: String,
    pub nquin_id: Option<u64>,
    pub function_index: u32,
    pub start_stmt: usize,
    pub end_stmt: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebugSourceMap {
    expr_to_symbol: BTreeMap<(u32, u32), SymbolId>,
    nquin_to_exprs: BTreeMap<u64, Vec<(u32, u32)>>,
    poet_to_exprs: BTreeMap<String, Vec<(u32, u32)>>,
    pub diagnostics: Vec<DiagnosticAnnotation>,
    pub marker_scopes: Vec<DebugMarkerScope>,
    next_scope_id: u32,
}

impl DebugSourceMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn bind_expression_index(
        &mut self,
        function_index: u32,
        expr_index: u32,
        nquin_id: Option<u64>,
        poet_symbol: impl Into<String>,
        debug_alias: impl Into<String>,
    ) {
        let poet_symbol = poet_symbol.into();
        let debug_alias = debug_alias.into();
        let key = (function_index, expr_index);
        if let Some(prev) = self.expr_to_symbol.remove(&key) {
            if let Some(old_nq) = prev.nquin_id {
                if let Some(list) = self.nquin_to_exprs.get_mut(&old_nq) {
                    list.retain(|entry| *entry != key);
                }
            }
            if let Some(list) = self.poet_to_exprs.get_mut(&prev.poet_symbol) {
                list.retain(|entry| *entry != key);
            }
        }
        if let Some(nq) = nquin_id {
            let list = self.nquin_to_exprs.entry(nq).or_default();
            if !list.contains(&key) {
                list.push(key);
            }
        }
        let poet_list = self.poet_to_exprs.entry(poet_symbol.clone()).or_default();
        if !poet_list.contains(&key) {
            poet_list.push(key);
        }
        self.expr_to_symbol.insert(
            key,
            SymbolId {
                nquin_id,
                poet_symbol,
                debug_alias,
            },
        );
    }

    #[cfg(feature = "prism-validate")]
    pub fn bind_expression(
        &mut self,
        function_index: u32,
        expr: prism::Handle<prism::Expression>,
        nquin_id: Option<u64>,
        poet_symbol: impl Into<String>,
        debug_alias: impl Into<String>,
    ) {
        self.bind_expression_index(
            function_index,
            expr.index() as u32,
            nquin_id,
            poet_symbol,
            debug_alias,
        );
    }

    #[cfg(feature = "prism-validate")]
    pub fn lookup_by_handle(
        &self,
        function_index: u32,
        expr: prism::Handle<prism::Expression>,
    ) -> Option<&SymbolId> {
        self.expr_to_symbol
            .get(&(function_index, expr.index() as u32))
    }

    pub fn lookup_by_index(&self, function_index: u32, expr_index: u32) -> Option<&SymbolId> {
        self.expr_to_symbol.get(&(function_index, expr_index))
    }

    pub fn lookup_by_nquin(&self, nquin_id: u64) -> &[(u32, u32)] {
        self.nquin_to_exprs
            .get(&nquin_id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn lookup_by_poet_symbol(&self, poet_symbol: &str) -> &[(u32, u32)] {
        self.poet_to_exprs
            .get(poet_symbol)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn add_diagnostic(&mut self, annotation: DiagnosticAnnotation) {
        self.diagnostics.push(annotation);
    }

    pub fn insert_debug_marker(
        &mut self,
        label: impl Into<String>,
        nquin_id: Option<u64>,
        function_index: u32,
        start_stmt: usize,
        end_stmt: usize,
    ) -> u32 {
        let scope_id = self.next_scope_id;
        self.next_scope_id = self.next_scope_id.saturating_add(1);
        self.marker_scopes.push(DebugMarkerScope {
            scope_id,
            label: label.into(),
            nquin_id,
            function_index,
            start_stmt,
            end_stmt,
        });
        scope_id
    }

    pub fn marker_scopes_for_function(&self, function_index: u32) -> Vec<&DebugMarkerScope> {
        self.marker_scopes
            .iter()
            .filter(|scope| scope.function_index == function_index)
            .collect()
    }

    pub fn emit_debug_alias_for_index(&self, function_index: u32, expr_index: u32) -> String {
        self.lookup_by_index(function_index, expr_index)
            .map(|sym| sym.debug_alias.clone())
            .unwrap_or_else(|| format!("_e{expr_index}"))
    }

    #[cfg(feature = "prism-validate")]
    pub fn emit_debug_alias_for_handle(
        &self,
        function_index: u32,
        expr: prism::Handle<prism::Expression>,
    ) -> String {
        self.emit_debug_alias_for_index(function_index, expr.index() as u32)
    }

    pub fn emit_wgsl_diagnostics_header(&self) -> String {
        let mut out = String::new();
        for diag in &self.diagnostics {
            let _ = writeln!(
                out,
                "diagnostic({}, {});",
                diag.severity.as_wgsl(),
                diag.rule
            );
        }
        out
    }

    pub fn emit_wgsl_diagnostic_attr(severity: DiagnosticSeverity, rule: &str) -> String {
        format!("@diagnostic({}, {})", severity.as_wgsl(), rule)
    }

    pub fn len(&self) -> usize {
        self.expr_to_symbol.len()
    }

    pub fn is_empty(&self) -> bool {
        self.expr_to_symbol.is_empty()
    }

    #[cfg(feature = "prism-validate")]
    pub fn populate_from_module(&mut self, module: &prism::Module) {
        for (ep_idx, ep) in module.entry_points.iter().enumerate() {
            let fn_idx = (module.functions.len() + ep_idx) as u32;
            self.populate_function(module, fn_idx, &ep.name, &ep.function);
        }
        for (handle, func) in module.functions.iter() {
            let fn_idx = handle.index() as u32;
            let fn_name = func.name.as_deref().unwrap_or("fn_anon");
            self.populate_function(module, fn_idx, fn_name, func);
        }
        for (_, node) in module.diagnostic_filters.iter() {
            let rule = match &node.inner.triggering_rule {
                prism::diagnostic_filter::FilterableTriggeringRule::Standard(
                    prism::diagnostic_filter::StandardFilterableTriggeringRule::DerivativeUniformity,
                ) => "derivative_uniformity".to_string(),
                prism::diagnostic_filter::FilterableTriggeringRule::Unknown(s) => s.to_string(),
                prism::diagnostic_filter::FilterableTriggeringRule::User(pair) => {
                    format!("{}.{}", pair[0], pair[1])
                }
            };
            let severity = match node.inner.new_severity {
                prism::diagnostic_filter::Severity::Off => DiagnosticSeverity::Off,
                prism::diagnostic_filter::Severity::Info => DiagnosticSeverity::Info,
                prism::diagnostic_filter::Severity::Warning => DiagnosticSeverity::Warning,
                prism::diagnostic_filter::Severity::Error => DiagnosticSeverity::Error,
            };
            self.add_diagnostic(DiagnosticAnnotation {
                function_index: 0,
                expr_index: None,
                rule,
                severity,
                message: "imported from module diagnostic_filters".to_string(),
            });
        }
    }

    #[cfg(feature = "prism-validate")]
    fn populate_function(
        &mut self,
        module: &prism::Module,
        fn_idx: u32,
        fn_name: &str,
        func: &prism::Function,
    ) {
        for (expr_h, name) in &func.named_expressions {
            let alias = sanitize_alias(name);
            self.bind_expression(fn_idx, *expr_h, None, format!("{fn_name}::{name}"), alias);
        }
        for (expr_h, expr) in func.expressions.iter() {
            if self.lookup_by_handle(fn_idx, expr_h).is_some() {
                continue;
            }
            let derived = match expr {
                prism::Expression::LocalVariable(lv) => func
                    .local_variables
                    .try_get(*lv)
                    .ok()
                    .and_then(|v| v.name.as_deref())
                    .map(|n| (format!("{fn_name}::local::{n}"), sanitize_alias(n))),
                prism::Expression::GlobalVariable(gv) => module
                    .global_variables
                    .try_get(*gv)
                    .ok()
                    .and_then(|v| v.name.as_deref())
                    .map(|n| (format!("global::{n}"), sanitize_alias(n))),
                prism::Expression::FunctionArgument(arg_i) => func
                    .arguments
                    .get(*arg_i as usize)
                    .and_then(|a| a.name.as_deref())
                    .map(|n| (format!("{fn_name}::arg::{n}"), sanitize_alias(n))),
                _ => None,
            };
            if let Some((poet_sym, alias)) = derived {
                self.bind_expression(fn_idx, expr_h, None, poet_sym, alias);
            }
        }
    }
}

#[cfg(feature = "prism-validate")]
fn sanitize_alias(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "sym".to_string()
    } else {
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bidirectional_lookup_and_markers() {
        let mut map = DebugSourceMap::new();
        map.bind_expression_index(2, 7, Some(0xBEEF_CAFE), "poet::sun::radiance", "sun_rad");
        assert_eq!(map.lookup_by_index(2, 7).unwrap().debug_alias, "sun_rad");
        assert_eq!(map.lookup_by_nquin(0xBEEF_CAFE), &[(2, 7)]);
        assert_eq!(map.lookup_by_poet_symbol("poet::sun::radiance"), &[(2, 7)]);
        assert_eq!(map.emit_debug_alias_for_index(2, 7), "sun_rad");
        assert_eq!(map.emit_debug_alias_for_index(2, 99), "_e99");

        let scope = map.insert_debug_marker("atmosphere_march", Some(0x1234), 2, 0, 5);
        assert_eq!(scope, 0);
        assert_eq!(map.marker_scopes_for_function(2).len(), 1);
        map.add_diagnostic(DiagnosticAnnotation {
            function_index: 2,
            expr_index: Some(7),
            rule: "derivative_uniformity".to_string(),
            severity: DiagnosticSeverity::Warning,
            message: "hoisted".to_string(),
        });
        assert_eq!(
            map.emit_wgsl_diagnostics_header(),
            "diagnostic(warning, derivative_uniformity);\n"
        );
        assert_eq!(
            DebugSourceMap::emit_wgsl_diagnostic_attr(
                DiagnosticSeverity::Off,
                "derivative_uniformity"
            ),
            "@diagnostic(off, derivative_uniformity)"
        );
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn populate_from_prism_module_resolves_names() {
        let src = r#"
            @group(0) @binding(0) var<uniform> params: vec4<f32>;
            @compute @workgroup_size(1)
            fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
                let exposure = params.x;
                _ = exposure;
                _ = gid;
            }
        "#;
        let module = prism::front::wgsl::parse_str(src).unwrap();
        let mut map = DebugSourceMap::new();
        map.populate_from_module(&module);
        assert!(!map.is_empty());
        assert!(!map.lookup_by_poet_symbol("global::params").is_empty());
    }
}
