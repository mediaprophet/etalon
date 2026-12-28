//! Deterministic WESL-compatible modular shader linker and multi-backend Prism validator.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.
//!
//! Supports named module registration, `import a::b::c;` and `import a::b::{sym1, sym2};`
//! statements with topological ordering and diamond deduplication, fail-closed cycle detection,
//! `@if(FLAG)` / `@elif(FLAG)` / `@else` conditional specialization, and optional multi-backend
//! validation across WGSL, SPIR-V, and WebGL2 GLSL ES 300.

use std::collections::{BTreeMap, BTreeSet};

use thiserror::Error;

const MAX_CONDITIONAL_DEPTH: usize = 64;

/// Errors returned during WESL module registration, linking, or multi-backend validation.
#[derive(Error, Debug, Clone, PartialEq, Eq)]
pub enum WeslError {
    #[error("invalid WESL module path `{0}`")]
    InvalidModulePath(String),
    #[error("duplicate WESL module registration `{0}`")]
    DuplicateModule(String),
    #[error("unknown WESL root module `{0}`")]
    UnknownModule(String),
    #[error("unknown WESL import `{import_path}` referenced from `{from_module}`")]
    UnknownImport {
        from_module: String,
        import_path: String,
    },
    #[error("WESL import cycle detected: {}", .0.join(" -> "))]
    ImportCycle(Vec<String>),
    #[error("invalid import statement in `{module}`: {message}")]
    InvalidImport { module: String, message: String },
    #[error("invalid conditional directive in `{module}`: {message}")]
    InvalidDirective { module: String, message: String },
    #[error("WGSL parse error:\n{0}")]
    WgslParse(String),
    #[error("WGSL validation error: {0}")]
    WgslValidation(String),
    #[error("SPIR-V generation error: {0}")]
    SpirvEmit(String),
    #[error("GLSL ES 300 generation error for `{entry_point}` ({stage}): {reason}")]
    GlslEmit {
        entry_point: String,
        stage: String,
        reason: String,
    },
}

/// Linked WGSL output produced by [`WeslModuleRegistry`] or [`WeslPackage`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkedWeslShader {
    pub wgsl: String,
    pub module_order: Vec<String>,
    pub source_hash: String,
}

/// Registry of named WESL/WGSL modules keyed by canonical `a::b::c` path.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WeslModuleRegistry {
    modules: BTreeMap<String, String>,
}

impl WeslModuleRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(
        &mut self,
        module_path: impl Into<String>,
        source: impl Into<String>,
    ) -> Result<(), WeslError> {
        let path = module_path.into();
        validate_module_path(&path)?;
        if self.modules.contains_key(&path) {
            return Err(WeslError::DuplicateModule(path));
        }
        self.modules.insert(path, source.into());
        Ok(())
    }

    pub fn register_or_replace(
        &mut self,
        module_path: impl Into<String>,
        source: impl Into<String>,
    ) -> Result<(), WeslError> {
        let path = module_path.into();
        validate_module_path(&path)?;
        self.modules.insert(path, source.into());
        Ok(())
    }

    pub fn contains(&self, module_path: &str) -> bool {
        self.modules.contains_key(module_path)
    }

    pub fn get(&self, module_path: &str) -> Option<&str> {
        self.modules.get(module_path).map(String::as_str)
    }

    pub fn len(&self) -> usize {
        self.modules.len()
    }

    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }

    pub fn module_names(&self) -> impl Iterator<Item = &str> {
        self.modules.keys().map(String::as_str)
    }

    /// Links `entry_module` and all transitive imports using deterministic topological order.
    pub fn link(
        &self,
        entry_module: &str,
        flags: &BTreeMap<String, bool>,
    ) -> Result<LinkedWeslShader, WeslError> {
        if !self.modules.contains_key(entry_module) {
            return Err(WeslError::UnknownModule(entry_module.to_string()));
        }
        self.link_internal(entry_module, None, flags)
    }

    /// Links an ad-hoc `entry_source` named `entry_name` against modules registered in `self`.
    pub fn link_source(
        &self,
        entry_name: &str,
        entry_source: &str,
        flags: &BTreeMap<String, bool>,
    ) -> Result<LinkedWeslShader, WeslError> {
        validate_module_path(entry_name)?;
        self.link_internal(entry_name, Some(entry_source), flags)
    }

    fn link_internal(
        &self,
        entry_name: &str,
        override_entry_source: Option<&str>,
        flags: &BTreeMap<String, bool>,
    ) -> Result<LinkedWeslShader, WeslError> {
        let mut visiting = Vec::new();
        let mut visited = BTreeSet::new();
        let mut ordered_modules: Vec<ProcessedModule> = Vec::new();

        self.visit_module(
            entry_name,
            override_entry_source,
            flags,
            &mut visiting,
            &mut visited,
            &mut ordered_modules,
        )?;

        let mut seen_enables = BTreeSet::new();
        let mut enables = Vec::new();
        let mut seen_requires = BTreeSet::new();
        let mut requires = Vec::new();
        let mut seen_diagnostics = BTreeSet::new();
        let mut diagnostics = Vec::new();

        for module in &ordered_modules {
            for ext in &module.enables {
                if seen_enables.insert(ext.clone()) {
                    enables.push(ext.clone());
                }
            }
            for req in &module.requires {
                if seen_requires.insert(req.clone()) {
                    requires.push(req.clone());
                }
            }
            for diag in &module.diagnostics {
                if seen_diagnostics.insert(diag.clone()) {
                    diagnostics.push(diag.clone());
                }
            }
        }

        let mut wgsl = String::new();
        for ext in &enables {
            wgsl.push_str("enable ");
            wgsl.push_str(ext);
            wgsl.push_str(";\n");
        }
        for req in &requires {
            wgsl.push_str("requires ");
            wgsl.push_str(req);
            wgsl.push_str(";\n");
        }
        for diag in &diagnostics {
            wgsl.push_str(diag);
            wgsl.push('\n');
        }
        if !enables.is_empty() || !requires.is_empty() || !diagnostics.is_empty() {
            wgsl.push('\n');
        }

        let mut module_order = Vec::with_capacity(ordered_modules.len());
        for (idx, module) in ordered_modules.into_iter().enumerate() {
            if idx > 0 {
                wgsl.push('\n');
            }
            wgsl.push_str("// --- module: ");
            wgsl.push_str(&module.name);
            wgsl.push_str(" ---\n");
            let trimmed = module.body.trim();
            if !trimmed.is_empty() {
                wgsl.push_str(trimmed);
                wgsl.push('\n');
            }
            module_order.push(module.name);
        }

        let source_hash = blake3::hash(wgsl.as_bytes()).to_hex().to_string();
        Ok(LinkedWeslShader {
            wgsl,
            module_order,
            source_hash,
        })
    }

    fn visit_module(
        &self,
        module_name: &str,
        override_source: Option<&str>,
        flags: &BTreeMap<String, bool>,
        visiting: &mut Vec<String>,
        visited: &mut BTreeSet<String>,
        ordered_modules: &mut Vec<ProcessedModule>,
    ) -> Result<(), WeslError> {
        if let Some(cycle_start) = visiting.iter().position(|m| m == module_name) {
            let mut cycle = visiting[cycle_start..].to_vec();
            cycle.push(module_name.to_string());
            return Err(WeslError::ImportCycle(cycle));
        }
        if visited.contains(module_name) {
            return Ok(());
        }

        let raw_source = match override_source {
            Some(src) => src,
            None => self
                .modules
                .get(module_name)
                .map(String::as_str)
                .ok_or_else(|| WeslError::UnknownModule(module_name.to_string()))?,
        };

        visiting.push(module_name.to_string());

        let expanded = expand_conditionals(module_name, raw_source, flags)?;
        let processed = extract_imports_and_directives(module_name, &expanded, self)?;

        for dep in &processed.dependencies {
            self.visit_module(dep, None, flags, visiting, visited, ordered_modules)?;
        }

        visiting.pop();
        visited.insert(module_name.to_string());
        ordered_modules.push(processed);
        Ok(())
    }
}

/// Named WESL package wrapping a [`WeslModuleRegistry`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeslPackage {
    name: String,
    registry: WeslModuleRegistry,
}

impl WeslPackage {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            registry: WeslModuleRegistry::new(),
        }
    }

    pub fn from_registry(name: impl Into<String>, registry: WeslModuleRegistry) -> Self {
        Self {
            name: name.into(),
            registry,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn registry(&self) -> &WeslModuleRegistry {
        &self.registry
    }

    pub fn registry_mut(&mut self) -> &mut WeslModuleRegistry {
        &mut self.registry
    }

    pub fn register(
        &mut self,
        module_path: impl Into<String>,
        source: impl Into<String>,
    ) -> Result<(), WeslError> {
        self.registry.register(module_path, source)
    }

    pub fn with_module(
        mut self,
        module_path: impl Into<String>,
        source: impl Into<String>,
    ) -> Result<Self, WeslError> {
        self.registry.register(module_path, source)?;
        Ok(self)
    }

    pub fn link(
        &self,
        entry_module: &str,
        flags: &BTreeMap<String, bool>,
    ) -> Result<LinkedWeslShader, WeslError> {
        self.registry.link(entry_module, flags)
    }

    pub fn link_source(
        &self,
        entry_name: &str,
        entry_source: &str,
        flags: &BTreeMap<String, bool>,
    ) -> Result<LinkedWeslShader, WeslError> {
        self.registry.link_source(entry_name, entry_source, flags)
    }
}

#[derive(Debug, Clone)]
struct ProcessedModule {
    name: String,
    dependencies: Vec<String>,
    enables: Vec<String>,
    requires: Vec<String>,
    diagnostics: Vec<String>,
    body: String,
}

fn validate_module_path(path: &str) -> Result<(), WeslError> {
    if path.is_empty() {
        return Err(WeslError::InvalidModulePath(path.to_string()));
    }
    for segment in path.split("::") {
        let mut chars = segment.chars();
        let valid_first = matches!(chars.next(), Some(c) if c == '_' || c.is_ascii_alphabetic());
        let valid_rest = chars.all(|c| c == '_' || c.is_ascii_alphanumeric());
        if !valid_first || !valid_rest {
            return Err(WeslError::InvalidModulePath(path.to_string()));
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DelimKind {
    BlockBrace,
    StructBrace,
    Paren,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BranchContext {
    BlockOrTop,
    CommaList,
}

impl BranchContext {
    fn from_stack(stack: &[DelimKind]) -> Self {
        match stack.last() {
            Some(DelimKind::StructBrace | DelimKind::Paren) => Self::CommaList,
            _ => Self::BlockOrTop,
        }
    }
}

const fn is_ident_start(b: u8) -> bool {
    b == b'_' || b.is_ascii_alphabetic()
}

const fn is_ident_continue(b: u8) -> bool {
    b == b'_' || b.is_ascii_alphanumeric()
}

fn next_char_len(src: &str, pos: usize) -> usize {
    src[pos..].chars().next().map_or(1, char::len_utf8)
}

fn matches_word_at(src: &str, pos: usize, word: &str) -> bool {
    let bytes = src.as_bytes();
    if pos > 0 && is_ident_continue(bytes[pos - 1]) {
        return false;
    }
    if !src[pos..].starts_with(word) {
        return false;
    }
    bytes
        .get(pos + word.len())
        .is_none_or(|&b| !is_ident_continue(b))
}

fn skip_block_comment(src: &str, start: usize) -> Result<usize, String> {
    let bytes = src.as_bytes();
    let mut pos = start + 2;
    let mut depth = 1usize;
    while pos < bytes.len() && depth > 0 {
        if src[pos..].starts_with("/*") {
            depth += 1;
            pos += 2;
        } else if src[pos..].starts_with("*/") {
            depth -= 1;
            pos += 2;
        } else {
            pos += next_char_len(src, pos);
        }
    }
    if depth != 0 {
        return Err("unterminated block comment".to_string());
    }
    Ok(pos)
}

fn skip_line_comment(src: &str, start: usize) -> usize {
    let bytes = src.as_bytes();
    let mut pos = start + 2;
    while pos < bytes.len() && bytes[pos] != b'\n' {
        pos += next_char_len(src, pos);
    }
    if pos < bytes.len() && bytes[pos] == b'\n' {
        pos + 1
    } else {
        pos
    }
}

fn skip_string_literal(src: &str, start: usize) -> Result<usize, String> {
    let bytes = src.as_bytes();
    let mut pos = start + 1;
    while pos < bytes.len() {
        if bytes[pos] == b'\\' {
            pos += 1;
            if pos >= bytes.len() {
                return Err("unterminated escape in string literal".to_string());
            }
            pos += next_char_len(src, pos);
        } else if bytes[pos] == b'"' {
            return Ok(pos + 1);
        } else {
            pos += next_char_len(src, pos);
        }
    }
    Err("unterminated string literal".to_string())
}

fn skip_ws_and_comments(src: &str, mut pos: usize) -> Result<usize, String> {
    let bytes = src.as_bytes();
    while pos < bytes.len() {
        if bytes[pos].is_ascii_whitespace() {
            pos += 1;
        } else if src[pos..].starts_with("//") {
            pos = skip_line_comment(src, pos);
        } else if src[pos..].starts_with("/*") {
            pos = skip_block_comment(src, pos)?;
        } else {
            break;
        }
    }
    Ok(pos)
}

fn find_matching_delim(src: &str, open_pos: usize, open: u8, close: u8) -> Result<usize, String> {
    let bytes = src.as_bytes();
    let mut pos = open_pos + 1;
    let mut depth = 1usize;
    while pos < bytes.len() {
        if src[pos..].starts_with("//") {
            pos = skip_line_comment(src, pos);
        } else if src[pos..].starts_with("/*") {
            pos = skip_block_comment(src, pos)?;
        } else if bytes[pos] == b'"' {
            pos = skip_string_literal(src, pos)?;
        } else if bytes[pos] == open {
            depth += 1;
            pos += 1;
        } else if bytes[pos] == close {
            depth -= 1;
            if depth == 0 {
                return Ok(pos);
            }
            pos += 1;
        } else {
            pos += next_char_len(src, pos);
        }
    }
    Err(format!("unterminated `{}` block", char::from(open)))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CondToken<'a> {
    LParen,
    RParen,
    Not,
    And,
    Or,
    True,
    False,
    Ident(&'a str),
}

fn tokenize_condition(src: &str) -> Result<Vec<CondToken<'_>>, String> {
    let bytes = src.as_bytes();
    let mut pos = 0usize;
    let mut tokens = Vec::new();
    while pos < bytes.len() {
        if bytes[pos].is_ascii_whitespace() {
            pos += 1;
        } else if src[pos..].starts_with("//") {
            pos = skip_line_comment(src, pos);
        } else if src[pos..].starts_with("/*") {
            pos = skip_block_comment(src, pos)?;
        } else if bytes[pos] == b'(' {
            tokens.push(CondToken::LParen);
            pos += 1;
        } else if bytes[pos] == b')' {
            tokens.push(CondToken::RParen);
            pos += 1;
        } else if bytes[pos] == b'!' {
            tokens.push(CondToken::Not);
            pos += 1;
        } else if src[pos..].starts_with("&&") {
            tokens.push(CondToken::And);
            pos += 2;
        } else if src[pos..].starts_with("||") {
            tokens.push(CondToken::Or);
            pos += 2;
        } else if is_ident_start(bytes[pos]) {
            let start = pos;
            pos += 1;
            while pos < bytes.len() && is_ident_continue(bytes[pos]) {
                pos += 1;
            }
            match &src[start..pos] {
                "true" => tokens.push(CondToken::True),
                "false" => tokens.push(CondToken::False),
                ident => tokens.push(CondToken::Ident(ident)),
            }
        } else {
            return Err(format!(
                "unexpected character `{}` in conditional expression",
                src[pos..].chars().next().unwrap_or('?')
            ));
        }
    }
    Ok(tokens)
}

fn eval_condition(src: &str, flags: &BTreeMap<String, bool>) -> Result<bool, String> {
    let tokens = tokenize_condition(src)?;
    if tokens.is_empty() {
        return Err("empty `@if`/`@elif` condition".to_string());
    }
    let mut idx = 0usize;
    let result = parse_cond_or(&tokens, &mut idx, flags)?;
    if idx != tokens.len() {
        return Err("unexpected trailing tokens in conditional expression".to_string());
    }
    Ok(result)
}

fn parse_cond_or(
    tokens: &[CondToken<'_>],
    idx: &mut usize,
    flags: &BTreeMap<String, bool>,
) -> Result<bool, String> {
    let mut lhs = parse_cond_and(tokens, idx, flags)?;
    while matches!(tokens.get(*idx), Some(CondToken::Or)) {
        *idx += 1;
        let rhs = parse_cond_and(tokens, idx, flags)?;
        lhs = lhs || rhs;
    }
    Ok(lhs)
}

fn parse_cond_and(
    tokens: &[CondToken<'_>],
    idx: &mut usize,
    flags: &BTreeMap<String, bool>,
) -> Result<bool, String> {
    let mut lhs = parse_cond_unary(tokens, idx, flags)?;
    while matches!(tokens.get(*idx), Some(CondToken::And)) {
        *idx += 1;
        let rhs = parse_cond_unary(tokens, idx, flags)?;
        lhs = lhs && rhs;
    }
    Ok(lhs)
}

fn parse_cond_unary(
    tokens: &[CondToken<'_>],
    idx: &mut usize,
    flags: &BTreeMap<String, bool>,
) -> Result<bool, String> {
    if matches!(tokens.get(*idx), Some(CondToken::Not)) {
        *idx += 1;
        Ok(!parse_cond_unary(tokens, idx, flags)?)
    } else {
        parse_cond_primary(tokens, idx, flags)
    }
}

fn parse_cond_primary(
    tokens: &[CondToken<'_>],
    idx: &mut usize,
    flags: &BTreeMap<String, bool>,
) -> Result<bool, String> {
    match tokens.get(*idx) {
        Some(CondToken::True) => {
            *idx += 1;
            Ok(true)
        }
        Some(CondToken::False) => {
            *idx += 1;
            Ok(false)
        }
        Some(CondToken::Ident(name)) => {
            *idx += 1;
            Ok(flags.get(*name).copied().unwrap_or(false))
        }
        Some(CondToken::LParen) => {
            *idx += 1;
            let value = parse_cond_or(tokens, idx, flags)?;
            if !matches!(tokens.get(*idx), Some(CondToken::RParen)) {
                return Err("expected `)` in conditional expression".to_string());
            }
            *idx += 1;
            Ok(value)
        }
        _ => {
            Err("expected flag identifier, boolean literal, `!`, or `(` in conditional".to_string())
        }
    }
}

fn scan_ident_at(src: &str, pos: usize) -> Option<(&str, usize)> {
    let bytes = src.as_bytes();
    if pos >= bytes.len() || !is_ident_start(bytes[pos]) {
        return None;
    }
    let mut end = pos + 1;
    while end < bytes.len() && is_ident_continue(bytes[end]) {
        end += 1;
    }
    Some((&src[pos..end], end))
}

fn parse_conditional_branch(
    src: &str,
    pos: usize,
    ctx: BranchContext,
) -> Result<((usize, usize), usize), String> {
    let bytes = src.as_bytes();
    let start = skip_ws_and_comments(src, pos)?;
    if start >= bytes.len() {
        return Err("expected declaration or block after `@if`/`@elif`/`@else`".to_string());
    }

    if bytes[start] == b'{' {
        let close = find_matching_delim(src, start, b'{', b'}')?;
        return Ok(((start + 1, close), close + 1));
    }

    let mut cur = start;
    loop {
        cur = skip_ws_and_comments(src, cur)?;
        if cur < bytes.len() && bytes[cur] == b'@' {
            if matches_word_at(src, cur + 1, "elif") || matches_word_at(src, cur + 1, "else") {
                return Err("unexpected `@elif`/`@else` before guarded declaration".to_string());
            }
            if matches_word_at(src, cur + 1, "if") {
                let (_, chain_end) = scan_if_chain_only(src, cur, ctx)?;
                return Ok(((start, chain_end), chain_end));
            }
            let (_, after_attr) = scan_ident_at(src, cur + 1)
                .ok_or_else(|| "expected attribute identifier after `@`".to_string())?;
            cur = skip_ws_and_comments(src, after_attr)?;
            if cur < bytes.len() && bytes[cur] == b'(' {
                let close = find_matching_delim(src, cur, b'(', b')')?;
                cur = close + 1;
            }
        } else {
            break;
        }
    }

    cur = skip_ws_and_comments(src, cur)?;
    if cur >= bytes.len() {
        return Err("expected item after attributes in conditional branch".to_string());
    }

    if bytes[cur] == b'{' {
        let close = find_matching_delim(src, cur, b'{', b'}')?;
        return Ok(((start, close + 1), close + 1));
    }

    match ctx {
        BranchContext::CommaList => {
            let mut p_depth = 0usize;
            let mut b_depth = 0usize;
            let mut k_depth = 0usize;
            let mut a_depth = 0usize;
            let mut i = cur;
            while i < bytes.len() {
                if src[i..].starts_with("//") {
                    i = skip_line_comment(src, i);
                } else if src[i..].starts_with("/*") {
                    i = skip_block_comment(src, i)?;
                } else if bytes[i] == b'"' {
                    i = skip_string_literal(src, i)?;
                } else if bytes[i] == b'(' {
                    p_depth += 1;
                    i += 1;
                } else if bytes[i] == b')' {
                    if p_depth == 0 && b_depth == 0 && k_depth == 0 {
                        return Ok(((start, i), i));
                    }
                    p_depth = p_depth.saturating_sub(1);
                    i += 1;
                } else if bytes[i] == b'{' {
                    b_depth += 1;
                    i += 1;
                } else if bytes[i] == b'}' {
                    if p_depth == 0 && b_depth == 0 && k_depth == 0 {
                        return Ok(((start, i), i));
                    }
                    b_depth = b_depth.saturating_sub(1);
                    i += 1;
                } else if bytes[i] == b'[' {
                    k_depth += 1;
                    i += 1;
                } else if bytes[i] == b']' {
                    k_depth = k_depth.saturating_sub(1);
                    i += 1;
                } else if bytes[i] == b'<'
                    && !src[i..].starts_with("<=")
                    && !src[i..].starts_with("<<")
                {
                    a_depth += 1;
                    i += 1;
                } else if bytes[i] == b'>'
                    && a_depth > 0
                    && !src[i..].starts_with(">=")
                    && !src[i..].starts_with(">>")
                    && !(i > 0 && bytes[i - 1] == b'-')
                {
                    a_depth -= 1;
                    i += 1;
                } else if bytes[i] == b','
                    && p_depth == 0
                    && b_depth == 0
                    && k_depth == 0
                    && a_depth == 0
                {
                    return Ok(((start, i + 1), i + 1));
                } else {
                    i += next_char_len(src, i);
                }
            }
            Err("unterminated conditional struct member or parameter".to_string())
        }
        BranchContext::BlockOrTop => {
            let leading_kw = scan_ident_at(src, cur).map(|(kw, _)| kw);
            let expects_brace_body = matches!(
                leading_kw,
                Some("fn" | "struct" | "if" | "for" | "while" | "loop" | "switch")
            );
            if expects_brace_body {
                let mut i = cur;
                let mut p_depth = 0usize;
                let mut k_depth = 0usize;
                let mut brace_pos = None;
                while i < bytes.len() {
                    if src[i..].starts_with("//") {
                        i = skip_line_comment(src, i);
                    } else if src[i..].starts_with("/*") {
                        i = skip_block_comment(src, i)?;
                    } else if bytes[i] == b'"' {
                        i = skip_string_literal(src, i)?;
                    } else if bytes[i] == b'(' {
                        p_depth += 1;
                        i += 1;
                    } else if bytes[i] == b')' {
                        p_depth = p_depth.saturating_sub(1);
                        i += 1;
                    } else if bytes[i] == b'[' {
                        k_depth += 1;
                        i += 1;
                    } else if bytes[i] == b']' {
                        k_depth = k_depth.saturating_sub(1);
                        i += 1;
                    } else if bytes[i] == b'{' && p_depth == 0 && k_depth == 0 {
                        brace_pos = Some(i);
                        break;
                    } else {
                        i += next_char_len(src, i);
                    }
                }
                let open = brace_pos
                    .ok_or_else(|| "expected `{` body in conditional declaration".to_string())?;
                let mut end = find_matching_delim(src, open, b'{', b'}')? + 1;

                if leading_kw == Some("struct") {
                    let after = skip_ws_and_comments(src, end)?;
                    if bytes.get(after) == Some(&b';') {
                        end = after + 1;
                    }
                } else if leading_kw == Some("if") {
                    let after = skip_ws_and_comments(src, end)?;
                    if matches_word_at(src, after, "else") {
                        let after_else = skip_ws_and_comments(src, after + 4)?;
                        if matches_word_at(src, after_else, "if") {
                            let (_, next_end) = parse_conditional_branch(
                                src,
                                after_else,
                                BranchContext::BlockOrTop,
                            )?;
                            end = next_end;
                        } else if bytes.get(after_else) == Some(&b'{') {
                            end = find_matching_delim(src, after_else, b'{', b'}')? + 1;
                        } else {
                            return Err("expected `{` or `if` after `else`".to_string());
                        }
                    }
                }
                Ok(((start, end), end))
            } else {
                let mut i = cur;
                let mut p_depth = 0usize;
                let mut b_depth = 0usize;
                let mut k_depth = 0usize;
                while i < bytes.len() {
                    if src[i..].starts_with("//") {
                        i = skip_line_comment(src, i);
                    } else if src[i..].starts_with("/*") {
                        i = skip_block_comment(src, i)?;
                    } else if bytes[i] == b'"' {
                        i = skip_string_literal(src, i)?;
                    } else if bytes[i] == b'(' {
                        p_depth += 1;
                        i += 1;
                    } else if bytes[i] == b')' {
                        p_depth = p_depth.saturating_sub(1);
                        i += 1;
                    } else if bytes[i] == b'{' {
                        b_depth += 1;
                        i += 1;
                    } else if bytes[i] == b'}' {
                        b_depth = b_depth.saturating_sub(1);
                        i += 1;
                    } else if bytes[i] == b'[' {
                        k_depth += 1;
                        i += 1;
                    } else if bytes[i] == b']' {
                        k_depth = k_depth.saturating_sub(1);
                        i += 1;
                    } else if bytes[i] == b';' && p_depth == 0 && b_depth == 0 && k_depth == 0 {
                        return Ok(((start, i + 1), i + 1));
                    } else {
                        i += next_char_len(src, i);
                    }
                }
                Err("expected `;` terminating conditional declaration/statement".to_string())
            }
        }
    }
}

fn scan_if_chain_only(
    src: &str,
    at_pos: usize,
    ctx: BranchContext,
) -> Result<(Option<(usize, usize)>, usize), String> {
    let empty_flags = BTreeMap::new();
    parse_if_chain(src, at_pos, ctx, &empty_flags)
}

fn parse_if_chain(
    src: &str,
    at_pos: usize,
    ctx: BranchContext,
    flags: &BTreeMap<String, bool>,
) -> Result<(Option<(usize, usize)>, usize), String> {
    let bytes = src.as_bytes();
    let cond_open = skip_ws_and_comments(src, at_pos + 3)?;
    if bytes.get(cond_open) != Some(&b'(') {
        return Err("expected `(` after `@if`".to_string());
    }
    let cond_close = find_matching_delim(src, cond_open, b'(', b')')?;
    let cond_val = eval_condition(&src[cond_open + 1..cond_close], flags)?;

    let (first_span, mut chain_end) = parse_conditional_branch(src, cond_close + 1, ctx)?;
    let mut chosen = if cond_val { Some(first_span) } else { None };

    loop {
        let peek = skip_ws_and_comments(src, chain_end)?;
        if peek < bytes.len() && bytes[peek] == b'@' && matches_word_at(src, peek + 1, "elif") {
            let elif_open = skip_ws_and_comments(src, peek + 5)?;
            if bytes.get(elif_open) != Some(&b'(') {
                return Err("expected `(` after `@elif`".to_string());
            }
            let elif_close = find_matching_delim(src, elif_open, b'(', b')')?;
            let elif_val = eval_condition(&src[elif_open + 1..elif_close], flags)?;
            let (branch_span, branch_end) = parse_conditional_branch(src, elif_close + 1, ctx)?;
            if chosen.is_none() && elif_val {
                chosen = Some(branch_span);
            }
            chain_end = branch_end;
        } else if peek < bytes.len()
            && bytes[peek] == b'@'
            && matches_word_at(src, peek + 1, "else")
        {
            let (else_span, else_end) = parse_conditional_branch(src, peek + 5, ctx)?;
            if chosen.is_none() {
                chosen = Some(else_span);
            }
            chain_end = else_end;
            break;
        } else {
            break;
        }
    }

    Ok((chosen, chain_end))
}

fn expand_conditionals(
    module_name: &str,
    src: &str,
    flags: &BTreeMap<String, bool>,
) -> Result<String, WeslError> {
    let mut ctx_stack = Vec::new();
    expand_conditionals_inner(module_name, src, flags, &mut ctx_stack, 0)
}

fn expand_conditionals_inner(
    module_name: &str,
    src: &str,
    flags: &BTreeMap<String, bool>,
    ctx_stack: &mut Vec<DelimKind>,
    depth: usize,
) -> Result<String, WeslError> {
    if depth > MAX_CONDITIONAL_DEPTH {
        return Err(WeslError::InvalidDirective {
            module: module_name.to_string(),
            message: "exceeded maximum nested `@if` depth".to_string(),
        });
    }

    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut last_copied = 0usize;
    let mut pos = 0usize;
    let mut pending_struct = false;

    while pos < bytes.len() {
        if src[pos..].starts_with("//") {
            pos = skip_line_comment(src, pos);
        } else if src[pos..].starts_with("/*") {
            pos = skip_block_comment(src, pos).map_err(|msg| WeslError::InvalidDirective {
                module: module_name.to_string(),
                message: msg,
            })?;
        } else if bytes[pos] == b'"' {
            pos = skip_string_literal(src, pos).map_err(|msg| WeslError::InvalidDirective {
                module: module_name.to_string(),
                message: msg,
            })?;
            pending_struct = false;
        } else if bytes[pos] == b'@' {
            if matches_word_at(src, pos + 1, "if") {
                out.push_str(&src[last_copied..pos]);
                let ctx = BranchContext::from_stack(ctx_stack);
                let (chosen, chain_end) = parse_if_chain(src, pos, ctx, flags).map_err(|msg| {
                    WeslError::InvalidDirective {
                        module: module_name.to_string(),
                        message: msg,
                    }
                })?;
                if let Some((b_start, b_end)) = chosen {
                    let mut branch_stack = ctx_stack.clone();
                    let expanded_branch = expand_conditionals_inner(
                        module_name,
                        &src[b_start..b_end],
                        flags,
                        &mut branch_stack,
                        depth + 1,
                    )?;
                    out.push_str(&expanded_branch);
                }
                pending_struct = false;
                pos = chain_end;
                last_copied = pos;
            } else if matches_word_at(src, pos + 1, "elif") {
                return Err(WeslError::InvalidDirective {
                    module: module_name.to_string(),
                    message: "unexpected `@elif` without preceding `@if`".to_string(),
                });
            } else if matches_word_at(src, pos + 1, "else") {
                return Err(WeslError::InvalidDirective {
                    module: module_name.to_string(),
                    message: "unexpected `@else` without preceding `@if`".to_string(),
                });
            } else {
                pos += 1;
            }
        } else if bytes[pos] == b'{' {
            let delim = if pending_struct {
                DelimKind::StructBrace
            } else {
                DelimKind::BlockBrace
            };
            ctx_stack.push(delim);
            pending_struct = false;
            pos += 1;
        } else if bytes[pos] == b'}' {
            ctx_stack.pop();
            pending_struct = false;
            pos += 1;
        } else if bytes[pos] == b'(' {
            ctx_stack.push(DelimKind::Paren);
            pending_struct = false;
            pos += 1;
        } else if bytes[pos] == b')' {
            ctx_stack.pop();
            pending_struct = false;
            pos += 1;
        } else if bytes[pos] == b';' || bytes[pos] == b'=' || bytes[pos] == b',' {
            pending_struct = false;
            pos += 1;
        } else if is_ident_start(bytes[pos]) && (pos == 0 || !is_ident_continue(bytes[pos - 1])) {
            let (ident, end) = scan_ident_at(src, pos).unwrap();
            if ident == "struct" {
                pending_struct = true;
            }
            pos = end;
        } else {
            pos += next_char_len(src, pos);
        }
    }

    out.push_str(&src[last_copied..]);
    Ok(out)
}

#[derive(Debug, Clone)]
struct ParsedImportTarget {
    full_path: String,
    alias: Option<String>,
    from_braced_group: Option<String>,
}

fn parse_import_statement(
    module_name: &str,
    stmt: &str,
) -> Result<Vec<ParsedImportTarget>, WeslError> {
    let mut cursor = 0usize;
    let mut out = Vec::new();
    parse_import_group(module_name, stmt, &mut cursor, None, &mut out)?;
    let trailing = skip_ws_and_comments(stmt, cursor).map_err(|msg| WeslError::InvalidImport {
        module: module_name.to_string(),
        message: msg,
    })?;
    if trailing < stmt.len() {
        return Err(WeslError::InvalidImport {
            module: module_name.to_string(),
            message: format!(
                "unexpected trailing syntax `{}` in import",
                &stmt[trailing..]
            ),
        });
    }
    Ok(out)
}

fn parse_import_group(
    module_name: &str,
    stmt: &str,
    cursor: &mut usize,
    prefix: Option<&str>,
    out: &mut Vec<ParsedImportTarget>,
) -> Result<(), WeslError> {
    let bytes = stmt.as_bytes();
    let mut segments: Vec<String> = Vec::new();
    let mut opened_brace = false;

    loop {
        *cursor = skip_ws_and_comments(stmt, *cursor).map_err(|msg| WeslError::InvalidImport {
            module: module_name.to_string(),
            message: msg,
        })?;
        if *cursor < bytes.len() && bytes[*cursor] == b'{' {
            opened_brace = true;
            break;
        }
        let Some((ident, next)) = scan_ident_at(stmt, *cursor) else {
            return Err(WeslError::InvalidImport {
                module: module_name.to_string(),
                message: format!("expected identifier in import `{stmt}`"),
            });
        };
        segments.push(ident.to_string());
        *cursor = next;

        *cursor = skip_ws_and_comments(stmt, *cursor).map_err(|msg| WeslError::InvalidImport {
            module: module_name.to_string(),
            message: msg,
        })?;
        if stmt[*cursor..].starts_with("::") {
            *cursor += 2;
        } else {
            break;
        }
    }

    let joined_local = segments.join("::");
    let full_prefix = match (prefix, joined_local.is_empty()) {
        (Some(p), true) => p.to_string(),
        (Some(p), false) => format!("{p}::{joined_local}"),
        (None, false) => joined_local,
        (None, true) => {
            return Err(WeslError::InvalidImport {
                module: module_name.to_string(),
                message: "empty import path".to_string(),
            });
        }
    };

    if opened_brace {
        *cursor += 1;
        loop {
            *cursor =
                skip_ws_and_comments(stmt, *cursor).map_err(|msg| WeslError::InvalidImport {
                    module: module_name.to_string(),
                    message: msg,
                })?;
            if *cursor < bytes.len() && bytes[*cursor] == b'}' {
                *cursor += 1;
                break;
            }
            parse_import_group(module_name, stmt, cursor, Some(&full_prefix), out)?;
            *cursor =
                skip_ws_and_comments(stmt, *cursor).map_err(|msg| WeslError::InvalidImport {
                    module: module_name.to_string(),
                    message: msg,
                })?;
            if *cursor < bytes.len() && bytes[*cursor] == b',' {
                *cursor += 1;
            } else if *cursor < bytes.len() && bytes[*cursor] == b'}' {
                *cursor += 1;
                break;
            } else {
                return Err(WeslError::InvalidImport {
                    module: module_name.to_string(),
                    message: format!("expected `,` or `}}` in import `{stmt}`"),
                });
            }
        }
        return Ok(());
    }

    *cursor = skip_ws_and_comments(stmt, *cursor).map_err(|msg| WeslError::InvalidImport {
        module: module_name.to_string(),
        message: msg,
    })?;
    let alias = if matches_word_at(stmt, *cursor, "as") {
        *cursor =
            skip_ws_and_comments(stmt, *cursor + 2).map_err(|msg| WeslError::InvalidImport {
                module: module_name.to_string(),
                message: msg,
            })?;
        let Some((alias_ident, next)) = scan_ident_at(stmt, *cursor) else {
            return Err(WeslError::InvalidImport {
                module: module_name.to_string(),
                message: format!("expected alias identifier after `as` in `{stmt}`"),
            });
        };
        *cursor = next;
        Some(alias_ident.to_string())
    } else {
        None
    };

    out.push(ParsedImportTarget {
        full_path: full_prefix,
        alias,
        from_braced_group: prefix.map(str::to_string),
    });
    Ok(())
}

fn resolve_import_target(
    from_module: &str,
    target: &ParsedImportTarget,
    registry: &WeslModuleRegistry,
) -> Result<(String, Option<String>), WeslError> {
    if registry.contains(&target.full_path) {
        return Ok((target.full_path.clone(), None));
    }

    if let Some(group_mod) = &target.from_braced_group {
        if registry.contains(group_mod) {
            let sym = target
                .full_path
                .strip_prefix(group_mod)
                .and_then(|rest| rest.strip_prefix("::"))
                .unwrap_or(&target.full_path);
            return Ok((group_mod.clone(), Some(sym.to_string())));
        }
    }

    if let Some((parent, sym)) = target.full_path.rsplit_once("::") {
        if registry.contains(parent) {
            return Ok((parent.to_string(), Some(sym.to_string())));
        }
    }

    Err(WeslError::UnknownImport {
        from_module: from_module.to_string(),
        import_path: target.full_path.clone(),
    })
}

fn extract_imports_and_directives(
    module_name: &str,
    src: &str,
    registry: &WeslModuleRegistry,
) -> Result<ProcessedModule, WeslError> {
    let bytes = src.as_bytes();
    let mut dependencies = Vec::new();
    let mut seen_deps = BTreeSet::new();
    let mut imported_prefixes: Vec<String> = Vec::new();
    let mut symbol_aliases: BTreeMap<String, String> = BTreeMap::new();
    let mut enables = Vec::new();
    let mut requires = Vec::new();
    let mut diagnostics = Vec::new();

    let mut body = String::with_capacity(src.len());
    let mut last_copied = 0usize;
    let mut pos = 0usize;
    let mut brace_depth = 0usize;

    while pos < bytes.len() {
        if src[pos..].starts_with("//") {
            pos = skip_line_comment(src, pos);
        } else if src[pos..].starts_with("/*") {
            pos = skip_block_comment(src, pos).map_err(|msg| WeslError::InvalidImport {
                module: module_name.to_string(),
                message: msg,
            })?;
        } else if bytes[pos] == b'"' {
            pos = skip_string_literal(src, pos).map_err(|msg| WeslError::InvalidImport {
                module: module_name.to_string(),
                message: msg,
            })?;
        } else if bytes[pos] == b'{' {
            brace_depth += 1;
            pos += 1;
        } else if bytes[pos] == b'}' {
            brace_depth = brace_depth.saturating_sub(1);
            pos += 1;
        } else if brace_depth == 0 && matches_word_at(src, pos, "import") {
            let semi =
                find_statement_semicolon(src, pos + 6).map_err(|msg| WeslError::InvalidImport {
                    module: module_name.to_string(),
                    message: msg,
                })?;
            body.push_str(&src[last_copied..pos]);
            let stmt_inner = src[pos + 6..semi].trim();
            let parsed_targets = parse_import_statement(module_name, stmt_inner)?;
            for target in parsed_targets {
                let (dep_module, symbol) = resolve_import_target(module_name, &target, registry)?;
                if seen_deps.insert(dep_module.clone()) {
                    dependencies.push(dep_module.clone());
                }
                if !imported_prefixes.contains(&dep_module) {
                    imported_prefixes.push(dep_module);
                }
                match (symbol, target.alias) {
                    (Some(sym), Some(alias)) => {
                        if alias != sym {
                            symbol_aliases.insert(alias, sym);
                        }
                    }
                    (None, Some(alias)) => {
                        imported_prefixes.push(alias);
                    }
                    _ => {}
                }
            }
            pos = semi + 1;
            last_copied = pos;
        } else if brace_depth == 0 && matches_word_at(src, pos, "enable") {
            let semi = find_statement_semicolon(src, pos + 6).map_err(|msg| {
                WeslError::InvalidDirective {
                    module: module_name.to_string(),
                    message: msg,
                }
            })?;
            body.push_str(&src[last_copied..pos]);
            for ext in src[pos + 6..semi].split(',') {
                let trimmed = ext.trim();
                if !trimmed.is_empty() {
                    enables.push(trimmed.to_string());
                }
            }
            pos = semi + 1;
            last_copied = pos;
        } else if brace_depth == 0 && matches_word_at(src, pos, "requires") {
            let semi = find_statement_semicolon(src, pos + 8).map_err(|msg| {
                WeslError::InvalidDirective {
                    module: module_name.to_string(),
                    message: msg,
                }
            })?;
            body.push_str(&src[last_copied..pos]);
            for req in src[pos + 8..semi].split(',') {
                let trimmed = req.trim();
                if !trimmed.is_empty() {
                    requires.push(trimmed.to_string());
                }
            }
            pos = semi + 1;
            last_copied = pos;
        } else if brace_depth == 0 && matches_word_at(src, pos, "diagnostic") {
            let after_kw =
                skip_ws_and_comments(src, pos + 10).map_err(|msg| WeslError::InvalidDirective {
                    module: module_name.to_string(),
                    message: msg,
                })?;
            if bytes.get(after_kw) == Some(&b'(') {
                let semi = find_statement_semicolon(src, pos + 10).map_err(|msg| {
                    WeslError::InvalidDirective {
                        module: module_name.to_string(),
                        message: msg,
                    }
                })?;
                body.push_str(&src[last_copied..pos]);
                diagnostics.push(src[pos..=semi].trim().to_string());
                pos = semi + 1;
                last_copied = pos;
            } else {
                pos += 10;
            }
        } else {
            pos += next_char_len(src, pos);
        }
    }

    body.push_str(&src[last_copied..]);
    let body = rewrite_qualified_paths_and_aliases(&body, &imported_prefixes, &symbol_aliases);

    Ok(ProcessedModule {
        name: module_name.to_string(),
        dependencies,
        enables,
        requires,
        diagnostics,
        body,
    })
}

fn find_statement_semicolon(src: &str, mut pos: usize) -> Result<usize, String> {
    let bytes = src.as_bytes();
    let mut brace_depth = 0usize;
    let mut paren_depth = 0usize;
    while pos < bytes.len() {
        if src[pos..].starts_with("//") {
            pos = skip_line_comment(src, pos);
        } else if src[pos..].starts_with("/*") {
            pos = skip_block_comment(src, pos)?;
        } else if bytes[pos] == b'"' {
            pos = skip_string_literal(src, pos)?;
        } else if bytes[pos] == b'{' {
            brace_depth += 1;
            pos += 1;
        } else if bytes[pos] == b'}' {
            brace_depth = brace_depth.saturating_sub(1);
            pos += 1;
        } else if bytes[pos] == b'(' {
            paren_depth += 1;
            pos += 1;
        } else if bytes[pos] == b')' {
            paren_depth = paren_depth.saturating_sub(1);
            pos += 1;
        } else if bytes[pos] == b';' && brace_depth == 0 && paren_depth == 0 {
            return Ok(pos);
        } else {
            pos += next_char_len(src, pos);
        }
    }
    Err("expected `;`".to_string())
}

fn rewrite_qualified_paths_and_aliases(
    src: &str,
    prefixes: &[String],
    aliases: &BTreeMap<String, String>,
) -> String {
    if prefixes.is_empty() && aliases.is_empty() {
        return src.to_string();
    }

    let mut sorted_prefixes: Vec<String> = prefixes.iter().map(|p| format!("{p}::")).collect();
    sorted_prefixes.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));

    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut last_copied = 0usize;
    let mut pos = 0usize;

    while pos < bytes.len() {
        if src[pos..].starts_with("//") {
            pos = skip_line_comment(src, pos);
        } else if src[pos..].starts_with("/*") {
            pos = skip_block_comment(src, pos).unwrap_or(bytes.len());
        } else if bytes[pos] == b'"' {
            pos = skip_string_literal(src, pos).unwrap_or(bytes.len());
        } else if is_ident_start(bytes[pos]) && (pos == 0 || !is_ident_continue(bytes[pos - 1])) {
            let mut matched_prefix = None;
            for prefix in &sorted_prefixes {
                if src[pos..].starts_with(prefix.as_str()) {
                    matched_prefix = Some(prefix.len());
                    break;
                }
            }
            if let Some(plen) = matched_prefix {
                out.push_str(&src[last_copied..pos]);
                pos += plen;
                last_copied = pos;
                continue;
            }
            let (ident, end) = scan_ident_at(src, pos).unwrap();
            if let Some(target) = aliases.get(ident) {
                out.push_str(&src[last_copied..pos]);
                out.push_str(target);
                last_copied = end;
            }
            pos = end;
        } else {
            pos += next_char_len(src, pos);
        }
    }

    out.push_str(&src[last_copied..]);
    out
}

/// Configuration for [`validate_linked_multi_backend`].
#[cfg(feature = "prism-validate")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiBackendValidationConfig {
    pub validate_spirv: bool,
    pub validate_glsl_es300: bool,
    pub emulate_readonly_storage_with_textures: bool,
    pub adjust_coordinate_space: bool,
    pub spirv_version: (u8, u8),
    pub validation_flags: prism::valid::ValidationFlags,
    pub capabilities: prism::valid::Capabilities,
}

#[cfg(feature = "prism-validate")]
impl Default for MultiBackendValidationConfig {
    fn default() -> Self {
        Self {
            validate_spirv: true,
            validate_glsl_es300: true,
            emulate_readonly_storage_with_textures: true,
            adjust_coordinate_space: true,
            spirv_version: (1, 0),
            validation_flags: prism::valid::ValidationFlags::all(),
            capabilities: prism::valid::Capabilities::all(),
        }
    }
}

/// Generated GLSL ES 300 output for a single non-compute entry point.
#[cfg(feature = "prism-validate")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlslEntryPointOutput {
    pub entry_point: String,
    pub stage: prism::ShaderStage,
    pub source: String,
}

/// Multi-backend validation results across WGSL, Prism IR, SPIR-V, and GLSL ES 300.
#[cfg(feature = "prism-validate")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiBackendValidationReport {
    pub source_hash: String,
    pub entry_points: Vec<String>,
    pub binding_count: usize,
    pub spirv_words: Option<Vec<u32>>,
    pub glsl_es300_sources: Vec<GlslEntryPointOutput>,
}

/// Validates a linked WGSL shader across Prism's WGSL parser, IR validator, SPIR-V backend,
/// and WebGL2 GLSL ES 300 backend (for non-compute entry points).
#[cfg(feature = "prism-validate")]
pub fn validate_linked_multi_backend(
    linked_wgsl: &str,
    config: &MultiBackendValidationConfig,
) -> Result<MultiBackendValidationReport, WeslError> {
    let module = prism::front::wgsl::parse_str(linked_wgsl)
        .map_err(|err| WeslError::WgslParse(err.emit_to_string(linked_wgsl)))?;

    let mut validator = prism::valid::Validator::new(config.validation_flags, config.capabilities);
    let module_info = validator
        .validate(&module)
        .map_err(|err| WeslError::WgslValidation(format!("{err:?}")))?;

    let empty_constants = prism::back::PipelineConstants::default();
    let (spv_module, spv_info) = if !module.overrides.is_empty() {
        prism::back::pipeline_constants::process_overrides(
            &module,
            &module_info,
            None,
            &empty_constants,
        )
        .map_err(|err| WeslError::WgslValidation(format!("override lowering failed: {err}")))?
    } else {
        (
            std::borrow::Cow::Borrowed(&module),
            std::borrow::Cow::Borrowed(&module_info),
        )
    };

    #[cfg(not(target_arch = "wasm32"))]
    let spirv_words = if config.validate_spirv {
        let spv_options = prism::back::spv::Options {
            lang_version: config.spirv_version,
            ..prism::back::spv::Options::default()
        };
        let words = prism::back::spv::write_vec(&spv_module, &spv_info, &spv_options, None)
            .map_err(|err| WeslError::SpirvEmit(err.to_string()))?;
        Some(words)
    } else {
        None
    };
    #[cfg(target_arch = "wasm32")]
    let spirv_words: Option<Vec<u32>> = {
        let _ = (&spv_module, &spv_info);
        if config.validate_spirv {
            return Err(WeslError::SpirvEmit(
                "SPIR-V emission is not available on wasm32 targets (prism/spv-out disabled)"
                    .to_string(),
            ));
        }
        None
    };

    let mut glsl_es300_sources = Vec::new();
    if config.validate_glsl_es300 {
        let mut writer_flags = prism::back::glsl::WriterFlags::empty();
        if config.adjust_coordinate_space {
            writer_flags |= prism::back::glsl::WriterFlags::ADJUST_COORDINATE_SPACE;
        }
        let glsl_options = prism::back::glsl::Options {
            version: prism::back::glsl::Version::Embedded {
                version: 300,
                is_webgl: true,
            },
            writer_flags,
            binding_map: prism::back::glsl::BindingMap::default(),
            zero_initialize_workgroup_memory: false,
            emulate_readonly_storage_with_textures: config.emulate_readonly_storage_with_textures,
        };

        for ep in &module.entry_points {
            if ep.stage.compute_like() {
                continue;
            }
            let (ep_module, ep_info) = if !module.overrides.is_empty() {
                prism::back::pipeline_constants::process_overrides(
                    &module,
                    &module_info,
                    Some((ep.stage, ep.name.as_str())),
                    &empty_constants,
                )
                .map_err(|err| WeslError::GlslEmit {
                    entry_point: ep.name.clone(),
                    stage: format!("{:?}", ep.stage),
                    reason: format!("override lowering failed: {err}"),
                })?
            } else {
                (
                    std::borrow::Cow::Borrowed(&module),
                    std::borrow::Cow::Borrowed(&module_info),
                )
            };
            let pipeline_options = prism::back::glsl::PipelineOptions {
                shader_stage: ep.stage,
                entry_point: ep.name.clone(),
                multiview: None,
            };
            let mut glsl_source = String::new();
            let mut writer = prism::back::glsl::Writer::new(
                &mut glsl_source,
                &ep_module,
                &ep_info,
                &glsl_options,
                &pipeline_options,
                prism::proc::BoundsCheckPolicies::default(),
            )
            .map_err(|err| WeslError::GlslEmit {
                entry_point: ep.name.clone(),
                stage: format!("{:?}", ep.stage),
                reason: err.to_string(),
            })?;
            writer.write().map_err(|err| WeslError::GlslEmit {
                entry_point: ep.name.clone(),
                stage: format!("{:?}", ep.stage),
                reason: err.to_string(),
            })?;
            glsl_es300_sources.push(GlslEntryPointOutput {
                entry_point: ep.name.clone(),
                stage: ep.stage,
                source: glsl_source,
            });
        }
    }

    let mut entry_points: Vec<String> = module
        .entry_points
        .iter()
        .map(|ep| ep.name.clone())
        .collect();
    entry_points.sort();
    let binding_count = module
        .global_variables
        .iter()
        .filter(|(_, var)| var.binding.is_some())
        .count();

    Ok(MultiBackendValidationReport {
        source_hash: blake3::hash(linked_wgsl.as_bytes()).to_hex().to_string(),
        entry_points,
        binding_count,
        spirv_words,
        glsl_es300_sources,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diamond_imports_deduplicated_and_topologically_ordered() {
        let mut pkg = WeslPackage::new("qualia");
        pkg.register(
            "qualia::math::constants",
            r#"
const TAU: f32 = 6.2831853;
fn clamp01(v: f32) -> f32 {
    return clamp(v, 0.0, 1.0);
}
"#,
        )
        .unwrap();
        pkg.register(
            "qualia::spectral::cmf",
            r#"
import qualia::math::constants;

fn eval_cmf_luma(wavelength_norm: f32) -> f32 {
    return clamp01(wavelength_norm) * (TAU * 0.1);
}
"#,
        )
        .unwrap();
        pkg.register(
            "qualia::impostor::raymarch",
            r#"
import qualia::math::constants::{clamp01};

fn march_alpha(t: f32) -> f32 {
    return clamp01(1.0 - t);
}
"#,
        )
        .unwrap();
        pkg.register(
            "qualia::render::surface",
            r#"
import qualia::spectral::cmf::{eval_cmf_luma};
import qualia::impostor::raymarch;

@vertex
fn vs_main(@location(0) pos: vec2<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(pos, 0.0, 1.0);
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    let luma = eval_cmf_luma(uv.x);
    let alpha = qualia::impostor::raymarch::march_alpha(uv.y);
    return vec4<f32>(luma, luma, luma, alpha);
}
"#,
        )
        .unwrap();

        let flags = BTreeMap::new();
        let linked = pkg.link("qualia::render::surface", &flags).unwrap();
        assert_eq!(
            linked.module_order,
            vec![
                "qualia::math::constants",
                "qualia::spectral::cmf",
                "qualia::impostor::raymarch",
                "qualia::render::surface",
            ]
        );
        assert_eq!(linked.wgsl.matches("const TAU: f32").count(), 1);
        assert_eq!(linked.wgsl.matches("fn clamp01").count(), 1);
        assert!(!linked.wgsl.contains("import "));
        assert!(!linked.wgsl.contains("qualia::impostor::raymarch::"));

        let linked_again = pkg.link("qualia::render::surface", &flags).unwrap();
        assert_eq!(linked, linked_again);
    }

    #[test]
    fn import_cycle_is_rejected_fail_closed() {
        let mut reg = WeslModuleRegistry::new();
        reg.register("pkg::a", "import pkg::b; fn fa() {}").unwrap();
        reg.register("pkg::b", "import pkg::c; fn fb() {}").unwrap();
        reg.register("pkg::c", "import pkg::a; fn fc() {}").unwrap();

        let err = reg.link("pkg::a", &BTreeMap::new()).unwrap_err();
        assert_eq!(
            err,
            WeslError::ImportCycle(vec![
                "pkg::a".to_string(),
                "pkg::b".to_string(),
                "pkg::c".to_string(),
                "pkg::a".to_string(),
            ])
        );

        let mut self_reg = WeslModuleRegistry::new();
        self_reg
            .register("pkg::self_loop", "import pkg::self_loop; fn f() {}")
            .unwrap();
        let self_err = self_reg
            .link("pkg::self_loop", &BTreeMap::new())
            .unwrap_err();
        assert_eq!(
            self_err,
            WeslError::ImportCycle(vec![
                "pkg::self_loop".to_string(),
                "pkg::self_loop".to_string(),
            ])
        );
    }

    #[test]
    fn conditional_if_elif_else_top_level_and_function_body() {
        let mut reg = WeslModuleRegistry::new();
        reg.register("qualia::extra", "const EXTRA_GAIN: f32 = 2.0;")
            .unwrap();
        reg.register(
            "qualia::shader",
            r#"
@if(USE_EXTRA)
import qualia::extra;

// Comment with fake @if(NOPE) { } and }
/* Nested /* } @if(NOPE) */ comment */
@if(QUALITY_HIGH) {
    const SAMPLES: u32 = 64u;
} @elif(QUALITY_MED) {
    const SAMPLES: u32 = 16u;
} @else {
    const SAMPLES: u32 = 4u;
}

struct Params {
    base: f32,
    @if(HAS_SCALE)
    scale: f32,
};

@if(INCLUDE_DEBUG_FN)
fn debug_bias() -> f32 {
    return 0.1;
}

@compute @workgroup_size(64)
fn main() {
    /* { brace inside comment } */
    let ignored = "string } with @if(NOPE)";
    @if(USE_EXTRA) {
        let gain = EXTRA_GAIN;
    } @else {
        let gain = 1.0;
    }
    var acc: f32 = gain;
    for (var i = 0u; i < SAMPLES; i = i + 1u) {
        acc = acc + 0.01;
    }
}
"#,
        )
        .unwrap();

        let mut high_flags = BTreeMap::new();
        high_flags.insert("QUALITY_HIGH".to_string(), true);
        high_flags.insert("USE_EXTRA".to_string(), true);
        high_flags.insert("HAS_SCALE".to_string(), true);
        let linked_high = reg.link("qualia::shader", &high_flags).unwrap();
        assert_eq!(
            linked_high.module_order,
            vec!["qualia::extra", "qualia::shader"]
        );
        assert!(linked_high.wgsl.contains("const SAMPLES: u32 = 64u;"));
        assert!(linked_high.wgsl.contains("let gain = EXTRA_GAIN;"));
        assert!(linked_high.wgsl.contains("scale: f32,"));
        assert!(!linked_high.wgsl.contains("fn debug_bias"));

        let mut med_flags = BTreeMap::new();
        med_flags.insert("QUALITY_MED".to_string(), true);
        let linked_med = reg.link("qualia::shader", &med_flags).unwrap();
        assert_eq!(linked_med.module_order, vec!["qualia::shader"]);
        assert!(linked_med.wgsl.contains("const SAMPLES: u32 = 16u;"));
        assert!(linked_med.wgsl.contains("let gain = 1.0;"));
        assert!(!linked_med.wgsl.contains("scale: f32,"));

        let linked_low = reg.link("qualia::shader", &BTreeMap::new()).unwrap();
        assert!(linked_low.wgsl.contains("const SAMPLES: u32 = 4u;"));
    }

    #[test]
    fn orphan_elif_or_else_fails_closed() {
        let mut reg = WeslModuleRegistry::new();
        reg.register("bad::elif_only", "@elif(FOO) fn a() {}")
            .unwrap();
        let err = reg.link("bad::elif_only", &BTreeMap::new()).unwrap_err();
        assert!(matches!(err, WeslError::InvalidDirective { .. }));
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn multi_backend_prism_validation_passes_wgsl_spirv_and_webgl2_glsl_es300() {
        let mut pkg = WeslPackage::new("qualia");
        pkg.register(
            "qualia::spectral::cmf",
            r#"
struct PaletteEntry {
    color: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> palette: array<PaletteEntry>;

fn sample_palette(idx: u32) -> vec4<f32> {
    let n = arrayLength(&palette);
    let safe_idx = min(idx, n - 1u);
    return palette[safe_idx].color;
}
"#,
        )
        .unwrap();
        pkg.register(
            "qualia::render::preview",
            r#"
import qualia::spectral::cmf::{sample_palette};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) palette_idx: u32,
};

@vertex
fn vs_main(@location(0) pos: vec2<f32>, @location(1) idx: u32) -> VsOut {
    var out: VsOut;
    out.pos = vec4<f32>(pos, 0.0, 1.0);
    out.palette_idx = idx;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return sample_palette(in.palette_idx);
}
"#,
        )
        .unwrap();

        let linked = pkg
            .link("qualia::render::preview", &BTreeMap::new())
            .unwrap();
        let report =
            validate_linked_multi_backend(&linked.wgsl, &MultiBackendValidationConfig::default())
                .expect("linked multi-stage shader must validate on WGSL, SPIR-V, and GLSL ES 300");

        assert_eq!(report.entry_points, vec!["fs_main", "vs_main"]);
        assert_eq!(report.binding_count, 1);
        let spirv = report.spirv_words.as_ref().expect("SPIR-V words expected");
        assert_eq!(spirv.first().copied(), Some(0x0723_0203));
        assert_eq!(report.glsl_es300_sources.len(), 2);

        let fs_glsl = report
            .glsl_es300_sources
            .iter()
            .find(|s| s.entry_point == "fs_main")
            .expect("fs_main GLSL ES 300 output");
        assert!(fs_glsl.source.starts_with("#version 300 es"));
        assert!(
            fs_glsl.source.contains("usampler2D"),
            "readonly storage buffer in fragment stage should emulate with usampler2D:\n{}",
            fs_glsl.source
        );
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn multi_backend_validation_rejects_writable_storage_in_webgl2_fragment() {
        let wgsl = r#"
@group(0) @binding(0) var<storage, read_write> out_buf: array<u32>;

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    out_buf[0] = 1u;
    return vec4<f32>(1.0);
}
"#;
        let err = validate_linked_multi_backend(wgsl, &MultiBackendValidationConfig::default())
            .unwrap_err();
        assert!(
            matches!(err, WeslError::GlslEmit { .. }),
            "expected GlslEmit error for writable storage in GLSL ES 300, got: {err:?}"
        );

        let spv_only = MultiBackendValidationConfig {
            validate_glsl_es300: false,
            ..Default::default()
        };
        let report = validate_linked_multi_backend(wgsl, &spv_only).unwrap();
        assert!(report.spirv_words.is_some());
        assert!(report.glsl_es300_sources.is_empty());
    }

    #[cfg(feature = "prism-validate")]
    #[test]
    fn multi_backend_validation_handles_compute_shaders_without_failing_glsl_es300() {
        let mut reg = WeslModuleRegistry::new();
        reg.register(
            "qualia::compute::kernel",
            r#"
@group(0) @binding(0) var<storage, read_write> data: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < arrayLength(&data)) {
        data[i] = data[i] * 2.0;
    }
}
"#,
        )
        .unwrap();
        let linked = reg
            .link("qualia::compute::kernel", &BTreeMap::new())
            .unwrap();
        let report =
            validate_linked_multi_backend(&linked.wgsl, &MultiBackendValidationConfig::default())
                .expect("compute shader should pass WGSL + SPIR-V and skip GLSL ES 300");
        assert_eq!(report.entry_points, vec!["main"]);
        assert!(report.spirv_words.is_some());
        assert!(report.glsl_es300_sources.is_empty());
    }
}
