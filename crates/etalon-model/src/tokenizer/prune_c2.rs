use alloc::vec;
use alloc::vec::Vec;

use super::alphabet::ALPHABET as GPT2_ALPHABET;
use super::json_bpe::{is_preserved_combining_or_glottal, parse_sp_hex_byte};

pub const MIN_C2_PRUNE_RATIO: f32 = 0.60;
pub const MAX_C2_PRUNE_RATIO: f32 = 0.75;
pub const C2_TENSOR_CORE_MULTIPLE: usize = 128;
pub const CBOR_LD_TAG_0501: [u8; 3] = [0xD9, 0x05, 0x01];
const Q42LEX_VAULT_DOMAIN: &[u8] = b"qualia-vault/q42lex/v1\0";
const CBOR_LD_REMAP_CONTEXT: &str = "https://ns.webcivics.net/qualia/q42lex/remap/v1";

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum C2RetentionTier {
    ByteAndControl = 1,
    VibeAndRdfGrammar = 2,
    Q42LexOntology = 3,
    ProtectedBcp47MotherTongue = 4,
    DomainTfIdfTopK = 5,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PruneC2Error {
    EmptyVocabulary,
    InvalidTargetPruneRatio,
    TfIdfLengthMismatch,
    CannotAlignPruneWindow { vocab_size: usize, min_keep: usize, max_keep: usize },
    ProtectedTokensExceedBudget { protected_count: usize, target_keep: usize },
    InvalidCborLdTag,
    MalformedCbor,
    NonCanonicalCbor,
}

impl core::fmt::Display for PruneC2Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "prune_c2: {self:?}")
    }
}
impl core::error::Error for PruneC2Error {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenRemapRecord {
    pub student_id: u32,
    pub teacher_id: u32,
    pub q42lex_fnv60: u64,
    pub q42lex_blake3: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct PruneC2Config<'a> {
    pub target_prune_ratio: f32,
    pub control_token_ids: &'a [u32],
    pub q42lex_terms: &'a [&'a str],
    pub protected_bcp47_subwords: &'a [&'a str],
    pub tfidf_scores: Option<&'a [f32]>,
}

impl Default for PruneC2Config<'_> {
    fn default() -> Self {
        Self {
            target_prune_ratio: 0.68,
            control_token_ids: &[],
            q42lex_terms: &[],
            protected_bcp47_subwords: &[],
            tfidf_scores: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PruneC2Result {
    pub teacher_vocab_size: u32,
    pub student_vocab_size: u32,
    pub pruned_count: u32,
    pub actual_prune_ratio: f32,
    pub tier_counts: [u32; 5],
    pub remap: Vec<TokenRemapRecord>,
    pub teacher_to_student: Vec<Option<u32>>,
}

/// Deterministic 60-bit FNV-1a `Q42LEX` identifier matching `qualia_core_types::q_hash`.
#[inline]
pub const fn q42lex_fnv60_hash(term: &str) -> u64 {
    let bytes = term.as_bytes();
    let (mut hash, mut i) = (0xcbf2_9ce4_8422_2325u64, 0usize);
    while i < bytes.len() {
        hash = (hash ^ (bytes[i] as u64)).wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    hash & 0x0FFF_FFFF_FFFF_FFFF
}

/// Deterministic 64-bit domain-separated BLAKE3 `Q42LEX` identifier matching `qualia_vault::q_hash`.
pub fn q42lex_blake3_hash(term: &str) -> u64 {
    let mut msg = Vec::with_capacity(Q42LEX_VAULT_DOMAIN.len() + term.len());
    msg.extend_from_slice(Q42LEX_VAULT_DOMAIN);
    msg.extend_from_slice(term.as_bytes());
    u64::from_le_bytes(blake3_hash_32(&msg)[..8].try_into().unwrap())
}

const B3_IV: [u32; 8] = [
    0x6A09_E667, 0xBB67_AE85, 0x3C6E_F372, 0xA54F_F53A,
    0x510E_527F, 0x9B05_688C, 0x1F83_D9AB, 0x5BE0_CD19,
];
const B3_PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
const B3_ROUNDS: [[usize; 6]; 8] = [
    [0, 4, 8, 12, 0, 1], [1, 5, 9, 13, 2, 3], [2, 6, 10, 14, 4, 5], [3, 7, 11, 15, 6, 7],
    [0, 5, 10, 15, 8, 9], [1, 6, 11, 12, 10, 11], [2, 7, 8, 13, 12, 13], [3, 4, 9, 14, 14, 15],
];

fn b3_compress(cv: &[u32; 8], block: &[u8; 64], counter: u64, block_len: u32, flags: u32) -> [u32; 8] {
    let m_init: [u32; 16] = core::array::from_fn(|i| u32::from_le_bytes(block[i * 4..i * 4 + 4].try_into().unwrap()));
    let mut m = m_init;
    let mut s = [
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        B3_IV[0], B3_IV[1], B3_IV[2], B3_IV[3],
        counter as u32, (counter >> 32) as u32, block_len, flags,
    ];
    for _ in 0..7 {
        for [a, b, c, d, x, y] in B3_ROUNDS {
            s[a] = s[a].wrapping_add(s[b]).wrapping_add(m[x]);
            s[d] = (s[d] ^ s[a]).rotate_right(16);
            s[c] = s[c].wrapping_add(s[d]);
            s[b] = (s[b] ^ s[c]).rotate_right(12);
            s[a] = s[a].wrapping_add(s[b]).wrapping_add(m[y]);
            s[d] = (s[d] ^ s[a]).rotate_right(8);
            s[c] = s[c].wrapping_add(s[d]);
            s[b] = (s[b] ^ s[c]).rotate_right(7);
        }
        m = core::array::from_fn(|i| m[B3_PERM[i]]);
    }
    core::array::from_fn(|i| s[i] ^ s[i + 8])
}

pub(crate) fn blake3_hash_32(data: &[u8]) -> [u8; 32] {
    let to_b = |w: &[u32; 8]| -> [u8; 32] {
        let mut o = [0u8; 32];
        for (i, &v) in w.iter().enumerate() {
            o[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        o
    };
    if data.is_empty() {
        return to_b(&b3_compress(&B3_IV, &[0u8; 64], 0, 0, 1 | 2 | 8));
    }
    let (mut stack, mut pos, mut chunk_idx) = (Vec::<[u32; 8]>::new(), 0usize, 0u64);
    while pos < data.len() {
        let end = (pos + 1024).min(data.len());
        let (chunk, is_last) = (&data[pos..end], end == data.len());
        pos = end;
        let (mut cv, b_count) = (B3_IV, chunk.len().div_ceil(64));
        for bi in 0..b_count {
            let sl = &chunk[bi * 64..((bi + 1) * 64).min(chunk.len())];
            let mut blk = [0u8; 64];
            blk[..sl.len()].copy_from_slice(sl);
            let fl = u32::from(bi == 0)
                | (u32::from(bi + 1 == b_count) << 1)
                | (u32::from(is_last && chunk_idx == 0 && bi + 1 == b_count) << 3);
            cv = b3_compress(&cv, &blk, chunk_idx, sl.len() as u32, fl);
        }
        if is_last && chunk_idx == 0 {
            return to_b(&cv);
        }
        let mut total = chunk_idx + 1;
        while (total & 1) == 0 && !stack.is_empty() && !(is_last && stack.len() == 1) {
            let mut pblk = [0u8; 64];
            pblk[..32].copy_from_slice(&to_b(&stack.pop().unwrap()));
            pblk[32..].copy_from_slice(&to_b(&cv));
            cv = b3_compress(&B3_IV, &pblk, 0, 64, 4);
            total >>= 1;
        }
        stack.push(cv);
        chunk_idx += 1;
    }
    while stack.len() > 1 {
        let (right, left) = (stack.pop().unwrap(), stack.pop().unwrap());
        let mut pblk = [0u8; 64];
        pblk[..32].copy_from_slice(&to_b(&left));
        pblk[32..].copy_from_slice(&to_b(&right));
        let fl = 4 | (u32::from(stack.is_empty()) << 3);
        stack.push(b3_compress(&B3_IV, &pblk, 0, 64, fl));
    }
    to_b(&stack[0])
}

fn is_grammar_core(clean: &str) -> bool {
    const EXACT: &str = ",@prefix,@base,aura,pulse,law,using,direction,cohort,requires,capability,import,<think>,</think>,::,->,=>,~>,^>,-o,<=,>=,==,!=,mWh,Hz,mm,nm,Pa,mol,rad,sr,µ,Ω,°,±,×,÷,²,³,⁻,";
    const PRE: &str = "did:q42:|urn:|qualia://|q42://|hmc://|http://|https://|sh:|xsd:|rdf:|rdfs:|prov:|dcterms:|lic:|env:|fauna:|flora:|biosphere:|emf:|qac:|qudt:|cue:|lod:|nquin:|q16:|p64:";
    const SUF: &str = ".vibe|.q42|.p64|.p64b|.10d|.hmc|.m64|.qac|.emf|.qap|.qar";
    (!clean.contains(',') && EXACT.split(',').any(|w| !w.is_empty() && w == clean))
        || PRE.split('|').any(|p| clean.starts_with(p))
        || SUF.split('|').any(|s| clean.ends_with(s))
}

fn classify_protected_tier(id: u32, tok: &str, cfg: &PruneC2Config<'_>) -> Option<C2RetentionTier> {
    const CTRL: &str = "<s>|</s>|<pad>|<unk>|<bos>|<eos>|<|endoftext|>|<|im_start|>|<|im_end|>";
    if cfg.control_token_ids.contains(&id)
        || (!tok.contains('|') && CTRL.split('|').any(|w| w == tok))
        || tok == "<|endoftext|>"
        || tok == "<|im_start|>"
        || tok == "<|im_end|>"
        || parse_sp_hex_byte(tok).is_some()
        || (tok.chars().count() == 1 && tok.chars().next().is_some_and(|c| (c as u32) < 128 || GPT2_ALPHABET.contains(&c)))
    {
        return Some(C2RetentionTier::ByteAndControl);
    }
    let clean = tok.strip_prefix('\u{2581}').or_else(|| tok.strip_prefix('\u{0120}')).unwrap_or(tok);
    if !clean.is_empty() && is_grammar_core(clean) {
        return Some(C2RetentionTier::VibeAndRdfGrammar);
    }
    if !clean.is_empty() && cfg.q42lex_terms.iter().any(|t| *t == clean || (clean.len() >= 3 && t.contains(clean))) {
        return Some(C2RetentionTier::Q42LexOntology);
    }
    let is_lang = clean.starts_with('@') && clean.len() >= 3 && clean.as_bytes()[1..].iter().all(|b| b.is_ascii_alphanumeric() || *b == b'-');
    if (!clean.is_empty() && (cfg.protected_bcp47_subwords.contains(&clean) || cfg.protected_bcp47_subwords.contains(&tok)))
        || tok.chars().any(|c| is_preserved_combining_or_glottal(c) || matches!(c as u32, 0x0250..=0x02AF))
        || is_lang
    {
        return Some(C2RetentionTier::ProtectedBcp47MotherTongue);
    }
    None
}

/// Deterministic 5-tier Path C2 `Q42LEX` vocabulary pruner (`60%–75%` reduction, `128`-token aligned).
pub fn prune_vocabulary_path_c2(
    teacher_vocab: &[&str],
    config: &PruneC2Config<'_>,
) -> Result<PruneC2Result, PruneC2Error> {
    let total = teacher_vocab.len();
    if total == 0 {
        return Err(PruneC2Error::EmptyVocabulary);
    }
    if !config.target_prune_ratio.is_finite()
        || !(MIN_C2_PRUNE_RATIO..=MAX_C2_PRUNE_RATIO).contains(&config.target_prune_ratio)
    {
        return Err(PruneC2Error::InvalidTargetPruneRatio);
    }
    if config.tfidf_scores.is_some_and(|s| s.len() != total) {
        return Err(PruneC2Error::TfIdfLengthMismatch);
    }

    let (min_keep, max_keep) = (total.div_ceil(4), (total * 2) / 5);
    let desired = (((1.0 - config.target_prune_ratio) * (total as f32)) + 0.5) as usize;
    let first_al = min_keep.div_ceil(C2_TENSOR_CORE_MULTIPLE) * C2_TENSOR_CORE_MULTIPLE;
    let last_al = (max_keep / C2_TENSOR_CORE_MULTIPLE) * C2_TENSOR_CORE_MULTIPLE;
    if first_al == 0 || first_al > last_al {
        return Err(PruneC2Error::CannotAlignPruneWindow { vocab_size: total, min_keep, max_keep });
    }
    let target_keep = (desired.div_ceil(C2_TENSOR_CORE_MULTIPLE) * C2_TENSOR_CORE_MULTIPLE).clamp(first_al, last_al);

    let (mut assigned, mut protected_count, mut tier_counts) = (vec![None; total], 0usize, [0u32; 5]);
    for (idx, &tok) in teacher_vocab.iter().enumerate() {
        if let Some(tier) = classify_protected_tier(idx as u32, tok, config) {
            assigned[idx] = Some(tier);
            protected_count += 1;
            tier_counts[(tier as usize) - 1] += 1;
        }
    }
    if protected_count > target_keep {
        return Err(PruneC2Error::ProtectedTokensExceedBudget { protected_count, target_keep });
    }

    let needed = target_keep - protected_count;
    if needed > 0 {
        let mut cands: Vec<(usize, f32)> = (0..total)
            .filter(|&i| assigned[i].is_none())
            .map(|i| {
                let s = config.tfidf_scores.map_or(-(i as f32), |a| if a[i].is_finite() { a[i] } else { f32::NEG_INFINITY });
                (i, s)
            })
            .collect();
        cands.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        for &(idx, _) in cands.iter().take(needed) {
            assigned[idx] = Some(C2RetentionTier::DomainTfIdfTopK);
            tier_counts[4] += 1;
        }
    }

    let (mut remap, mut teacher_to_student) = (Vec::with_capacity(target_keep), vec![None; total]);
    for (t_idx, slot) in assigned.iter().enumerate() {
        if slot.is_some() {
            let s_id = remap.len() as u32;
            let tok = teacher_vocab[t_idx];
            teacher_to_student[t_idx] = Some(s_id);
            remap.push(TokenRemapRecord {
                student_id: s_id,
                teacher_id: t_idx as u32,
                q42lex_fnv60: q42lex_fnv60_hash(tok),
                q42lex_blake3: q42lex_blake3_hash(tok),
            });
        }
    }
    let pruned_count = (total - remap.len()) as u32;
    Ok(PruneC2Result {
        teacher_vocab_size: total as u32,
        student_vocab_size: remap.len() as u32,
        pruned_count,
        actual_prune_ratio: (pruned_count as f32) / (total as f32),
        tier_counts,
        remap,
        teacher_to_student,
    })
}

fn cbor_push_head(out: &mut Vec<u8>, major: u8, val: u64) {
    let hi = major << 5;
    if val <= 23 {
        out.push(hi | (val as u8));
    } else if val <= 0xFF {
        out.extend_from_slice(&[hi | 24, val as u8]);
    } else {
        let (info, width) = if val <= 0xFFFF { (25, 2) } else if val <= 0xFFFF_FFFF { (26, 4) } else { (27, 8) };
        out.push(hi | info);
        out.extend_from_slice(&val.to_be_bytes()[8 - width..]);
    }
}

fn cbor_push_tstr(out: &mut Vec<u8>, s: &str) {
    cbor_push_head(out, 3, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}

fn cbor_read_head(b: &[u8], pos: &mut usize) -> Result<(u8, u64), PruneC2Error> {
    let first = *b.get(*pos).ok_or(PruneC2Error::MalformedCbor)?;
    *pos += 1;
    let (major, info) = (first >> 5, first & 0x1F);
    if info <= 23 {
        return Ok((major, info as u64));
    }
    if !(24..=27).contains(&info) {
        return Err(PruneC2Error::MalformedCbor);
    }
    let width = 1usize << (info - 24);
    let slice = b.get(*pos..*pos + width).ok_or(PruneC2Error::MalformedCbor)?;
    *pos += width;
    let val = slice.iter().fold(0u64, |acc, &x| (acc << 8) | (x as u64));
    let min_canonical = [24u64, 0x100, 0x1_0000, 0x1_0000_0000][(info - 24) as usize];
    if val < min_canonical {
        return Err(PruneC2Error::NonCanonicalCbor);
    }
    Ok((major, val))
}

fn cbor_expect_tstr(b: &[u8], pos: &mut usize, expected: &str) -> Result<(), PruneC2Error> {
    let (major, len) = cbor_read_head(b, pos)?;
    let len = usize::try_from(len).map_err(|_| PruneC2Error::MalformedCbor)?;
    let s = (major == 3)
        .then(|| b.get(*pos..*pos + len))
        .flatten()
        .and_then(|sl| core::str::from_utf8(sl).ok())
        .ok_or(PruneC2Error::MalformedCbor)?;
    *pos += len;
    (s == expected).then_some(()).ok_or(PruneC2Error::NonCanonicalCbor)
}

/// Serialize deterministic RFC 8949 W3C CBOR-LD (`0xD9 0x0501`) `token_id_remap.cborld`.
pub fn encode_token_id_remap_cborld(
    teacher_vocab_size: u32,
    remap: &[TokenRemapRecord],
) -> Result<Vec<u8>, PruneC2Error> {
    for (idx, r) in remap.iter().enumerate() {
        if r.student_id != (idx as u32)
            || r.teacher_id >= teacher_vocab_size
            || (r.q42lex_fnv60 >> 60) != 0
            || (idx > 0 && r.teacher_id <= remap[idx - 1].teacher_id)
        {
            return Err(PruneC2Error::MalformedCbor);
        }
    }
    let mut out = Vec::with_capacity(64 + remap.len() * 24);
    out.extend_from_slice(&CBOR_LD_TAG_0501);
    cbor_push_head(&mut out, 5, 5);
    for (k, v) in [("v", 1u64), ("ns", remap.len() as u64), ("nt", teacher_vocab_size as u64)] {
        cbor_push_tstr(&mut out, k);
        cbor_push_head(&mut out, 0, v);
    }
    cbor_push_tstr(&mut out, "rows");
    cbor_push_head(&mut out, 4, remap.len() as u64);
    for r in remap {
        cbor_push_head(&mut out, 4, 3);
        cbor_push_head(&mut out, 0, r.teacher_id as u64);
        cbor_push_head(&mut out, 0, r.q42lex_fnv60);
        cbor_push_head(&mut out, 0, r.q42lex_blake3);
    }
    cbor_push_tstr(&mut out, "@context");
    cbor_push_tstr(&mut out, CBOR_LD_REMAP_CONTEXT);
    Ok(out)
}

/// Deserialize and verify deterministic W3C CBOR-LD (`0xD9 0x0501`) `token_id_remap.cborld`.
pub fn decode_token_id_remap_cborld(
    bytes: &[u8],
) -> Result<(u32, Vec<TokenRemapRecord>), PruneC2Error> {
    if bytes.get(..3) != Some(&CBOR_LD_TAG_0501) {
        return Err(PruneC2Error::InvalidCborLdTag);
    }
    let mut pos = 3usize;
    let read_u = |p: &mut usize| -> Result<u64, PruneC2Error> {
        let (m, v) = cbor_read_head(bytes, p)?;
        (m == 0).then_some(v).ok_or(PruneC2Error::MalformedCbor)
    };
    if cbor_read_head(bytes, &mut pos)? != (5, 5) {
        return Err(PruneC2Error::MalformedCbor);
    }
    cbor_expect_tstr(bytes, &mut pos, "v")?;
    if read_u(&mut pos)? != 1 {
        return Err(PruneC2Error::MalformedCbor);
    }
    cbor_expect_tstr(bytes, &mut pos, "ns")?;
    let ns_u64 = read_u(&mut pos)?;
    cbor_expect_tstr(bytes, &mut pos, "nt")?;
    let nt = u32::try_from(read_u(&mut pos)?).map_err(|_| PruneC2Error::MalformedCbor)?;
    let ns = usize::try_from(ns_u64).map_err(|_| PruneC2Error::MalformedCbor)?;

    cbor_expect_tstr(bytes, &mut pos, "rows")?;
    if cbor_read_head(bytes, &mut pos)? != (4, ns_u64) {
        return Err(PruneC2Error::MalformedCbor);
    }
    let mut rows: Vec<TokenRemapRecord> = Vec::with_capacity(ns);
    for idx in 0..ns {
        if cbor_read_head(bytes, &mut pos)? != (4, 3) {
            return Err(PruneC2Error::MalformedCbor);
        }
        let teacher_id = u32::try_from(read_u(&mut pos)?).map_err(|_| PruneC2Error::MalformedCbor)?;
        let fnv60 = read_u(&mut pos)?;
        let b3_64 = read_u(&mut pos)?;
        if teacher_id >= nt || (fnv60 >> 60) != 0 {
            return Err(PruneC2Error::MalformedCbor);
        }
        if idx > 0 && teacher_id <= rows[idx - 1].teacher_id {
            return Err(PruneC2Error::NonCanonicalCbor);
        }
        rows.push(TokenRemapRecord {
            student_id: idx as u32,
            teacher_id,
            q42lex_fnv60: fnv60,
            q42lex_blake3: b3_64,
        });
    }
    cbor_expect_tstr(bytes, &mut pos, "@context")?;
    cbor_expect_tstr(bytes, &mut pos, CBOR_LD_REMAP_CONTEXT)?;
    (pos == bytes.len()).then_some((nt, rows)).ok_or(PruneC2Error::MalformedCbor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::String;

    #[test]
    fn blake3_known_vectors_and_5tier_path_c2_pruning_with_cborld_0501_roundtrip() {
        assert_eq!(&blake3_hash_32(b"")[..8], &[0xaf, 0x13, 0x49, 0xb9, 0xf5, 0xf9, 0xa1, 0xa6]);
        assert_eq!(q42lex_fnv60_hash("") & 0xF000_0000_0000_0000, 0);

        let mut owned: Vec<String> = (0..=255u8).map(|b| alloc::format!("<0x{:02X}>", b)).collect();
        let protected = [
            "<s>", "</s>", "@prefix", "@base", "aura", "pulse", "law", "using", "did:q42:node1",
            "urn:qualia:v1", "µ", "Ω", "env:AlpineRidge", "Eucalyptus", "Ngunnawal\u{02BC}s",
            "ng\u{0061}\u{0301}ri", "@en-AU",
        ];
        owned.extend(protected.iter().map(|s| (*s).into()));
        while owned.len() < 2048 {
            owned.push(alloc::format!("chat_filler_tok_{}", owned.len()));
        }
        let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
        let mut scores = vec![0.1f32; 2048];
        scores[1900] = 99.0;
        scores[1901] = 98.0;

        let cfg = PruneC2Config {
            target_prune_ratio: 0.68,
            control_token_ids: &[0, 256, 257],
            q42lex_terms: &["Eucalyptus", "PendulousFalcateLanceolate"],
            protected_bcp47_subwords: &["Ngunnawal\u{02BC}s"],
            tfidf_scores: Some(&scores),
        };
        let res = prune_vocabulary_path_c2(&refs, &cfg).unwrap();
        assert_eq!(res.student_vocab_size % 128, 0);
        assert!((0.60..=0.75).contains(&res.actual_prune_ratio));
        assert!(res.tier_counts.iter().all(|&c| c > 0));
        for s in protected {
            assert!(res.teacher_to_student[refs.iter().position(|&x| x == s).unwrap()].is_some());
        }
        assert!(res.teacher_to_student[1900].is_some() && res.teacher_to_student[1901].is_some());

        let cborld = encode_token_id_remap_cborld(res.teacher_vocab_size, &res.remap).unwrap();
        assert_eq!(&cborld[..3], &[0xD9, 0x05, 0x01]);
        assert_eq!(decode_token_id_remap_cborld(&cborld).unwrap(), (2048, res.remap));
    }
}
