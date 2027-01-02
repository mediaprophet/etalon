use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use super::alphabet::{decode as decode_gpt2_byte, ALPHABET as GPT2_ALPHABET};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JsonBpeFlavor {
    TiktokenByteLevel,
    SentencePieceBpe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JsonBpeNormalizerPolicy {
    PreserveCombiningAndGlottal,
    RejectDestructiveConfig,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JsonBpeError {
    InvalidUtf8,
    MalformedJson,
    UnsupportedModelType,
    DestructiveNormalizerForbidden,
    MissingTokenInVocab,
    UnknownTokenId(u32),
    InvalidDropoutProbability,
    InvalidByteSequence,
}

impl core::fmt::Display for JsonBpeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "json_bpe: {self:?}")
    }
}
impl core::error::Error for JsonBpeError {}

#[inline]
pub fn philox4x32_10(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for _ in 0..10 {
        let p0 = (ctr[0] as u64).wrapping_mul(0xD251_1F53);
        let p1 = (ctr[2] as u64).wrapping_mul(0xCD9E_8D57);
        ctr = [
            ((p1 >> 32) as u32) ^ ctr[1] ^ key[0],
            p1 as u32,
            ((p0 >> 32) as u32) ^ ctr[3] ^ key[1],
            p0 as u32,
        ];
        key = [key[0].wrapping_add(0x9E37_79B9), key[1].wrapping_add(0xBB67_AE85)];
    }
    ctr
}

#[inline]
pub fn is_preserved_combining_or_glottal(c: char) -> bool {
    let u = c as u32;
    (0x02BB..=0x02BC).contains(&u) || (0x0300..=0x036F).contains(&u) || (0x0483..=0x0489).contains(&u)
        || (0x0591..=0x05BD).contains(&u) || (0x0610..=0x061A).contains(&u) || (0x064B..=0x065F).contains(&u)
        || (0x0900..=0x0903).contains(&u) || (0x1AB0..=0x1AFF).contains(&u) || (0x1DC0..=0x1DFF).contains(&u)
        || (0x20D0..=0x20FF).contains(&u) || (0xFE20..=0xFE2F).contains(&u)
}

#[inline]
pub(super) fn parse_sp_hex_byte(tok: &str) -> Option<u8> {
    let b = tok.as_bytes();
    if b.len() == 6 && b[0] == b'<' && b[1] == b'0' && matches!(b[2], b'x' | b'X') && b[5] == b'>' {
        Some(((b[3] as char).to_digit(16)? as u8) << 4 | ((b[4] as char).to_digit(16)? as u8))
    } else {
        None
    }
}

pub(super) struct JsonCur<'a> {
    pub src: &'a str,
    pub p: usize,
}

impl<'a> JsonCur<'a> {
    pub fn new(bytes: &'a [u8]) -> Result<Self, JsonBpeError> {
        Ok(Self { src: core::str::from_utf8(bytes).map_err(|_| JsonBpeError::InvalidUtf8)?, p: 0 })
    }
    pub fn ws(&mut self) -> Option<u8> {
        let b = self.src.as_bytes();
        while self.p < b.len() && matches!(b[self.p], b' ' | b'\t' | b'\r' | b'\n') {
            self.p += 1;
        }
        b.get(self.p).copied()
    }
    pub fn eat(&mut self, ch: u8) -> Result<(), JsonBpeError> {
        (self.ws() == Some(ch)).then(|| self.p += 1).ok_or(JsonBpeError::MalformedJson)
    }
    pub fn more(&mut self, end_ch: u8) -> bool {
        let at_end = self.ws() == Some(end_ch);
        if at_end {
            self.p += 1;
        }
        !at_end
    }
    pub fn step(&mut self, end_ch: u8) -> Result<(), JsonBpeError> {
        match self.ws() {
            Some(b',') => {
                self.p += 1;
                (self.ws() != Some(end_ch)).then_some(()).ok_or(JsonBpeError::MalformedJson)
            }
            Some(c) if c == end_ch => Ok(()),
            _ => Err(JsonBpeError::MalformedJson),
        }
    }
    pub fn str(&mut self) -> Result<String, JsonBpeError> {
        self.eat(b'"')?;
        let b = self.src.as_bytes();
        let hex4 = |o: usize| u16::from_str_radix(self.src.get(o..o + 4)?, 16).ok();
        let mut out = String::new();
        while self.p < b.len() {
            if b[self.p] == b'"' {
                self.p += 1;
                return Ok(out);
            }
            if b[self.p] != b'\\' {
                let c = self.src[self.p..].chars().next().ok_or(JsonBpeError::MalformedJson)?;
                out.push(c);
                self.p += c.len_utf8();
                continue;
            }
            let esc = *b.get(self.p + 1).ok_or(JsonBpeError::MalformedJson)?;
            self.p += 2;
            let ch = if let Some(idx) = b"\"\\/bfnrt".iter().position(|&x| x == esc) {
                ['"', '\\', '/', '\u{0008}', '\u{000C}', '\n', '\r', '\t'][idx]
            } else if esc == b'u' {
                let u1 = hex4(self.p).ok_or(JsonBpeError::MalformedJson)?;
                self.p += 4;
                let cp = if (0xD800..=0xDBFF).contains(&u1) {
                    let u2 = (b.get(self.p..self.p + 2) == Some(b"\\u"))
                        .then(|| hex4(self.p + 2))
                        .flatten()
                        .filter(|u| (0xDC00..=0xDFFF).contains(u))
                        .ok_or(JsonBpeError::MalformedJson)?;
                    self.p += 6;
                    0x1_0000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00))
                } else {
                    u1 as u32
                };
                char::from_u32(cp).ok_or(JsonBpeError::MalformedJson)?
            } else {
                return Err(JsonBpeError::MalformedJson);
            };
            out.push(ch);
        }
        Err(JsonBpeError::MalformedJson)
    }
    pub fn u32(&mut self) -> Result<u32, JsonBpeError> {
        self.ws();
        let b = self.src.as_bytes();
        let n = b[self.p..].iter().take_while(|c| c.is_ascii_digit()).count();
        let v = self.src.get(self.p..self.p + n).filter(|s| !s.is_empty()).and_then(|s| s.parse().ok()).ok_or(JsonBpeError::MalformedJson)?;
        self.p += n;
        Ok(v)
    }
    pub fn bool(&mut self) -> Result<bool, JsonBpeError> {
        self.ws();
        let rest = &self.src[self.p..];
        let (val, len) = if rest.starts_with("true") { (true, 4) } else if rest.starts_with("false") { (false, 5) } else { return Err(JsonBpeError::MalformedJson) };
        self.p += len;
        Ok(val)
    }
    pub fn skip(&mut self) -> Result<&'a str, JsonBpeError> {
        let first = self.ws().ok_or(JsonBpeError::MalformedJson)?;
        let start = self.p;
        if first == b'"' {
            self.str()?;
            return Ok(&self.src[start..self.p]);
        }
        let b = self.src.as_bytes();
        if !matches!(first, b'{' | b'[') {
            let n = b[self.p..].iter().take_while(|&&c| !matches!(c, b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n')).count();
            self.p += (n > 0).then_some(n).ok_or(JsonBpeError::MalformedJson)?;
            return Ok(&self.src[start..self.p]);
        }
        let mut depth = 0usize;
        while self.p < b.len() {
            match b[self.p] {
                b'"' => drop(self.str()?),
                b'{' | b'[' => { depth += 1; self.p += 1; }
                b'}' | b']' => {
                    depth = depth.checked_sub(1).ok_or(JsonBpeError::MalformedJson)?;
                    self.p += 1;
                    if depth == 0 { return Ok(&self.src[start..self.p]); }
                }
                _ => self.p += 1,
            }
        }
        Err(JsonBpeError::MalformedJson)
    }
    pub fn added_tokens(&mut self, out: &mut Vec<(String, u32)>) -> Result<(), JsonBpeError> {
        self.eat(b'[')?;
        while self.more(b']') {
            self.eat(b'{')?;
            let (mut id, mut txt) = (None, None);
            while self.more(b'}') {
                let k = self.str()?;
                self.eat(b':')?;
                match k.as_str() {
                    "id" => id = Some(self.u32()?),
                    "content" => txt = Some(self.str()?),
                    _ => drop(self.skip()?),
                }
                self.step(b'}')?;
            }
            if let (Some(t), Some(i)) = (txt, id) {
                out.push((t, i));
            }
            self.step(b']')?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct JsonBpeTokenizer {
    flavor: JsonBpeFlavor,
    byte_fallback: bool,
    had_destructive_normalizer_decl: bool,
    vocab: BTreeMap<String, u32>,
    id_to_token: BTreeMap<u32, String>,
    merges: BTreeMap<(String, String), u32>,
    added_tokens: Vec<(String, u32)>,
    byte_fallback_ids: [Option<u32>; 256],
}

impl JsonBpeTokenizer {
    pub fn from_tokenizer_json(json_bytes: &[u8]) -> Result<Self, JsonBpeError> {
        Self::from_tokenizer_json_with_policy(json_bytes, JsonBpeNormalizerPolicy::PreserveCombiningAndGlottal)
    }

    pub fn from_tokenizer_json_with_policy(json_bytes: &[u8], policy: JsonBpeNormalizerPolicy) -> Result<Self, JsonBpeError> {
        let mut c = JsonCur::new(json_bytes)?;
        c.eat(b'{')?;
        let (mut vocab, mut merges, mut added_tokens) = (BTreeMap::new(), BTreeMap::new(), Vec::new());
        let (mut byte_fallback, mut metaspace, mut byte_level, mut bad_norm, mut saw_model) = (false, false, false, false, false);

        while c.more(b'}') {
            let key = c.str()?;
            c.eat(b':')?;
            match key.as_str() {
                "normalizer" => {
                    let s = c.skip()?;
                    bad_norm |= s.contains("\"NFKC\"") || s.contains("\"NFKD\"") || s.contains("\"StripAccents\"");
                }
                "pre_tokenizer" | "decoder" => {
                    let s = c.skip()?;
                    metaspace |= s.contains("\"Metaspace\"") || s.contains('\u{2581}') || s.contains("\\u2581");
                    byte_level |= s.contains("\"ByteLevel\"");
                }
                "added_tokens" => c.added_tokens(&mut added_tokens)?,
                "model" => { saw_model = true; parse_bpe_model(&mut c, &mut vocab, &mut merges, &mut byte_fallback)?; }
                _ => drop(c.skip()?),
            }
            c.step(b'}')?;
        }
        if !saw_model || vocab.is_empty() { return Err(JsonBpeError::MalformedJson); }
        if bad_norm && policy == JsonBpeNormalizerPolicy::RejectDestructiveConfig { return Err(JsonBpeError::DestructiveNormalizerForbidden); }
        let is_sp = !(byte_level && !metaspace) && (metaspace || byte_fallback || vocab.keys().any(|k| k.contains('\u{2581}')));
        let flavor = if is_sp { JsonBpeFlavor::SentencePieceBpe } else { JsonBpeFlavor::TiktokenByteLevel };
        let (mut id_to_token, mut byte_fallback_ids) = (BTreeMap::new(), [None; 256]);
        for (tok, &id) in &vocab {
            id_to_token.insert(id, tok.clone());
            if let Some(byte) = parse_sp_hex_byte(tok) { byte_fallback_ids[byte as usize] = Some(id); }
        }
        added_tokens.iter().for_each(|(txt, id)| { id_to_token.entry(*id).or_insert_with(|| txt.clone()); });
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        Ok(Self { flavor, byte_fallback, had_destructive_normalizer_decl: bad_norm, vocab, id_to_token, merges, added_tokens, byte_fallback_ids })
    }

    pub const fn flavor(&self) -> JsonBpeFlavor { self.flavor }
    pub const fn had_destructive_normalizer_decl(&self) -> bool { self.had_destructive_normalizer_decl }
    pub fn vocab_size(&self) -> usize { self.id_to_token.len() }
    pub fn token_to_id(&self, token: &str) -> Option<u32> { self.vocab.get(token).copied() }
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, JsonBpeError> { self.encode_with_bpe_dropout(text, 0.0, 0, 0) }

    pub fn encode_with_bpe_dropout(&self, text: &str, p_drop: f32, philox_seed: u64, sample_seq_id: u64) -> Result<Vec<u32>, JsonBpeError> {
        if !p_drop.is_finite() || !(0.0..1.0).contains(&p_drop) {
            return Err(JsonBpeError::InvalidDropoutProbability);
        }
        let (mut out, mut cur, mut span_id) = (Vec::new(), 0usize, 0u32);
        while cur < text.len() {
            if let Some((aid, pos, alen)) = find_earliest_added(&self.added_tokens, &text[cur..]) {
                if pos > 0 {
                    self.encode_span(&text[cur..cur + pos], p_drop, philox_seed, sample_seq_id, &mut span_id, &mut out)?;
                }
                out.push(aid);
                cur += pos + alen;
            } else {
                self.encode_span(&text[cur..], p_drop, philox_seed, sample_seq_id, &mut span_id, &mut out)?;
                break;
            }
        }
        Ok(out)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, JsonBpeError> {
        let mut raw = Vec::new();
        for &id in ids {
            if let Some((txt, _)) = self.added_tokens.iter().find(|(_, aid)| *aid == id) {
                raw.extend_from_slice(txt.as_bytes());
                continue;
            }
            let tok = self.id_to_token.get(&id).ok_or(JsonBpeError::UnknownTokenId(id))?;
            if self.flavor == JsonBpeFlavor::TiktokenByteLevel {
                for c in tok.chars() {
                    if let Some(b) = decode_gpt2_byte(c) {
                        raw.push(b);
                    } else {
                        raw.extend_from_slice(c.encode_utf8(&mut [0u8; 4]).as_bytes());
                    }
                }
            } else if let Some(b) = parse_sp_hex_byte(tok) {
                raw.push(b);
            } else {
                for c in tok.chars() {
                    let ch = if c == '\u{2581}' { ' ' } else { c };
                    raw.extend_from_slice(ch.encode_utf8(&mut [0u8; 4]).as_bytes());
                }
            }
        }
        String::from_utf8(raw).map_err(|_| JsonBpeError::InvalidByteSequence)
    }

    fn encode_span(&self, span: &str, p_drop: f32, seed: u64, seq_id: u64, span_id: &mut u32, out: &mut Vec<u32>) -> Result<(), JsonBpeError> {
        if self.flavor == JsonBpeFlavor::TiktokenByteLevel {
            for pre in pretokenize_tiktoken(span) {
                let mut syms: Vec<String> = pre.as_bytes().iter().map(|&b| GPT2_ALPHABET[b as usize].to_string()).collect();
                self.merge_syms(&mut syms, p_drop, seed, seq_id, *span_id);
                *span_id = span_id.wrapping_add(1);
                for s in syms {
                    out.push(*self.vocab.get(&s).ok_or(JsonBpeError::MissingTokenInVocab)?);
                }
            }
            return Ok(());
        }
        let mut syms: Vec<String> = span.chars().map(|c| if c == ' ' { "\u{2581}".into() } else { c.to_string() }).collect();
        self.merge_syms(&mut syms, p_drop, seed, seq_id, *span_id);
        *span_id = span_id.wrapping_add(1);
        for s in syms {
            if let Some(&id) = self.vocab.get(&s) {
                out.push(id);
            } else {
                if !self.byte_fallback {
                    return Err(JsonBpeError::MissingTokenInVocab);
                }
                for &byte in s.as_bytes() {
                    out.push(self.byte_fallback_ids[byte as usize].ok_or(JsonBpeError::MissingTokenInVocab)?);
                }
            }
        }
        Ok(())
    }

    fn merge_syms(&self, syms: &mut Vec<String>, p_drop: f32, seed: u64, seq_id: u64, span_idx: u32) {
        let key = [(seed as u32) ^ (seq_id as u32), ((seed >> 32) as u32) ^ ((seq_id >> 32) as u32)];
        let mut step = 0u32;
        while syms.len() >= 2 {
            let mut best: Option<(usize, u32)> = None;
            for i in 0..(syms.len() - 1) {
                let Some(&rank) = self.merges.get(&(syms[i].clone(), syms[i + 1].clone())) else { continue };
                let drop = p_drop > 0.0 && ((philox4x32_10([span_idx, step, i as u32, rank], key)[0] >> 8) as f32) * (1.0 / 16_777_216.0) < p_drop;
                if !drop && best.is_none_or(|(_, br)| rank < br) {
                    best = Some((i, rank));
                }
            }
            let Some((wi, _)) = best else { break };
            let right = syms.remove(wi + 1);
            syms[wi].push_str(&right);
            step = step.wrapping_add(1);
        }
    }
}

fn parse_bpe_model(c: &mut JsonCur<'_>, vocab: &mut BTreeMap<String, u32>, merges: &mut BTreeMap<(String, String), u32>, byte_fallback: &mut bool) -> Result<(), JsonBpeError> {
    c.eat(b'{')?;
    while c.more(b'}') {
        let mk = c.str()?;
        c.eat(b':')?;
        match mk.as_str() {
            "type" if c.str()? != "BPE" => return Err(JsonBpeError::UnsupportedModelType),
            "type" => {}
            "byte_fallback" => *byte_fallback = c.bool()?,
            "vocab" => {
                c.eat(b'{')?;
                while c.more(b'}') {
                    let tok = c.str()?;
                    c.eat(b':')?;
                    vocab.insert(tok, c.u32()?);
                    c.step(b'}')?;
                }
            }
            "merges" => {
                c.eat(b'[')?;
                let mut rank = 0u32;
                while c.more(b']') {
                    let pair = if c.ws() == Some(b'[') {
                        c.eat(b'[')?;
                        let l = c.str()?;
                        c.step(b']')?;
                        let r = c.str()?;
                        c.eat(b']')?;
                        (l, r)
                    } else {
                        let s = c.str()?;
                        let (l, r) = s.split_once(' ').ok_or(JsonBpeError::MalformedJson)?;
                        (l.to_string(), r.to_string())
                    };
                    merges.entry(pair).or_insert(rank);
                    rank = rank.saturating_add(1);
                    c.step(b']')?;
                }
            }
            _ => drop(c.skip()?),
        }
        c.step(b'}')?;
    }
    Ok(())
}

pub(super) fn find_earliest_added(added: &[(String, u32)], slice: &str) -> Option<(u32, usize, usize)> {
    let mut best: Option<(u32, usize, usize)> = None;
    for (t, id) in added.iter().filter(|(t, _)| !t.is_empty()) {
        if let Some(p) = slice.find(t.as_str()) {
            if best.is_none_or(|(_, bp, bl)| p < bp || (p == bp && t.len() > bl)) {
                best = Some((*id, p, t.len()));
            }
        }
    }
    best
}

fn pretokenize_tiktoken(text: &str) -> Vec<&str> {
    let is_w = |c: char| c.is_alphabetic() || is_preserved_combining_or_glottal(c);
    let run = |s: &str, n: usize, f: fn(char) -> bool| -> usize { s.chars().take_while(|c| f(*c)).take(n).map(char::len_utf8).sum() };
    let (mut spans, mut idx) = (Vec::new(), 0usize);
    while idx < text.len() {
        let mut chars = text[idx..].char_indices();
        let (_, first) = chars.next().unwrap();
        let mut end = idx + first.len_utf8();
        end += match first {
            ' ' => match chars.next().filter(|(_, c)| is_w(*c)) {
                Some((_, sec)) => sec.len_utf8() + run(&text[end + sec.len_utf8()..], usize::MAX, is_w),
                None => run(&text[end..], usize::MAX, char::is_whitespace),
            },
            c if is_w(c) => run(&text[end..], usize::MAX, is_w),
            c if c.is_numeric() => run(&text[end..], 2, char::is_numeric),
            c if c.is_whitespace() => run(&text[end..], usize::MAX, char::is_whitespace),
            _ => 0,
        };
        spans.push(&text[idx..end]);
        idx = end;
    }
    spans
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn qwen_tiktoken_gemma_sp_philox_dropout_and_u02bc_combining_fidelity() {
        let mut v: Vec<String> = (0..=255u8).map(|b| alloc::format!("\"\\u{:04x}\":{b}", GPT2_ALPHABET[b as usize] as u32)).collect();
        v.extend(["\"au\":256".into(), "\"ra\":257".into(), "\"aura\":258".into()]);
        let qwen_json = alloc::format!(
            r#"{{"normalizer":{{"type":"NFKC"}},"pre_tokenizer":{{"type":"ByteLevel"}},"added_tokens":[{{"id":259,"content":"<|im_start|>"}}],"model":{{"type":"BPE","vocab":{{{}}},"merges":["a u","r a","au ra"]}}}}"#,
            v.join(",")
        );
        assert_eq!(JsonBpeTokenizer::from_tokenizer_json_with_policy(qwen_json.as_bytes(), JsonBpeNormalizerPolicy::RejectDestructiveConfig).unwrap_err(), JsonBpeError::DestructiveNormalizerForbidden);
        let tok = JsonBpeTokenizer::from_tokenizer_json(qwen_json.as_bytes()).unwrap();
        let sample = "<|im_start|>aura Ngunnawal\u{02BC}s ng\u{0061}\u{0301}ri";
        let ids = tok.encode(sample).unwrap();
        assert_eq!(&ids[..2], &[259, 258]);
        assert_eq!(tok.decode(&ids).unwrap(), sample);

        let d1 = tok.encode_with_bpe_dropout("aura aura aura aura", 0.45, 0xCAFE_BABE, 7).unwrap();
        assert_eq!(d1, tok.encode_with_bpe_dropout("aura aura aura aura", 0.45, 0xCAFE_BABE, 7).unwrap());
        assert!(d1.len() > 4 && tok.decode(&d1).unwrap() == "aura aura aura aura");

        let mut sp_v = vec!["\"\\u2581\":0".into(), "\"a\":1".into(), "\"\\u2581a\":2".into()];
        sp_v.extend((0..=255u8).map(|b| alloc::format!("\"<0x{:02X}>\":{}", b, 3 + b as u32)));
        let sp_json = alloc::format!(r#"{{"pre_tokenizer":{{"type":"Metaspace"}},"model":{{"type":"BPE","byte_fallback":true,"vocab":{{{}}},"merges":[["\u2581","a"]]}}}}"#, sp_v.join(","));
        let sp = JsonBpeTokenizer::from_tokenizer_json(sp_json.as_bytes()).unwrap();
        let text_sp = " a \u{02BC}e\u{0301}";
        let sp_ids = sp.encode(text_sp).unwrap();
        assert_eq!(sp_ids[0], 2);
        assert_eq!(sp.decode(&sp_ids).unwrap(), text_sp);
    }
}
