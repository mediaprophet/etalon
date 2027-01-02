use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use super::json_bpe::{find_earliest_added, parse_sp_hex_byte, JsonBpeError, JsonCur};

fn json_parse_f64(c: &mut JsonCur<'_>) -> Result<f64, JsonBpeError> {
    c.ws();
    let n = c.src.as_bytes()[c.p..]
        .iter()
        .take_while(|&&ch| matches!(ch, b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E'))
        .count();
    let v = c
        .src
        .get(c.p..c.p + n)
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse().ok())
        .ok_or(JsonBpeError::MalformedJson)?;
    c.p += n;
    Ok(v)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnigramError {
    Json(JsonBpeError),
    EmptyVocabulary,
    InvalidUnkId(u32),
    NonFiniteScore(u32),
    UnsegmentableSpan,
    UnknownTokenId(u32),
    InvalidByteSequence,
}

impl From<JsonBpeError> for UnigramError {
    fn from(e: JsonBpeError) -> Self {
        Self::Json(e)
    }
}

impl core::fmt::Display for UnigramError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "unigram: {self:?}")
    }
}
impl core::error::Error for UnigramError {}

#[derive(Clone, Debug)]
struct SortedPiece {
    first_byte: u8,
    text: String,
    id: u32,
    log_prob: f64,
}

/// Pure-Rust log-probability Viterbi Unigram segmenter with SentencePiece `▁` round-trip decoding.
#[derive(Clone, Debug)]
pub struct UnigramTokenizer {
    pieces: Vec<(String, f64)>,
    sorted_by_first: Vec<SortedPiece>,
    bucket_bounds: [(usize, usize); 256],
    unk_id: u32,
    unk_penalty: f64,
    add_dummy_prefix: bool,
    byte_fallback: bool,
    byte_fallback_ids: [Option<(u32, f64)>; 256],
    added_tokens: Vec<(String, u32)>,
}

impl UnigramTokenizer {
    pub fn new(
        pieces: Vec<(String, f64)>,
        unk_id: u32,
        add_dummy_prefix: bool,
        byte_fallback: bool,
    ) -> Result<Self, UnigramError> {
        Self::with_added_tokens(pieces, unk_id, add_dummy_prefix, byte_fallback, Vec::new())
    }

    pub fn with_added_tokens(
        pieces: Vec<(String, f64)>,
        unk_id: u32,
        add_dummy_prefix: bool,
        byte_fallback: bool,
        mut added_tokens: Vec<(String, u32)>,
    ) -> Result<Self, UnigramError> {
        if pieces.is_empty() {
            return Err(UnigramError::EmptyVocabulary);
        }
        if (unk_id as usize) >= pieces.len() {
            return Err(UnigramError::InvalidUnkId(unk_id));
        }
        let mut min_score = 0.0f64;
        let mut sorted_by_first = Vec::with_capacity(pieces.len());
        let mut byte_fallback_ids = [None; 256];

        for (idx, (txt, score)) in pieces.iter().enumerate() {
            let id = idx as u32;
            if !score.is_finite() {
                return Err(UnigramError::NonFiniteScore(id));
            }
            if *score < min_score {
                min_score = *score;
            }
            if let Some(b) = parse_sp_hex_byte(txt) {
                byte_fallback_ids[b as usize] = Some((id, *score));
            } else if !txt.is_empty() && id != unk_id {
                sorted_by_first.push(SortedPiece {
                    first_byte: txt.as_bytes()[0],
                    text: txt.clone(),
                    id,
                    log_prob: *score,
                });
            }
        }
        sorted_by_first.sort_by(|a, b| {
            a.first_byte
                .cmp(&b.first_byte)
                .then(a.text.len().cmp(&b.text.len()))
                .then(a.id.cmp(&b.id))
        });
        let mut bucket_bounds = [(0usize, 0usize); 256];
        let mut i = 0usize;
        while i < sorted_by_first.len() {
            let fb = sorted_by_first[i].first_byte as usize;
            let start = i;
            while i < sorted_by_first.len() && (sorted_by_first[i].first_byte as usize) == fb {
                i += 1;
            }
            bucket_bounds[fb] = (start, i);
        }
        added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));

        Ok(Self {
            pieces,
            sorted_by_first,
            bucket_bounds,
            unk_id,
            unk_penalty: min_score - 10.0,
            add_dummy_prefix,
            byte_fallback,
            byte_fallback_ids,
            added_tokens,
        })
    }

    pub fn from_tokenizer_json(json_bytes: &[u8]) -> Result<Self, UnigramError> {
        let mut c = JsonCur::new(json_bytes)?;
        c.eat(b'{')?;
        let (mut pieces, mut added) = (Vec::new(), Vec::new());
        let (mut unk_id, mut byte_fallback, mut add_dummy_prefix, mut saw_model) =
            (0u32, false, true, false);

        while c.more(b'}') {
            let key = c.str()?;
            c.eat(b':')?;
            match key.as_str() {
                "added_tokens" => c.added_tokens(&mut added)?,
                "pre_tokenizer" | "normalizer" => {
                    let s = c.skip()?;
                    if s.contains("\"add_prefix_space\":false")
                        || s.contains("\"add_prefix_space\": false")
                    {
                        add_dummy_prefix = false;
                    }
                }
                "model" => {
                    saw_model = true;
                    parse_unigram_model(&mut c, &mut pieces, &mut unk_id, &mut byte_fallback)?;
                }
                _ => {
                    c.skip()?;
                }
            }
            c.step(b'}')?;
        }
        if !saw_model {
            return Err(UnigramError::Json(JsonBpeError::MalformedJson));
        }
        Self::with_added_tokens(pieces, unk_id, add_dummy_prefix, byte_fallback, added)
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    /// Optimal forward-backward Viterbi segmentation preserving combining marks & `U+02BC` (`0` NFKC).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, UnigramError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        let mut cursor = 0usize;
        let mut first_span = true;
        while cursor < text.len() {
            if let Some((aid, pos, alen)) = find_earliest_added(&self.added_tokens, &text[cursor..])
            {
                if pos > 0 {
                    self.viterbi_span(&text[cursor..cursor + pos], first_span, &mut out)?;
                }
                out.push(aid);
                cursor += pos + alen;
                first_span = false;
            } else {
                self.viterbi_span(&text[cursor..], first_span, &mut out)?;
                break;
            }
        }
        Ok(out)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, UnigramError> {
        if ids.is_empty() {
            return Ok(String::new());
        }
        let mut raw = Vec::new();
        let mut first_regular = true;
        for &id in ids {
            if let Some((txt, _)) = self.added_tokens.iter().find(|(_, aid)| *aid == id) {
                raw.extend_from_slice(txt.as_bytes());
                continue;
            }
            let (piece, _) = self
                .pieces
                .get(id as usize)
                .ok_or(UnigramError::UnknownTokenId(id))?;
            if let Some(byte) = parse_sp_hex_byte(piece) {
                raw.push(byte);
                first_regular = false;
            } else {
                let mut chars = piece.chars();
                if first_regular && self.add_dummy_prefix {
                    let mut clone = chars.clone();
                    if clone.next() == Some('\u{2581}') {
                        chars = clone;
                    }
                }
                first_regular = false;
                for ch in chars {
                    if ch == '\u{2581}' {
                        raw.push(b' ');
                    } else {
                        let mut u = [0u8; 4];
                        raw.extend_from_slice(ch.encode_utf8(&mut u).as_bytes());
                    }
                }
            }
        }
        String::from_utf8(raw).map_err(|_| UnigramError::InvalidByteSequence)
    }

    fn viterbi_span(
        &self,
        raw_span: &str,
        is_first_span: bool,
        out: &mut Vec<u32>,
    ) -> Result<(), UnigramError> {
        let mut norm = String::with_capacity(raw_span.len() + 4);
        if self.add_dummy_prefix && is_first_span {
            norm.push('\u{2581}');
        }
        for ch in raw_span.chars() {
            norm.push(if ch == ' ' { '\u{2581}' } else { ch });
        }
        let n = norm.len();
        let bytes = norm.as_bytes();
        let mut best_score = vec![f64::NEG_INFINITY; n + 1];
        let mut back_prev = vec![0usize; n + 1];
        let mut back_tok = vec![u32::MAX; n + 1];
        let mut back_is_bytes = vec![false; n + 1];
        best_score[0] = 0.0;

        for (pos, ch) in norm.char_indices() {
            let cur = best_score[pos];
            if !cur.is_finite() {
                continue;
            }
            let (b_start, b_end) = self.bucket_bounds[bytes[pos] as usize];
            let mut matched_any = false;
            for cand in &self.sorted_by_first[b_start..b_end] {
                let end = pos + cand.text.len();
                if end > n {
                    break;
                }
                if &bytes[pos..end] == cand.text.as_bytes() {
                    matched_any = true;
                    let cand_score = cur + cand.log_prob;
                    if cand_score > best_score[end]
                        || (cand_score == best_score[end] && cand.id < back_tok[end])
                    {
                        best_score[end] = cand_score;
                        back_prev[end] = pos;
                        back_tok[end] = cand.id;
                        back_is_bytes[end] = false;
                    }
                }
            }
            if !matched_any {
                let next_pos = pos + ch.len_utf8();
                if self.byte_fallback
                    && bytes[pos..next_pos]
                        .iter()
                        .all(|&b| self.byte_fallback_ids[b as usize].is_some())
                {
                    let fb_score: f64 = bytes[pos..next_pos]
                        .iter()
                        .map(|&b| self.byte_fallback_ids[b as usize].unwrap().1)
                        .sum();
                    let cand_score = cur + fb_score;
                    if cand_score > best_score[next_pos] {
                        best_score[next_pos] = cand_score;
                        back_prev[next_pos] = pos;
                        back_tok[next_pos] = 0;
                        back_is_bytes[next_pos] = true;
                    }
                } else {
                    let cand_score = cur + self.unk_penalty;
                    if cand_score > best_score[next_pos] {
                        best_score[next_pos] = cand_score;
                        back_prev[next_pos] = pos;
                        back_tok[next_pos] = self.unk_id;
                        back_is_bytes[next_pos] = false;
                    }
                }
            }
        }

        if !best_score[n].is_finite() {
            return Err(UnigramError::UnsegmentableSpan);
        }
        let mut rev = Vec::new();
        let mut cur = n;
        while cur > 0 {
            let prev = back_prev[cur];
            if back_is_bytes[cur] {
                for &b in bytes[prev..cur].iter().rev() {
                    rev.push(self.byte_fallback_ids[b as usize].unwrap().0);
                }
            } else {
                rev.push(back_tok[cur]);
            }
            cur = prev;
        }
        rev.reverse();
        out.extend_from_slice(&rev);
        Ok(())
    }
}

fn parse_unigram_model(
    c: &mut JsonCur<'_>,
    pieces: &mut Vec<(String, f64)>,
    unk_id: &mut u32,
    byte_fallback: &mut bool,
) -> Result<(), JsonBpeError> {
    c.eat(b'{')?;
    while c.more(b'}') {
        let k = c.str()?;
        c.eat(b':')?;
        match k.as_str() {
            "type" if c.str()? != "Unigram" => return Err(JsonBpeError::UnsupportedModelType),
            "type" => {}
            "unk_id" => *unk_id = c.u32()?,
            "byte_fallback" => *byte_fallback = c.bool()?,
            "vocab" => {
                c.eat(b'[')?;
                while c.more(b']') {
                    c.eat(b'[')?;
                    let tok = c.str()?;
                    c.step(b']')?;
                    let score = json_parse_f64(c)?;
                    c.eat(b']')?;
                    pieces.push((tok, score));
                    c.step(b']')?;
                }
            }
            _ => {
                c.skip()?;
            }
        }
        c.step(b'}')?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn viterbi_selects_highest_log_prob_path_and_roundtrips_metaspace_and_u02bc() {
        let mut vocab = vec![
            String::from("[\"<unk>\", 0.0]"),
            ("[\"\\u2581\", -2.5]".into()),
            ("[\"\\u2581un\", -2.0]".into()),
            ("[\"\\u2581uni\", -1.5]".into()),
            ("[\"gram\", -1.4]".into()),
            ("[\"ig\", -3.0]".into()),
            ("[\"ram\", -3.0]".into()),
            ("[\"\\u2581unigram\", -1.1]".into()),
        ];
        for b in 0..=255u8 {
            vocab.push(alloc::format!("[\"<0x{:02X}>\", -6.0]", b));
        }
        let json = alloc::format!(
            r#"{{"model":{{"type":"Unigram","unk_id":0,"byte_fallback":true,"vocab":[{}]}}}}"#,
            vocab.join(",")
        );
        let tok = UnigramTokenizer::from_tokenizer_json(json.as_bytes()).unwrap();

        // Single piece "\u2581unigram" (-1.1) strictly beats "\u2581uni" + "gram" (-2.9).
        let ids = tok.encode("unigram").unwrap();
        assert_eq!(ids, vec![7]);
        assert_eq!(tok.decode(&ids).unwrap(), "unigram");

        // Leading spaces + glottal stop U+02BC + combining mark U+0301 round-trip losslessly.
        let complex = " unigram Ngunnawal\u{02BC}s \u{0061}\u{0301}";
        let c_ids = tok.encode(complex).unwrap();
        assert_eq!(tok.decode(&c_ids).unwrap(), complex);
    }
}
