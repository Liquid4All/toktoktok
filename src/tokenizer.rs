//! Pre-tokenization that reproduces tiktoken's cl100k pattern exactly.
//!
//! Inference (`scripts/test_tokenizer.py`, `scripts/tiktoken_to_hf.py`) splits text with
//! [`TIKTOKEN_PATTERN`], which needs a backtracking engine for `\s+(?!\S)`. The original
//! trainer approximated it with `\s+`, which splits whitespace before words differently.
//! [`for_each_piece`] is a hand-written matcher for the exact pattern: it is several
//! times faster than a regex engine, and is checked against one in the tests below.
use regex::Regex;
use std::sync::OnceLock;

/// The pattern used at inference time (tiktoken cl100k_base).
pub const TIKTOKEN_PATTERN: &str = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Letter,
    Number,
    /// White_Space other than \r and \n
    Space,
    Newline,
    Other,
}

/// Bitsets of `\p{L}` and `\p{N}` over all code points, from the regex crate's tables.
struct Tables {
    letter: Vec<u64>,
    number: Vec<u64>,
    ascii: [Class; 128],
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let bitset = |class: &str| {
            let mut bits = vec![0u64; 0x110000 / 64];
            let hir = regex_syntax::parse(class).expect("unicode class");
            let regex_syntax::hir::HirKind::Class(regex_syntax::hir::Class::Unicode(set)) = hir.kind() else {
                unreachable!("{class} is a Unicode class")
            };
            for range in set.ranges() {
                for cp in range.start() as u32..=range.end() as u32 {
                    bits[cp as usize / 64] |= 1 << (cp % 64);
                }
            }
            bits
        };
        let mut t = Tables {
            letter: bitset(r"\p{L}"),
            number: bitset(r"\p{N}"),
            ascii: [Class::Other; 128],
        };
        for b in 0..128u8 {
            t.ascii[b as usize] = classify_slow(&t, b as char);
        }
        t
    })
}

fn classify_slow(t: &Tables, c: char) -> Class {
    let cp = c as usize;
    if t.letter[cp / 64] >> (cp % 64) & 1 == 1 {
        Class::Letter
    } else if t.number[cp / 64] >> (cp % 64) & 1 == 1 {
        Class::Number
    } else if c == '\r' || c == '\n' {
        Class::Newline
    } else if c.is_whitespace() {
        Class::Space
    } else {
        Class::Other
    }
}

/// Character at byte offset `i` (None at the end), its class and byte length.
#[inline]
fn at(t: &Tables, text: &str, i: usize) -> Option<(char, Class, usize)> {
    let b = *text.as_bytes().get(i)?;
    if b < 128 {
        return Some((b as char, t.ascii[b as usize], 1));
    }
    let c = text[i..].chars().next()?;
    Some((c, classify_slow(t, c), c.len_utf8()))
}

/// End of the run of characters of class `class` starting at `i`.
#[inline]
fn run(t: &Tables, text: &str, mut i: usize, class: Class) -> usize {
    while let Some((_, k, len)) = at(t, text, i) {
        if k != class {
            break;
        }
        i += len;
    }
    i
}

/// End of the pre-token starting at byte `i` (which must be < text.len()).
fn piece_end(t: &Tables, text: &str, i: usize) -> usize {
    let (c, class, len) = at(t, text, i).unwrap();
    let next = at(t, text, i + len);
    let b = text.as_bytes();
    // '(?i:[sdmt]|ll|ve|re)   (case folding maps 's' and 'S' to U+017F as well)
    if c == '\'' {
        if let Some((n, _, nlen)) = next {
            if matches!(n, 's' | 'S' | 'd' | 'D' | 'm' | 'M' | 't' | 'T' | '\u{17F}') {
                return i + 1 + nlen;
            }
            if let Some(pair) = b.get(i + 1..i + 3) {
                let pair = [pair[0].to_ascii_lowercase(), pair[1].to_ascii_lowercase()];
                if matches!(&pair, b"ll" | b"ve" | b"re") {
                    return i + 3;
                }
            }
        }
    }
    // [^\r\n\p{L}\p{N}]?\p{L}+
    if class == Class::Letter {
        return run(t, text, i, Class::Letter);
    }
    if matches!(class, Class::Space | Class::Other) {
        if let Some((_, Class::Letter, _)) = next {
            return run(t, text, i + len, Class::Letter);
        }
    }
    // \p{N}{1,3}
    if class == Class::Number {
        let mut end = i + len;
        for _ in 0..2 {
            match at(t, text, end) {
                Some((_, Class::Number, l)) => end += l,
                _ => break,
            }
        }
        return end;
    }
    // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
    let start = match (c, next) {
        (' ', Some((_, Class::Other, _))) => Some(i + 1),
        _ if class == Class::Other => Some(i),
        _ => None,
    };
    if let Some(start) = start {
        let end = run(t, text, start, Class::Other);
        return run(t, text, end, Class::Newline);
    }
    // Whitespace: \s++$ | \s*[\r\n] | \s+(?!\S) | \s
    let mut end = i;
    let mut last_newline = None;
    let mut last_len = 0;
    while let Some((_, k, l)) = at(t, text, end) {
        match k {
            Class::Newline => last_newline = Some(end + l),
            Class::Space => {}
            _ => break,
        }
        end += l;
        last_len = l;
    }
    if end == text.len() {
        end
    } else if let Some(nl) = last_newline {
        nl
    } else if end - i > last_len {
        end - last_len
    } else {
        end
    }
}

/// Call `f` for every pre-token of `text`, exactly as tiktoken splits it.
#[inline]
pub fn for_each_piece<'t>(text: &'t str, mut f: impl FnMut(&'t str)) {
    let t = tables();
    let mut i = 0;
    while i < text.len() {
        let end = piece_end(t, text, i);
        f(&text[i..end]);
        i = end;
    }
}

/// Splits documents at special tokens. Matches are leftmost, then longest.
pub struct SpecialSplitter {
    re: Option<Regex>,
}

/// A piece of a document: ordinary text, or the index of a special token.
pub enum Segment<'t> {
    Text(&'t str),
    Special(usize),
}

impl SpecialSplitter {
    pub fn new(special_tokens: &[String]) -> Self {
        let mut sorted: Vec<&String> = special_tokens.iter().filter(|s| !s.is_empty()).collect();
        sorted.sort_by_key(|s| std::cmp::Reverse(s.len()));
        let re = (!sorted.is_empty()).then(|| {
            let alternation: Vec<String> = sorted.iter().map(|s| regex::escape(s)).collect();
            Regex::new(&alternation.join("|")).expect("escaped special tokens")
        });
        Self { re }
    }

    /// Call `f` for each ordinary text segment and each special token occurrence, in order.
    /// `index` resolves a matched string to its position in the special token list.
    pub fn split<'t>(
        &self,
        text: &'t str,
        index: impl Fn(&str) -> usize,
        mut f: impl FnMut(Segment<'t>),
    ) {
        let Some(re) = &self.re else {
            if !text.is_empty() {
                f(Segment::Text(text));
            }
            return;
        };
        let mut last = 0;
        for m in re.find_iter(text) {
            if m.start() > last {
                f(Segment::Text(&text[last..m.start()]));
            }
            f(Segment::Special(index(m.as_str())));
            last = m.end();
        }
        if last < text.len() {
            f(Segment::Text(&text[last..]));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(text: &str) -> Vec<&str> {
        let mut out = Vec::new();
        for_each_piece(text, |p| out.push(p));
        out
    }

    /// Oracle: the inference pattern on the regex crate, with the `\s+(?!\S)` lookahead
    /// emulated by giving back the last character of a trailing whitespace run.
    fn split_regex(text: &str) -> Vec<&str> {
        static RE: OnceLock<Regex> = OnceLock::new();
        let re = RE.get_or_init(|| Regex::new(r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s+$|\s*[\r\n]|\s+").unwrap());
        let mut out = Vec::new();
        let mut pos = 0;
        while let Some(m) = re.find_at(text, pos) {
            let (start, mut end) = (m.start(), m.end());
            let piece = &text[start..end];
            if end < text.len()
                && piece.chars().count() > 1
                && piece.chars().all(char::is_whitespace)
                && !piece.ends_with(['\r', '\n'])
            {
                end -= piece.chars().last().unwrap().len_utf8();
            }
            out.push(&text[start..end]);
            pos = end;
        }
        out
    }

    #[test]
    fn matches_regex_oracle_on_random_text() {
        let alphabet: Vec<char> = "aZé ß'sStTlLvVeErRdDmM\u{17F}0123٣½\t\n\r \u{a0}\u{3000}!?.,-()\u{301}\u{94d}中\u{1F600}\u{2028}"
            .chars()
            .collect();
        let mut state = 1u64;
        for _ in 0..20000 {
            let mut text = String::new();
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            for _ in 0..(state >> 60) as usize + 1 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                text.push(alphabet[(state >> 33) as usize % alphabet.len()]);
            }
            assert_eq!(split(&text), split_regex(&text), "{text:?}");
        }
    }

    #[test]
    fn whitespace_lookahead_is_emulated() {
        assert_eq!(split("a   b"), ["a", "  ", " b"]);
        assert_eq!(split("x  1"), ["x", " ", " ", "1"]);
        assert_eq!(split("a \u{a0}b"), ["a", " ", "\u{a0}b"]);
        assert_eq!(split("a  "), ["a", "  "]);
        assert_eq!(split("a\n\n  b"), ["a", "\n\n", " ", " b"]);
        assert_eq!(split("  \n  x"), ["  \n", " ", " x"]);
        assert_eq!(split("a\t!"), ["a", "\t", "!"]);
        assert_eq!(split(" b"), [" b"]);
    }

    #[test]
    fn ordinary_pieces() {
        assert_eq!(split("I'm 12345 dogs!!\n"), ["I", "'m", " ", "123", "45", " dogs", "!!\n"]);
        assert_eq!(split("Don'T"), ["Don", "'T"]);
    }

    #[test]
    fn specials_prefer_longest() {
        let s = SpecialSplitter::new(&["<a>".into(), "<a><b>".into()]);
        let mut out = Vec::new();
        s.split("x<a><b>y<a>", |m| m.len(), |seg| {
            out.push(match seg {
                Segment::Text(t) => t.to_string(),
                Segment::Special(i) => format!("#{i}"),
            })
        });
        assert_eq!(out, ["x", "#6", "y", "#3"]);
    }
}
