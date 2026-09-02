use regex::Regex;
use std::sync::OnceLock;

// Split the GPT-4 pattern into parts that standard regex can handle
// The problematic part is `\s+(?!\S)` (trailing whitespace with negative lookahead).
// The `regex` crate does not support lookahead, so instead of dropping that
// alternative (which silently changes token boundaries, see GitHub issue #2)
// we keep the lookahead-free pattern for matching and reproduce the lookahead's
// effect with cheap post-processing in `trim_trailing_whitespace_match` below.
//
// `\s+(?!\S)` means: greedily match whitespace, but only claim it if the next
// character is not non-whitespace. Because `\s+` is already maximal, that
// assertion can only fail at the position right after the match, and the only
// way for the engine to satisfy it is to give back exactly the last character
// of the run (unless the run is already at the end of the string/segment, or
// the run is only one character long, in which case backing off would make
// the match empty and the whole alternative fails, falling through to the
// plain `\s+` fallback that consumes the run in full). We special-case runs
// that contain `\r`/`\n` because those are already claimed by the earlier
// `\s*[\r\n]+` alternative and must not be touched.
//
// Pattern WITHOUT the lookahead - standard regex can handle this efficiently
const GPT4_PATTERN_FAST: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+";

static TOKENIZER_REGEX: OnceLock<Regex> = OnceLock::new();

/// Get the compiled pre-tokenization regex (fast version)
pub fn get_regex() -> &'static Regex {
    TOKENIZER_REGEX.get_or_init(|| {
        Regex::new(GPT4_PATTERN_FAST).expect("Failed to compile regex pattern")
    })
}

/// Given a match's start/end (byte offsets into `text`), return the end offset
/// that reproduces `\s+(?!\S)` semantics for whitespace-only matches that
/// don't contain a newline. Newline-containing runs are handled by the
/// earlier `\s*[\r\n]+` alternative and are returned unchanged.
#[inline]
fn trim_trailing_whitespace_match(text: &str, start: usize, end: usize) -> usize {
    // Only whitespace runs that reach neither the end of the text/segment nor
    // contain a newline need adjusting; everything else already matches the
    // documented pattern's behavior.
    if end >= text.len() {
        return end;
    }
    let matched = &text[start..end];
    if matched.is_empty() || matched.contains(['\r', '\n']) {
        return end;
    }
    if !matched.chars().all(char::is_whitespace) {
        return end;
    }
    // Hold back the last whitespace character so it attaches to the next
    // token, mirroring `\s+(?!\S)` backtracking by one character. If the run
    // is a single character, backing off would produce an empty match (the
    // lookahead alternative fails entirely), so the plain `\s+` fallback
    // consumes it in full and we leave `end` untouched.
    let last_char_len = matched.chars().next_back().unwrap().len_utf8();
    if matched.len() > last_char_len {
        end - last_char_len
    } else {
        end
    }
}

/// Pre-tokenize text into regex-matched chunks
/// Returns byte sequences for each match
///
/// This is optimized for speed using the standard regex crate, which does not
/// support the lookahead in the documented `\s+(?!\S)` alternative. The
/// lookahead's effect is instead reproduced by `trim_trailing_whitespace_match`
/// so pre-tokenization boundaries match the documented cl100k pattern exactly.
#[inline]
pub fn pre_tokenize(text: &str) -> Vec<Vec<u8>> {
    let regex = get_regex();
    let mut result = Vec::new();
    let mut pos = 0;
    while pos < text.len() {
        let Some(m) = regex.find_at(text, pos) else {
            break;
        };
        let end = trim_trailing_whitespace_match(text, m.start(), m.end());
        result.push(text[m.start()..end].as_bytes().to_vec());
        pos = end;
    }
    result
}

/// Fast pre-tokenize that reuses a buffer
#[inline]
pub fn pre_tokenize_into(text: &str, output: &mut Vec<Vec<u8>>) {
    let regex = get_regex();
    output.clear();
    let mut pos = 0;
    while pos < text.len() {
        let Some(m) = regex.find_at(text, pos) else {
            break;
        };
        let end = trim_trailing_whitespace_match(text, m.start(), m.end());
        output.push(text[m.start()..end].as_bytes().to_vec());
        pos = end;
    }
}

/// Pre-tokenize text, avoiding special tokens
/// Special tokens are identified and excluded from the regex splitting
pub fn pre_tokenize_with_special_tokens(text: &str, special_tokens: &[String]) -> Vec<PreToken> {
    if special_tokens.is_empty() {
        return pre_tokenize(text)
            .into_iter()
            .map(PreToken::Regular)
            .collect();
    }

    let mut result = Vec::new();
    let mut remaining = text;

    while !remaining.is_empty() {
        // Find the earliest special token
        let mut earliest_match: Option<(usize, &str)> = None;
        for special in special_tokens {
            if let Some(pos) = remaining.find(special.as_str()) {
                match earliest_match {
                    None => earliest_match = Some((pos, special)),
                    Some((prev_pos, _)) if pos < prev_pos => {
                        earliest_match = Some((pos, special));
                    }
                    _ => {}
                }
            }
        }

        match earliest_match {
            Some((0, special)) => {
                // Special token at start - skip it
                result.push(PreToken::Special(()));
                remaining = &remaining[special.len()..];
            }
            Some((pos, special)) => {
                // Regular text before special token
                let before = &remaining[..pos];
                for bytes in pre_tokenize(before) {
                    result.push(PreToken::Regular(bytes));
                }
                result.push(PreToken::Special(()));
                remaining = &remaining[pos + special.len()..];
            }
            None => {
                // No more special tokens
                for bytes in pre_tokenize(remaining) {
                    result.push(PreToken::Regular(bytes));
                }
                break;
            }
        }
    }

    result
}

#[derive(Debug, Clone)]
pub enum PreToken {
    Regular(Vec<u8>),
    Special(()),  // We don't need to store special token bytes for training
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_tokenization() {
        let tokens = pre_tokenize("Hello, world!");
        assert!(!tokens.is_empty());
    }

    #[test]
    fn test_contractions() {
        let tokens = pre_tokenize("I'm don't won't");
        assert!(!tokens.is_empty());
    }

    #[test]
    fn test_numbers() {
        let tokens = pre_tokenize("123 4567 89");
        assert!(!tokens.is_empty());
    }

    /// Freezes the pre-tokenization boundaries for whitespace runs against the
    /// documented cl100k / tiktoken pattern
    /// (`.../\s*[\r\n]+|\s+(?!\S)|\s+`, see AGENTS.md / README.md), which the
    /// trainer's lookahead-free regex must reproduce exactly.
    /// Regression test for https://github.com/Liquid4All/toktoktok/issues/2.
    fn pre_tokenize_strings(text: &str) -> Vec<String> {
        pre_tokenize(text)
            .into_iter()
            .map(|b| String::from_utf8(b).unwrap())
            .collect()
    }

    #[test]
    fn test_leading_spaces_before_letter_issue_2() {
        // Documented/full pattern: [" ", " a"]
        assert_eq!(pre_tokenize_strings("  a"), vec![" ", " a"]);
    }

    #[test]
    fn test_single_leading_space_before_letter() {
        // Only one whitespace char: `\s+(?!\S)` can't back off to an empty
        // match, so the plain `\s+` fallback consumes it, and the leading
        // space attaches to the following word via the letter alternative.
        assert_eq!(pre_tokenize_strings(" a"), vec![" a"]);
    }

    #[test]
    fn test_tabs_before_non_whitespace() {
        // Same shape as the space case, for tabs.
        assert_eq!(pre_tokenize_strings("\t\tb"), vec!["\t", "\tb"]);
    }

    #[test]
    fn test_trailing_whitespace_at_end_of_text() {
        // At end of text/segment the negative lookahead is trivially
        // satisfied, so the whole run is a single trailing-whitespace token.
        assert_eq!(pre_tokenize_strings("a  "), vec!["a", "  "]);
    }

    #[test]
    fn test_whitespace_before_newline_untouched() {
        // Runs containing \r/\n are claimed by the earlier `\s*[\r\n]+`
        // alternative and must not be trimmed by the lookahead emulation.
        assert_eq!(pre_tokenize_strings("a  \n\nb"), vec!["a", "  \n\n", "b"]);
    }

    #[test]
    fn test_multiple_spaces_between_words() {
        // Interior runs longer than one char hold back their last space for
        // the following word, exactly like `\s+(?!\S)`.
        assert_eq!(pre_tokenize_strings("a   b"), vec!["a", "  ", " b"]);
    }
}
