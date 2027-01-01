//! Rank-based BPE encoding, identical to tiktoken's `byte_pair_merge`.
use ahash::AHashMap;
use std::sync::Mutex;

use crate::tokenizer::{for_each_piece, Segment, SpecialSplitter};

/// Encodes pre-tokens with mergeable ranks (lowest rank merges first).
pub struct Encoder<'a> {
    ranks: &'a AHashMap<Vec<u8>, u32>,
    byte_ids: [u32; 256],
}

impl<'a> Encoder<'a> {
    /// `ranks` must contain every single byte for exact results; a missing byte encodes
    /// as its raw byte value, as in the original trainer's fallback.
    pub fn new(ranks: &'a AHashMap<Vec<u8>, u32>) -> Self {
        let mut byte_ids = [0u32; 256];
        for b in 0..=255u8 {
            byte_ids[b as usize] = ranks.get(&[b][..]).copied().unwrap_or(b as u32);
        }
        Self { ranks, byte_ids }
    }

    #[inline]
    fn rank(&self, bytes: &[u8]) -> u32 {
        self.ranks.get(bytes).copied().unwrap_or(u32::MAX)
    }

    /// Append the token IDs for one pre-token.
    pub fn encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        match piece.len() {
            0 => return,
            1 => return out.push(self.byte_ids[piece[0] as usize]),
            _ => {}
        }
        if let Some(&id) = self.ranks.get(piece) {
            return out.push(id);
        }
        // parts[i] = (start offset, rank of merging part i with part i + 1)
        let mut parts: Vec<(usize, u32)> = (0..piece.len() - 1)
            .map(|i| (i, self.rank(&piece[i..i + 2])))
            .collect();
        parts.push((piece.len() - 1, u32::MAX));
        parts.push((piece.len(), u32::MAX));
        loop {
            let (mut min_rank, mut i) = (u32::MAX, 0);
            for (j, &(_, r)) in parts[..parts.len() - 1].iter().enumerate() {
                if r < min_rank {
                    (min_rank, i) = (r, j);
                }
            }
            if min_rank == u32::MAX {
                break;
            }
            parts.remove(i + 1);
            parts[i].1 = match parts.get(i + 2) {
                Some(&(end, _)) => self.rank(&piece[parts[i].0..end]),
                None => u32::MAX,
            };
            if i > 0 {
                parts[i - 1].1 = self.rank(&piece[parts[i - 1].0..parts[i + 1].0]);
            }
        }
        for w in parts.windows(2) {
            let bytes = &piece[w[0].0..w[1].0];
            match self.ranks.get(bytes) {
                Some(&id) => out.push(id),
                None => out.extend(bytes.iter().map(|&b| self.byte_ids[b as usize])),
            }
        }
    }
}

/// Encodes whole documents and caches frequent pre-tokens per worker thread.
pub struct DocumentEncoder<'a> {
    encoder: Encoder<'a>,
    specials: SpecialSplitter,
    special_ids: AHashMap<String, u32>,
    caches: Vec<Mutex<AHashMap<Box<[u8]>, Box<[u32]>>>>,
}

const CACHE_ENTRIES: usize = 1 << 16;
const CACHE_PIECE_BYTES: usize = 32;

impl<'a> DocumentEncoder<'a> {
    /// Special tokens take IDs after all mergeable ranks, in list order.
    pub fn new(ranks: &'a AHashMap<Vec<u8>, u32>, special_tokens: &[String]) -> Self {
        let first = ranks.len() as u32;
        let special_ids = special_tokens
            .iter()
            .enumerate()
            .map(|(i, s)| (s.clone(), first + i as u32))
            .collect();
        let threads = rayon::current_num_threads() + 1;
        Self {
            encoder: Encoder::new(ranks),
            specials: SpecialSplitter::new(special_tokens),
            special_ids,
            caches: (0..threads).map(|_| Mutex::default()).collect(),
        }
    }

    /// Append the IDs of `text`, including special tokens, to `out`.
    pub fn encode(&self, text: &str, out: &mut Vec<u32>) {
        let slot = rayon::current_thread_index().map_or(0, |i| i + 1);
        let mut cache = self.caches[slot % self.caches.len()].lock().unwrap();
        self.specials.split(
            text,
            |s| self.special_ids[s] as usize,
            |segment| match segment {
                Segment::Special(id) => out.push(id as u32),
                Segment::Text(text) => for_each_piece(text, |piece| {
                    let bytes = piece.as_bytes();
                    if bytes.len() == 1 || bytes.len() > CACHE_PIECE_BYTES {
                        return self.encoder.encode_piece(bytes, out);
                    }
                    if let Some(ids) = cache.get(bytes) {
                        return out.extend_from_slice(ids);
                    }
                    let start = out.len();
                    self.encoder.encode_piece(bytes, out);
                    if cache.len() < CACHE_ENTRIES {
                        cache.insert(bytes.into(), out[start..].into());
                    }
                }),
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ranks(tokens: &[&[u8]]) -> AHashMap<Vec<u8>, u32> {
        let mut ranks: AHashMap<Vec<u8>, u32> = (0..=255u8).map(|b| (vec![b], b as u32)).collect();
        for t in tokens {
            let id = ranks.len() as u32;
            ranks.insert(t.to_vec(), id);
        }
        ranks
    }

    #[test]
    fn lowest_rank_merges_first() {
        // "bc" outranks "ab", so "abc" is a + bc, then "abcd" can't form.
        let ranks = ranks(&[b"bc", b"ab", b"abcd", b"  ", b"   ", b"     "]);
        let enc = Encoder::new(&ranks);
        let mut out = Vec::new();
        enc.encode_piece(b"abc", &mut out);
        assert_eq!(out, [b'a' as u32, 256]);
        out.clear();
        // Five spaces: tiktoken merges by rank to a single token where a greedy
        // left-to-right pass would stop at "    " + " ".
        enc.encode_piece(b"     ", &mut out);
        assert_eq!(out, [261]);
    }

    #[test]
    fn documents_keep_special_ids() {
        let ranks = ranks(&[b" b"]);
        let enc = DocumentEncoder::new(&ranks, &["<e>".into()]);
        let mut out = Vec::new();
        enc.encode("a<e> b", &mut out);
        assert_eq!(out, [b'a' as u32, 257, 256]);
    }
}
