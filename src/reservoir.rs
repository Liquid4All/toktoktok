//! Uniform, memory-bounded sample of the training corpus.
//!
//! Documents are grouped into chunks of about [`CHUNK_BYTES`] of raw text. Chunks are
//! sampled with Algorithm R, so every chunk of the corpus has the same chance to be kept
//! no matter how large the corpus is. The sample is kept as raw text, the most compact
//! form, and only kept chunks are ever pre-tokenized: the sampling decision is made
//! before any tokenization work. The kept text is then reduced to distinct pre-tokens
//! with counts ("words"), on which BPE training runs.
use ahash::AHashMap;
use indicatif::{ProgressBar, ProgressStyle};
use rand::prelude::*;
use rand_xoshiro::Xoshiro256PlusPlus;
use rayon::prelude::*;
use std::error::Error;

use crate::bpe::Encoder;
use crate::config::Source;
use crate::tokenizer::{for_each_piece, Segment, SpecialSplitter};

/// Raw text per sampled chunk. Small enough for a fine-grained sample, large enough to
/// keep per-chunk overhead negligible.
const CHUNK_BYTES: usize = 64 * 1024;

/// A run of whole documents.
struct Chunk {
    text: String,
    /// End offset of each document in `text`.
    ends: Vec<u32>,
}

impl Chunk {
    fn new() -> Self {
        Self {
            text: String::with_capacity(CHUNK_BYTES + 4096),
            ends: Vec::new(),
        }
    }

    fn size(&self) -> usize {
        self.text.capacity() + self.ends.capacity() * 4 + std::mem::size_of::<Self>()
    }

    fn docs(&self) -> impl Iterator<Item = &str> {
        let mut start = 0;
        self.ends.iter().map(move |&end| {
            let doc = &self.text[start..end as usize];
            start = end as usize;
            doc
        })
    }
}

pub struct Reservoir {
    chunks: Vec<Chunk>,
    bytes: usize,
    max_bytes: usize,
    seen: u64,
    full: bool,
    rng: Xoshiro256PlusPlus,
    docs: u64,
    text_bytes: u64,
}

/// A distinct pre-token, encoded with the current ranks, and its frequency in the sample.
pub struct Word {
    pub ids: Vec<u32>,
    pub count: u64,
}

impl Reservoir {
    fn new(max_bytes: usize) -> Self {
        Self {
            chunks: Vec::new(),
            bytes: 0,
            max_bytes,
            seen: 0,
            full: false,
            rng: Xoshiro256PlusPlus::seed_from_u64(42),
            docs: 0,
            text_bytes: 0,
        }
    }

    fn offer(&mut self, mut chunk: Chunk) {
        self.seen += 1;
        chunk.text.shrink_to_fit();
        chunk.ends.shrink_to_fit();
        let size = chunk.size();
        if !self.full {
            if self.bytes + size <= self.max_bytes || self.chunks.is_empty() {
                self.bytes += size;
                self.chunks.push(chunk);
                return;
            }
            self.full = true;
        }
        let j = self.rng.gen_range(0..self.seen) as usize;
        if j < self.chunks.len() {
            self.bytes = self.bytes - self.chunks[j].size() + size;
            self.chunks[j] = chunk;
        }
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// Reduce the sample to distinct pre-tokens with counts and encode each once.
    /// Pre-tokens that encode to a single token can never take part in a merge and are
    /// dropped. Special tokens split documents and are not counted.
    pub fn into_words(self, encoder: &Encoder, special_tokens: &[String]) -> (Vec<Word>, u64) {
        let splitter = SpecialSplitter::new(special_tokens);
        // Count in groups of chunks so per-chunk maps stay small next to the total, and
        // merge them into hash-partitioned shards in parallel.
        let threads = rayon::current_num_threads();
        let shard_hasher = ahash::RandomState::with_seeds(1, 2, 3, 4);
        let shard_of = |piece: &str| (shard_hasher.hash_one(piece) % threads as u64) as usize;
        let mut shards: Vec<AHashMap<&str, u64>> = (0..threads).map(|_| AHashMap::new()).collect();
        for chunks in self.chunks.chunks(threads * 8) {
            let locals: Vec<Vec<AHashMap<&str, u64>>> = chunks
                .par_iter()
                .map(|chunk| {
                    let mut counts: Vec<AHashMap<&str, u64>> =
                        (0..threads).map(|_| AHashMap::new()).collect();
                    for doc in chunk.docs() {
                        splitter.split(doc, |_| 0, |segment| {
                            if let Segment::Text(text) = segment {
                                for_each_piece(text, |p| {
                                    *counts[shard_of(p)].entry(p).or_default() += 1
                                });
                            }
                        });
                    }
                    counts
                })
                .collect();
            shards.par_iter_mut().enumerate().for_each(|(i, shard)| {
                for local in &locals {
                    for (&piece, &count) in &local[i] {
                        *shard.entry(piece).or_default() += count;
                    }
                }
            });
        }
        let pieces: Vec<(&str, u64)> = shards.into_iter().flatten().collect();
        let encoded: Vec<(Word, u64)> = pieces
            .par_iter()
            .map(|&(piece, count)| {
                let mut ids = Vec::with_capacity(piece.len());
                encoder.encode_piece(piece.as_bytes(), &mut ids);
                let tokens = ids.len() as u64 * count;
                ids.shrink_to_fit();
                (Word { ids, count }, tokens)
            })
            .collect();
        let tokens = encoded.iter().map(|(_, t)| t).sum();
        let words = encoded
            .into_iter()
            .filter_map(|(w, _)| (w.ids.len() > 1).then_some(w))
            .collect();
        (words, tokens)
    }
}

/// Stream all sources and keep a uniform sample of at most `max_bytes` of raw text.
pub fn fill_reservoir(
    sources: &[Source],
    max_bytes: usize,
    verbose: bool,
) -> Result<Reservoir, Box<dyn Error>> {
    let files = crate::corpus::files(sources).collect::<Result<Vec<_>, _>>()?;
    println!("      Found {} files to process", files.len());
    println!(
        "      Text sample budget: {:.2} GB in chunks of {} KB",
        max_bytes as f64 / (1u64 << 30) as f64,
        CHUNK_BYTES / 1024
    );

    let pb = ProgressBar::new(files.len() as u64);
    pb.set_style(
        ProgressStyle::default_bar()
            .template("      [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} files {msg}")
            .unwrap()
            .progress_chars("█▓░"),
    );

    let mut reservoir = Reservoir::new(max_bytes);
    let mut chunk = Chunk::new();
    for path in &files {
        let mut logged = false;
        crate::corpus::batches(path, 1024, |batch| {
            for doc in batch.iter().filter(|d| !d.is_empty()) {
                if verbose && !logged {
                    let preview: String = doc.chars().take(100).collect();
                    pb.println(format!("        [DEBUG] First record of {path:?}: {preview:?}"));
                    logged = true;
                }
                reservoir.docs += 1;
                reservoir.text_bytes += doc.len() as u64;
                chunk.text.push_str(doc);
                chunk.ends.push(chunk.text.len() as u32);
                if chunk.text.len() >= CHUNK_BYTES {
                    reservoir.offer(std::mem::replace(&mut chunk, Chunk::new()));
                }
            }
            pb.set_message(format!(
                "({} docs, {:.2} GB)",
                reservoir.docs,
                reservoir.text_bytes as f64 / (1u64 << 30) as f64
            ));
            Ok(true)
        })
        .map_err(|e| format!("{}: {e}", path.display()))?;
        pb.inc(1);
    }
    if !chunk.text.is_empty() {
        reservoir.offer(chunk);
    }
    pb.finish();

    println!(
        "      Read {} documents ({:.2} GB of text) from {} files",
        reservoir.docs,
        reservoir.text_bytes as f64 / (1u64 << 30) as f64,
        files.len()
    );
    println!(
        "      Sample: {} of {} chunks ({:.2}%), {:.2} GB",
        reservoir.chunks.len(),
        reservoir.seen,
        100.0 * reservoir.chunks.len() as f64 / reservoir.seen.max(1) as f64,
        reservoir.bytes as f64 / (1u64 << 30) as f64
    );
    Ok(reservoir)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(i: usize) -> Chunk {
        let mut c = Chunk::new();
        c.text.push_str(&format!("{i:04}"));
        c.ends.push(4);
        c
    }

    #[test]
    fn sample_is_bounded_and_uniform() {
        // 1000 equal chunks with room for 100: each should be kept 10% of the time.
        let mut kept = vec![0u32; 1000];
        let size = {
            let mut c = chunk(0);
            c.text.shrink_to_fit();
            c.ends.shrink_to_fit();
            c.size()
        };
        for seed in 0..200 {
            let mut r = Reservoir::new(size * 100);
            r.rng = Xoshiro256PlusPlus::seed_from_u64(seed);
            for i in 0..1000 {
                r.offer(chunk(i));
            }
            assert_eq!(r.chunks.len(), 100);
            assert!(r.bytes <= size * 100);
            for c in &r.chunks {
                kept[c.text.parse::<usize>().unwrap()] += 1;
            }
        }
        let early: u32 = kept[..500].iter().sum();
        let late: u32 = kept[500..].iter().sum();
        assert!((early as f64 / late as f64 - 1.0).abs() < 0.1, "{early} vs {late}");
    }
}
