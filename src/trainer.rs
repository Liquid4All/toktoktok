use ahash::{AHashMap, AHashSet};
use base64::{engine::general_purpose::STANDARD, Engine};
use indicatif::{ProgressBar, ProgressStyle};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use crate::bpe::Encoder;
use crate::config::Config;
use crate::hardcoded::generate_hardcoded_merges;
use crate::reservoir::{fill_reservoir, Word};

type Pair = (u32, u32);

/// Share of `working_set_mb` given to the raw text sample. The rest holds the distinct
/// words, pair counts and the pair index built from it (measured at up to ~60% of the
/// sampled text on web data).
const TEXT_SHARE: f64 = 0.6;

/// BPE trainer. Token IDs equal ranks: `vocab[id]` holds the bytes of token `id`.
pub struct BpeTrainer {
    config: Config,
    vocab: Vec<Vec<u8>>,
    ranks: AHashMap<Vec<u8>, u32>,
    /// Number of tokens before training: 256 bytes + hardcoded merges, or the warm start.
    initial: usize,
    warm_start: bool,
}

impl BpeTrainer {
    pub fn new(config: Config) -> Result<Self, Box<dyn Error>> {
        if config.special_tokens.iter().flatten().any(String::is_empty) {
            return Err("special tokens must be nonempty".into());
        }
        if let Some(ng) = &config.ngrams {
            ng.validate(&config)?;
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(config.get_thread_count())
            .build_global()
            .ok();

        let (vocab, warm_start) = match &config.warm_start {
            Some(warm) => (Self::load_warm_start(&config, &warm.file)?, true),
            None => {
                let mut vocab: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
                vocab.extend(generate_hardcoded_merges().0.into_iter().map(|m| m.bytes));
                (vocab, false)
            }
        };
        let ranks = vocab
            .iter()
            .enumerate()
            .map(|(id, bytes)| (bytes.clone(), id as u32))
            .collect();
        Ok(Self {
            config,
            initial: vocab.len(),
            vocab,
            ranks,
            warm_start,
        })
    }

    fn load_warm_start(config: &Config, path: &Path) -> Result<Vec<Vec<u8>>, Box<dyn Error>> {
        println!("[1/{}] Loading warm start vocabulary from {:?}...", config.phases.len() + 2, path);
        let mut tokens = Vec::new();
        for line in BufReader::new(File::open(path)?).lines() {
            let line = line?;
            let mut parts = line.split_whitespace();
            if let (Some(b64), Some(rank), None) = (parts.next(), parts.next(), parts.next()) {
                tokens.push((rank.parse::<u32>()?, STANDARD.decode(b64)?));
            }
        }
        tokens.sort_by_key(|t| t.0);
        for (i, (rank, _)) in tokens.iter().enumerate() {
            if *rank != i as u32 {
                return Err(format!(
                    "Warm start file has non-contiguous ranks: expected rank {i} but found {rank}"
                )
                .into());
            }
        }
        let vocab: Vec<Vec<u8>> = tokens.into_iter().map(|t| t.1).collect();
        println!("      Loaded {} tokens, ranks contiguous 0..{}", vocab.len(), vocab.len());

        let distinct: AHashSet<&[u8]> = vocab.iter().map(Vec::as_slice).collect();
        let missing = (0..=255u8).filter(|b| !distinct.contains(&[*b][..])).count();
        if config.ngrams.is_some() && (missing > 0 || distinct.len() != vocab.len()) {
            return Err("n-grams require unique ranks for all 256 bytes and all merges".into());
        }
        if missing > 0 {
            println!("      WARNING: {missing} single-byte tokens missing from vocabulary");
        }
        if distinct.len() != vocab.len() {
            println!("      WARNING: {} duplicate byte sequences", vocab.len() - distinct.len());
        }
        Ok(vocab)
    }

    pub fn train(&mut self) -> Result<(), Box<dyn Error>> {
        let special_tokens = self.config.special_tokens.clone().unwrap_or_default();
        let text_budget = (self.config.get_working_set_bytes() as f64 * TEXT_SHARE) as usize;
        let num_phases = self.config.phases.len();
        let total_steps = num_phases + 2 + usize::from(self.config.ngrams.is_some());

        for (idx, phase) in self.config.phases.clone().into_iter().enumerate() {
            println!(
                "[{}/{}] Phase: \"{}\" - {} merges (vocab {} -> {})",
                idx + 2,
                total_steps,
                phase.name,
                phase.merges,
                self.vocab.len(),
                self.vocab.len() + phase.merges
            );
            if phase.merges == 0 {
                continue;
            }
            println!("      Loading training data...");
            let start = Instant::now();
            let reservoir = fill_reservoir(&phase.sources, text_budget, self.config.verbose)?;
            if reservoir.is_empty() {
                println!("      Warning: No data loaded for this phase, skipping");
                continue;
            }
            let (mut words, tokens) =
                reservoir.into_words(&Encoder::new(&self.ranks), &special_tokens);
            println!(
                "      {} tokens -> {} distinct multi-token words ({:.2}s)",
                tokens,
                words.len(),
                start.elapsed().as_secs_f64()
            );
            self.train_phase(&mut words, phase.merges);
        }

        println!("[{}/{}] Writing output...", num_phases + 2, total_steps);
        self.write_output(&special_tokens)?;
        if let Some(ng) = &self.config.ngrams {
            println!("[{}/{}] N-gram table...", total_steps, total_steps);
            ng.train(&self.config, &self.ranks, &self.vocab)?;
        }
        Ok(())
    }

    fn write_output(&self, special_tokens: &[String]) -> Result<(), Box<dyn Error>> {
        let mut writer = BufWriter::new(File::create(&self.config.output)?);
        for (rank, bytes) in self.vocab.iter().enumerate() {
            writeln!(writer, "{} {}", STANDARD.encode(bytes), rank)?;
        }
        writer.flush()?;

        let trained = self.vocab.len() - self.initial;
        println!("      Output: {}", self.config.output);
        println!("      Total vocabulary size: {}", self.vocab.len() + special_tokens.len());
        if self.warm_start {
            println!("        - Warm start tokens: {}", self.initial);
        } else {
            println!("        - Base bytes: 256");
            println!("        - Hardcoded merges: {}", self.initial - 256);
        }
        println!("        - Trained merges: {trained}");
        println!("        - Special tokens: {}", special_tokens.len());
        Ok(())
    }

    /// Greedy BPE on distinct words: repeatedly merge the most frequent adjacent pair.
    ///
    /// Pair counts are kept incrementally with an index from each pair to the words that
    /// contain it, and the best pair comes from a lazy max-heap. Ties break towards the
    /// smaller (left, right) IDs, so training is deterministic. Pairs that would recreate
    /// an existing token are skipped, and a pair must occur at least twice.
    fn train_phase(&mut self, words: &mut [Word], num_merges: usize) -> Vec<Pair> {
        let mut merges = Vec::with_capacity(num_merges);
        let start = Instant::now();
        let verbose = self.config.verbose;
        let mut counts: AHashMap<Pair, i64> = AHashMap::new();
        let mut index: AHashMap<Pair, Vec<u32>> = AHashMap::new();
        for (w, word) in words.iter().enumerate() {
            for p in word.ids.windows(2) {
                let pair = (p[0], p[1]);
                *counts.entry(pair).or_default() += word.count as i64;
                let list = index.entry(pair).or_default();
                if list.last() != Some(&(w as u32)) {
                    list.push(w as u32);
                }
            }
        }
        let mut heap: BinaryHeap<(i64, Reverse<Pair>)> = counts
            .iter()
            .filter(|(_, &c)| c >= 2)
            .map(|(&p, &c)| (c, Reverse(p)))
            .collect();

        let pb = ProgressBar::new(num_merges as u64);
        pb.set_style(
            ProgressStyle::default_bar()
                .template("      [{elapsed_precise}] [{bar:40.green/white}] {pos}/{len} merges ({per_sec}, eta: {eta})")
                .unwrap()
                .progress_chars("█▓░"),
        );

        let mut skipped: AHashSet<Pair> = AHashSet::new();
        let mut touched: AHashSet<Pair> = AHashSet::new();
        let mut done = 0;
        while done < num_merges {
            let Some((count, Reverse(pair))) = heap.pop() else {
                pb.println(format!(
                    "      No more pairs to merge (skipped {} duplicates)",
                    skipped.len()
                ));
                break;
            };
            if counts.get(&pair) != Some(&count) || skipped.contains(&pair) {
                continue; // stale entry
            }
            let (left, right) = pair;
            let combined = [&self.vocab[left as usize][..], &self.vocab[right as usize][..]].concat();
            if self.ranks.contains_key(&combined) {
                skipped.insert(pair);
                if skipped.len() <= 5 {
                    pb.println(format!(
                        "        [SKIP] Pair ({left}, {right}) -> \"{}\" already exists in vocabulary",
                        format_bytes_for_display(&combined)
                    ));
                }
                continue;
            }

            let new = self.vocab.len() as u32;
            merges.push(pair);
            self.ranks.insert(combined.clone(), new);
            self.vocab.push(combined);

            touched.clear();
            counts.remove(&pair);
            for w in index.remove(&pair).unwrap_or_default() {
                let word = &mut words[w as usize];
                let c = word.count as i64;
                if !word.ids.windows(2).any(|p| p == [left, right]) {
                    continue; // already merged away by an earlier merge
                }
                for p in word.ids.windows(2) {
                    let p = (p[0], p[1]);
                    if p != pair {
                        *counts.get_mut(&p).expect("indexed pair") -= c;
                        touched.insert(p);
                    }
                }
                let (mut read, mut write) = (0, 0);
                while read < word.ids.len() {
                    if read + 1 < word.ids.len() && word.ids[read] == left && word.ids[read + 1] == right {
                        word.ids[write] = new;
                        read += 2;
                    } else {
                        word.ids[write] = word.ids[read];
                        read += 1;
                    }
                    write += 1;
                }
                word.ids.truncate(write);
                for p in word.ids.windows(2) {
                    let p = (p[0], p[1]);
                    *counts.entry(p).or_default() += c;
                    touched.insert(p);
                    if p.0 == new || p.1 == new {
                        let list = index.entry(p).or_default();
                        if list.last() != Some(&w) {
                            list.push(w);
                        }
                    }
                }
            }
            for p in touched.drain() {
                match counts.get(&p).copied() {
                    Some(c) if c >= 2 => heap.push((c, Reverse(p))),
                    Some(c) if c <= 0 => {
                        counts.remove(&p);
                        index.remove(&p);
                    }
                    _ => {}
                }
            }

            done += 1;
            pb.inc(1);
            if done <= 10 || (verbose && done % 100 == 0) {
                pb.println(format!(
                    "        Merge {}: \"{}\" + \"{}\" -> \"{}\" (id {} + {} -> {}, count: {})",
                    done,
                    format_bytes_for_display(&self.vocab[left as usize]),
                    format_bytes_for_display(&self.vocab[right as usize]),
                    format_bytes_for_display(&self.vocab[new as usize]),
                    left,
                    right,
                    new,
                    count
                ));
            }
        }
        pb.finish();

        let elapsed = start.elapsed().as_secs_f64();
        println!(
            "      Completed {} merges in {:.2}s ({:.1} merges/sec)",
            done,
            elapsed,
            done as f64 / elapsed.max(1e-9)
        );
        if !skipped.is_empty() {
            println!("      Skipped {} pairs that would have created duplicate tokens", skipped.len());
        }
        merges
    }
}

/// Format bytes for human-readable display.
/// Shows printable ASCII as-is, non-printable as hex escape.
pub fn format_bytes_for_display(bytes: &[u8]) -> String {
    let mut result = String::new();
    for &b in bytes {
        match b {
            0x20..0x7F => result.push(b as char),
            b'\n' => result.push_str("\\n"),
            b'\r' => result.push_str("\\r"),
            b'\t' => result.push_str("\\t"),
            _ => result.push_str(&format!("\\x{b:02X}")),
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference: recount every pair from scratch after each merge.
    fn naive(mut words: Vec<Vec<u32>>, counts: &[i64], merges: usize) -> Vec<Pair> {
        let mut vocab: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        let mut out = Vec::new();
        let mut banned = AHashSet::new();
        while out.len() < merges {
            let mut pc: AHashMap<Pair, i64> = AHashMap::new();
            for (w, c) in words.iter().zip(counts) {
                for p in w.windows(2) {
                    *pc.entry((p[0], p[1])).or_default() += c;
                }
            }
            let best = pc
                .iter()
                .filter(|(p, &c)| c >= 2 && !banned.contains(*p))
                .max_by_key(|(&p, &c)| (c, Reverse(p)));
            let Some((&best, _)) = best else { break };
            let bytes = [&vocab[best.0 as usize][..], &vocab[best.1 as usize][..]].concat();
            if vocab.contains(&bytes) {
                banned.insert(best);
                continue;
            }
            let next = vocab.len() as u32;
            vocab.push(bytes);
            for w in &mut words {
                let mut i = 0;
                let mut merged = Vec::new();
                while i < w.len() {
                    if i + 1 < w.len() && (w[i], w[i + 1]) == best {
                        merged.push(next);
                        i += 2;
                    } else {
                        merged.push(w[i]);
                        i += 1;
                    }
                }
                *w = merged;
            }
            out.push(best);
        }
        out
    }

    #[test]
    fn incremental_training_matches_recount() {
        let mut state = 7u64;
        let mut rand = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        let mut words = Vec::new();
        let mut counts = Vec::new();
        for _ in 0..300 {
            let len = 2 + rand() % 9;
            words.push((0..len).map(|_| (rand() % 4) as u32 + b'a' as u32).collect::<Vec<_>>());
            counts.push((1 + rand() % 5) as i64);
        }
        let config: Config = serde_yaml::from_str("output: x\nphases: []").unwrap();
        let mut trainer = BpeTrainer {
            config,
            vocab: (0..=255u8).map(|b| vec![b]).collect(),
            ranks: (0..=255u8).map(|b| (vec![b], b as u32)).collect(),
            initial: 256,
            warm_start: false,
        };
        let mut ws: Vec<Word> = words
            .iter()
            .zip(&counts)
            .map(|(ids, &c)| Word { ids: ids.clone(), count: c as u64 })
            .collect();
        let got = trainer.train_phase(&mut ws, 60);
        assert_eq!(got.len(), 60);
        assert_eq!(got, naive(words, &counts, 60));
    }
}
