//! N-gram table for hashed n-gram embeddings (Qwen4 / Qwen-Flash-Next PLE, DeepSeek Engram).
//!
//! Both models hash every n-gram window into a fixed set of embedding rows at runtime, so
//! the embedding "table" is a hash table. Given the corpus and the layer size this pass
//!
//! 1. derives the hash configuration that fills the layer (`ngram_vocab_size_base`) and the
//!    buffers the Hugging Face `Qwen4MoeTextNGramEmbedding` builds from it,
//! 2. counts every n-gram window exactly as the model forms them (EOS resets the context
//!    and pads it at the start of a document), in bounded memory, and
//! 3. writes the most frequent n-grams with their counts and the embedding rows they
//!    occupy in each layer, plus coverage and collision statistics.
mod count;
mod qwen;

use crate::bpe::DocumentEncoder;
use crate::config::{Config, Ngrams};
use crate::trainer::format_bytes_for_display;
use ahash::AHashMap;
use count::{Counter, Key, Local, OrderStats, PAD};
use indicatif::{ProgressBar, ProgressStyle};
use rayon::prelude::*;
use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
use serde_json::json;
use std::collections::HashMap;
use std::error::Error;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const FORMAT: &str = "toktoktok.ngrams.v2";
/// Documents per parallel batch. Bounds the per-thread partial counts held in memory.
const BATCH_DOCS: usize = 1024;

/// Everything derived from the config before counting.
struct Plan {
    settings: qwen::Settings,
    layers: Vec<qwen::Layer>,
    eos: Option<(String, u32)>,
    token_map: Option<Vec<u32>>,
    entries_per_order: usize,
}

/// Running totals while reading the corpus.
#[derive(Default)]
struct Totals {
    docs: u64,
    tokens: u64,
    windows: [u64; 2],
}

impl Ngrams {
    pub fn validate(&self, config: &Config) -> Result<(), Box<dyn Error>> {
        if !(2..=3).contains(&self.ngram_size) {
            return Err("ngrams.ngram_size must be 2 or 3".into());
        }
        if self.heads_per_ngram == 0 || self.layers == 0 || self.min_count == 0 {
            return Err("ngrams needs positive heads_per_ngram, layers and min_count".into());
        }
        if self.make_ngram_vocab_size_divisible_by == 0 {
            return Err("ngrams.make_ngram_vocab_size_divisible_by must be positive".into());
        }
        match (self.size, self.ngram_vocab_size_base) {
            (Some(_), Some(_)) => return Err("set either ngrams.size or ngrams.ngram_vocab_size_base".into()),
            (None, None) => return Err("ngrams needs size (rows per layer) or ngram_vocab_size_base".into()),
            (_, Some(base)) if base < 2 => return Err("ngram_vocab_size_base must be at least 2".into()),
            _ => {}
        }
        if std::path::absolute(&self.output)? == std::path::absolute(&config.output)? {
            return Err("ngrams.output needs a separate file".into());
        }
        if config.get_working_set_bytes() == 0 {
            return Err("ngrams requires a positive working_set_mb".into());
        }
        if let Some(sources) = &self.sources {
            if sources.iter().any(|s| s.file.is_some() == s.path.is_some()) {
                return Err("each n-gram source must specify either file or path".into());
            }
        }
        if let Some(eos) = &self.eos_token {
            if !config.special_tokens.iter().flatten().any(|s| s == eos) {
                return Err(format!("ngrams.eos_token {eos:?} must be one of special_tokens").into());
            }
        }
        Ok(())
    }

    fn plan(&self, config: &Config, ranks: usize) -> Result<Plan, Box<dyn Error>> {
        let specials = config.special_tokens.clone().unwrap_or_default();
        let tokenizer_vocab = (ranks + specials.len()) as u64;
        let vocab_size = self.vocab_size.unwrap_or(tokenizer_vocab);
        if vocab_size < tokenizer_vocab {
            return Err(format!(
                "ngrams.vocab_size {vocab_size} is smaller than the tokenizer ({tokenizer_vocab} tokens)"
            )
            .into());
        }
        let eos_name = self.eos_token.clone().or_else(|| {
            specials
                .iter()
                .find(|s| *s == "<|endoftext|>")
                .or(specials.first())
                .cloned()
        });
        let eos = eos_name.map(|name| {
            let id = ranks + specials.iter().position(|s| *s == name).unwrap();
            (name, id as u32)
        });

        let mut settings = qwen::Settings {
            vocab_size,
            ngram_size: self.ngram_size,
            heads_per_ngram: self.heads_per_ngram,
            ngram_vocab_size_base: self.ngram_vocab_size_base.unwrap_or(0),
            divisible_by: self.make_ngram_vocab_size_divisible_by,
            seed: self.seed,
        };
        if let Some(size) = self.size {
            settings.ngram_vocab_size_base = settings
                .clone()
                .base_for_size(size, self.layers)
                .ok_or_else(|| format!("ngrams.size {size} is too small for {} heads", settings.heads()))?;
        }
        let layers = settings.layers(self.layers);

        let token_map = match &self.token_map {
            None => None,
            Some(path) => Some(load_token_map(path, tokenizer_vocab as usize)?),
        };
        let entries_per_order = self
            .entries_per_order
            .unwrap_or(settings.ngram_vocab_size_base as usize);
        Ok(Plan { settings, layers, eos, token_map, entries_per_order })
    }

    pub fn train(
        &self,
        config: &Config,
        ranks: &AHashMap<Vec<u8>, u32>,
        vocab: &[Vec<u8>],
    ) -> Result<(), Box<dyn Error>> {
        let start = Instant::now();
        let plan = self.plan(config, ranks.len())?;
        let s = &plan.settings;
        println!(
            "      Qwen4 PLE: ngram_size {}, {} heads/order, ngram_vocab_size_base {}, vocab_size {}, seed {}",
            s.ngram_size, s.heads_per_ngram, s.ngram_vocab_size_base, s.vocab_size, s.seed
        );
        for (i, layer) in plan.layers.iter().enumerate() {
            println!("      Layer {i}: {} embedding rows", layer.rows);
        }
        match &plan.eos {
            Some((name, id)) => println!("      EOS {name:?} (id {id}) ends documents and resets context"),
            None => println!("      No special tokens: counting windows inside documents only (Qwen4 needs an eos_token_id)"),
        }
        if plan.token_map.is_some() {
            println!("      Counting mapped token IDs from {:?}", self.token_map.as_ref().unwrap());
        }

        let sources = self.sources.clone().unwrap_or_else(|| {
            config.phases.iter().flat_map(|p| p.sources.iter().cloned()).collect()
        });
        let files = crate::corpus::files(&sources).collect::<Result<Vec<_>, _>>()?;
        if files.is_empty() {
            return Err("no n-gram input files".into());
        }
        let specials = config.special_tokens.clone().unwrap_or_default();
        let encoder = DocumentEncoder::new(ranks, &specials);
        let threads = rayon::current_num_threads();
        let mut counter = Counter::new(
            config.get_working_set_bytes(),
            threads.max(1),
            self.spill_dir.clone(),
        );
        let shards = counter.shards();
        println!(
            "      Counting {} files with {} shards, {} MB for counts",
            files.len(),
            counter.shards(),
            config.get_working_set_bytes() >> 20
        );

        let pb = ProgressBar::new_spinner();
        pb.set_style(ProgressStyle::default_spinner().template("      [{elapsed_precise}] {msg}").unwrap());
        let mut totals = Totals::default();
        let eos = plan.eos.as_ref().map(|e| e.1);
        let map = plan.token_map.as_deref();
        for batch in crate::corpus::prefetch(files.clone(), BATCH_DOCS) {
            let batch = batch?;
            let mut batch = &batch[..];
            if let Some(max) = self.max_docs {
                let left = max.saturating_sub(totals.docs) as usize;
                batch = &batch[..batch.len().min(left)];
            }
            let per_thread = batch.len().div_ceil(threads).max(1);
            let locals: Vec<(Local, [u64; 3])> = batch
                .par_chunks(per_thread)
                .map(|docs| {
                    let (mut local, mut n, mut ids) = (Local::new(shards), [0u64; 3], Vec::new());
                    for doc in docs {
                        ids.clear();
                        encoder.encode(doc, &mut ids);
                        if let Some(eos) = eos {
                            if ids.last() != Some(&eos) {
                                ids.push(eos);
                            }
                        }
                        n[0] += ids.len() as u64;
                        windows(&ids, eos, s.ngram_size, |key| {
                            n[order(&key) - 1] += 1;
                            local.add(map.map_or(key, |m| remap(key, m)));
                        });
                    }
                    (local, n)
                })
                .collect();
            totals.docs += batch.len() as u64;
            for (_, n) in &locals {
                totals.tokens += n[0];
                totals.windows[0] += n[1];
                totals.windows[1] += n[2];
            }
            let locals: Vec<Local> = locals.into_iter().map(|l| l.0).collect();
            counter.absorb(&locals)?;
            pb.set_message(format!(
                "{} docs, {} tokens ({:.1} M tokens/s), {} spill runs",
                totals.docs,
                totals.tokens,
                totals.tokens as f64 / 1e6 / start.elapsed().as_secs_f64(),
                counter.runs()
            ));
            pb.tick();
            let stop = self.max_docs.is_some_and(|m| totals.docs >= m)
                || self.max_tokens.is_some_and(|m| totals.tokens >= m);
            if stop {
                break;
            }
        }
        pb.finish();
        let counted = start.elapsed().as_secs_f64();
        println!(
            "      Read {} documents, {} tokens in {:.1}s; merging counts...",
            totals.docs, totals.tokens, counted
        );

        let (tables, stats) = counter.finish(plan.entries_per_order, self.min_count)?;
        let tables: Vec<Vec<(Key, u64)>> = tables.into_iter().take(s.ngram_size - 1).collect();
        let report = self.report(&plan, &tables, &stats, &totals, vocab, &specials);
        self.save(&plan, &tables, &totals, &report, ranks.len(), &specials)?;
        if self.tsv {
            self.write_tsv(&tables, vocab, &specials)?;
        }
        println!(
            "      Wrote {} n-grams to {} ({:.1}s)",
            tables.iter().map(Vec::len).sum::<usize>(),
            self.output.display(),
            start.elapsed().as_secs_f64()
        );
        Ok(())
    }

    /// Print and return coverage and collision statistics.
    fn report(
        &self,
        plan: &Plan,
        tables: &[Vec<(Key, u64)>],
        stats: &[OrderStats],
        totals: &Totals,
        vocab: &[Vec<u8>],
        specials: &[String],
    ) -> serde_json::Value {
        let heads = plan.settings.heads_per_ngram;
        let mut orders = Vec::new();
        for (o, table) in tables.iter().enumerate() {
            let n = o + 2;
            let windows = totals.windows[o];
            let mass: u64 = table.iter().map(|e| e.1).sum();
            let coverage = mass as f64 / windows.max(1) as f64;
            println!(
                "      {n}-grams: {} windows, {} distinct, {} seen >= {} times; table keeps {} covering {:.2}% of windows",
                windows,
                stats[o].distinct,
                stats[o].frequent,
                self.min_count,
                table.len(),
                100.0 * coverage
            );
            // Collisions: an entry is shadowed in a head when a more frequent entry of
            // the table already hashed to the same row.
            let collisions: Vec<serde_json::Value> = if plan.token_map.is_some() {
                Vec::new()
            } else {
                plan.layers
                    .iter()
                    .map(|layer| {
                        let mut seen = vec![0u64; layer.rows.div_ceil(64) as usize];
                        let (mut any, mut all, mut any_mass, mut all_mass) = (0u64, 0u64, 0u64, 0u64);
                        let mut rows = Vec::with_capacity(heads);
                        for (key, count) in table {
                            rows.clear();
                            layer.rows_for(&key[..n], heads, &mut rows);
                            let mut shadowed = 0;
                            for &r in &rows {
                                let (w, b) = ((r / 64) as usize, r % 64);
                                if seen[w] >> b & 1 == 1 {
                                    shadowed += 1;
                                }
                                seen[w] |= 1 << b;
                            }
                            if shadowed > 0 {
                                any += 1;
                                any_mass += count;
                            }
                            if shadowed == rows.len() {
                                all += 1;
                                all_mass += count;
                            }
                        }
                        let entries = table.len().max(1) as f64;
                        json!({
                            "shadowed_in_some_head": any as f64 / entries,
                            "shadowed_in_all_heads": all as f64 / entries,
                            "shadowed_in_some_head_mass": any_mass as f64 / mass.max(1) as f64,
                            "shadowed_in_all_heads_mass": all_mass as f64 / mass.max(1) as f64,
                        })
                    })
                    .collect()
            };
            if let Some(c) = collisions.first() {
                println!(
                    "        layer 0 collisions: {:.2}% of entries share a row with a more frequent one in some head, {:.4}% in all {} heads",
                    100.0 * c["shadowed_in_some_head"].as_f64().unwrap(),
                    100.0 * c["shadowed_in_all_heads"].as_f64().unwrap(),
                    heads
                );
            }
            if !table.is_empty() {
                println!("        most frequent:");
                for (key, count) in table.iter().take(10) {
                    println!("          {count:>12}  {}", describe(&key[..n], vocab, specials, plan.token_map.is_some()));
                }
            }
            orders.push(json!({
                "order": n,
                "windows": windows,
                "distinct": stats[o].distinct,
                "distinct_min_count": stats[o].frequent,
                "entries": table.len(),
                "min_entry_count": table.last().map_or(0, |e| e.1),
                "coverage": coverage,
                "coverage_of_min_count_windows": mass as f64 / stats[o].frequent_mass.max(1) as f64,
                "collisions_per_layer": collisions,
            }));
        }
        serde_json::Value::Array(orders)
    }

    fn save(
        &self,
        plan: &Plan,
        tables: &[Vec<(Key, u64)>],
        totals: &Totals,
        report: &serde_json::Value,
        ranks: usize,
        specials: &[String],
    ) -> Result<(), Box<dyn Error>> {
        let s = &plan.settings;
        let width = s.ngram_size;
        let entries: Vec<(&Key, u64, usize)> = tables
            .iter()
            .enumerate()
            .flat_map(|(o, t)| t.iter().map(move |(k, c)| (k, *c, o + 2)))
            .collect();
        let rows = entries.len();
        let mut ids = Vec::<i64>::with_capacity(rows * width);
        for (key, _, _) in &entries {
            ids.extend(key[..width].iter().map(|&t| if t == PAD { -1 } else { t as i64 }));
        }
        let counts: Vec<i64> = entries.iter().map(|e| e.1 as i64).collect();
        let orders: Vec<i64> = entries.iter().map(|e| e.2 as i64).collect();

        let mut owned: Vec<(String, Vec<usize>, Vec<i64>)> = vec![
            ("token_ids".into(), vec![rows, width], ids),
            ("counts".into(), vec![rows], counts),
            ("orders".into(), vec![rows], orders),
        ];
        if plan.token_map.is_none() {
            let heads = s.heads_per_ngram;
            for (l, layer) in plan.layers.iter().enumerate() {
                let as_i64 = |v: &[u64]| v.iter().map(|&x| x as i64).collect::<Vec<_>>();
                let mut layer_rows = Vec::with_capacity(rows * heads);
                let mut buf = Vec::with_capacity(heads);
                for (key, _, n) in &entries {
                    buf.clear();
                    layer.rows_for(&key[..*n], heads, &mut buf);
                    layer_rows.extend(buf.iter().map(|&r| r as i64));
                }
                owned.push((format!("ple.{l}.layer_multipliers"), vec![width], as_i64(&layer.multipliers)));
                owned.push((format!("ple.{l}.ngram_heads_vocab_sizes"), vec![s.heads()], as_i64(&layer.head_sizes)));
                owned.push((format!("ple.{l}.ngram_heads_offsets"), vec![s.heads()], as_i64(&layer.head_offsets)));
                owned.push((format!("ple.{l}.rows"), vec![rows, heads], layer_rows));
            }
        }

        let qwen = json!({
            "vocab_size": s.vocab_size,
            "eos_token_id": plan.eos.as_ref().map(|e| e.1),
            "ngram_size": s.ngram_size,
            "heads_per_ngram": s.heads_per_ngram,
            "ngram_vocab_size_base": s.ngram_vocab_size_base,
            "make_ngram_vocab_size_divisible_by": s.divisible_by,
            "seed": s.seed,
        });
        let summary = json!({
            "format": FORMAT,
            "qwen4_config": qwen,
            "layers": plan.layers.iter().enumerate().map(|(i, l)| json!({
                "ple_layer_index": i,
                "embedding_rows": l.rows,
                "layer_multipliers": l.multipliers,
                "ngram_heads_vocab_sizes": l.head_sizes,
            })).collect::<Vec<_>>(),
            "tokenizer": {
                "mergeable_ranks": ranks,
                "special_tokens": specials,
                "eos_token": plan.eos.as_ref().map(|e| e.0.clone()),
                "pattern": crate::tokenizer::TIKTOKEN_PATTERN,
            },
            "token_map": self.token_map,
            "corpus": {"documents": totals.docs, "tokens": totals.tokens},
            "min_count": self.min_count,
            "entries_per_order": plan.entries_per_order,
            "orders": report,
            "safetensors": self.output.file_name().map(|f| f.to_string_lossy()),
        });

        let views = owned
            .iter()
            .map(|(name, shape, data)| {
                Ok((name.as_str(), TensorView::new(Dtype::I64, shape.clone(), bytemuck::cast_slice(data))?))
            })
            .collect::<Result<Vec<_>, safetensors::SafeTensorError>>()?;
        let metadata = HashMap::from([
            ("format".to_string(), FORMAT.to_string()),
            ("config".to_string(), qwen.to_string()),
        ]);
        let dir = self.output.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let tmp = tempfile::NamedTempFile::new_in(dir)?;
        serialize_to_file(views, Some(metadata), tmp.path())?;
        tmp.persist(&self.output)?;
        let json_path = self.output.with_extension("json");
        std::fs::write(&json_path, serde_json::to_string_pretty(&summary)? + "\n")?;
        println!("      Wrote summary and model config to {}", json_path.display());
        Ok(())
    }

    fn write_tsv(&self, tables: &[Vec<(Key, u64)>], vocab: &[Vec<u8>], specials: &[String]) -> Result<(), Box<dyn Error>> {
        let path: PathBuf = self.output.with_extension("tsv");
        let mut w = std::io::BufWriter::new(std::fs::File::create(&path)?);
        writeln!(w, "order\tcount\ttoken_ids\ttext")?;
        for (o, table) in tables.iter().enumerate() {
            let n = o + 2;
            for (key, count) in table {
                let ids: Vec<String> = key[..n].iter().map(u32::to_string).collect();
                let text = describe(&key[..n], vocab, specials, self.token_map.is_some());
                writeln!(w, "{n}\t{count}\t{}\t{}", ids.join(" "), text.replace('\t', "\\t"))?;
            }
        }
        w.flush()?;
        println!("      Wrote {}", path.display());
        Ok(())
    }
}

fn order(key: &Key) -> usize {
    count::order(key)
}

/// Emit every n-gram window the model forms, oldest token first.
///
/// Mirrors `Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos`: context before the start
/// of a segment (document start, or the token after an EOS) is filled with EOS. Without an
/// EOS token only windows inside the document are emitted.
fn windows(ids: &[u32], eos: Option<u32>, max_order: usize, mut emit: impl FnMut(Key)) {
    let mut segment = 0;
    for (i, &cur) in ids.iter().enumerate() {
        let ctx = |k: usize| if i >= segment + k { Some(ids[i - k]) } else { eos };
        let prev = ctx(1);
        if let Some(p1) = prev {
            emit([p1, cur, PAD]);
            if max_order >= 3 {
                if let Some(p2) = ctx(2) {
                    emit([p2, p1, cur]);
                }
            }
        }
        if Some(cur) == eos {
            segment = i + 1;
        }
    }
}

fn remap(key: Key, map: &[u32]) -> Key {
    key.map(|t| if t == PAD { PAD } else { map[t as usize] })
}

fn load_token_map(path: &Path, vocab: usize) -> Result<Vec<u32>, Box<dyn Error>> {
    let bytes = std::fs::read(path)?;
    let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
    let lookup = tensors.tensor("lookup")?;
    if lookup.dtype() != Dtype::I64 || lookup.shape().len() != 1 {
        return Err(format!("{}: 'lookup' must be a 1-D int64 tensor", path.display()).into());
    }
    let map: Vec<u32> = lookup
        .data()
        .chunks_exact(8)
        .map(|b| u32::try_from(i64::from_le_bytes(b.try_into().unwrap())))
        .collect::<Result<_, _>>()
        .map_err(|_| format!("{}: lookup values must be in 0..2^32-1", path.display()))?;
    if map.len() < vocab {
        return Err(format!("{}: lookup has {} entries, tokenizer has {vocab}", path.display(), map.len()).into());
    }
    Ok(map)
}

/// Human-readable n-gram: decoded text, with special tokens by name.
fn describe(ids: &[u32], vocab: &[Vec<u8>], specials: &[String], mapped: bool) -> String {
    if mapped {
        return ids.iter().map(|t| format!("#{t}")).collect::<Vec<_>>().join(" ");
    }
    let parts: Vec<String> = ids
        .iter()
        .map(|&t| match vocab.get(t as usize) {
            Some(bytes) => format_bytes_for_display(bytes),
            None => specials.get(t as usize - vocab.len()).cloned().unwrap_or(format!("#{t}")),
        })
        .collect();
    format!("[{}]", parts.iter().map(|p| format!("\"{p}\"")).collect::<Vec<_>>().join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect(ids: &[u32], eos: Option<u32>, order: usize) -> Vec<Key> {
        let mut out = Vec::new();
        windows(ids, eos, order, |k| out.push(k));
        out
    }

    #[test]
    fn windows_inside_documents_without_eos() {
        assert_eq!(collect(&[1, 2, 3], None, 3), vec![[1, 2, PAD], [2, 3, PAD], [1, 2, 3]]);
        assert_eq!(collect(&[1], None, 3), Vec::<Key>::new());
    }

    #[test]
    fn eos_pads_and_resets_context() {
        // doc "1 2" + EOS(9), then "3"
        let got = collect(&[1, 2, 9, 3], Some(9), 3);
        assert_eq!(
            got,
            vec![
                [9, 1, PAD], [9, 9, 1],
                [1, 2, PAD], [9, 1, 2],
                [2, 9, PAD], [1, 2, 9],
                [9, 3, PAD], [9, 9, 3],
            ]
        );
    }
}
