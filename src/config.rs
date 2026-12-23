use serde::Deserialize;
use std::path::PathBuf;

#[derive(Debug, Deserialize, Clone)]
pub struct Config {
    /// Output path for the .tiktoken file
    pub output: String,

    /// Maximum memory usage in MB for the working set
    #[serde(default = "default_working_set")]
    pub working_set_mb: Option<f64>,

    /// Number of threads (-1 for auto)
    pub threads: Option<i32>,

    /// Verbose logging
    #[serde(default)]
    pub verbose: bool,

    /// Special tokens to add at the end of vocabulary
    pub special_tokens: Option<Vec<String>>,

    /// Warm start from existing tokenizer
    pub warm_start: Option<WarmStart>,

    /// Training phases
    #[serde(default)]
    pub phases: Vec<Phase>,

    /// Optional final pass over documents encoded with the completed ranks.
    pub ngrams: Option<Ngrams>,
}

/// N-gram embedding table for Qwen4 / Qwen-Flash-Next style hashed n-gram layers.
/// Field names follow the Hugging Face `Qwen4MoeTextConfig` where one exists.
#[derive(Debug, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Ngrams {
    /// SafeTensors output. A JSON summary with the matching model config is written
    /// next to it (same path, `.json` extension).
    pub output: PathBuf,
    /// Rows of one layer's n-gram embedding matrix. Determines `ngram_vocab_size_base`.
    pub size: Option<u64>,
    /// Use this `ngram_vocab_size_base` instead of deriving it from `size`.
    pub ngram_vocab_size_base: Option<u64>,
    /// Largest n-gram order (2 = bigrams, 3 = bigrams and trigrams).
    #[serde(default = "default_order", alias = "max_order")]
    pub ngram_size: usize,
    #[serde(default = "default_heads")]
    pub heads_per_ngram: usize,
    /// Number of PLE layers. Each has its own hash multipliers and head sizes.
    #[serde(default = "default_layers")]
    pub layers: usize,
    #[serde(default = "default_seed")]
    pub seed: i64,
    #[serde(default = "default_divisor")]
    pub make_ngram_vocab_size_divisible_by: u64,
    /// Model (embedding) vocabulary size. Defaults to ranks plus special tokens.
    pub vocab_size: Option<u64>,
    /// Token that separates documents and resets n-gram context, as `eos_token_id`.
    /// Defaults to `<|endoftext|>` or else the first special token.
    pub eos_token: Option<String>,
    /// N-grams seen fewer times are left out of the table.
    #[serde(default = "default_count")]
    pub min_count: u64,
    /// Table entries per order. Defaults to `ngram_vocab_size_base`, one per head row.
    pub entries_per_order: Option<usize>,
    /// SafeTensors file with an int64 `lookup` tensor mapping token IDs to the IDs to
    /// count, such as DeepSeek Engram's compressed vocabulary (see scripts/ngrams.py).
    pub token_map: Option<PathBuf>,
    /// Directory for sorted spill runs. Defaults to the system temporary directory.
    pub spill_dir: Option<PathBuf>,
    /// Stop after this many documents (for quick runs).
    pub max_docs: Option<u64>,
    /// Stop after this many tokens (for quick runs).
    pub max_tokens: Option<u64>,
    /// Also write the table as tab-separated text (`.tsv` next to `output`).
    #[serde(default)]
    pub tsv: bool,
    /// Corpus to count. Defaults to the sources of all phases.
    pub sources: Option<Vec<Source>>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct WarmStart {
    /// Path to existing .tiktoken file
    pub file: PathBuf,
}

#[derive(Debug, Deserialize, Clone)]
pub struct Phase {
    /// Name of this phase (for logging)
    pub name: String,

    /// Number of merges to perform in this phase
    pub merges: usize,

    /// Data sources for this phase
    pub sources: Vec<Source>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct Source {
    /// Directory path (recursive scan for .txt/.parquet)
    pub path: Option<PathBuf>,

    /// Single file path
    pub file: Option<PathBuf>,
}

fn default_working_set() -> Option<f64> {
    Some(1024.0)
}

impl Config {
    pub fn get_thread_count(&self) -> usize {
        match self.threads {
            Some(-1) | None => num_cpus::get(),
            Some(n) if n > 0 => n as usize,
            _ => num_cpus::get(),
        }
    }

    pub fn get_working_set_bytes(&self) -> usize {
        (self.working_set_mb.unwrap_or(1024.0).max(0.0) * 1024.0 * 1024.0) as usize
    }
}

fn default_order() -> usize {
    3
}
fn default_heads() -> usize {
    8
}
fn default_layers() -> usize {
    1
}
fn default_seed() -> i64 {
    1234
}
fn default_divisor() -> u64 {
    128
}
fn default_count() -> u64 {
    2
}
