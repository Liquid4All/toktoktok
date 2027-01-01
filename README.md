# toktoktok

A high-performance BPE tokenizer trainer that produces vocabularies compatible with OpenAI's [tiktoken](https://github.com/openai/tiktoken) and Hugging Face [tokenizers](https://github.com/huggingface/tokenizers). It trains on trillions of tokens on a single machine, stays inside a memory budget you declare, and writes a `.tiktoken` file that loads directly into either library.

## The experiment behind this repository

This repository is the result of an experiment we ran in late 2025 to answer one question: *can coding agents autonomously solve a production-grade problem from scratch on their own?*

We needed a BPE tokenizer trainer for [our research on vocabulary size in edge LLMs](https://www.liquid.ai/blog/tokenizer-expansion) — the existing options were either too slow, ran out of memory on our corpora, or couldn't train at all. Instead of staffing it, we handed the problem to coding agents: a short specification stating outcomes and constraints ([AGENTS.md](AGENTS.md)), sandboxed access to production data and a large machine, and an external verification harness the agents couldn't influence — the trained vocabulary had to load in `tiktoken` and Hugging Face `tokenizers` and produce identical token IDs in both.

**Every line of code in this repository was written by an agent, and none of it has been read by us.** The full write-up of what happened — why neither agent zero-shot it, why the iteration loop against real data was what got it there, and what became standard practice on our team afterwards — is in the accompanying blog post: [github.com/Liquid4All/toktoktok](https://github.com/Liquid4All/toktoktok) *(blog URL coming soon)*.

## Features

- **tiktoken-compatible output** — the `.tiktoken` file loads directly in `tiktoken` and converts losslessly to a Hugging Face tokenizer
- **Memory-bounded** — reservoir sampling keeps training inside a configurable memory budget, so corpora far larger than RAM stay fairly represented
- **N-gram embedding tables** — exact bigram/trigram counts over the whole corpus and the hash configuration for Qwen4 / Qwen-Flash-Next n-gram embeddings (DeepSeek Engram supported via a token map)
- **Fast** — the corpus is sampled before it is tokenized, BPE runs incrementally on distinct words, and pre-tokenization uses a hand-written matcher for the exact `cl100k` pattern
- **Multi-phase training** — allocate vocabulary budget explicitly across languages and domains instead of letting the largest corpus dominate
- **Warm start** — extend an existing tokenizer (including one converted from Hugging Face) without invalidating its token IDs
- **`.txt` and `.parquet` input** — directories are scanned recursively; parquet files need a `text` column

## Installation

Build from source (requires a [Rust toolchain](https://rustup.rs)):

```bash
cargo build --release
```

The binary lands at `./target/release/toktoktok`.

## Quick start

Train a small tokenizer on the bundled sample corpus:

```bash
./target/release/toktoktok -c examples/from_scratch.yaml
```

Then verify the result loads in `tiktoken` and round-trips:

```bash
pip install -r scripts/requirements.txt
python scripts/test_tokenizer.py tokenizer.tiktoken examples/special_tokens.txt
```

## Configuration

Training is driven entirely by a YAML file passed with `-c` / `--config`. Example configurations are in [`examples/`](examples/).

### Train from scratch

The minimal setup: one phase, one data source.

```yaml
output: ./tokenizer.tiktoken

# Cap on how much training data is held in memory. Anything beyond this is
# reservoir-sampled, so the sample stays representative of the whole corpus.
working_set_mb: 1024

# -1 uses every available core.
threads: -1

verbose: true

# Appended at the end of the vocabulary, after all trained merges. They are not
# written into the .tiktoken file — pass the same list when loading.
special_tokens:
  - "<|pad|>"
  - "<|startoftext|>"
  - "<|endoftext|>"
  - "<|im_start|>"
  - "<|im_end|>"

phases:
  - name: "Sample corpus"
    merges: 2000
    sources:
      # A directory is scanned recursively for .txt and .parquet files.
      - path: ./test_data
```

The final vocabulary is always:

```
256 base bytes + 1,161 hardcoded merges + Σ(phase merges) + special tokens
```

The 1,161 hardcoded merges reserve ranks for all two- and three-digit numbers, runs of spaces and newlines, `\r\n`, common programming operators, and ellipses — so numeric and whitespace encoding is consistent regardless of what the corpus happens to contain. See [AGENTS.md](AGENTS.md) for the full breakdown.

### Multi-phase training

Phases run sequentially and share one merge history: every phase starts from the vocabulary the previous phase ended with. Splitting the run this way is how you control the vocabulary budget per domain — otherwise whichever corpus is largest dominates the merge table.

```yaml
output: ./tokenizer.tiktoken

working_set_mb: 8192
threads: -1

special_tokens:
  - "<|endoftext|>"
  - "<|im_start|>"
  - "<|im_end|>"

phases:
  # Phase 1: general English text gets the largest share.
  - name: "English"
    merges: 30000
    sources:
      - path: /data/corpus/english/wikipedia
      - path: /data/corpus/english/books
      # A single file works too. Parquet files must have a "text" column.
      - file: /data/corpus/english/common_crawl.parquet

  # Phase 2: code, kept separate so it gets a guaranteed budget.
  - name: "Code"
    merges: 15000
    sources:
      - path: /data/corpus/code

  # Phase 3: other languages.
  - name: "Multilingual"
    merges: 5000
    sources:
      - path: /data/corpus/german
      - path: /data/corpus/french
      - path: /data/corpus/spanish
```

### Warm start (extend an existing tokenizer)

Load an existing `.tiktoken` file and append new merges after it. The existing ranks keep their token IDs, so text already tokenized with the base vocabulary encodes identically — this is how you grow a vocabulary for a new domain or language without invalidating an already-trained model's embedding table.

```yaml
output: ./extended_tokenizer.tiktoken

working_set_mb: 4096
threads: -1

warm_start:
  # An existing .tiktoken file — one this trainer produced, or one converted
  # from a Hugging Face tokenizer with scripts/convert_hf_to_tiktoken.py.
  file: ./tokenizer.tiktoken

phases:
  - name: "Extension"
    merges: 4000
    sources:
      # Point this at your new-domain corpus.
      - path: /data/corpus/new_domain

# Special tokens are re-applied to the extended vocabulary, so list every token
# the base tokenizer had plus any new ones — not just the additions.
special_tokens:
  - "<|endoftext|>"
  - "<|im_start|>"
  - "<|im_end|>"
```

To warm-start from an existing Hugging Face model's tokenizer, convert it first:

```bash
python scripts/convert_hf_to_tiktoken.py ./model_dir/tokenizer.json ./base.tiktoken
```

### N-gram embedding tables (Qwen4 / Qwen-Flash-Next, DeepSeek Engram)

Qwen4 / Qwen-Flash-Next (`Qwen4MoeTextNGramEmbedding` in Hugging Face `transformers`) and DeepSeek [Engram](https://github.com/deepseek-ai/Engram) add an n-gram embedding to some layers. Neither stores a list of n-grams: every bigram and trigram window is hashed into a fixed table of embedding rows (one hash per head, `heads_per_ngram` heads per order). The table is the hash table, and its layout is fully determined by a few config values. Given the corpus and the size of the layer, the `ngrams` pass:

1. derives `ngram_vocab_size_base` so that one layer's embedding has at most `size` rows, and computes the buffers the Hugging Face module builds from it (multipliers, head sizes, offsets);
2. re-encodes the corpus with the final vocabulary (exactly as `tiktoken` does) and counts every n-gram window exactly as the model forms them, in bounded memory;
3. writes the most frequent n-grams with their counts and the embedding rows they occupy in every layer, plus coverage and collision statistics, and the matching model config.

```yaml
special_tokens: ["<|endoftext|>"]
ngrams:
  output: ./ngrams.safetensors   # a .json summary is written next to it
  size: 1048576                  # rows of one layer's n-gram embedding
  layers: 2                      # number of PLE layers (each hashes differently)
  vocab_size: 151936             # the model's vocab_size (embedding rows), if padded
```

Run `cargo run --release -- -c examples/ngrams.yaml` for a complete example. With `phases: []` and a `warm_start`, the pass runs on an existing tokenizer without training merges.

**Windows.** Like the Hugging Face module, each document is followed by the EOS token, and context before the start of a document is filled with EOS: `"a b"` yields bigrams `[EOS, a]`, `[a, b]`, `[b, EOS]` and trigrams `[EOS, EOS, a]`, `[EOS, a, b]`, `[a, b, EOS]`. The EOS token is `eos_token`, by default `<|endoftext|>` or else the first special token. Other special tokens are ordinary tokens inside the windows. Without special tokens, only windows inside a document are counted. Each text line and each non-null Parquet `text` row is a document.

**Exact counts in bounded memory.** Counting is spread over one shard per thread. When the counts reach `working_set_mb`, a shard writes a sorted, delta-encoded run to disk (`spill_dir`, default the system temporary directory) and continues. Runs are merged at the end, so counts are exact for any corpus size. On the 2 GB debug corpus (983M tokens), a 1 GB budget takes about 20 s with about 1.1 GB of temporary disk; allow temporary disk of roughly a few bytes per distinct n-gram per spill.

**Output.** The SafeTensors file holds int64 tensors, with entries grouped by order and sorted by count (descending), ties by token IDs:

| Tensor | Shape | Meaning |
|---|---|---|
| `token_ids` | `[N, ngram_size]` | Oldest to newest token, right-padded with `-1` |
| `orders` | `[N]` | 2 or 3 |
| `counts` | `[N]` | Exact number of windows in the corpus |
| `ple.{i}.layer_multipliers` | `[ngram_size]` | Buffer `layer_multipliers` of PLE layer `i` |
| `ple.{i}.ngram_heads_vocab_sizes` | `[heads]` | Buffer `ngram_heads_vocab_sizes` |
| `ple.{i}.ngram_heads_offsets` | `[heads]` | Buffer `ngram_heads_offsets` |
| `ple.{i}.rows` | `[N, heads_per_ngram]` | Embedding row of each entry in each head of its order |

The `.json` summary has a `qwen4_config` block with the values to put into the model's `Qwen4MoeTextConfig` (`vocab_size`, `eos_token_id`, `ngram_size`, `heads_per_ngram`, `ngram_vocab_size_base`, `make_ngram_vocab_size_divisible_by`, `seed`), the embedding rows of each layer, and per order: number of windows, distinct n-grams, coverage of the table, and how many entries share a row with a more frequent entry in some or all heads. By default each order keeps `ngram_vocab_size_base` entries, one per row of a head.

The multipliers depend on `vocab_size`, so set `ngrams.vocab_size` to the model's `vocab_size` when it is padded beyond the tokenizer. `ple_layer_ids` is the model's choice; layer `i` of the table is the `i`-th entry of the sorted `ple_layer_ids`. Check a table against the installed `transformers` and bundle it with the Hugging Face tokenizer:

```bash
python scripts/ngrams.py verify ngrams.safetensors     # buffers and forward-pass rows
python scripts/ngrams.py show ngrams.safetensors --tokenizer tokenizer.tiktoken
python scripts/tiktoken_to_hf.py tokenizer.tiktoken -o hf_tokenizer --ngrams ngrams.safetensors
```

**DeepSeek Engram** hashes compressed token IDs (NFKC, accent-stripped, lower-cased, whitespace-collapsed). Write the compression map with the reference normalizer and count in that space:

```bash
python scripts/ngrams.py engram-map hf_tokenizer engram_map.safetensors
```

```yaml
ngrams:
  output: ./engram_ngrams.safetensors
  size: 1048576
  token_map: ./engram_map.safetensors
```

`token_ids` then hold compressed IDs, and `engram_rows(table, layer)` in [scripts/ngrams.py](scripts/ngrams.py) gives the rows in an `Engram` layer from `engram_demo_v1.py`. Qwen buffers are not written for mapped tables. Engram pads the start of a sequence with `pad_id` instead of resetting at EOS, so only windows at document starts differ.

| `ngrams` key | Default | Description |
|---|---|---|
| `output` | required | SafeTensors path; `.json` (and `.tsv`) are written next to it |
| `size` | — | Rows of one layer's n-gram embedding; derives `ngram_vocab_size_base`. Set this or the next key |
| `ngram_vocab_size_base` | — | Use an existing model's value instead of `size` |
| `ngram_size` | `3` | Largest order: `2` (bigrams) or `3` (bigrams and trigrams) |
| `heads_per_ngram` | `8` | Hash heads per order |
| `layers` | `1` | Number of PLE layers |
| `seed` | `1234` | Hash seed (`Qwen4MoeTextConfig.seed`) |
| `make_ngram_vocab_size_divisible_by` | `128` | Padding of each layer's embedding rows |
| `vocab_size` | ranks + special tokens | Model `vocab_size`; the multipliers depend on it |
| `eos_token` | `<\|endoftext\|>` or first special token | Document separator and context reset |
| `min_count` | `2` | Leave out n-grams seen fewer times |
| `entries_per_order` | `ngram_vocab_size_base` | Table entries kept per order |
| `token_map` | — | SafeTensors with an int64 `lookup` tensor; counts mapped IDs (Engram) |
| `spill_dir` | system temp dir | Where sorted runs are written |
| `max_docs`, `max_tokens` | — | Stop early, for quick runs |
| `tsv` | `false` | Also write a readable `.tsv` |
| `sources` | all phase sources | Corpus to count |

### Option reference

| Key | Required | Default | Description |
|-----|----------|---------|-------------|
| `output` | yes | — | Path for the trained `.tiktoken` file |
| `working_set_mb` | no | `1024` | Memory budget in MB for data that grows with the corpus: the training sample and its word counts, or the n-gram counts. Larger corpora are sampled (BPE) or spilled to disk (n-grams) |
| `threads` | no | `-1` | Thread count; `-1` uses all cores |
| `verbose` | no | `false` | Detailed logging |
| `special_tokens` | no | — | Strings appended as atomic tokens at the end of the vocabulary; kept out of merge statistics |
| `warm_start.file` | no | — | Existing `.tiktoken` file whose ranks are loaded as-is before training |
| `ngrams` | no | disabled | N-gram embedding table pass, see above |
| `phases` | no | `[]` | List of training phases, run sequentially |
| `phases[].name` | yes | — | Phase name, for logging |
| `phases[].merges` | yes | — | Merge budget for this phase |
| `phases[].sources` | yes | — | List of `path:` (directory, scanned recursively for `.txt`/`.parquet`) or `file:` (single file) entries |

## Using the trained tokenizer

### With tiktoken (Python)

```python
import base64, tiktoken

mergeable_ranks = {}
with open("tokenizer.tiktoken") as f:
    for line in f:
        if line.strip():
            token_b64, rank = line.split()
            mergeable_ranks[base64.b64decode(token_b64)] = int(rank)

special_tokens = ["<|pad|>", "<|startoftext|>", "<|endoftext|>"]
enc = tiktoken.Encoding(
    name="custom_bpe",
    pat_str=r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s",
    mergeable_ranks=mergeable_ranks,
    special_tokens={t: len(mergeable_ranks) + i for i, t in enumerate(special_tokens)},
)

print(enc.encode("Hello, world!"))
```

The regex is the GPT-4 / `cl100k_base` pre-tokenization pattern. The trainer splits text exactly the same way (its matcher is tested against this pattern), and encodes words with the same lowest-rank-first merge order as `tiktoken`.

### With Hugging Face

Convert to a `PreTrainedTokenizerFast` — the script verifies that both tokenizers produce identical IDs on a test suite before writing anything:

```bash
python scripts/tiktoken_to_hf.py tokenizer.tiktoken -s examples/special_tokens.txt -o hf_tokenizer
```

```python
from transformers import PreTrainedTokenizerFast
tok = PreTrainedTokenizerFast.from_pretrained("./hf_tokenizer")
```

## Helper scripts

All in [`scripts/`](scripts/) — see [`scripts/README.md`](scripts/README.md) for details.

| Script | Purpose |
|--------|---------|
| `test_tokenizer.py` | Load a trained vocabulary with `tiktoken` and check encode/decode round-trips — run this first after any training run |
| `vocab_viewer.py` | Terminal UI for browsing a vocabulary: search tokens, inspect raw bytes |
| `tiktoken_to_hf.py` | Convert `.tiktoken` → Hugging Face tokenizer, with ID-level equivalence verification |
| `convert_hf_to_tiktoken.py` | Convert a Hugging Face `tokenizer.json` → `.tiktoken`, mainly to produce warm-start files |
| `ngrams.py` | Show and verify n-gram tables against `transformers`, and write the Engram token map |
| `convert_parquet_tree.py` | Corpus prep: mirror a directory tree of `.parquet`/`.jsonl.zst` files, renaming a chosen column to `text` |

## Sizing a run

BPE training keeps a uniform sample of the corpus as raw text, about 60% of `working_set_mb`; the rest holds the distinct words and pair statistics built from it. A 1 GB budget therefore trains on roughly 600 MB of text. The corpus is sampled in 64 KB chunks before any tokenization, so the rest of the corpus is only read, never tokenized.

| Working set | Text sample |
|-------------|-------------|
| 1 GB | ~0.6 GB |
| 4 GB | ~2.4 GB |
| 16 GB | ~10 GB |
| 64 GB+ | ~40 GB and beyond |

The corpus itself is streamed, never loaded whole, so corpus size is limited by reading time, not RAM. On top of the budget the process needs a roughly constant amount of memory (about 0.5 GB, mostly Parquet decoding buffers). On the 2 GB debug corpus (`examples/fineweb_data.parquet`, 3.2 GB of text) with a 512 MB budget, 4,096 merges train in about 5 s.

## License

Apache 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
