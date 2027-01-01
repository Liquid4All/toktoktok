use base64::{engine::general_purpose::STANDARD, Engine};
use safetensors::SafeTensors;
use std::{fs, path::Path, process::Command};

fn train(dir: &Path, config: &str) -> String {
    fs::write(dir.join("train.yaml"), config).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_toktoktok"))
        .current_dir(dir)
        .args(["-c", "train.yaml"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn tensor(table: &SafeTensors, name: &str) -> Vec<i64> {
    table
        .tensor(name)
        .unwrap()
        .data()
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn load(dir: &Path) -> Vec<u8> {
    fs::read(dir.join("table.safetensors")).unwrap()
}

#[test]
fn warm_start_uses_final_ranks_and_eos_boundaries() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let mut ranks: String = (0u8..=255)
        .rev()
        .map(|b| format!("{} {}\n", STANDARD.encode([b]), 255 - b))
        .collect();
    // bc outranks ab, so abc must become a + bc, despite ab occurring first.
    ranks.push_str("YmM= 256\nYWI= 257\n");
    fs::write(dir.join("base.tiktoken"), &ranks).unwrap();
    fs::write(dir.join("docs.txt"), "abc\nabc\n").unwrap();
    train(
        dir,
        r#"
output: out.tiktoken
warm_start: {file: base.tiktoken}
special_tokens: ["<e>"]
ngrams:
  output: table.safetensors
  ngram_vocab_size_base: 101
  ngram_size: 2
  min_count: 1
  tsv: true
  sources: [{file: docs.txt}]
"#,
    );
    assert_eq!(fs::read_to_string(dir.join("out.tiktoken")).unwrap(), ranks);
    let bytes = load(dir);
    let table = SafeTensors::deserialize(&bytes).unwrap();
    // a = 158, bc = 256, <e> = 258. Each document is [<e>] a bc <e>: the context before
    // the first token is EOS, and the appended EOS ends the document.
    assert_eq!(tensor(&table, "token_ids"), [158, 256, 256, 258, 258, 158]);
    assert_eq!(tensor(&table, "counts"), [2, 2, 2]);
    assert_eq!(tensor(&table, "orders"), [2, 2, 2]);
    assert_eq!(tensor(&table, "ple.0.ngram_heads_vocab_sizes"), [101, 103, 107, 109, 113, 127, 131, 137]);

    let summary: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(dir.join("table.json")).unwrap()).unwrap();
    assert_eq!(summary["qwen4_config"]["eos_token_id"], 258);
    assert_eq!(summary["qwen4_config"]["vocab_size"], 259);
    assert_eq!(summary["layers"][0]["embedding_rows"], 1024);
    let tsv = fs::read_to_string(dir.join("table.tsv")).unwrap();
    assert!(tsv.contains("2\t2\t158 256\t[\"a\", \"bc\"]"), "{tsv}");
}

#[test]
fn cold_start_counts_after_last_phase_without_eos() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::write(dir.join("docs.txt"), "ab!\nab!\nab!\n").unwrap();
    train(
        dir,
        r#"
output: out.tiktoken
phases:
  - name: sample
    merges: 1
    sources: [{file: docs.txt}]
ngrams: {output: table.safetensors, size: 4096, ngram_size: 2}
"#,
    );
    let bytes = load(dir);
    let table = SafeTensors::deserialize(&bytes).unwrap();
    // No special tokens: only windows inside each document. "ab" is the trained merge.
    assert_eq!(tensor(&table, "token_ids"), [1417, 33]);
    assert_eq!(tensor(&table, "counts"), [3]);
    // The layer fills the requested rows as closely as the prime head sizes allow.
    let rows = tensor(&table, "ple.0.ngram_heads_vocab_sizes").iter().sum::<i64>();
    assert!(rows <= 4096 && rows > 4096 - 8 * 20, "{rows}");
}

#[test]
fn parquet_projects_text_and_stops_at_max_docs() {
    use arrow::array::{ArrayRef, Int32Array, StringArray};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use std::sync::Arc;

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(Int32Array::from(vec![1, 2, 3, 4])) as ArrayRef),
        (
            "text",
            Arc::new(StringArray::from(vec![Some("12!"), None, Some("12!"), Some("12!")])) as ArrayRef,
        ),
    ])
    .unwrap();
    let file = fs::File::create(dir.join("docs.parquet")).unwrap();
    let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    train(
        dir,
        r#"
output: out.tiktoken
ngrams:
  output: table.safetensors
  size: 4096
  min_count: 1
  max_docs: 2
  sources: [{file: docs.parquet}]
"#,
    );
    let bytes = load(dir);
    let table = SafeTensors::deserialize(&bytes).unwrap();
    assert_eq!(tensor(&table, "token_ids"), [268, 33, -1]);
    assert_eq!(tensor(&table, "counts"), [2]);
}

#[test]
fn spilled_counts_equal_in_memory_counts() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let mut docs = String::new();
    let mut state = 3u64;
    for _ in 0..3000 {
        let mut line = String::new();
        for _ in 0..12 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            line.push_str(["the", " cat", " sat", " on", " a", " mat", ".", " 42"][(state >> 61) as usize]);
        }
        docs.push_str(&line);
        docs.push('\n');
    }
    fs::write(dir.join("docs.txt"), docs).unwrap();
    let config = |mb: &str| {
        format!(
            "output: out.tiktoken\nworking_set_mb: {mb}\nspecial_tokens: [\"<|endoftext|>\"]\n\
             ngrams: {{output: table.safetensors, size: 4096, min_count: 1, sources: [{{file: docs.txt}}]}}\n"
        )
    };
    let read = |dir: &Path| {
        let bytes = load(dir);
        let table = SafeTensors::deserialize(&bytes).unwrap();
        (tensor(&table, "token_ids"), tensor(&table, "counts"), tensor(&table, "ple.0.rows"))
    };
    train(dir, &config("1024"));
    let in_memory = read(dir);
    // 0.001 MB holds about 10 keys, so counting spills and compacts many runs.
    let log = train(dir, &config("0.001"));
    assert_eq!(read(dir), in_memory, "{log}");
    assert!(!in_memory.1.is_empty());
}
