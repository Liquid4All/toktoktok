//! Shared streaming readers. Keep one document per line or non-null Parquet row.
use arrow::array::{Array, LargeStringArray, StringArray};
use parquet::arrow::{arrow_reader::ParquetRecordBatchReaderBuilder, ProjectionMask};
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

use crate::config::Source;

/// Keep repeated sources so callers can intentionally weight a corpus.
pub fn files(sources: &[Source]) -> impl Iterator<Item = io::Result<PathBuf>> + '_ {
    sources.iter().flat_map(|source| {
        let directory = source
            .path
            .iter()
            .flat_map(|path| WalkDir::new(path).follow_links(true))
            .filter_map(|entry| match entry {
                Ok(entry)
                    if entry.file_type().is_file()
                        && matches!(entry.path().extension()?.to_str()?, "txt" | "parquet") =>
                {
                    Some(Ok(entry.into_path()))
                }
                Ok(_) => None,
                Err(err) => Some(Err(err.into())),
            });
        directory.chain(source.file.iter().cloned().map(Ok))
    })
}

/// Call `visit` with batches of documents until the file ends or `visit` returns false.
pub fn batches(
    path: &Path,
    batch_size: usize,
    mut visit: impl FnMut(&[String]) -> io::Result<bool>,
) -> io::Result<()> {
    let file = File::open(path)?;
    let mut batch = Vec::with_capacity(batch_size);
    let mut done = false;
    // Returns false once `visit` asks to stop.
    let mut push = |text, batch: &mut Vec<String>| {
        batch.push(text);
        if batch.len() == batch_size {
            done = !visit(batch)?;
            batch.clear();
        }
        Ok::<_, io::Error>(!done)
    };

    match path.extension().and_then(|s| s.to_str()) {
        Some("txt") => {
            for line in BufReader::with_capacity(256 * 1024, file).lines() {
                if !push(line?, &mut batch)? {
                    return Ok(());
                }
            }
        }
        Some("parquet") => {
            let builder =
                ParquetRecordBatchReaderBuilder::try_new(file).map_err(io::Error::other)?;
            let idx = builder
                .schema()
                .index_of("text")
                .map_err(io::Error::other)?;
            let mask = ProjectionMask::roots(builder.parquet_schema(), [idx]);
            let reader = builder
                .with_projection(mask)
                .with_batch_size(batch_size)
                .build()
                .map_err(io::Error::other)?;
            for record in reader {
                let record = record.map_err(io::Error::other)?;
                let column = record.column(0).as_any();
                if let Some(strings) = column.downcast_ref::<StringArray>() {
                    for text in strings.iter().flatten() {
                        if !push(text.to_owned(), &mut batch)? {
                            return Ok(());
                        }
                    }
                } else if let Some(strings) = column.downcast_ref::<LargeStringArray>() {
                    for text in strings.iter().flatten() {
                        if !push(text.to_owned(), &mut batch)? {
                            return Ok(());
                        }
                    }
                } else {
                    return Err(io::Error::other("expected a string 'text' column"));
                }
            }
        }
        _ => return Err(io::Error::other("expected .txt or .parquet")),
    }
    if !batch.is_empty() {
        visit(&batch)?;
    }
    Ok(())
}

/// Read `files` on a background thread, a few batches ahead of the consumer.
/// Dropping the iterator stops the reader.
pub fn prefetch(files: Vec<PathBuf>, batch_size: usize) -> impl Iterator<Item = Result<Vec<String>, String>> {
    let (tx, rx) = std::sync::mpsc::sync_channel(4);
    std::thread::spawn(move || {
        for path in files {
            let result = batches(&path, batch_size, |batch| Ok(tx.send(Ok(batch.to_vec())).is_ok()));
            if let Err(e) = result {
                let _ = tx.send(Err(format!("{}: {e}", path.display())));
                return;
            }
        }
    });
    rx.into_iter()
}
