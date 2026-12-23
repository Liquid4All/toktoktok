//! Exact n-gram counts in bounded memory.
//!
//! Keys are hash-partitioned into shards that are filled in parallel. A shard whose hash
//! table reaches its share of the budget writes a sorted run to disk and starts over.
//! Runs are compacted in groups of [`FAN_IN`] and finally merged, summing counts, so the
//! result is exact however large the corpus. Only the per-order top entries are kept.
use ahash::AHashMap;
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use tempfile::TempPath;

/// Window tokens from oldest to newest; a bigram is `[a, b, PAD]`.
pub(super) type Key = [u32; 3];
pub(super) const PAD: u32 = u32::MAX;
type Entry = (Key, u64);
const FAN_IN: usize = 16;
/// Bytes of budget per counted key: hash table at worst-case load plus the sort buffer.
pub(super) const BYTES_PER_KEY: usize = 96;

pub(super) fn order(key: &Key) -> usize {
    if key[2] == PAD { 2 } else { 3 }
}

#[inline]
fn shard_of(key: &Key, shards: usize) -> usize {
    let h = (key[0] as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left(21)
        ^ (key[1] as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ (key[2] as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    let h = h ^ (h >> 29);
    (((h >> 32) * shards as u64) >> 32) as usize
}

/// Per-thread partial counts for one input batch, already split by shard.
pub(super) struct Local {
    pub maps: Vec<AHashMap<Key, u64>>,
}

impl Local {
    pub fn new(shards: usize) -> Self {
        Self { maps: (0..shards).map(|_| AHashMap::new()).collect() }
    }

    #[inline]
    pub fn add(&mut self, key: Key) {
        let s = shard_of(&key, self.maps.len());
        *self.maps[s].entry(key).or_default() += 1;
    }
}

pub(super) struct Counter {
    shards: Vec<Shard>,
}

struct Shard {
    limit: usize,
    counts: AHashMap<Key, u64>,
    runs: Vec<Run>,
    dir: Option<PathBuf>,
}

struct Run {
    level: usize,
    path: TempPath,
}

/// Per-order statistics from the final merge.
#[derive(Default, Clone, Debug)]
pub(super) struct OrderStats {
    pub distinct: u64,
    pub frequent: u64,
    pub frequent_mass: u64,
}

impl Counter {
    pub fn new(memory: usize, shards: usize, dir: Option<PathBuf>) -> Self {
        let limit = (memory / BYTES_PER_KEY / shards).max(1);
        let shards = (0..shards)
            .map(|_| Shard { limit, counts: AHashMap::new(), runs: Vec::new(), dir: dir.clone() })
            .collect();
        Self { shards }
    }

    pub fn shards(&self) -> usize {
        self.shards.len()
    }

    pub fn runs(&self) -> usize {
        self.shards.iter().map(|s| s.runs.len()).sum()
    }

    /// Fold per-thread partial counts into the shards, in parallel across shards.
    pub fn absorb(&mut self, locals: &[Local]) -> io::Result<()> {
        self.shards
            .par_iter_mut()
            .enumerate()
            .try_for_each(|(s, shard)| {
                for local in locals {
                    for (&key, &count) in &local.maps[s] {
                        *shard.counts.entry(key).or_default() += count;
                        if shard.counts.len() >= shard.limit {
                            shard.spill()?;
                        }
                    }
                }
                Ok(())
            })
    }

    /// Merge everything and return the `k` most frequent keys of each order with
    /// `count >= min_count`, sorted by count (descending), then key.
    pub fn finish(self, k: usize, min_count: u64) -> io::Result<(Vec<Vec<Entry>>, Vec<OrderStats>)> {
        let tops: Vec<TopK> = (0..2).map(|_| TopK::new(k)).collect();
        let stats = self
            .shards
            .into_par_iter()
            .map(|shard| {
                let mut stats = vec![OrderStats::default(); 2];
                let mut pending: [Vec<Entry>; 2] = Default::default();
                shard.finish(|(key, count)| {
                    let o = order(&key) - 2;
                    stats[o].distinct += 1;
                    if count >= min_count {
                        stats[o].frequent += 1;
                        stats[o].frequent_mass += count;
                        if count >= tops[o].floor() {
                            pending[o].push((key, count));
                            if pending[o].len() >= 1 << 16 {
                                tops[o].offer(&mut pending[o]);
                            }
                        }
                    }
                })?;
                for (top, p) in tops.iter().zip(&mut pending) {
                    top.offer(p);
                }
                Ok(stats)
            })
            .collect::<io::Result<Vec<_>>>()?
            .into_iter()
            .fold(vec![OrderStats::default(); 2], |mut acc, s| {
                for (a, s) in acc.iter_mut().zip(s) {
                    a.distinct += s.distinct;
                    a.frequent += s.frequent;
                    a.frequent_mass += s.frequent_mass;
                }
                acc
            });
        let tables = tops.into_iter().map(TopK::into_sorted).collect();
        Ok((tables, stats))
    }
}

impl Shard {
    fn spill(&mut self) -> io::Result<()> {
        let mut entries: Vec<Entry> = self.counts.drain().collect();
        entries.sort_unstable_by_key(|e| e.0);
        let mut run = Run::write(self.dir.as_deref(), 0, |w| {
            entries.into_iter().try_for_each(|e| w.push(e))
        })?;
        // Merge FAN_IN runs of one level into a single run of the next level, so a
        // shard holds at most FAN_IN - 1 runs per level.
        while self.runs.iter().rev().take_while(|r| r.level == run.level).count() == FAN_IN - 1 {
            let mut group = self.runs.split_off(self.runs.len() + 1 - FAN_IN);
            group.push(run);
            let level = group[0].level + 1;
            run = Run::write(self.dir.as_deref(), level, |w| {
                merge(group.iter().map(Run::open).collect::<io::Result<_>>()?, |e| w.push(e))
            })?;
        }
        self.runs.push(run);
        Ok(())
    }

    fn finish(mut self, emit: impl FnMut(Entry)) -> io::Result<()> {
        // Bound the number of files open at once.
        while self.runs.len() >= FAN_IN {
            let group: Vec<Run> = self.runs.drain(..FAN_IN).collect();
            let run = Run::write(self.dir.as_deref(), usize::MAX, |w| {
                merge(group.iter().map(Run::open).collect::<io::Result<_>>()?, |e| w.push(e))
            })?;
            self.runs.push(run);
        }
        let mut memory: Vec<Entry> = self.counts.drain().collect();
        memory.sort_unstable_by_key(|e| e.0);
        let mut sources: Vec<Source> = self.runs.iter().map(Run::open).collect::<io::Result<_>>()?;
        sources.push(Source::Memory(memory.into_iter()));
        let mut emit = emit;
        merge(sources, |e| {
            emit(e);
            Ok(())
        })
    }
}

/// Keeps the `k` best entries; `floor` lets callers skip hopeless ones without locking.
struct TopK {
    k: usize,
    heap: Mutex<BinaryHeap<Reverse<(u64, Reverse<Key>)>>>,
    floor: AtomicU64,
}

impl TopK {
    fn new(k: usize) -> Self {
        Self { k, heap: Mutex::default(), floor: AtomicU64::new(0) }
    }

    fn floor(&self) -> u64 {
        self.floor.load(Ordering::Relaxed)
    }

    fn offer(&self, entries: &mut Vec<Entry>) {
        if self.k == 0 {
            entries.clear();
            return;
        }
        let mut heap = self.heap.lock().unwrap();
        for (key, count) in entries.drain(..) {
            let item = Reverse((count, Reverse(key)));
            if heap.len() < self.k {
                heap.push(item);
            } else if let Some(mut worst) = heap.peek_mut() {
                if item < *worst {
                    *worst = item;
                }
            }
        }
        if heap.len() == self.k {
            self.floor.store(heap.peek().unwrap().0 .0, Ordering::Relaxed);
        }
    }

    fn into_sorted(self) -> Vec<Entry> {
        self.heap
            .into_inner()
            .unwrap()
            .into_sorted_vec()
            .into_iter()
            .map(|Reverse((n, Reverse(k)))| (k, n))
            .collect()
    }
}

/// Writes a sorted run compactly: each key as the difference to the previous one
/// (LEB128 varints), then the count. Typical entries take 4-7 bytes instead of 20.
struct RunWriter {
    w: BufWriter<File>,
    prev: Key,
}

fn put(w: &mut impl Write, mut v: u64) -> io::Result<()> {
    let mut buf = [0u8; 10];
    let mut n = 0;
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        buf[n] = byte | if v > 0 { 0x80 } else { 0 };
        n += 1;
        if v == 0 {
            return w.write_all(&buf[..n]);
        }
    }
}

fn get(r: &mut impl BufRead) -> io::Result<Option<u64>> {
    let (mut v, mut shift) = (0u64, 0);
    loop {
        let byte = match r.fill_buf()?.first() {
            Some(&b) => b,
            None if shift == 0 => return Ok(None),
            None => return Err(io::ErrorKind::UnexpectedEof.into()),
        };
        r.consume(1);
        v |= ((byte & 0x7F) as u64) << shift;
        if byte & 0x80 == 0 {
            return Ok(Some(v));
        }
        shift += 7;
    }
}

/// PAD (u32::MAX) maps to 0 so the bigram marker costs one byte.
fn raw(t: u32) -> u64 {
    t.wrapping_add(1) as u64
}

impl RunWriter {
    fn push(&mut self, (key, count): Entry) -> io::Result<()> {
        let p = self.prev;
        let w = &mut self.w;
        put(w, (key[0] - p[0]) as u64)?;
        if key[0] != p[0] {
            put(w, key[1] as u64)?;
            put(w, raw(key[2]))?;
        } else {
            put(w, (key[1] - p[1]) as u64)?;
            if key[1] != p[1] {
                put(w, raw(key[2]))?;
            } else {
                put(w, (key[2] - p[2]) as u64)?;
            }
        }
        self.prev = key;
        put(w, count)
    }
}

struct RunReader {
    r: BufReader<File>,
    prev: Key,
}

impl RunReader {
    fn next(&mut self) -> io::Result<Option<Entry>> {
        let Some(d0) = get(&mut self.r)? else { return Ok(None) };
        let mut field = || get(&mut self.r)?.ok_or(io::Error::from(io::ErrorKind::UnexpectedEof));
        let p = self.prev;
        let key = if d0 != 0 {
            [p[0] + d0 as u32, field()? as u32, (field()? as u32).wrapping_sub(1)]
        } else {
            let d1 = field()? as u32;
            if d1 != 0 {
                [p[0], p[1] + d1, (field()? as u32).wrapping_sub(1)]
            } else {
                [p[0], p[1], p[2] + field()? as u32]
            }
        };
        let count = field()?;
        self.prev = key;
        Ok(Some((key, count)))
    }
}

impl Run {
    fn write(
        dir: Option<&Path>,
        level: usize,
        emit: impl FnOnce(&mut RunWriter) -> io::Result<()>,
    ) -> io::Result<Self> {
        let file = match dir {
            Some(dir) => tempfile::NamedTempFile::new_in(dir)?,
            None => tempfile::NamedTempFile::new()?,
        };
        let (file, path) = file.into_parts();
        let mut writer = RunWriter { w: BufWriter::with_capacity(1 << 20, file), prev: [0; 3] };
        emit(&mut writer)?;
        writer.w.into_inner().map_err(|e| e.into_error())?;
        Ok(Self { level, path })
    }

    fn open(&self) -> io::Result<Source> {
        let r = BufReader::with_capacity(1 << 20, File::open(&self.path)?);
        Ok(Source::File(RunReader { r, prev: [0; 3] }))
    }
}

enum Source {
    File(RunReader),
    Memory(std::vec::IntoIter<Entry>),
}

impl Source {
    fn next(&mut self) -> io::Result<Option<Entry>> {
        match self {
            Source::Memory(it) => Ok(it.next()),
            Source::File(reader) => reader.next(),
        }
    }
}

/// K-way merge of sorted sources, summing the counts of equal keys.
fn merge(mut sources: Vec<Source>, mut emit: impl FnMut(Entry) -> io::Result<()>) -> io::Result<()> {
    let mut heap = BinaryHeap::with_capacity(sources.len());
    for (i, source) in sources.iter_mut().enumerate() {
        if let Some(entry) = source.next()? {
            heap.push(Reverse((entry, i)));
        }
    }
    let mut pending: Option<Entry> = None;
    while let Some(Reverse(((key, count), i))) = heap.pop() {
        match &mut pending {
            Some((prev, total)) if *prev == key => *total += count,
            _ => {
                if let Some(entry) = pending.replace((key, count)) {
                    emit(entry)?;
                }
            }
        }
        if let Some(entry) = sources[i].next()? {
            heap.push(Reverse((entry, i)));
        }
    }
    if let Some(entry) = pending {
        emit(entry)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn count(windows: &[Key], memory: usize, shards: usize, k: usize, min: u64) -> Vec<Vec<Entry>> {
        let mut counter = Counter::new(memory, shards, None);
        // Feed in several batches from several "threads".
        for batch in windows.chunks(5) {
            let locals: Vec<Local> = batch
                .chunks(2)
                .map(|part| {
                    let mut l = Local::new(shards);
                    part.iter().for_each(|&w| l.add(w));
                    l
                })
                .collect();
            counter.absorb(&locals).unwrap();
        }
        counter.finish(k, min).unwrap().0
    }

    #[test]
    fn exact_top_k_in_memory_and_across_compacted_runs() {
        let mut windows = Vec::new();
        for i in 0..40u32 {
            windows.push([7, 7, PAD]);
            windows.push([1, 2, 3]);
            if i % 2 == 0 {
                windows.push([7, 0, PAD]);
            }
            windows.push([100 + i, 5, PAD]); // singletons, forcing many spills
        }
        let expected = vec![
            vec![([7, 7, PAD], 40), ([7, 0, PAD], 20)],
            vec![([1, 2, 3], 40)],
        ];
        for (memory, shards) in [(1, 1), (BYTES_PER_KEY * 3, 2), (BYTES_PER_KEY * 7, 3), (1 << 20, 4)] {
            assert_eq!(count(&windows, memory, shards, 2, 2), expected, "{memory} {shards}");
        }
    }

    #[test]
    fn ties_break_by_key_and_min_count_applies() {
        let windows = [[3, 1, PAD], [2, 9, PAD], [3, 1, PAD], [2, 9, PAD], [5, 5, PAD]];
        let got = count(&windows, 1 << 20, 2, 1, 1);
        assert_eq!(got[0], vec![([2, 9, PAD], 2)]);
        assert_eq!(count(&windows, 1 << 20, 2, 10, 3)[0], vec![]);
    }

    #[test]
    fn run_encoding_round_trips() {
        let mut entries = vec![
            ([0, 0, 0], 1),
            ([0, 0, 5], u64::MAX),
            ([0, 0, PAD], 3),
            ([0, 7, PAD], 1),
            ([1, 0, 0], 2),
            ([1, 0, PAD], 1),
            ([PAD - 1, PAD - 1, PAD - 1], 9),
            ([PAD - 1, PAD - 1, PAD], 1 << 40),
        ];
        entries.sort();
        let run = Run::write(None, 0, |w| entries.iter().try_for_each(|&e| w.push(e))).unwrap();
        let mut source = run.open().unwrap();
        let mut back = Vec::new();
        while let Some(e) = source.next().unwrap() {
            back.push(e);
        }
        assert_eq!(back, entries);
    }
}
