//! Hash parameters of Hugging Face `Qwen4MoeTextNGramEmbedding` (Qwen4 / Qwen-Flash-Next).
//!
//! Mirrors `_splitmix64`, `_build_layer_multipliers` and `_find_nth_prime_after` in
//! `transformers/models/qwen4_moe/modeling_qwen4_moe.py`. For a window ending at token
//! `t0` with predecessors `t1, t2, ...` the model computes
//! `mixed = (t0 * m[0]) ^ (t1 * m[1]) ^ ...` and, for each head `h` of that order, the
//! embedding row `mixed % head_vocab_sizes[h] + head_offsets[h]`.

const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const M1: u64 = 0xBF58_476D_1CE4_E5B9;
const M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10007;

/// Model-level settings shared by all PLE layers.
#[derive(Clone, Debug)]
pub struct Settings {
    pub vocab_size: u64,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: u64,
    pub divisible_by: u64,
    pub seed: i64,
}

/// Buffers of one PLE layer, as registered by the Hugging Face module.
#[derive(Clone, Debug)]
pub struct Layer {
    pub multipliers: Vec<u64>,
    pub head_sizes: Vec<u64>,
    pub head_offsets: Vec<u64>,
    /// `ngram_embedding.num_embeddings`: the head total padded to the divisor.
    pub rows: u64,
}

fn splitmix64(mut v: u64) -> u64 {
    v = v.wrapping_add(GAMMA);
    v = (v ^ (v >> 30)).wrapping_mul(M1);
    v = (v ^ (v >> 27)).wrapping_mul(M2);
    v ^ (v >> 31)
}

fn mul_mod(a: u64, b: u64, m: u64) -> u64 {
    ((a as u128 * b as u128) % m as u128) as u64
}

fn pow_mod(mut b: u64, mut e: u64, m: u64) -> u64 {
    let mut r = 1;
    b %= m;
    while e > 0 {
        if e & 1 == 1 {
            r = mul_mod(r, b, m);
        }
        b = mul_mod(b, b, m);
        e >>= 1;
    }
    r
}

/// Deterministic Miller-Rabin, exact for all u64.
pub fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    for p in [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        if n % p == 0 {
            return n == p;
        }
    }
    let (mut d, mut s) = (n - 1, 0);
    while d % 2 == 0 {
        d /= 2;
        s += 1;
    }
    'witness: for a in [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        let mut x = pow_mod(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..s {
            x = mul_mod(x, x, n);
            if x == n - 1 {
                continue 'witness;
            }
        }
        return false;
    }
    true
}

/// The first `count` primes that are >= `base`.
fn primes_from(base: u64, count: usize) -> Vec<u64> {
    let mut out = Vec::with_capacity(count);
    let mut p = base.saturating_sub(1);
    while out.len() < count {
        p += 1;
        if is_prime(p) {
            out.push(p);
        }
    }
    out
}

impl Settings {
    pub fn heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    pub fn layers(&self, count: usize) -> Vec<Layer> {
        let heads = self.heads();
        let primes = primes_from(self.ngram_vocab_size_base, heads * count);
        primes
            .chunks(heads)
            .enumerate()
            .map(|(index, sizes)| {
                let offsets = sizes
                    .iter()
                    .scan(0, |acc, &s| {
                        let o = *acc;
                        *acc += s;
                        Some(o)
                    })
                    .collect();
                let total: u64 = sizes.iter().sum();
                Layer {
                    multipliers: self.multipliers(index as u64),
                    head_sizes: sizes.to_vec(),
                    head_offsets: offsets,
                    rows: total.div_ceil(self.divisible_by) * self.divisible_by,
                }
            })
            .collect()
    }

    fn multipliers(&self, ple_layer_index: u64) -> Vec<u64> {
        let half_bound = ((i64::MAX as u64) / self.vocab_size.max(1) / 2).max(1);
        let base = (self.seed as u64).wrapping_add(PRIME_1.wrapping_mul(ple_layer_index));
        (0..self.ngram_size as u64)
            .map(|i| 2 * (splitmix64(base.wrapping_add(GAMMA.wrapping_mul(i + 1))) % half_bound) + 1)
            .collect()
    }

    /// Largest `ngram_vocab_size_base` whose layers all fit in `size` rows.
    pub fn base_for_size(mut self, size: u64, layers: usize) -> Option<u64> {
        let heads = self.heads() as u64;
        let mut rows_for = |base: u64| {
            self.ngram_vocab_size_base = base;
            self.layers(layers).iter().map(|l| l.rows).max().unwrap_or(0)
        };
        // Step down from the estimate until all layers fit, then back up to the largest
        // base that still fits.
        let mut base = size / heads;
        loop {
            if base < 2 {
                return None;
            }
            let rows = rows_for(base);
            if rows <= size {
                break;
            }
            base -= (rows - size).div_ceil(heads).max(1).min(base);
        }
        while rows_for(base + 1) <= size {
            base += 1;
        }
        Some(base)
    }
}

impl Layer {
    /// Embedding rows of a window given oldest to newest, one per head of its order.
    pub fn rows_for(&self, window: &[u32], heads_per_ngram: usize, out: &mut Vec<u64>) {
        let n = window.len();
        let mixed = window
            .iter()
            .rev()
            .zip(&self.multipliers)
            .fold(0u64, |acc, (&t, &m)| acc ^ (t as u64).wrapping_mul(m));
        let block = (n - 2) * heads_per_ngram..(n - 1) * heads_per_ngram;
        for h in block {
            out.push(mixed % self.head_sizes[h] + self.head_offsets[h]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primes() {
        assert_eq!(primes_from(32768, 3), [32771, 32779, 32783]);
        assert!(is_prime(1_000_000_007) && !is_prime(1_000_000_007 * 3));
        assert!(is_prime(18_446_744_073_709_551_557));
    }

    fn settings() -> Settings {
        Settings {
            vocab_size: 5514,
            ngram_size: 3,
            heads_per_ngram: 8,
            ngram_vocab_size_base: 32768,
            divisible_by: 128,
            seed: 1234,
        }
    }

    #[test]
    fn layers_follow_global_head_index() {
        let s = settings();
        let layers = s.layers(2);
        assert_eq!(layers[0].head_sizes.len(), 16);
        assert_eq!(layers[1].head_sizes[0], primes_from(32768, 17)[16]);
        assert_eq!(layers[0].head_offsets[1], layers[0].head_sizes[0]);
        assert_eq!(layers[0].rows % 128, 0);
        assert!(layers[0].multipliers.iter().all(|m| m % 2 == 1));
    }

    #[test]
    fn base_fits_size() {
        let s = settings();
        let base = s.clone().base_for_size(1 << 20, 2).unwrap();
        let mut fitted = s.clone();
        fitted.ngram_vocab_size_base = base;
        assert!(fitted.layers(2).iter().all(|l| l.rows <= 1 << 20));
        fitted.ngram_vocab_size_base = base + 1;
        assert!(fitted.layers(2).iter().any(|l| l.rows > 1 << 20));
    }
}
