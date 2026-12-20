//! A paged KV cache with automatic prefix caching: the two memory ideas behind vLLM.
//!
//! Part I gave each request one contiguous KV buffer sized for the whole context. With many users
//! that wastes most of the memory: a 50-token chat reserves room for 4,096. Instead, like an
//! operating system's virtual memory, we cut the cache into fixed-size **blocks** (pages) of 16
//! positions and give each sequence a **block table** mapping its positions to physical blocks.
//!
//! Full blocks are immutable, so they can be *shared*: if two requests start with the same 400 tokens
//! (a system prompt, or the same conversation one turn later), they can point at the same 25 blocks.
//! Each full block is identified by a hash of its tokens *and everything before it* (a hash chain),
//! so equal hashes mean equal KV contents.

use std::collections::{HashMap, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};

use crate::model::Config;

/// Positions per block. Small blocks waste less memory at the end of each sequence; big blocks mean
/// smaller block tables and fewer hash lookups. vLLM's default is 16 too.
pub const BLOCK: usize = 16;

// ANCHOR: paged_kv
pub struct PagedKv {
    pub n_blocks: usize,
    n_layers: usize,
    k_dim: usize,
    v_dim: usize,
    /// Layout: [block][layer][position in block][k_dim] (v: [v_dim]). One block holds all layers of 16 positions.
    k: Vec<f32>,
    v: Vec<f32>,
    /// How many sequences currently use each block.
    refs: Vec<u32>,
    /// The prefix hash of a full block that is registered in `cached`.
    hash_of: Vec<Option<u64>>,
    /// Blocks holding nothing useful.
    free: Vec<u32>,
    /// Full-block hash -> block holding those K/V values.
    cached: HashMap<u64, u32>,
    /// Unused (refs == 0) but still-cached blocks, oldest first: reused on a prefix hit, evicted when
    /// we run out of free blocks. A simple LRU.
    evictable: VecDeque<u32>,
}
// ANCHOR_END: paged_kv

/// Hash of a block's tokens chained onto the hash of everything before it.
pub fn chain_hash(prev: u64, tokens: &[u32]) -> u64 {
    let mut h = DefaultHasher::new();
    (prev, tokens).hash(&mut h);
    h.finish()
}

impl PagedKv {
    #[cfg(test)]
    pub fn new(n_blocks: usize, n_layers: usize, kv_dim: usize) -> PagedKv {
        Self::with_dims(n_blocks, n_layers, kv_dim, kv_dim)
    }

    pub fn for_model(n_blocks: usize, c: &Config) -> PagedKv {
        Self::with_dims(n_blocks, c.n_layers, c.kv_k_dim, c.kv_v_dim)
    }

    fn with_dims(n_blocks: usize, n_layers: usize, k_dim: usize, v_dim: usize) -> PagedKv {
        let len = n_blocks * n_layers * BLOCK;
        PagedKv {
            n_blocks,
            n_layers,
            k_dim,
            v_dim,
            k: vec![0.0; len * k_dim],
            v: vec![0.0; len * v_dim],
            refs: vec![0; n_blocks],
            hash_of: vec![None; n_blocks],
            free: (0..n_blocks as u32).rev().collect(),
            cached: HashMap::new(),
            evictable: VecDeque::new(),
        }
    }

    pub fn bytes(&self) -> usize {
        (self.k.len() + self.v.len()) * 4
    }

    #[inline]
    fn offset(&self, block: u32, layer: usize, slot: usize) -> usize {
        (block as usize * self.n_layers + layer) * BLOCK + slot
    }

    // ANCHOR: lookup
    /// K and V of one position: physical block `block`, slot `slot` (= position % BLOCK).
    #[inline]
    pub fn k(&self, layer: usize, block: u32, slot: usize) -> &[f32] {
        let o = self.offset(block, layer, slot) * self.k_dim;
        &self.k[o..o + self.k_dim]
    }
    #[inline]
    pub fn v(&self, layer: usize, block: u32, slot: usize) -> &[f32] {
        let o = self.offset(block, layer, slot) * self.v_dim;
        &self.v[o..o + self.v_dim]
    }
    // ANCHOR_END: lookup

    pub fn write(&mut self, layer: usize, block: u32, slot: usize, k: &[f32], v: &[f32]) {
        debug_assert!(self.hash_of[block as usize].is_none(), "writing into a shared (hashed) block");
        let o = self.offset(block, layer, slot);
        self.k[o * self.k_dim..(o + 1) * self.k_dim].copy_from_slice(k);
        self.v[o * self.v_dim..(o + 1) * self.v_dim].copy_from_slice(v);
    }

    /// Blocks that `alloc` could hand out right now.
    pub fn available(&self) -> usize {
        self.free.len() + self.evictable.len()
    }

    // ANCHOR: prefix
    /// Longest run of cached full blocks matching the start of `tokens`: (blocks, their hashes).
    /// Doesn't take references yet; call `acquire` once you've decided to admit the request.
    pub fn match_prefix(&self, tokens: &[u32]) -> (Vec<u32>, Vec<u64>) {
        let (mut blocks, mut hashes, mut prev) = (Vec::new(), Vec::new(), 0u64);
        for chunk in tokens.chunks_exact(BLOCK) {
            let h = chain_hash(prev, chunk);
            match self.cached.get(&h) {
                Some(&b) => {
                    blocks.push(b);
                    hashes.push(h);
                    prev = h;
                }
                None => break,
            }
        }
        (blocks, hashes)
    }

    /// Start using already-cached blocks (from `match_prefix`).
    pub fn acquire(&mut self, blocks: &[u32]) {
        for &b in blocks {
            if self.refs[b as usize] == 0 {
                self.evictable.retain(|&e| e != b); // O(n), but prefix hits are rare next to tokens
            }
            self.refs[b as usize] += 1;
        }
    }
    // ANCHOR_END: prefix

    // ANCHOR: alloc
    /// A fresh block for exclusive use: a free one if any, otherwise evict the least recently used
    /// cached block (its contents are only a cache, so dropping it is always safe).
    pub fn alloc(&mut self) -> Option<u32> {
        let b = match self.free.pop() {
            Some(b) => b,
            None => {
                let b = self.evictable.pop_front()?;
                if let Some(h) = self.hash_of[b as usize].take() {
                    self.cached.remove(&h);
                }
                b
            }
        };
        self.refs[b as usize] = 1;
        Some(b)
    }

    /// A sequence is done with these blocks. Hashed (full, registered) blocks stay cached for the
    /// next request with the same prefix; the rest are free immediately.
    pub fn release(&mut self, blocks: &[u32]) {
        for &b in blocks {
            let r = &mut self.refs[b as usize];
            *r -= 1;
            if *r == 0 {
                if self.hash_of[b as usize].is_some() {
                    self.evictable.push_back(b);
                } else {
                    self.free.push(b);
                }
            }
        }
    }
    // ANCHOR_END: alloc

    /// A block just became full: make it findable by its prefix hash. If another block already holds
    /// the same prefix (two requests computed it at the same time), keep that one and leave ours private.
    pub fn register(&mut self, block: u32, hash: u64) {
        if let std::collections::hash_map::Entry::Vacant(e) = self.cached.entry(hash) {
            e.insert(block);
            self.hash_of[block as usize] = Some(hash);
        }
    }

    /// How many of `blocks` are currently evictable (counted in `available()` but about to be
    /// acquired, so they can't also be allocated).
    pub fn evictable_among(&self, blocks: &[u32]) -> usize {
        blocks.iter().filter(|&&b| self.refs[b as usize] == 0).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alloc_release_and_prefix_reuse() {
        let mut kv = PagedKv::new(4, 1, 2);
        let toks: Vec<u32> = (0..40).collect(); // 2 full blocks + 8 tokens
        let mine: Vec<u32> = (0..3).map(|_| kv.alloc().unwrap()).collect();
        assert_eq!(kv.available(), 1);
        // Register the two full blocks, as the scheduler does once they're computed.
        let h0 = chain_hash(0, &toks[..16]);
        let h1 = chain_hash(h0, &toks[16..32]);
        kv.register(mine[0], h0);
        kv.register(mine[1], h1);
        kv.release(&mine);
        assert_eq!(kv.available(), 4); // 1 free + 1 released-unhashed + 2 cached-evictable

        // Same prefix, different tail: both full blocks are found again.
        let mut other = toks[..32].to_vec();
        other.extend([999; 5]);
        let (blocks, hashes) = kv.match_prefix(&other);
        assert_eq!(blocks, vec![mine[0], mine[1]]);
        assert_eq!(hashes, vec![h0, h1]);
        assert_eq!(kv.evictable_among(&blocks), 2);
        kv.acquire(&blocks);
        assert_eq!(kv.available(), 2);

        // A different first block changes every later hash: no false sharing.
        let mut diff = toks.clone();
        diff[0] = 7;
        assert!(kv.match_prefix(&diff).0.is_empty());

        // Running out of free blocks evicts cached-but-unused ones, oldest first.
        kv.release(&blocks);
        let all: Vec<u32> = (0..4).map(|_| kv.alloc().unwrap()).collect();
        assert_eq!(all.len(), 4);
        assert!(kv.alloc().is_none());
        assert!(kv.match_prefix(&toks).0.is_empty(), "evicted blocks must leave the cache");
    }
}
