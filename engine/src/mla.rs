//! Multi-head latent attention (MLA, DeepSeek-V2): cache a small compressed vector per token instead
//! of every head's keys and values. Book: "Attention That Scales".

use crate::kv::{BLOCK, PagedKv};
use crate::model::Config;
use crate::ops::{self, Weight, softmax};

// ANCHOR: mla_weights
/// The extra weights of an MLA layer. `Layer`'s own matrices take on new roles:
///   wq: compressed query -> all heads' queries      wk: x -> the token's latent vector + its RoPE key
///   wv: latent -> every head's key and value (read through `up`; see `attend`)
pub(crate) struct Mla<'a> {
    pub(crate) q_down: Weight<'a>,
    pub(crate) q_norm: Vec<f32>,
    pub(crate) latent_norm: Vec<f32>,
    /// `wv` as f32, [n_heads * (key part + value_dim)][latent]: we need it transposed too, which a
    /// row-quantized matrix can't do.
    pub(crate) up: Vec<f32>,
}
// ANCHOR_END: mla_weights

// ANCHOR: mla_attend
/// One head's attention at position `pos`. `q` = [key part | RoPE part], the latter already rotated.
/// Plain MLA would expand every cached latent into this head's key and value. We move the matrix to
/// the other side instead: q . (U c) = (U^T q) . c, so the query is compressed once and each cached
/// position costs one short dot product. Values work the same way: mix the latents, expand the result.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend(c: &Config, m: &Mla, kv: &PagedKv, l: usize, blocks: &[u32], pos: usize, h: usize, q: &[f32], out: &mut [f32]) {
    let latent = c.kv_k_dim;
    let plain = c.head_dim - c.kv_v_dim; // dimensions of the key without a position
    let per_head = (plain + c.value_dim) * latent;
    let rows = &m.up[h * per_head..][..per_head];
    let (key_rows, value_rows) = rows.split_at(plain * latent);

    let mut cq = vec![0f32; latent];
    for (qi, row) in q[..plain].iter().zip(key_rows.chunks_exact(latent)) {
        cq.iter_mut().zip(row).for_each(|(a, b)| *a += qi * b);
    }
    let at = |p: usize| (blocks[p / BLOCK], p % BLOCK);
    let mut att: Vec<f32> = (0..=pos)
        .map(|p| {
            let (b, slot) = at(p);
            (ops::dot(&cq, kv.k(l, b, slot)) + ops::dot(&q[plain..], kv.v(l, b, slot))) * c.att_scale
        })
        .collect();
    softmax(&mut att);
    let mut mixed = vec![0f32; latent];
    for (p, a) in att.iter().enumerate() {
        let (b, slot) = at(p);
        mixed.iter_mut().zip(kv.k(l, b, slot)).for_each(|(m, v)| *m += a * v);
    }
    out.iter_mut().zip(value_rows.chunks_exact(latent)).for_each(|(o, row)| *o = ops::dot(row, &mixed));
}
// ANCHOR_END: mla_attend
