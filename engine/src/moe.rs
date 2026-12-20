//! Mixture of experts: a feed-forward layer split into many small ones ("experts"), of which each
//! token uses only a few. Book: "Mixture of Experts".
//!
//! The model gets the capacity of all experts and pays, per token, for the few it runs. Every expert
//! still has to be in memory, because the next token may want any of them.

use crate::model::{Config, Layer};
use crate::ops::{self, Weight, matmul_batch, matmul_batch_fused, softmax};
use crate::quant::QVec;

impl<'a> Weight<'a> {
    /// Expert `e` of a matrix that stacks all experts' rows.
    fn expert(&self, e: usize, n_experts: usize) -> Weight<'a> {
        let rows = self.rows / n_experts;
        let bytes = rows * self.row_bytes;
        Weight { rows, data: &self.data[e * bytes..(e + 1) * bytes], ..*self }
    }
}

// ANCHOR: route
/// Which experts one token uses, and how much each counts: the `k` highest scores, with their softmax
/// probabilities rescaled to sum to 1.
pub(crate) fn route(scores: &mut [f32], k: usize) -> Vec<(usize, f32)> {
    softmax(scores);
    let mut best: Vec<usize> = (0..scores.len()).collect();
    best.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    best.truncate(k);
    let total: f32 = best.iter().map(|&e| scores[e]).sum();
    best.into_iter().map(|e| (e, scores[e] / total)).collect()
}
// ANCHOR_END: route

// ANCHOR: moe_ffn
/// The feed-forward step for `n` tokens: out = sum over a token's experts of weight * expert(x).
/// Tokens are grouped by expert, so each expert's weights are read once for all tokens that chose it.
pub(crate) fn moe_ffn(c: &Config, layer: &Layer, router: &Weight, x: &[f32], out: &mut [f32], n: usize) {
    let mut xq = QVec::default();
    let mut scores = vec![0f32; n * c.n_experts];
    xq.quantize(x);
    matmul_batch(&mut scores, router, x, &xq, n);
    let mut users: Vec<Vec<(usize, f32)>> = vec![Vec::new(); c.n_experts]; // expert -> (token, weight)
    for (t, row) in scores.chunks_exact_mut(c.n_experts).enumerate() {
        for (e, w) in route(row, c.n_experts_used) {
            users[e].push((t, w));
        }
    }

    out.fill(0.0);
    let (mut ex, mut y) = (Vec::new(), Vec::new());
    let (mut gate, mut up) = (Vec::new(), Vec::new());
    for (e, tokens) in users.iter().enumerate().filter(|(_, t)| !t.is_empty()) {
        let m = tokens.len();
        ex.clear();
        tokens.iter().for_each(|&(t, _)| ex.extend_from_slice(&x[t * c.dim..(t + 1) * c.dim]));
        gate.resize(m * c.hidden_dim, 0.0);
        up.resize(m * c.hidden_dim, 0.0);
        y.resize(m * c.dim, 0.0);
        let [w_gate, w_up, w_down] = [&layer.w_gate, &layer.w_up, &layer.w_down].map(|w| w.expert(e, c.n_experts));
        xq.quantize(&ex);
        matmul_batch_fused(&mut [(&mut gate, &w_gate), (&mut up, &w_up)], &ex, &xq, m);
        ops::swiglu(&mut gate, &up);
        xq.quantize(&gate);
        matmul_batch(&mut y, &w_down, &gate, &xq, m);
        for (&(t, w), row) in tokens.iter().zip(y.chunks_exact(c.dim)) {
            out[t * c.dim..(t + 1) * c.dim].iter_mut().zip(row).for_each(|(o, v)| *o += w * v);
        }
    }
}
// ANCHOR_END: moe_ffn

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_keeps_the_best_and_rescales() {
        let mut s = [0.0, 3.0f32.ln(), f32::NEG_INFINITY, 2.0f32.ln()]; // probabilities 1/6, 3/6, 0, 2/6
        let r = route(&mut s, 2);
        assert_eq!([r[0].0, r[1].0], [1, 3]);
        assert!((r[0].1 - 0.6).abs() < 1e-6 && (r[1].1 - 0.4).abs() < 1e-6, "{r:?}");
    }
}
