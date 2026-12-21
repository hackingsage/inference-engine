//! `engine serve --gpu 1`: the GPU reads prompts, the CPU writes answers.
//! Book: "Making the GPU Win", section "Putting it in the server".

use super::forward::{GpuModel, Opts};
use super::Gpu;
use crate::gguf::Result;
use crate::kv::{BLOCK, PagedKv};
use crate::model::Model;
use crate::scheduler::Prefill;

// ANCHOR: gpu_prefill
/// The scheduler's `Prefill` on a `GpuModel`. The GPU has room for one sequence, so `held` remembers
/// which tokens its KV cache currently describes; whatever a request shares with them stays put.
pub struct GpuPrefill<'g, 'a> {
    gm: GpuModel<'g, 'a>,
    held: Vec<u32>,
}

impl<'g, 'a> GpuPrefill<'g, 'a> {
    pub fn new(gpu: &'g Gpu, model: &Model<'a>, ctx: usize) -> Result<Self> {
        // An f32 cache, like the CPU's, so moving it is a plain copy.
        let gm = GpuModel::new(gpu, model, ctx, Opts { kv_f16: false, cpu_reads_kv: true, ..Opts::FAST })?;
        eprintln!("{} reads prompts of up to {} tokens | its KV cache: {:.0} MiB", gpu.name(), gm.ctx, gm.kv_bytes as f64 / (1 << 20) as f64);
        Ok(GpuPrefill { gm, held: Vec::new() })
    }
}

impl Prefill for GpuPrefill<'_, '_> {
    fn ctx(&self) -> usize {
        self.gm.ctx
    }

    fn prefill(&mut self, kv: &mut PagedKv, tokens: &[u32], start: usize, blocks: &[u32]) -> Result<usize> {
        let end = tokens.len().min(start + self.gm.opts.chunk);
        let same = self.held.iter().zip(&tokens[..start]).take_while(|(a, b)| a == b).count();
        self.held.truncate(same); // if anything below fails, we claim only what is certainly there
        // 1. Give the GPU the earlier positions it lacks (a cached prefix, or another sequence's turn).
        for l in 0..self.gm.cfg.n_layers {
            for pos in same..start {
                let (b, slot) = (blocks[pos / BLOCK], pos % BLOCK);
                self.gm.write_kv(l, pos, kv.k(l, b, slot), kv.v(l, b, slot));
            }
        }
        // 2. Run the chunk. 3. Copy its keys and values into the sequence's blocks.
        self.gm.prefill(&tokens[start..end], start)?;
        let dim = self.gm.cfg.n_kv_heads * self.gm.cfg.head_dim;
        let (mut k, mut v) = (vec![0.0; (end - start) * dim], vec![0.0; (end - start) * dim]);
        for l in 0..self.gm.cfg.n_layers {
            self.gm.read_kv(l, start, &mut k, &mut v);
            for (i, (k, v)) in k.chunks(dim).zip(v.chunks(dim)).enumerate() {
                kv.write(l, blocks[(start + i) / BLOCK], (start + i) % BLOCK, k, v);
            }
        }
        self.held.extend_from_slice(&tokens[same..end]);
        Ok(end - start)
    }
}
// ANCHOR_END: gpu_prefill

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::Item;
    use crate::gguf::Gguf;
    use crate::gpu::forward::{argmax, rel_err};

    /// Two sequences take turns on the GPU, so each chunk after the first must upload the other
    /// sequence's history. The CPU then predicts from the GPU's cache and from its own: same token.
    #[test]
    #[ignore]
    fn gpu_prefill_hands_over_to_the_cpu() {
        for file in ["smollm2-360m-instruct-q8_0.gguf", "Llama-3.2-3B-Instruct-Q4_K_M.gguf", "gemma-3-4b-it-Q4_K_M.gguf"] {
            let path = std::path::Path::new("../models").join(file);
            match Gpu::new() {
                Ok(gpu) if path.exists() => hand_over(&gpu, &path),
                _ => eprintln!("skipping: needs a Vulkan device and {}", path.display()),
            }
        }
    }

    fn hand_over(gpu: &Gpu, path: &std::path::Path) {
        let g = Gguf::open(path).unwrap();
        let model = Model::load(&g).unwrap();
        let tok = crate::tokenizer::Tokenizer::from_gguf(&g).unwrap();
        let mut pre = GpuPrefill::new(gpu, &model, 512).unwrap();
        let mut kv = PagedKv::new(128, model.cfg.n_layers, model.cfg.n_kv_heads * model.cfg.head_dim);
        let prompts = ["The capital of France is Paris. ", "One, two, three, four, five. "].map(|s| tok.encode(&s.repeat(30)));
        let blocks = prompts.each_ref().map(|p| [(); 2].map(|_| (0..p.len().div_ceil(BLOCK)).map(|_| kv.alloc().unwrap()).collect::<Vec<_>>()));
        let mut done = [0; 2];
        while (0..2).any(|i| done[i] < prompts[i].len() - 1) {
            for i in 0..2 {
                let p = &prompts[i][..prompts[i].len() - 1];
                if done[i] < p.len() {
                    done[i] += pre.prefill(&mut kv, p, done[i], &blocks[i][0]).unwrap();
                }
            }
        }
        for (p, b) in prompts.iter().zip(&blocks) {
            let n = p.len() - 1;
            assert!(n > 128, "needs more than one chunk");
            let gpu = model.forward_batch(&mut kv, &[Item { tokens: &p[n..], start: n, blocks: &b[0], logits: true, images: &[] }]);
            let cpu = model.forward_batch(&mut kv, &[Item { tokens: p, start: 0, blocks: &b[1], logits: true, images: &[] }]);
            eprintln!("{}: {n} tokens: max rel diff {:.2e}", path.display(), rel_err(&gpu, &cpu));
            assert!(rel_err(&gpu, &cpu) < 5e-2);
            assert_eq!(argmax(&gpu), argmax(&cpu));
        }
    }

    /// Text, picture, text: the GPU reads both texts, the CPU the picture in between. For the second text
    /// the GPU must first be given the picture's K and V. Same prediction as the CPU doing everything.
    #[test]
    #[ignore]
    fn gpu_carries_on_after_a_picture() {
        let dir = std::path::Path::new("../models");
        let (text, eyes) = (dir.join("SmolVLM2-2.2B-Instruct-Q4_K_M.gguf"), dir.join("mmproj-SmolVLM2-2.2B-Instruct-Q8_0.gguf"));
        let gpu = match Gpu::new() {
            Ok(g) if text.exists() && eyes.exists() => g,
            _ => return eprintln!("skipping: needs a Vulkan device and SmolVLM2 2.2B"),
        };
        let (g, e) = (Gguf::open(&text).unwrap(), Gguf::open(&eyes).unwrap());
        let model = Model::load(&g).unwrap();
        let tok = crate::tokenizer::Tokenizer::from_gguf(&g).unwrap();
        let v = crate::vision::Vision::load(&e).unwrap();
        // Left half red, right half blue.
        let rgb: Vec<u8> = (0..v.size * v.size).flat_map(|i| if i % v.size < v.size / 2 { [220, 30, 30] } else { [30, 30, 220] }).collect();
        let prompt = format!(
            "<|im_start|>User:{}<image>{}Which two colors are in the picture?<end_of_utterance>\nAssistant:",
            "You are looking at a screen with a friend. ".repeat(20),
            "They have been talking about games all evening. ".repeat(20)
        );
        let (ids, images) = crate::vision::splice(&v, &tok, &prompt, &[rgb]).unwrap();
        let (from, to, last) = (images[0].at, images[0].at + v.tokens(), ids.len() - 1);
        assert!(from > 128 && last - to > 128, "both texts need more than one chunk: {from}, {}", last - to);

        let mut pre = GpuPrefill::new(&gpu, &model, 1024).unwrap();
        let mut kv = PagedKv::for_model(2 * ids.len().div_ceil(BLOCK), &model.cfg);
        let [a, b] = [(); 2].map(|_| (0..ids.len().div_ceil(BLOCK)).map(|_| kv.alloc().unwrap()).collect::<Vec<_>>());
        let mut done = 0;
        while done < from {
            done += pre.prefill(&mut kv, &ids[..from], done, &a).unwrap();
        }
        model.forward_batch(&mut kv, &[Item { tokens: &ids[from..to], start: from, blocks: &a, logits: false, images: &images }]);
        done = to;
        while done < last {
            done += pre.prefill(&mut kv, &ids[..last], done, &a).unwrap();
        }
        let mut finish = |blocks: &[u32], start: usize| {
            model.forward_batch(&mut kv, &[Item { tokens: &ids[start..], start, blocks, logits: true, images: &images }])
        };
        let (shared, cpu) = (finish(&a, last), finish(&b, 0));
        eprintln!("{from} + {} + {} tokens: max rel diff {:.2e}, next {:?}", to - from, last - to, rel_err(&shared, &cpu), tok.token_text(argmax(&shared)));
        assert!(rel_err(&shared, &cpu) < 8e-2);
        assert_eq!(argmax(&shared), argmax(&cpu));
    }
}
