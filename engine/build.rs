//! Build script. Without `--features vulkan` it does nothing.
//! With it, it compiles the GLSL compute shaders in src/gpu/shaders/ to SPIR-V (the bytecode Vulkan
//! drivers accept) using naga, a pure-Rust shader translator. So no Vulkan SDK / glslc is needed.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    #[cfg(feature = "vulkan")]
    if let Err(e) = shaders::compile_all() {
        panic!("shader compilation failed:\n{e}");
    }
}

#[cfg(feature = "vulkan")]
mod shaders {
    use naga::back::spv;
    use naga::front::glsl;
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    // ANCHOR: shaders
    /// (output name, source file, preprocessor defines). One source can become several shaders:
    /// matmat.comp is compiled once per weight type, rope and attention once per KV-cache type.
    pub const SHADERS: [(&str, &str, &[&str]); 21] = [
        ("add", "add", &[]),
        ("matvec_q8_0", "matvec_q8_0", &[]),
        ("matvec_q4_k", "matvec_q4_k", &[]),
        ("matvec_q6_k", "matvec_q6_k", &[]),
        ("rmsnorm", "rmsnorm", &[]),
        ("rope", "rope", &[]),
        ("attention", "attention", &[]),
        ("silu_mul", "silu_mul", &[]),
        ("gelu_mul", "silu_mul", &["GELU"]),
        // "Making the GPU Win": batched prefill, split attention, f16 KV cache.
        ("rope_batch", "rope_batch", &[]),
        ("rope_batch_f16", "rope_batch", &["KV_F16"]),
        ("attention_split", "attention_split", &[]),
        ("attention_split_f16", "attention_split", &["KV_F16"]),
        ("attn_merge", "attn_merge", &[]),
        ("matmat_q8_0", "matmat", &["Q8_0"]),
        ("matmat_q4_k", "matmat", &["Q4_K"]),
        ("matmat_q6_k", "matmat", &["Q6_K"]),
        // The same with int8 activations and the integer dot product instruction.
        ("quantize", "quantize", &[]),
        ("matmat_int_q8_0", "matmat_int", &["Q8_0"]),
        ("matmat_int_q4_k", "matmat_int", &["Q4_K"]),
        ("matmat_int_q6_k", "matmat_int", &["Q6_K"]),
    ];
    // ANCHOR_END: shaders

    // ANCHOR: compile
    pub fn compile_all() -> Result<(), String> {
        let out_dir = std::env::var("OUT_DIR").map_err(|e| e.to_string())?;
        for (name, file, defines) in SHADERS {
            let path = format!("src/gpu/shaders/{file}.comp");
            println!("cargo:rerun-if-changed={path}");
            let src = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
            // 1. GLSL text -> naga's intermediate representation (a typed syntax tree). Each define
            //    acts like a `#define NAME 1` line at the top of the file.
            let mut opts = glsl::Options::from(naga::ShaderStage::Compute);
            opts.defines.extend(defines.iter().map(|d| (d.to_string(), "1".to_string())));
            let mut module = glsl::Frontend::default()
                .parse(&opts, &src)
                .map_err(|e| e.emit_to_string_with_path(&src, &path))?;
            // 2. Fix barrier() (see workgroup_barriers below), then type-check.
            for ep in &mut module.entry_points {
                workgroup_barriers(&mut ep.function.body);
            }
            for (_, f) in module.functions.iter_mut() {
                workgroup_barriers(&mut f.body);
                if f.name.as_deref() == Some("idot4") {
                    integer_dot(f);
                }
            }
            // IMMEDIATES = push constants (naga's newer name for them).
            let info = Validator::new(ValidationFlags::all(), Capabilities::IMMEDIATES)
                .validate(&module)
                .map_err(|e| e.emit_to_string_with_path(&src, &path))?;
            // 3. IR -> SPIR-V words. Turn off naga's safety padding we don't need in a hot loop:
            //    injected loop counters, divide-by-zero guards, zero-filling shared memory.
            let opts = spv::Options {
                flags: spv::WriterFlags::empty(),
                force_loop_bounding: false,
                emit_int_div_checks: false,
                zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
                ..Default::default()
            };
            let pipe = spv::PipelineOptions { shader_stage: naga::ShaderStage::Compute, entry_point: "main".into() };
            let words = spv::write_vec(&module, &info, &opts, Some(&pipe)).map_err(|e| format!("{path}: {e}"))?;
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(format!("{out_dir}/{name}.spv"), bytes).map_err(|e| e.to_string())?;
        }
        Ok(())
    }
    // ANCHOR_END: compile

    // ANCHOR: barrier_fix
    /// naga 31's GLSL frontend lowers `barrier()` to a barrier with *every* flag set, and its SPIR-V
    /// writer turns the SUB_GROUP flag into a *subgroup*-scoped execution barrier: it would only wait
    /// for the 8-32 invocations of one subgroup, not the whole workgroup, and our shared-memory
    /// reductions would race. In a Vulkan compute shader, GLSL's barrier() means "every invocation
    /// of the workgroup gets here, and their shared-memory writes are visible", so we say exactly that.
    fn workgroup_barriers(block: &mut naga::Block) {
        use naga::Statement as S;
        for st in block.iter_mut() {
            match st {
                S::ControlBarrier(flags) => *flags = naga::Barrier::WORK_GROUP,
                S::Block(b) => workgroup_barriers(b),
                S::If { accept, reject, .. } => {
                    workgroup_barriers(accept);
                    workgroup_barriers(reject);
                }
                S::Loop { body, continuing, .. } => {
                    workgroup_barriers(body);
                    workgroup_barriers(continuing);
                }
                S::Switch { cases, .. } => cases.iter_mut().for_each(|c| workgroup_barriers(&mut c.body)),
                _ => {}
            }
        }
    }
    // ANCHOR_END: barrier_fix

    // ANCHOR: integer_dot
    /// naga can emit the integer dot product instruction, but its GLSL frontend has no function for
    /// it. So the shader declares `int idot4(uint a, uint b)` and we swap the body for
    /// `return dot4I8Packed(a, b)`, written directly in naga's IR.
    fn integer_dot(f: &mut naga::Function) {
        use naga::{Expression as E, Span, Statement as S};
        f.expressions.clear();
        f.local_variables.clear();
        f.named_expressions.clear();
        let arg = f.expressions.append(E::FunctionArgument(0), Span::UNDEFINED);
        let arg1 = Some(f.expressions.append(E::FunctionArgument(1), Span::UNDEFINED));
        let dot = E::Math { fun: naga::MathFunction::Dot4I8Packed, arg, arg1, arg2: None, arg3: None };
        let dot = f.expressions.append(dot, Span::UNDEFINED);
        let emit = S::Emit(naga::Range::new_from_bounds(dot, dot));
        f.body = naga::Block::from_vec(vec![emit, S::Return { value: Some(dot) }]);
    }
    // ANCHOR_END: integer_dot
}
