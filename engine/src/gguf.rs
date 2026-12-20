//! GGUF file parser.
//!
//! GGUF is llama.cpp's model format: a small header of key/value metadata, a table of
//! tensor descriptions, then raw tensor bytes. Spec: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
//!
//! Layout (all little-endian):
//!   magic "GGUF" | version u32 | n_tensors u64 | n_kv u64
//!   n_kv   x (key: string, type: u32, value)
//!   n_tensors x (name: string, n_dims: u32, dims: [u64; n_dims], ggml_type: u32, offset: u64)
//!   padding to `general.alignment` (default 32)
//!   tensor data (each tensor at data_start + offset)
//!
//! The file is memory-mapped: the OS pages weights in lazily and shares them with the page cache,
//! so "loading" a 2 GB model takes milliseconds. The model file is untrusted input, so every
//! length and offset is bounds-checked before use.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// A metadata value. GGUF has 13 value types; we keep them all so `engine info` can print anything.
#[derive(Debug, Clone)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v as u64),
            Value::U16(v) => Some(v as u64),
            Value::U32(v) => Some(v as u64),
            Value::U64(v) => Some(v),
            Value::I8(v) if v >= 0 => Some(v as u64),
            Value::I16(v) if v >= 0 => Some(v as u64),
            Value::I32(v) if v >= 0 => Some(v as u64),
            Value::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Value::F32(v) => Some(v),
            Value::F64(v) => Some(v as f32),
            _ => self.as_u64().map(|v| v as f32),
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        if let Value::Bool(b) = *self { Some(b) } else { None }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Value::Str(s) = self { Some(s) } else { None }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        if let Value::Arr(a) = self { Some(a) } else { None }
    }
}

/// Storage formats this engine can compute with. GGUF defines ~30 (see ggml.h `enum ggml_type`);
/// supporting more (Q4_K, Q6_K...) is a journey exercise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
// ANCHOR: dtype
pub enum DType {
    F32,
    F16,
    BF16,
    /// 32 weights per block: f16 scale `d` + 32 x i8. weight = d * q
    Q8_0,
    /// 32 weights per block: f16 scale `d` + 16 bytes of 4-bit values. weight = d * (q - 8)
    Q4_0,
    Q5_0,
    /// 256-weight super-blocks of 8 sub-blocks, 6-bit scales and mins: ~4.5 bits per weight.
    Q4_K,
    /// 256-weight super-blocks of 16 sub-blocks, 6-bit values: ~6.6 bits per weight.
    Q6_K,
}
// ANCHOR_END: dtype

impl DType {
    pub fn from_ggml(id: u32) -> Result<DType> {
        Ok(match id {
            0 => DType::F32,
            1 => DType::F16,
            2 => DType::Q4_0,
            6 => DType::Q5_0,
            8 => DType::Q8_0,
            12 => DType::Q4_K,
            14 => DType::Q6_K,
            30 => DType::BF16,
            _ => return Err(format!("unsupported tensor type {} ({})", id, ggml_type_name(id)).into()),
        })
    }

    /// (elements per block, bytes per block). Quantized formats store weights in fixed-size blocks.
    pub fn block(self) -> (usize, usize) {
        match self {
            DType::F32 => (1, 4),
            DType::F16 | DType::BF16 => (1, 2),
            DType::Q8_0 => (32, 34),
            DType::Q4_0 => (32, 18),
            DType::Q5_0 => (32, 22),
            DType::Q4_K => (256, 144),
            DType::Q6_K => (256, 210),
        }
    }

    /// Bytes needed to store `n` elements. `n` must be a multiple of the block size.
    pub fn bytes_for(self, n: usize) -> Result<usize> {
        let (per_block, block_bytes) = self.block();
        if n % per_block != 0 {
            return Err(format!("{n} elements is not a multiple of block size {per_block} for {self:?}").into());
        }
        Ok(n / per_block * block_bytes)
    }
}

/// Human-readable names for every ggml type id, so `engine info` can describe files we can't run.
pub fn ggml_type_name(id: u32) -> &'static str {
    const NAMES: [&str; 31] = [
        "F32",
        "F16",
        "Q4_0",
        "Q4_1",
        "Q4_2(removed)",
        "Q4_3(removed)",
        "Q5_0",
        "Q5_1",
        "Q8_0",
        "Q8_1",
        "Q2_K",
        "Q3_K",
        "Q4_K",
        "Q5_K",
        "Q6_K",
        "Q8_K",
        "IQ2_XXS",
        "IQ2_XS",
        "IQ3_XXS",
        "IQ1_S",
        "IQ4_NL",
        "IQ3_S",
        "IQ2_S",
        "IQ4_XS",
        "I8",
        "I16",
        "I32",
        "I64",
        "F64",
        "IQ1_M",
        "BF16",
    ];
    NAMES.get(id as usize).copied().unwrap_or("unknown")
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// GGUF/ggml order: dims[0] is the fastest-varying (the length of one row).
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    /// Absolute byte offset in the file.
    pub offset: usize,
}

pub struct Gguf {
    pub version: u32,
    pub meta: HashMap<String, Value>,
    /// In file order, so `engine info` prints them the way the converter wrote them.
    pub tensors: Vec<TensorInfo>,
    by_name: HashMap<String, usize>,
    pub mmap: Mmap,
}

impl Gguf {
    // ANCHOR: open
    pub fn open(path: &Path) -> Result<Gguf> {
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        // SAFETY: the mapping is read-only. If another process truncates the file while we run, reads
        // can fault (SIGBUS on Linux). That is the accepted trade-off of mmap for model files.
        let mmap = unsafe { Mmap::map(&file)? };
        let mut c = Cursor { buf: &mmap, pos: 0 };

        if c.bytes(4)? != b"GGUF" {
            return Err("not a GGUF file (bad magic)".into());
        }
        let version = c.u32()?;
        if !(2..=3).contains(&version) {
            return Err(format!("unsupported GGUF version {version}").into());
        }
        let n_tensors = c.u64()?;
        let n_kv = c.u64()?;

        let mut meta = HashMap::new();
        for _ in 0..n_kv {
            let key = c.string()?;
            let ty = c.u32()?;
            let val = c.value(ty, 0)?;
            meta.insert(key, val);
        }

        let mut tensors = Vec::new();
        for _ in 0..n_tensors {
            let name = c.string()?;
            let n_dims = c.u32()?;
            if n_dims > 4 {
                return Err(format!("tensor {name}: {n_dims} dims (max 4)").into());
            }
            let dims = (0..n_dims).map(|_| c.u64()).collect::<Result<Vec<_>>>()?;
            let ggml_type = c.u32()?;
            let offset = c.u64()? as usize;
            tensors.push(TensorInfo { name, dims, ggml_type, offset });
        }

        // Tensor data starts at the next multiple of `alignment` after the header.
        let align = meta.get("general.alignment").and_then(Value::as_u64).unwrap_or(32) as usize;
        if align == 0 || !align.is_power_of_two() {
            return Err(format!("bad general.alignment {align}").into());
        }
        let data_start = c.pos.div_ceil(align) * align;
        for t in &mut tensors {
            t.offset = data_start.checked_add(t.offset).ok_or("tensor offset overflow")?;
        }

        let by_name = tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Ok(Gguf { version, meta, tensors, by_name, mmap })
    }
    // ANCHOR_END: open

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name.get(name).map(|&i| &self.tensors[i])
    }

    /// The raw bytes of a tensor, bounds-checked against the file.
    pub fn tensor_bytes(&self, t: &TensorInfo) -> Result<&[u8]> {
        let n: u64 = t.dims.iter().product();
        let size = DType::from_ggml(t.ggml_type)?.bytes_for(n as usize)?;
        let end = t.offset.checked_add(size).ok_or("tensor size overflow")?;
        self.mmap.get(t.offset..end).ok_or_else(|| format!("tensor {} extends past end of file", t.name).into())
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.meta.get(key)
    }

    pub fn get_u64(&self, key: &str) -> Result<u64> {
        self.get(key).and_then(Value::as_u64).ok_or_else(|| format!("missing metadata {key}").into())
    }
}

/// A read position in a byte slice. Every read checks bounds, so a corrupt file is an error, not UB.
// ANCHOR: cursor
struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}
// ANCHOR_END: cursor

// ANCHOR: cursor_impl
impl<'a> Cursor<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.buf.len()).ok_or("unexpected end of file")?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.bytes(N)?.try_into().unwrap())
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    fn string(&mut self) -> Result<String> {
        let len = self.u64()? as usize;
        let bytes = self.bytes(len)?;
        // Lossy: a few real GGUF vocabularies contain invalid UTF-8 tokens; don't refuse the whole file.
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }
    fn value(&mut self, ty: u32, depth: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(self.array::<1>()?[0]),
            1 => Value::I8(self.array::<1>()?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.array()?)),
            3 => Value::I16(i16::from_le_bytes(self.array()?)),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(i32::from_le_bytes(self.array()?)),
            6 => Value::F32(f32::from_le_bytes(self.array()?)),
            7 => Value::Bool(self.array::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                if depth > 2 {
                    return Err("metadata arrays nested too deeply".into());
                }
                let elem_ty = self.u32()?;
                let count = self.u64()? as usize;
                // Every element takes >= 1 byte, so a count larger than the rest of the file is a lie.
                // Checking first stops a malicious file from making us allocate terabytes.
                if count > self.buf.len() - self.pos {
                    return Err("metadata array length exceeds file size".into());
                }
                let mut v = Vec::with_capacity(count);
                for _ in 0..count {
                    v.push(self.value(elem_ty, depth + 1)?);
                }
                Value::Arr(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(i64::from_le_bytes(self.array()?)),
            12 => Value::F64(f64::from_le_bytes(self.array()?)),
            _ => return Err(format!("unknown metadata value type {ty}").into()),
        })
    }
}
// ANCHOR_END: cursor_impl
