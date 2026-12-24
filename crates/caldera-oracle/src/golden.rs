use crate::OracleError;
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, BufWriter, Cursor, Read, Write};
use std::path::Path;

pub const GOLDEN_MAGIC: [u8; 8] = *b"CLDGOLD\0";
pub const GOLDEN_VERSION: u32 = 1;

const LAYER_FLAG_ROUTER_LOGITS: u8 = 1 << 0;
const LAYER_FLAG_TOPK_IDS: u8 = 1 << 1;
const MAX_ELEMENTS: usize = 256 * 1024 * 1024;
const MAX_MODEL_ID_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerTrace {
    pub layer_idx: u32,
    pub hidden_state: Vec<f32>,
    pub router_logits: Option<Vec<f32>>,
    pub topk_ids: Option<Vec<u32>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GoldenTrace {
    pub model_id: String,
    pub prompt_tokens: Vec<u32>,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub layers: Vec<LayerTrace>,
    pub final_logits: Vec<f32>,
}

struct Fnv64(u64);

impl Fnv64 {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn finish(self) -> u64 {
        self.0
    }
}

struct HashWriter<W> {
    inner: W,
    hasher: Fnv64,
}

impl<W: Write> HashWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            hasher: Fnv64::new(),
        }
    }

    fn write_bytes(&mut self, bytes: &[u8]) -> Result<(), OracleError> {
        self.hasher.update(bytes);
        self.inner.write_all(bytes)?;
        Ok(())
    }

    fn write_u8(&mut self, v: u8) -> Result<(), OracleError> {
        self.write_bytes(&[v])
    }

    fn write_u32(&mut self, v: u32) -> Result<(), OracleError> {
        self.write_bytes(&v.to_le_bytes())
    }

    fn write_u32_slice(&mut self, vals: &[u32]) -> Result<(), OracleError> {
        let len = u32::try_from(vals.len())
            .map_err(|_| OracleError::InvalidTrace("u32 slice exceeds u32::MAX".to_string()))?;
        self.write_u32(len)?;
        let mut buf = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        self.write_bytes(&buf)
    }

    fn write_f32_slice(&mut self, vals: &[f32]) -> Result<(), OracleError> {
        let len = u32::try_from(vals.len())
            .map_err(|_| OracleError::InvalidTrace("f32 slice exceeds u32::MAX".to_string()))?;
        self.write_u32(len)?;
        let mut buf = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            buf.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        self.write_bytes(&buf)
    }

    fn finish(mut self) -> Result<(), OracleError> {
        let sum = self.hasher.finish();
        self.inner.write_all(&sum.to_le_bytes())?;
        self.inner.flush()?;
        Ok(())
    }
}

struct HashReader<R> {
    inner: R,
    hasher: Fnv64,
}

impl<R: Read> HashReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            hasher: Fnv64::new(),
        }
    }

    fn read_exact_hashed(&mut self, buf: &mut [u8]) -> Result<(), OracleError> {
        self.inner.read_exact(buf)?;
        self.hasher.update(buf);
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8, OracleError> {
        let mut b = [0u8; 1];
        self.read_exact_hashed(&mut b)?;
        Ok(b[0])
    }

    fn read_u32(&mut self) -> Result<u32, OracleError> {
        let mut b = [0u8; 4];
        self.read_exact_hashed(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_u32_vec(&mut self) -> Result<Vec<u32>, OracleError> {
        let len = self.read_u32()? as usize;
        if len > MAX_ELEMENTS {
            return Err(OracleError::InvalidTrace(format!(
                "u32 array length {len} exceeds limit"
            )));
        }
        let mut raw = vec![0u8; len * 4];
        self.read_exact_hashed(&mut raw)?;
        let mut out = Vec::with_capacity(len);
        for &chunk in raw.as_chunks::<4>().0 {
            out.push(u32::from_le_bytes(chunk));
        }
        Ok(out)
    }

    fn read_f32_vec(&mut self) -> Result<Vec<f32>, OracleError> {
        let len = self.read_u32()? as usize;
        if len > MAX_ELEMENTS {
            return Err(OracleError::InvalidTrace(format!(
                "f32 array length {len} exceeds limit"
            )));
        }
        let mut raw = vec![0u8; len * 4];
        self.read_exact_hashed(&mut raw)?;
        let mut out = Vec::with_capacity(len);
        for &chunk in raw.as_chunks::<4>().0 {
            out.push(f32::from_bits(u32::from_le_bytes(chunk)));
        }
        Ok(out)
    }

    fn verify_checksum_and_eof(mut self) -> Result<(), OracleError> {
        let expected = self.hasher.finish();
        let mut buf = [0u8; 8];
        self.inner.read_exact(&mut buf)?;
        let stored = u64::from_le_bytes(buf);
        if stored != expected {
            return Err(OracleError::ChecksumMismatch { expected, stored });
        }
        let mut extra = [0u8; 1];
        if self.inner.read(&mut extra)? != 0 {
            return Err(OracleError::InvalidTrace(
                "unexpected trailing bytes after checksum".to_string(),
            ));
        }
        Ok(())
    }
}

impl GoldenTrace {
    pub fn write_to<W: Write>(&self, writer: W) -> Result<(), OracleError> {
        let mut w = HashWriter::new(writer);
        w.write_bytes(&GOLDEN_MAGIC)?;
        w.write_u32(GOLDEN_VERSION)?;
        w.write_u32(0)?;
        let id_bytes = self.model_id.as_bytes();
        let id_len = u32::try_from(id_bytes.len())
            .map_err(|_| OracleError::InvalidTrace("model_id too large".to_string()))?;
        w.write_u32(id_len)?;
        w.write_bytes(id_bytes)?;
        w.write_u32_slice(&self.prompt_tokens)?;
        w.write_u32(self.hidden_size)?;
        w.write_u32(self.vocab_size)?;
        let num_layers = u32::try_from(self.layers.len())
            .map_err(|_| OracleError::InvalidTrace("too many layers".to_string()))?;
        w.write_u32(num_layers)?;
        for layer in &self.layers {
            w.write_u32(layer.layer_idx)?;
            let mut flags = 0u8;
            if layer.router_logits.is_some() {
                flags |= LAYER_FLAG_ROUTER_LOGITS;
            }
            if layer.topk_ids.is_some() {
                flags |= LAYER_FLAG_TOPK_IDS;
            }
            w.write_u8(flags)?;
            w.write_f32_slice(&layer.hidden_state)?;
            if let Some(ref rl) = layer.router_logits {
                w.write_f32_slice(rl)?;
            }
            if let Some(ref tk) = layer.topk_ids {
                w.write_u32_slice(tk)?;
            }
        }
        w.write_f32_slice(&self.final_logits)?;
        w.finish()
    }

    pub fn read_from<R: Read>(reader: R) -> Result<Self, OracleError> {
        let mut r = HashReader::new(reader);
        let mut magic = [0u8; 8];
        r.read_exact_hashed(&mut magic)?;
        if magic != GOLDEN_MAGIC {
            return Err(OracleError::InvalidTrace(
                "invalid golden magic".to_string(),
            ));
        }
        let version = r.read_u32()?;
        if version != GOLDEN_VERSION {
            return Err(OracleError::UnsupportedVersion(version));
        }
        let flags = r.read_u32()?;
        if flags != 0 {
            return Err(OracleError::InvalidTrace(format!(
                "unsupported header flags {flags}"
            )));
        }
        let id_len = r.read_u32()? as usize;
        if id_len > MAX_MODEL_ID_BYTES {
            return Err(OracleError::InvalidTrace(format!(
                "model_id length {id_len} exceeds limit"
            )));
        }
        let mut id_buf = vec![0u8; id_len];
        r.read_exact_hashed(&mut id_buf)?;
        let model_id = String::from_utf8(id_buf)
            .map_err(|_| OracleError::InvalidTrace("model_id is not valid utf-8".to_string()))?;
        let prompt_tokens = r.read_u32_vec()?;
        let hidden_size = r.read_u32()?;
        let vocab_size = r.read_u32()?;
        let num_layers = r.read_u32()? as usize;
        if num_layers > 65_536 {
            return Err(OracleError::InvalidTrace(format!(
                "layer count {num_layers} exceeds limit"
            )));
        }
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let layer_idx = r.read_u32()?;
            let layer_flags = r.read_u8()?;
            if (layer_flags & !(LAYER_FLAG_ROUTER_LOGITS | LAYER_FLAG_TOPK_IDS)) != 0 {
                return Err(OracleError::InvalidTrace(format!(
                    "unsupported layer flags {layer_flags}"
                )));
            }
            let hidden_state = r.read_f32_vec()?;
            let router_logits = if (layer_flags & LAYER_FLAG_ROUTER_LOGITS) != 0 {
                Some(r.read_f32_vec()?)
            } else {
                None
            };
            let topk_ids = if (layer_flags & LAYER_FLAG_TOPK_IDS) != 0 {
                Some(r.read_u32_vec()?)
            } else {
                None
            };
            layers.push(LayerTrace {
                layer_idx,
                hidden_state,
                router_logits,
                topk_ids,
            });
        }
        let final_logits = r.read_f32_vec()?;
        r.verify_checksum_and_eof()?;
        Ok(Self {
            model_id,
            prompt_tokens,
            hidden_size,
            vocab_size,
            layers,
            final_logits,
        })
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), OracleError> {
        let f = File::create(path.as_ref())?;
        self.write_to(BufWriter::new(f))
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, OracleError> {
        let f = File::open(path.as_ref())?;
        Self::read_from(BufReader::new(f))
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, OracleError> {
        let mut buf = Vec::new();
        self.write_to(&mut buf)?;
        Ok(buf)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, OracleError> {
        Self::read_from(Cursor::new(bytes))
    }
}
