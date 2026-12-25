use crate::FormatError;
use caldera_hal::DType;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

const MAX_HEADER_BYTES: u64 = 256 << 20;
const MAX_INDEX_BYTES: u64 = 64 << 20;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorDesc {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub file_offset: u64,
    pub byte_len: u64,
}

#[derive(Debug, Clone)]
pub struct SafetensorsFile {
    pub path: PathBuf,
    pub data_start: u64,
    pub metadata: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, TensorDesc>,
}

#[derive(Deserialize)]
struct RawStEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

fn is_valid_mxfp4_u8_tensor(
    name: &str,
    shape: &[usize],
    metadata: &BTreeMap<String, String>,
) -> bool {
    if shape.is_empty() || shape.contains(&0) {
        return false;
    }
    let last = *shape.last().unwrap();
    if !last.is_multiple_of(17) && !last.is_multiple_of(16) {
        return false;
    }
    let meta_mxfp4 = metadata.iter().any(|(k, v)| {
        (k == "format" || k == "quant_method" || k == "dtype" || k == "caldera_dtype")
            && v.to_ascii_lowercase().contains("mxfp4")
    });
    let lower_name = name.to_ascii_lowercase();
    let name_mxfp4 = lower_name.contains("mxfp4")
        || lower_name.ends_with("_blocks")
        || lower_name.ends_with(".blocks");
    meta_mxfp4 || name_mxfp4
}

fn parse_st_dtype(
    s: &str,
    name: &str,
    shape: &[usize],
    metadata: &BTreeMap<String, String>,
) -> Result<(DType, u64), FormatError> {
    match s {
        "F32" => Ok((DType::F32, 4)),
        "F16" => Ok((DType::F16, 2)),
        "BF16" => Ok((DType::Bf16, 2)),
        "F8_E4M3" => Ok((DType::Fp8E4m3, 1)),
        "U8" if is_valid_mxfp4_u8_tensor(name, shape, metadata) => Ok((DType::MxFp4, 1)),
        other => Err(FormatError::UnsupportedDType(other.to_string())),
    }
}

impl SafetensorsFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        let mut f = File::open(path.as_ref())?;
        let file_len = f.metadata()?.len();
        Self::read_from(&mut f, path.as_ref().to_path_buf(), file_len)
    }

    pub fn read_from(
        mut r: impl Read + Seek,
        path: PathBuf,
        file_len: u64,
    ) -> Result<Self, FormatError> {
        r.seek(SeekFrom::Start(0))?;
        if file_len < 10 {
            return Err(FormatError::Invalid("safetensors file too short".into()));
        }
        let mut len_buf = [0u8; 8];
        r.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf);
        if !(2..=MAX_HEADER_BYTES).contains(&header_len) {
            return Err(FormatError::Invalid(format!(
                "invalid safetensors header length {header_len}"
            )));
        }
        let data_start = 8u64
            .checked_add(header_len)
            .ok_or_else(|| FormatError::Invalid("safetensors header length overflow".into()))?;
        if data_start > file_len {
            return Err(FormatError::Invalid(
                "safetensors header exceeds file size".into(),
            ));
        }
        let mut hdr = vec![0u8; header_len as usize];
        r.read_exact(&mut hdr)?;
        let mut raw_map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&hdr)?;
        let mut metadata = BTreeMap::new();
        if let Some(val) = raw_map.remove("__metadata__")
            && let Some(obj) = val.as_object()
        {
            for (k, v) in obj {
                let s = match v {
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                metadata.insert(k.clone(), s);
            }
        }
        let mut tensors = BTreeMap::new();
        for (name, val) in raw_map {
            let entry: RawStEntry = serde_json::from_value(val)?;
            let (dtype, elem_bytes) = parse_st_dtype(&entry.dtype, &name, &entry.shape, &metadata)?;
            let start = entry.data_offsets[0];
            let end = entry.data_offsets[1];
            if end < start {
                return Err(FormatError::Invalid(format!("bad offsets for {name}")));
            }
            let byte_len = end - start;
            let file_offset = data_start
                .checked_add(start)
                .ok_or_else(|| FormatError::Invalid(format!("offset overflow for {name}")))?;
            let abs_end = data_start
                .checked_add(end)
                .ok_or_else(|| FormatError::Invalid(format!("end offset overflow for {name}")))?;
            if abs_end > file_len {
                return Err(FormatError::Invalid(format!(
                    "tensor {name} exceeds file size"
                )));
            }
            let mut elem_count = 1u64;
            for &d in &entry.shape {
                elem_count = elem_count
                    .checked_mul(d as u64)
                    .ok_or_else(|| FormatError::Invalid(format!("shape overflow for {name}")))?;
            }
            let expected_bytes = elem_count
                .checked_mul(elem_bytes)
                .ok_or_else(|| FormatError::Invalid(format!("byte length overflow for {name}")))?;
            if byte_len != expected_bytes {
                return Err(FormatError::Invalid(format!(
                    "tensor {name} byte_len {byte_len} does not match shape expectation {expected_bytes}"
                )));
            }
            tensors.insert(
                name.clone(),
                TensorDesc {
                    name,
                    dtype,
                    shape: entry.shape,
                    file_offset,
                    byte_len,
                },
            );
        }
        Ok(Self {
            path,
            data_start,
            metadata,
            tensors,
        })
    }

    pub fn get(&self, name: &str) -> Option<&TensorDesc> {
        self.tensors.get(name)
    }

    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, FormatError> {
        let desc = self
            .tensors
            .get(name)
            .ok_or_else(|| FormatError::Invalid(format!("tensor not found: {name}")))?;
        let len = usize::try_from(desc.byte_len)
            .map_err(|_| FormatError::Invalid(format!("tensor {name} too large to buffer")))?;
        let mut f = File::open(&self.path)?;
        f.seek(SeekFrom::Start(desc.file_offset))?;
        let mut out = vec![0u8; len];
        f.read_exact(&mut out)?;
        Ok(out)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SafetensorsIndex {
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,
    pub weight_map: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardTensorRef {
    pub shard_index: usize,
    pub shard_path: PathBuf,
    pub desc: TensorDesc,
}

#[derive(Debug, Clone)]
pub struct SafetensorsModel {
    pub root_dir: PathBuf,
    pub shards: Vec<SafetensorsFile>,
    pub tensors: BTreeMap<String, ShardTensorRef>,
    pub index_metadata: BTreeMap<String, serde_json::Value>,
}

fn validate_shard_rel_path(rel: &str) -> Result<&Path, FormatError> {
    let p = Path::new(rel);
    if p.is_absolute() {
        return Err(FormatError::Invalid(format!(
            "shard path must be relative: {rel}"
        )));
    }
    let mut has_normal = false;
    for comp in p.components() {
        match comp {
            Component::Normal(_) => has_normal = true,
            Component::CurDir => {}
            _ => {
                return Err(FormatError::Invalid(format!(
                    "unsafe shard path traversal: {rel}"
                )));
            }
        }
    }
    if !has_normal {
        return Err(FormatError::Invalid(format!("empty shard path: {rel}")));
    }
    Ok(p)
}

impl SafetensorsModel {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        let path = path.as_ref();
        let meta = fs::metadata(path)?;
        if meta.is_dir() {
            let index_path = path.join("model.safetensors.index.json");
            if index_path.is_file() {
                return Self::open_index(&index_path);
            }
            let single = path.join("model.safetensors");
            if single.is_file() {
                return Self::open_single(&single);
            }
            let mut candidates = Vec::new();
            for entry in fs::read_dir(path)? {
                let entry = entry?;
                let p = entry.path();
                if p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                    candidates.push(p);
                }
            }
            candidates.sort();
            match candidates.len() {
                0 => Err(FormatError::Invalid(format!(
                    "no safetensors files found in {}",
                    path.display()
                ))),
                1 => Self::open_single(&candidates[0]),
                n => Err(FormatError::Invalid(format!(
                    "found {n} safetensors shards in {} without model.safetensors.index.json",
                    path.display()
                ))),
            }
        } else {
            let is_index = path
                .file_name()
                .and_then(|s| s.to_str())
                .map(|s| s.ends_with(".index.json"))
                .unwrap_or(false);
            if is_index {
                Self::open_index(path)
            } else {
                Self::open_single(path)
            }
        }
    }

    pub fn open_single(path: impl AsRef<Path>) -> Result<Self, FormatError> {
        let path = path.as_ref();
        let root_dir = path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let shard = SafetensorsFile::open(path)?;
        let mut tensors = BTreeMap::new();
        for (name, desc) in &shard.tensors {
            tensors.insert(
                name.clone(),
                ShardTensorRef {
                    shard_index: 0,
                    shard_path: shard.path.clone(),
                    desc: desc.clone(),
                },
            );
        }
        Ok(Self {
            root_dir,
            shards: vec![shard],
            tensors,
            index_metadata: BTreeMap::new(),
        })
    }

    pub fn open_index(index_path: impl AsRef<Path>) -> Result<Self, FormatError> {
        let index_path = index_path.as_ref();
        let root_dir = index_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let f = File::open(index_path)?;
        let file_len = f.metadata()?.len();
        if file_len > MAX_INDEX_BYTES {
            return Err(FormatError::Invalid(format!(
                "safetensors index size {file_len} exceeds limit {MAX_INDEX_BYTES}"
            )));
        }
        let mut raw = Vec::with_capacity(file_len as usize);
        f.take(MAX_INDEX_BYTES + 1).read_to_end(&mut raw)?;
        if raw.len() as u64 > MAX_INDEX_BYTES {
            return Err(FormatError::Invalid(
                "safetensors index exceeds maximum allowed size".into(),
            ));
        }
        let index: SafetensorsIndex = serde_json::from_slice(&raw)?;
        if index.weight_map.is_empty() {
            return Err(FormatError::Invalid(
                "safetensors index weight_map is empty".into(),
            ));
        }

        let mut unique_shards = BTreeSet::new();
        for shard_name in index.weight_map.values() {
            validate_shard_rel_path(shard_name)?;
            unique_shards.insert(shard_name.clone());
        }

        let mut shard_to_idx = BTreeMap::new();
        let mut shards = Vec::with_capacity(unique_shards.len());
        for (idx, shard_name) in unique_shards.into_iter().enumerate() {
            let full_path = root_dir.join(&shard_name);
            let sf = SafetensorsFile::open(&full_path)?;
            shard_to_idx.insert(shard_name, idx);
            shards.push(sf);
        }

        let mut tensors = BTreeMap::new();
        for (tensor_name, shard_name) in index.weight_map {
            let shard_index = shard_to_idx[&shard_name];
            let shard = &shards[shard_index];
            let desc = shard.tensors.get(&tensor_name).ok_or_else(|| {
                FormatError::Invalid(format!(
                    "index references tensor {tensor_name} in {shard_name}, but shard lacks it"
                ))
            })?;
            if tensors
                .insert(
                    tensor_name.clone(),
                    ShardTensorRef {
                        shard_index,
                        shard_path: shard.path.clone(),
                        desc: desc.clone(),
                    },
                )
                .is_some()
            {
                return Err(FormatError::Invalid(format!(
                    "duplicate tensor in index: {tensor_name}"
                )));
            }
        }

        Ok(Self {
            root_dir,
            shards,
            tensors,
            index_metadata: index.metadata,
        })
    }

    pub fn get(&self, name: &str) -> Option<&ShardTensorRef> {
        self.tensors.get(name)
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn total_weight_bytes(&self) -> u64 {
        self.tensors.values().map(|t| t.desc.byte_len).sum()
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, FormatError> {
        let tref = self
            .tensors
            .get(name)
            .ok_or_else(|| FormatError::Invalid(format!("tensor not found: {name}")))?;
        self.shards[tref.shard_index].read_tensor_bytes(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_st_bytes(entries: &[(&str, &str, &[usize], &[u8])]) -> Vec<u8> {
        let mut header_obj = serde_json::Map::new();
        let mut meta = serde_json::Map::new();
        meta.insert("format".into(), serde_json::Value::String("pt".into()));
        header_obj.insert("__metadata__".into(), serde_json::Value::Object(meta));
        let mut payload = Vec::new();
        for &(name, dtype, shape, data) in entries {
            let start = payload.len() as u64;
            payload.extend_from_slice(data);
            let end = payload.len() as u64;
            header_obj.insert(
                name.into(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let hdr = serde_json::to_vec(&serde_json::Value::Object(header_obj)).unwrap();
        let mut out = Vec::with_capacity(8 + hdr.len() + payload.len());
        out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        out.extend_from_slice(&hdr);
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn parse_safetensors_roundtrip() {
        let bytes = build_st_bytes(&[("w", "BF16", &[2, 4], &[0xAAu8; 16])]);
        let path = std::env::temp_dir().join("caldera_st_test_single.safetensors");
        fs::write(&path, &bytes).unwrap();
        let st = SafetensorsFile::open(&path).unwrap();
        let raw = st.read_tensor_bytes("w").unwrap();
        let _ = fs::remove_file(&path);
        let w = st.tensors.get("w").unwrap();
        assert_eq!(w.dtype, DType::Bf16);
        assert_eq!(w.shape, vec![2, 4]);
        assert_eq!(w.byte_len, 16);
        assert_eq!(st.metadata.get("format").map(String::as_str), Some("pt"));
        assert_eq!(raw, vec![0xAAu8; 16]);
    }

    #[test]
    fn multi_shard_index_and_single_fallback() {
        let dir = std::env::temp_dir().join("caldera_st_sharded_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let s1 = build_st_bytes(&[("model.embed.weight", "BF16", &[4, 2], &[1u8; 16])]);
        let s2 = build_st_bytes(&[
            ("model.layers.0.proj.weight", "F8_E4M3", &[4, 4], &[2u8; 16]),
            ("model.layers.0.norm.weight", "F32", &[4], &[3u8; 16]),
        ]);
        fs::write(dir.join("model-00001-of-00002.safetensors"), &s1).unwrap();
        fs::write(dir.join("model-00002-of-00002.safetensors"), &s2).unwrap();
        let index = serde_json::json!({
            "metadata": { "total_size": 48 },
            "weight_map": {
                "model.embed.weight": "model-00001-of-00002.safetensors",
                "model.layers.0.proj.weight": "model-00002-of-00002.safetensors",
                "model.layers.0.norm.weight": "model-00002-of-00002.safetensors"
            }
        });
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&index).unwrap(),
        )
        .unwrap();

        let model = SafetensorsModel::open(&dir).unwrap();
        assert_eq!(model.shard_count(), 2);
        assert_eq!(model.len(), 3);
        assert_eq!(model.total_weight_bytes(), 48);
        assert_eq!(
            model.get("model.embed.weight").unwrap().desc.dtype,
            DType::Bf16
        );
        assert_eq!(
            model.get("model.layers.0.proj.weight").unwrap().desc.dtype,
            DType::Fp8E4m3
        );
        assert_eq!(
            model
                .read_tensor_bytes("model.layers.0.norm.weight")
                .unwrap(),
            vec![3u8; 16]
        );

        let single_dir = std::env::temp_dir().join("caldera_st_fallback_test");
        let _ = fs::remove_dir_all(&single_dir);
        fs::create_dir_all(&single_dir).unwrap();
        fs::write(single_dir.join("model.safetensors"), &s1).unwrap();
        let fallback = SafetensorsModel::open(&single_dir).unwrap();
        assert_eq!(fallback.shard_count(), 1);
        assert_eq!(fallback.len(), 1);
        assert_eq!(
            fallback.read_tensor_bytes("model.embed.weight").unwrap(),
            vec![1u8; 16]
        );

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&single_dir);
    }

    #[test]
    fn rejects_unsupported_dtype_and_traversal() {
        let bad_st = build_st_bytes(&[("x", "I64", &[2], &[0u8; 16])]);
        let path = std::env::temp_dir().join("caldera_st_bad_dtype.safetensors");
        fs::write(&path, &bad_st).unwrap();
        let err = SafetensorsFile::open(&path).unwrap_err();
        let _ = fs::remove_file(&path);
        assert!(matches!(err, FormatError::UnsupportedDType(ref s) if s == "I64"));

        let dir = std::env::temp_dir().join("caldera_st_traversal_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let idx = serde_json::json!({
            "weight_map": { "w": "../escape.safetensors" }
        });
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&idx).unwrap(),
        )
        .unwrap();
        let err = SafetensorsModel::open(&dir).unwrap_err();
        let _ = fs::remove_dir_all(&dir);
        assert!(matches!(err, FormatError::Invalid(_)));
    }

    #[test]
    fn scalar_tensor_missing_index_entry_and_real_safetensors() {
        let scalar_st = build_st_bytes(&[("scale", "F32", &[], &1.0f32.to_le_bytes())]);
        let dir = std::env::temp_dir().join("caldera_st_edge_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("part1.safetensors"), &scalar_st).unwrap();
        let sf = SafetensorsFile::open(dir.join("part1.safetensors")).unwrap();
        assert_eq!(sf.get("scale").unwrap().byte_len, 4);
        assert!(sf.get("scale").unwrap().shape.is_empty());

        let broken_idx = serde_json::json!({
            "weight_map": { "missing_tensor": "part1.safetensors" }
        });
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&broken_idx).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            SafetensorsModel::open(&dir),
            Err(FormatError::Invalid(_))
        ));
        let _ = fs::remove_dir_all(&dir);

        if let Some(real_st_os) = std::env::var_os("CALDERA_TEST_MISTRAL5_SAFETENSORS_ABL") {
            let real_st = Path::new(&real_st_os);
            if real_st.is_file() {
                let m = SafetensorsModel::open(real_st).unwrap();
                assert_eq!(m.shard_count(), 1);
                assert!(!m.is_empty());
            }
        }
    }

    #[test]
    fn safetensors_rejects_unvalidated_u8_and_oversized_index() {
        let plain_u8 = build_st_bytes(&[("weight", "U8", &[64, 64], &[0u8; 4096])]);
        let u8_path = std::env::temp_dir().join(format!(
            "caldera_st_plain_u8_{}.safetensors",
            std::process::id()
        ));
        fs::write(&u8_path, &plain_u8).unwrap();
        let err = SafetensorsFile::open(&u8_path).unwrap_err();
        let _ = fs::remove_file(&u8_path);
        assert!(matches!(err, FormatError::UnsupportedDType(ref s) if s == "U8"));

        let valid_mxfp4 = build_st_bytes(&[("blk.0.w_blocks", "U8", &[2, 16], &[0u8; 32])]);
        let mx_path = std::env::temp_dir().join(format!(
            "caldera_st_mxfp4_u8_{}.safetensors",
            std::process::id()
        ));
        fs::write(&mx_path, &valid_mxfp4).unwrap();
        let sf = SafetensorsFile::open(&mx_path).unwrap();
        let _ = fs::remove_file(&mx_path);
        assert_eq!(sf.get("blk.0.w_blocks").unwrap().dtype, DType::MxFp4);

        let huge_idx =
            std::env::temp_dir().join(format!("caldera_st_huge_{}.index.json", std::process::id()));
        let f = File::create(&huge_idx).unwrap();
        f.set_len(MAX_INDEX_BYTES + 4096).unwrap();
        drop(f);
        assert!(matches!(
            SafetensorsModel::open_index(&huge_idx),
            Err(FormatError::Invalid(_))
        ));
        let _ = fs::remove_file(&huge_idx);
    }
}
