use crate::Result;
use candle_core::Tensor;
use indicatif::{ProgressBar, ProgressStyle};
use memmap2::Mmap;
use std::fs::File;
use std::path::Path;

use crate::INPUT_SIZE;

pub fn parse_features(encoded: &str) -> Result<Vec<f32>> {
    let mut features = vec![0.0f32; INPUT_SIZE];
    let tokens: Vec<&str> = encoded.split('X').collect();
    let mut pos = 0usize;

    for (i, token) in tokens.iter().enumerate() {
        let zero_count = if token.is_empty() {
            0
        } else {
            token.parse::<usize>()?
        };

        if i < tokens.len() - 1 {
            let end_pos = (pos + zero_count + 1).min(INPUT_SIZE);
            if pos + zero_count < INPUT_SIZE {
                features[pos + zero_count] = 1.0;
            }
            pos = end_pos;
        } else {
            pos = (pos + zero_count).min(INPUT_SIZE);
        }
    }

    Ok(features)
}

pub struct TextDataset {
    offsets: Vec<usize>,
    mmap: Mmap,
    length: usize,
}

impl TextDataset {
    pub fn new<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };

        let mut offsets = Vec::new();
        let mut pos = 0usize;
        let total_len = mmap.len();

        let pb = ProgressBar::new(total_len as u64);
        pb.set_style(
            ProgressStyle::default_bar()
                .template("{prefix} [{bar:30}] {pos}/{len} {msg}")?
                .progress_chars("=>-"),
        );
        pb.set_prefix("Indexing");

        let data = &mmap[..];
        while pos < data.len() {
            offsets.push(pos);
            while pos < data.len() && data[pos] != b'\n' {
                pos += 1;
            }
            if pos < data.len() {
                pos += 1;
            }
            pb.set_position(pos as u64);
        }

        let length = offsets.len();
        pb.finish_and_clear();
        println!("Indexed {} samples from {:?}", length, path);

        Ok(Self {
            offsets,
            mmap,
            length,
        })
    }

    pub fn len(&self) -> usize {
        self.length
    }

    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    pub fn get(&self, idx: usize) -> Result<(Vec<f32>, f32)> {
        if idx >= self.length {
            return Err(format!("Index {} out of bounds (length {})", idx, self.length).into());
        }

        let start = self.offsets[idx];
        let end = if idx + 1 < self.length {
            self.offsets[idx + 1]
        } else {
            self.mmap.len()
        };

        let line_bytes = &self.mmap[start..end];
        let line = std::str::from_utf8(line_bytes)?.trim();

        let parts: Vec<&str> = line.splitn(2, ',').collect();
        if parts.len() != 2 {
            return Err(format!(
                "Invalid line format: expected 2 columns, got {}: {}",
                parts.len(),
                line
            )
            .into());
        }

        let features = parse_features(parts[0])?;
        let label: f32 = parts[1].parse()?;

        Ok((features, label))
    }

    pub fn get_batch(
        &self,
        indices: &[usize],
        device: &candle_core::Device,
    ) -> Result<(Tensor, Tensor)> {
        let batch_size = indices.len();
        let mut features_flat = Vec::with_capacity(batch_size * INPUT_SIZE);
        let mut labels = Vec::with_capacity(batch_size);

        for &idx in indices {
            let (feat, label) = self.get(idx)?;
            features_flat.extend(feat);
            labels.push(label);
        }

        let features = Tensor::from_vec(features_flat, (batch_size, INPUT_SIZE), device)?;
        let labels = Tensor::from_vec(labels, (batch_size,), device)?;

        Ok((features, labels))
    }
}
