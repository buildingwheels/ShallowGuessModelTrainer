use crate::Result;
use candle_core::{DType, Module, Tensor};
use candle_nn::{Linear, VarBuilder, VarMap};
use std::collections::HashMap;

use crate::{INPUT_SIZE, OUTPUT_SIZE};

pub struct QuantizedLinear {
    weight: Tensor,
    bias: Tensor,
}

impl QuantizedLinear {
    pub fn new(in_features: usize, out_features: usize, vb: VarBuilder) -> Result<Self> {
        let weight = vb.get_with_hints(
            (out_features, in_features),
            "weight",
            candle_nn::init::DEFAULT_KAIMING_NORMAL,
        )?;
        let bound = 1.0 / (in_features as f64).sqrt();
        let bias = vb.get_with_hints(
            out_features,
            "bias",
            candle_nn::Init::Uniform {
                lo: -bound,
                up: bound,
            },
        )?;
        Ok(Self { weight, bias })
    }

    fn quantize_with_ste(&self, tensor: &Tensor, bits: i32) -> candle_core::Result<Tensor> {
        let device = tensor.device();

        let qmax: f64 = 2.0_f64.powi(bits - 1) - 1.0;
        let qmin: f64 = -2.0_f64.powi(bits - 1);

        let max_abs = tensor.abs()?.max_all()?.to_scalar::<f32>()? as f64;
        let scale = (max_abs / qmax) + 1e-6;

        let scale_t = Tensor::new(&[scale as f32], device)?;

        let scaled = tensor.broadcast_div(&scale_t)?;
        let clamped = scaled.clamp(qmin, qmax)?;
        let quantized = clamped.round()?;
        let dequantized = quantized.broadcast_mul(&scale_t)?;

        let diff = (&dequantized - tensor)?;
        let dequantized = (tensor + &diff.detach())?;

        Ok(dequantized)
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    pub fn bias(&self) -> &Tensor {
        &self.bias
    }
}

impl Module for QuantizedLinear {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let weight_q = self.quantize_with_ste(&self.weight, 8)?;
        let x = x.matmul(&weight_q.t()?)?;
        x.broadcast_add(&self.bias)
    }
}

pub struct PlayerModel {
    hidden_size: usize,
    fc1: QuantizedLinear,
    fc2: Linear,
}

impl PlayerModel {
    pub fn new(hidden_size: usize, vb: VarBuilder) -> Result<Self> {
        let fc1 = QuantizedLinear::new(INPUT_SIZE, hidden_size, vb.pp("fc1"))?;
        let fc2 = candle_nn::linear(hidden_size, OUTPUT_SIZE, vb.pp("fc2"))?;
        Ok(Self {
            hidden_size,
            fc1,
            fc2,
        })
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    pub fn pub_name(&self) -> String {
        format!("Player-{}", self.hidden_size)
    }

    pub fn fc1(&self) -> &QuantizedLinear {
        &self.fc1
    }

    pub fn fc2(&self) -> &Linear {
        &self.fc2
    }
}

impl Module for PlayerModel {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let x = self.fc1.forward(x)?;
        let zeros = x.zeros_like()?;
        let x = x.maximum(&zeros)?;
        let x = self.fc2.forward(&x)?;
        candle_nn::ops::sigmoid(&x)
    }
}

pub fn load_model(
    hidden_size: usize,
    path: &str,
    device: &candle_core::Device,
) -> Result<(PlayerModel, VarMap)> {
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
    let model = PlayerModel::new(hidden_size, vb)?;

    let tensors = candle_core::safetensors::load(path, device)?;
    {
        let data = varmap.data();
        let mut guard = data.lock().unwrap();

        for (name, tensor) in tensors {
            if let Some(var) = guard.get_mut(&name) {
                var.set(&tensor)?;
            }
        }
    }

    Ok((model, varmap))
}

pub fn save_model(varmap: &VarMap, path: &str) -> Result<()> {
    let data = varmap.data();
    let guard = data.lock().unwrap();

    let tensors: HashMap<String, Tensor> = guard
        .iter()
        .map(|(k, v)| (k.clone(), v.as_ref().clone()))
        .collect();

    candle_core::safetensors::save(&tensors, path)?;
    Ok(())
}
