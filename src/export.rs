use crate::Result;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::model::load_model;

pub fn export_weights(hidden_layer_size: usize, model_file: &str, export_file: &str) -> Result<()> {
    let device = candle_core::Device::Cpu;
    let (model, _) = load_model(hidden_layer_size, model_file, &device)?;

    let fc1_weight = model.fc1().weight().flatten_all()?.to_vec1::<f32>()?;
    let fc1_bias = model.fc1().bias().flatten_all()?.to_vec1::<f32>()?;
    let fc2_weight = model.fc2().weight().flatten_all()?.to_vec1::<f32>()?;
    let fc2_bias = model
        .fc2()
        .bias()
        .ok_or_else(|| "fc2 has no bias".to_string())?
        .flatten_all()?
        .to_vec1::<f32>()?;

    let qmax: f64 = 127.0;
    let max_abs = fc1_weight
        .iter()
        .map(|v| v.abs() as f64)
        .fold(0.0_f64, |a, b| a.max(b));
    let scale = (max_abs / qmax) + 1e-6;

    let fc1_weight_quantized: Vec<i8> = fc1_weight
        .iter()
        .map(|v| {
            let scaled = (*v as f64 / scale).clamp(-128.0, 127.0);
            scaled.round() as i8
        })
        .collect();

    if let Some(parent) = Path::new(export_file).parent() {
        std::fs::create_dir_all(parent)?;
    }

    let file = File::create(export_file)?;
    let mut writer = BufWriter::new(file);

    let fc1_weight_str: String = fc1_weight_quantized
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(",");

    let fc1_bias_str: String = fc1_bias
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(",");

    let fc2_weight_str: String = fc2_weight
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(",");

    writeln!(
        writer,
        "{},{},{},{},{}",
        fc1_weight_str, fc1_bias_str, fc2_weight_str, fc2_bias[0], scale as f32
    )?;
    writer.flush()?;

    println!("Model weights exported to {}", export_file);
    println!(
        "fc1_weights: {} (int8), scale: {}",
        fc1_weight_quantized.len(),
        scale
    );
    println!("fc1_bias: {} (f32)", fc1_bias.len());
    println!("fc2_weights: {} (f32)", fc2_weight.len());
    println!("fc2_bias: 1 (f32)");

    Ok(())
}
