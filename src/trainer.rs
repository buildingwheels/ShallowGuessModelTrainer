use crate::Result;
use candle_core::{Device, Module};
use candle_nn::{loss, AdamW, Optimizer};
use chrono::{DateTime, Local};
use indicatif::{ProgressBar, ProgressStyle};
use rand::seq::SliceRandom;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::dataset::TextDataset;
use crate::model::{load_model, save_model, PlayerModel};

const MILLION_BASE: f64 = 1_000_000.0;
const SECONDS_PER_HOUR: f64 = 3600.0;
const MIN_LR: f64 = 0.00000001;

static TRAINING_INTERRUPTED: AtomicBool = AtomicBool::new(false);

pub fn setup_signal_handler() {
    ctrlc::set_handler(|| {
        if TRAINING_INTERRUPTED.load(Ordering::SeqCst) {
            println!("\nForce exit...");
            std::process::exit(1);
        }
        println!("\nCtrl+C detected! Stopping training and saving model...");
        TRAINING_INTERRUPTED.store(true, Ordering::SeqCst);
    })
    .ok();
}

pub fn is_interrupted() -> bool {
    TRAINING_INTERRUPTED.load(Ordering::SeqCst)
}

pub struct TrainingConfig {
    pub hidden_layer_size: usize,
    pub data_dir: PathBuf,
    pub validation_file: PathBuf,
    pub model_export_path: PathBuf,
    pub max_epochs: usize,
    pub sample_size: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub existing_model: Option<PathBuf>,
    pub warmup_steps: usize,
    pub total_steps: usize,
}

struct WarmupCosineScheduler {
    warmup_steps: usize,
    total_steps: usize,
    min_lr: f64,
    base_lr: f64,
    current_step: usize,
}

impl WarmupCosineScheduler {
    fn new(base_lr: f64, warmup_steps: usize, total_steps: usize) -> Self {
        Self {
            warmup_steps,
            total_steps,
            min_lr: MIN_LR,
            base_lr,
            current_step: 0,
        }
    }

    fn step(&mut self) -> f64 {
        if self.base_lr <= self.min_lr {
            return self.base_lr;
        }

        let lr = if self.current_step < self.warmup_steps {
            let alpha = self.current_step as f64 / self.warmup_steps.max(1) as f64;
            self.base_lr * alpha
        } else {
            let progress = ((self.current_step - self.warmup_steps) as f64
                / (self.total_steps - self.warmup_steps).max(1) as f64)
                .min(1.0);
            let cosine_factor = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
            self.min_lr + (self.base_lr - self.min_lr) * cosine_factor
        };
        self.current_step += 1;
        lr
    }
}

pub fn train(config: TrainingConfig) -> Result<()> {
    setup_signal_handler();

    let device = Device::cuda_if_available(0)?;
    println!("Device: {:?}", device);
    println!("Hidden layers: {}", config.hidden_layer_size);
    println!("Batch size: {}", config.batch_size);
    println!("Learning rate: {}", config.learning_rate);

    let varmap = candle_nn::VarMap::new();
    let vb = candle_nn::VarBuilder::from_varmap(&varmap, candle_core::DType::F32, &device);
    let model = PlayerModel::new(config.hidden_layer_size, vb)?;

    if let Some(ref model_path) = config.existing_model {
        let (_loaded_model, loaded_varmap) = load_model(
            config.hidden_layer_size,
            model_path.to_str().unwrap(),
            &device,
        )?;
        let src_data = loaded_varmap.data();
        let src_guard = src_data.lock().unwrap();
        let dst_data = varmap.data();
        let mut dst_guard = dst_data.lock().unwrap();

        for (name, var) in src_guard.iter() {
            if let Some(dst_var) = dst_guard.get_mut(name) {
                dst_var.set(var.as_ref())?;
            }
        }
        println!("Loaded existing model file {:?}", model_path);
    }

    let params = candle_nn::ParamsAdamW {
        lr: config.learning_rate,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
    };
    let mut optimizer = AdamW::new(varmap.all_vars(), params)?;

    let mut scheduler = WarmupCosineScheduler::new(
        config.learning_rate,
        config.warmup_steps,
        config.total_steps,
    );

    let mut file_list: Vec<PathBuf> = fs::read_dir(&config.data_dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();

    println!("Found {} training files", file_list.len());

    let validation_loss = evaluate_validation(&model, &config, &device)?;
    println!("Initial validation loss: {:.6}", validation_loss);

    let start_time = Instant::now();
    let mut total_samples_trained: u64 = 0;
    let mut last_save_time: Option<DateTime<Local>> = None;

    for epoch in 0..config.max_epochs {
        if is_interrupted() {
            break;
        }

        let epoch_start = Instant::now();
        let mut rng = rand::thread_rng();
        file_list.shuffle(&mut rng);

        let selected_files: Vec<_> = file_list
            .iter()
            .take(config.sample_size.min(file_list.len()))
            .collect();

        let num_selected_files = selected_files.len();
        let mut epoch_loss = 0.0f64;
        let mut batch_count = 0usize;
        let mut epoch_samples_trained: u64 = 0;

        for (file_idx, file_path) in selected_files.iter().enumerate() {
            if is_interrupted() {
                break;
            }

            let file_start = Instant::now();
            let mut file_samples = 0usize;

            let dataset = match TextDataset::new(file_path) {
                Ok(d) => d,
                Err(e) => {
                    println!("Warning: Failed to load {:?}: {}", file_path, e);
                    continue;
                }
            };

            let dataset_len = dataset.len();
            let num_batches = (dataset_len + config.batch_size - 1) / config.batch_size;
            let pb = ProgressBar::new(num_batches as u64);
            pb.set_style(
                ProgressStyle::default_bar()
                    .template("{prefix} [{bar:30}] {pos}/{len} {msg}")?
                    .progress_chars("=>-"),
            );

            for batch_idx in 0..num_batches {
                if is_interrupted() {
                    break;
                }

                let start = batch_idx * config.batch_size;
                let end = (start + config.batch_size).min(dataset_len);
                let indices: Vec<usize> = (start..end).collect();

                let (features, labels) = dataset.get_batch(&indices, &device)?;

                let output = model.forward(&features)?;
                let output = output.squeeze(1)?;
                let loss = loss::mse(&output, &labels)?;

                optimizer.backward_step(&loss)?;

                let lr = scheduler.step();
                optimizer.set_learning_rate(lr);

                let batch_loss = loss.to_scalar::<f32>()? as f64;
                epoch_loss += batch_loss;
                batch_count += 1;

                let batch_size = end - start;
                total_samples_trained += batch_size as u64;
                epoch_samples_trained += batch_size as u64;
                file_samples += batch_size;

                let avg_epoch_loss_so_far = epoch_loss / batch_count as f64;
                let total_training_time = start_time.elapsed().as_secs_f64();
                let current_lr = optimizer.learning_rate();
                let samples_per_sec = total_samples_trained as f64 / total_training_time.max(0.001);
                let last_save_str = match &last_save_time {
                    Some(t) => format!("Last Saved: {}", t.format("%H:%M:%S")),
                    None => "Last Saved: --".to_string(),
                };

                pb.set_prefix(format!("File {}/{}:", file_idx + 1, num_selected_files));
                pb.set_message(format!(
                    "Batch {}/{} | Avg Loss: {:.4} | LR: {:.6} | Samples: {:.2}M ({:.2}M/s) | Time: {:.2}h | {}",
                    batch_idx + 1, num_batches,
                    avg_epoch_loss_so_far,
                    current_lr,
                    total_samples_trained as f64 / MILLION_BASE,
                    samples_per_sec / MILLION_BASE,
                    total_training_time / SECONDS_PER_HOUR,
                    last_save_str
                ));
                pb.inc(1);
            }
            pb.finish_and_clear();

            fs::create_dir_all(&config.model_export_path)?;
            let model_path = config
                .model_export_path
                .join(format!("{}.safetensors", model.pub_name()));
            save_model(&varmap, model_path.to_str().unwrap())?;
            last_save_time = Some(Local::now());
            println!("Saved model: {:?}", model_path);

            let file_time = file_start.elapsed().as_secs_f64();
            let total_training_time = start_time.elapsed().as_secs_f64();
            let samples_per_second = file_samples as f64 / file_time.max(0.001);
            let avg_epoch_loss_so_far = epoch_loss / batch_count.max(1) as f64;

            println!(
                "\x1b[1mEpoch\x1b[0m {}/{} \x1b[1mFile\x1b[0m {}/{} \x1b[1mSamples\x1b[0m: {:.2}M \x1b[1mAvg Loss\x1b[0m: {:.4} \x1b[1mSamples/sec\x1b[0m: {:.2}M \x1b[1mFile Time\x1b[0m: {:.1}s \x1b[1mTotal Time\x1b[0m: {:.2}h \x1b[1mLR\x1b[0m: {:.6}",
                epoch, config.max_epochs, file_idx + 1, num_selected_files,
                total_samples_trained as f64 / MILLION_BASE,
                avg_epoch_loss_so_far,
                samples_per_second / MILLION_BASE,
                file_time,
                total_training_time / SECONDS_PER_HOUR,
                optimizer.learning_rate()
            );
        }

        let avg_epoch_loss = epoch_loss / batch_count.max(1) as f64;
        let epoch_time = epoch_start.elapsed().as_secs_f64();
        let total_time = start_time.elapsed().as_secs_f64();
        let samples_per_sec_epoch = epoch_samples_trained as f64 / epoch_time.max(0.001);

        let validation_loss = evaluate_validation(&model, &config, &device)?;

        println!(
            "--- Epoch {}/{} Completed ---\n\
             \x1b[1mLoss\x1b[0m: {:.4}\n\
             \x1b[1mValidation Loss\x1b[0m: {:.4}\n\
             \x1b[1mEpoch Time\x1b[0m: {:.2}h\n\
             \x1b[1mTotal Time\x1b[0m: {:.2}h\n\
             \x1b[1mAvg Samples/sec\x1b[0m: {:.0}\n\
             \x1b[1mLR\x1b[0m: {:.6}\n",
            epoch,
            config.max_epochs,
            avg_epoch_loss,
            validation_loss,
            epoch_time / SECONDS_PER_HOUR,
            total_time / SECONDS_PER_HOUR,
            samples_per_sec_epoch,
            optimizer.learning_rate()
        );

        fs::create_dir_all(&config.model_export_path)?;
        let model_path = config
            .model_export_path
            .join(format!("{}.safetensors", model.pub_name()));
        save_model(&varmap, model_path.to_str().unwrap())?;
        println!("Saved model: {:?}", model_path);
    }

    println!("[COMPLETE] Saving final model...");

    fs::create_dir_all(&config.model_export_path)?;
    let final_model_path = config
        .model_export_path
        .join(format!("{}.safetensors", model.pub_name()));
    save_model(&varmap, final_model_path.to_str().unwrap())?;
    println!("[FINAL] {:?}", final_model_path);

    let total_time = start_time.elapsed().as_secs();
    let hours = total_time / 3600;
    let minutes = (total_time % 3600) / 60;
    let seconds = total_time % 60;

    println!("Total samples trained: {}", total_samples_trained);
    println!("Total training time: {}h {}m {}s", hours, minutes, seconds);
    println!(
        "Average samples per second: {:.1}",
        total_samples_trained as f64 / total_time.max(1) as f64
    );

    if is_interrupted() {
        println!("[DONE] Training stopped successfully.");
    }

    Ok(())
}

fn evaluate_validation(
    model: &PlayerModel,
    config: &TrainingConfig,
    device: &Device,
) -> Result<f64> {
    println!("\n\x1b[1mRunning validation...\x1b[0m");

    let dataset = TextDataset::new(&config.validation_file)?;
    let dataset_len = dataset.len();

    let mut total_loss = 0.0f64;
    let mut total_samples = 0usize;

    let num_batches = (dataset_len + config.batch_size - 1) / config.batch_size;
    let pb = ProgressBar::new(num_batches as u64);
    pb.set_style(
        ProgressStyle::default_bar()
            .template("Validating: [{bar:30}] {pos}/{len}")?
            .progress_chars("=>-"),
    );

    let val_start = Instant::now();

    for batch_idx in 0..num_batches {
        let start = batch_idx * config.batch_size;
        let end = (start + config.batch_size).min(dataset_len);
        let indices: Vec<usize> = (start..end).collect();

        let (features, labels) = dataset.get_batch(&indices, device)?;

        let output = model.forward(&features)?;
        let output = output.squeeze(1)?;
        let loss = loss::mse(&output, &labels)?;

        total_loss += loss.to_scalar::<f32>()? as f64 * (end - start) as f64;
        total_samples += end - start;

        pb.inc(1);
    }
    pb.finish_and_clear();

    let val_time = val_start.elapsed().as_secs_f64();
    let avg_loss = total_loss / total_samples.max(1) as f64;
    let samples_per_sec = total_samples as f64 / val_time.max(0.001);

    println!(
        "\x1b[1mValidation\x1b[0m: \x1b[1mLoss\x1b[0m={:.6} \x1b[1mSamples\x1b[0m={} \x1b[1mSamples/sec\x1b[0m={:.0} \x1b[1mTime\x1b[0m={:.1}s",
        avg_loss, total_samples, samples_per_sec, val_time
    );

    Ok(avg_loss)
}
