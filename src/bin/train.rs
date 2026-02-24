use std::env;
use std::path::PathBuf;

use shallow_guess_trainer::trainer::{train, TrainingConfig};
use shallow_guess_trainer::Result;

fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();

    let mut hidden_layer_size: Option<usize> = None;
    let mut data_dir: Option<PathBuf> = None;
    let mut validation_file: Option<PathBuf> = None;
    let mut model_export_path: Option<PathBuf> = None;
    let mut max_epochs: Option<usize> = None;
    let mut sample_size: Option<usize> = None;
    let mut total_steps: Option<usize> = None;
    let mut batch_size: usize = 32768;
    let mut learning_rate: f64 = 0.01;
    let mut existing_model: Option<PathBuf> = None;
    let mut warmup_steps: usize = 16;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--batch-size" => {
                batch_size = args[i + 1].parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("Invalid batch-size");
                    std::process::exit(1);
                });
                i += 2;
            }
            "--learning-rate" => {
                learning_rate = args[i + 1].parse::<f64>().unwrap_or_else(|_| {
                    eprintln!("Invalid learning-rate");
                    std::process::exit(1);
                });
                i += 2;
            }
            "--existing-model" => {
                existing_model = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--warmup-steps" => {
                warmup_steps = args[i + 1].parse::<usize>().unwrap_or_else(|_| {
                    eprintln!("Invalid warmup-steps");
                    std::process::exit(1);
                });
                i += 2;
            }
            arg if arg.starts_with("--") => {
                eprintln!("Unknown argument: {}", arg);
                print_usage(&args[0]);
                std::process::exit(1);
            }
            _ => {
                if hidden_layer_size.is_none() {
                    hidden_layer_size = Some(args[i].parse::<usize>().unwrap_or_else(|_| {
                        eprintln!("Invalid hidden_layer_size");
                        std::process::exit(1);
                    }));
                } else if data_dir.is_none() {
                    data_dir = Some(PathBuf::from(&args[i]));
                } else if validation_file.is_none() {
                    validation_file = Some(PathBuf::from(&args[i]));
                } else if model_export_path.is_none() {
                    model_export_path = Some(PathBuf::from(&args[i]));
                } else if max_epochs.is_none() {
                    max_epochs = Some(args[i].parse::<usize>().unwrap_or_else(|_| {
                        eprintln!("Invalid max_epochs");
                        std::process::exit(1);
                    }));
                } else if sample_size.is_none() {
                    sample_size = Some(args[i].parse::<usize>().unwrap_or_else(|_| {
                        eprintln!("Invalid sample_size");
                        std::process::exit(1);
                    }));
                } else if total_steps.is_none() {
                    total_steps = Some(args[i].parse::<usize>().unwrap_or_else(|_| {
                        eprintln!("Invalid total_steps");
                        std::process::exit(1);
                    }));
                } else {
                    eprintln!("Too many positional arguments");
                    print_usage(&args[0]);
                    std::process::exit(1);
                }
                i += 1;
            }
        }
    }

    let hidden_layer_size = match hidden_layer_size {
        Some(v) => v,
        None => {
            print_usage(&args[0]);
            std::process::exit(1);
        }
    };
    let data_dir = match data_dir {
        Some(v) => v,
        None => {
            print_usage(&args[0]);
            std::process::exit(1);
        }
    };
    let validation_file = match validation_file {
        Some(v) => v,
        None => {
            print_usage(&args[0]);
            std::process::exit(1);
        }
    };
    let model_export_path = match model_export_path {
        Some(v) => v,
        None => {
            print_usage(&args[0]);
            std::process::exit(1);
        }
    };
    let max_epochs = match max_epochs {
        Some(v) => v,
        None => {
            print_usage(&args[0]);
            std::process::exit(1);
        }
    };
    let sample_size = match sample_size {
        Some(v) => v,
        None => {
            print_usage(&args[0]);
            std::process::exit(1);
        }
    };
    let total_steps = match total_steps {
        Some(v) => v,
        None => {
            print_usage(&args[0]);
            std::process::exit(1);
        }
    };

    let config = TrainingConfig {
        hidden_layer_size,
        data_dir,
        validation_file,
        model_export_path,
        max_epochs,
        sample_size,
        batch_size,
        learning_rate,
        existing_model,
        warmup_steps,
        total_steps,
    };

    train(config)?;
    Ok(())
}

fn print_usage(program: &str) {
    eprintln!(
        "Usage: {} [options] <hidden_layer_size> <data_dir> <validation_file> <model_export_path> <max_epochs> <sample_size> <total_steps>",
        program
    );
    eprintln!("Options:");
    eprintln!("  --batch-size <N>           Batch size (default: 32768)");
    eprintln!("  --learning-rate <LR>       Learning rate (default: 0.01)");
    eprintln!("  --existing-model <PATH>    Path to existing model to continue training");
    eprintln!("  --warmup-steps <N>         Warmup steps for scheduler (default: 16)");
}
