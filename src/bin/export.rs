use std::env;

use shallow_guess_trainer::export::export_weights;
use shallow_guess_trainer::Result;

fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();

    if args.len() != 4 {
        eprintln!(
            "Usage: {} <hidden_layer_size> <model_file> <export_file>",
            args[0]
        );
        std::process::exit(1);
    }

    let hidden_layer_size = args[1].parse::<usize>().unwrap_or_else(|_| {
        eprintln!("Invalid hidden_layer_size");
        std::process::exit(1);
    });
    let model_file = &args[2];
    let export_file = &args[3];

    export_weights(hidden_layer_size, model_file, export_file)?;
    Ok(())
}
