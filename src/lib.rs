pub mod dataset;
pub mod export;
pub mod model;
pub mod trainer;

pub const INPUT_SIZE: usize = 768;
pub const OUTPUT_SIZE: usize = 1;

pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub type Result<T> = std::result::Result<T, Error>;
