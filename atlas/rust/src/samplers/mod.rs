//! Method registry. Each method lives in its own module and implements `core::Sampler`.
//! `params` are the two slider values from the page; a non-finite value means "default".

use crate::core::{Oracle, Sampler};
use crate::rng::Rng;

pub mod hmc;
pub mod rwm;

/// Every method key the page may request, in catalogue order.
pub const METHOD_KEYS: &[&str] = &["rwm", "hmc"];

pub fn build(key: &str, o: &Oracle, params: [f64; 2], rng: &mut Rng) -> Option<Box<dyn Sampler>> {
    let _ = &rng;
    Some(match key {
        "rwm" => Box::new(rwm::Rwm::new(o, params)),
        "hmc" => Box::new(hmc::Hmc::new(o, params)),
        _ => return None,
    })
}
