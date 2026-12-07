//! Method registry. Each method lives in its own module and implements `core::Sampler`.
//! `params` are the two slider values from the page; a non-finite value means "default".

use crate::core::{Oracle, Sampler};
use crate::rng::Rng;

pub mod coalescence;
pub mod crown_os;
pub mod hmc;
pub mod jet_is;
pub mod levy_curl;
pub mod nuts;
pub mod psis_is;
pub mod rwm;
pub mod speculative;

/// Every method key the page may request.
pub const METHOD_KEYS: &[&str] = &["nuts", "hmc", "rwm", "coalescence", "speculative", "jet_is", "crown_os", "levy_curl", "psis_is"];

pub fn build(key: &str, o: &Oracle, params: [f64; 2], rng: &mut Rng) -> Option<Box<dyn Sampler>> {
    Some(match key {
        "nuts" => Box::new(nuts::Nuts::new(o, params)),
        "hmc" => Box::new(hmc::Hmc::new(o, params)),
        "rwm" => Box::new(rwm::Rwm::new(o, params)),
        "coalescence" => Box::new(coalescence::Coalescence::new(o, params, rng)),
        "speculative" => Box::new(speculative::Speculative::new(o, params, rng)),
        "jet_is" => Box::new(jet_is::JetIs::new(o, params, rng)),
        "crown_os" => Box::new(crown_os::CrownOs::new(o, params)),
        "levy_curl" => Box::new(levy_curl::LevyCurl::new(o, params, rng)),
        "psis_is" => Box::new(psis_is::PsisIs::new(o, params)),
        _ => return None,
    })
}
