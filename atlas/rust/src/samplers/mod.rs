//! Method registry. Each method lives in its own module and implements `core::Sampler`.
//! `params` are the two slider values from the page; a non-finite value means "default".

use crate::core::{Oracle, Sampler};
use crate::rng::Rng;

pub mod bps;
pub mod cascade;
pub mod cascade_v02;
pub mod cascade_v04;
pub mod cascade_v08;
pub mod coalescence;
pub mod crown_os;
pub mod enzyme_catalysis;
pub mod fermi_sea;
pub mod hmc;
pub mod inla;
pub mod jet_is;
pub mod krylov_magnus;
pub mod laguerre_sdot;
pub mod levy_curl;
pub mod mams;
pub mod mbar;
pub mod nested;
pub mod nuts;
pub mod psis_is;
pub mod reparam_hmc;
pub mod rwm;
pub mod sheaf_atlas;
pub mod sota;
pub mod speculative;
pub mod sticky_zigzag;
pub mod teleport;

/// Every method key the page may request.
pub const METHOD_KEYS: &[&str] = &["cascade_v08", "sota", "cascade_v04", "cascade", "cascade_v02", "nuts", "hmc", "rwm", "coalescence", "speculative", "jet_is", "crown_os", "levy_curl", "psis_is", "krylov_magnus", "reparam_hmc", "inla", "mbar", "mams", "bps", "teleport", "nested", "sheaf_atlas", "laguerre_sdot", "sticky_zigzag", "enzyme_catalysis", "fermi_sea"];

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
        "cascade_v08" => Box::new(cascade_v08::CascadeV08::new(o, params, rng)),
        "sota" => Box::new(sota::Sota::new(o, params, rng)),
        "cascade_v04" => Box::new(cascade_v04::CascadeV04::new(o, params, rng)),
        "cascade" => Box::new(cascade::Cascade::new(o, params, rng)),
        "cascade_v02" => Box::new(cascade_v02::Cascade::new(o, params, rng)),
        "krylov_magnus" => Box::new(krylov_magnus::KrylovMagnus::new(o, params)),
        "reparam_hmc" => Box::new(reparam_hmc::ReparamHmc::new(o, params)),
        "inla" => Box::new(inla::Inla::new(o, params)),
        "mbar" => Box::new(mbar::Mbar::new(o, params)),
        "mams" => Box::new(mams::Mams::new(o, params, rng)),
        "bps" => Box::new(bps::Bps::new(o, params, rng)),
        "teleport" => Box::new(teleport::Teleport::new(o, params)),
        "nested" => Box::new(nested::Nested::new(o, params, rng)),
        "sheaf_atlas" => Box::new(sheaf_atlas::SheafAtlas::new(o, params, rng)),
        "laguerre_sdot" => Box::new(laguerre_sdot::LaguerreSdot::new(o, params, rng)),
        "sticky_zigzag" => Box::new(sticky_zigzag::StickyZigZag::new(o, params, rng)),
        "fermi_sea" => Box::new(fermi_sea::FermiSea::new(o, params)),
        "enzyme_catalysis" => Box::new(enzyme_catalysis::EnzymeCatalysis::new(o, params, rng)),
        _ => return None,
    })
}
