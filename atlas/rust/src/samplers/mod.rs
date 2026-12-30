//! Method registry. Each method lives in its own module and implements `core::Sampler`.
//! `params` are the two slider values from the page; a non-finite value means "default".

use crate::core::{Oracle, Sampler};
use crate::rng::Rng;

pub mod att_psm;
pub mod beckmann_coulomb;
pub mod bps;
pub mod cascade_v04;
pub mod cascade_v08;
pub mod coalescence;
pub mod crown_os;
pub mod fermi_sea;
pub mod flat_histogram;
pub mod hmc;
pub mod inla;
pub mod jet_is;
pub mod kelvin_mobius;
pub mod laguerre_sdot;
pub mod levy_curl;
pub mod litho_ilt;
pub mod mams;
pub mod mbar;
pub mod nested;
pub mod nuts;
pub mod pathfinder;
pub mod pilot;
pub mod psis_is;
pub mod reparam_hmc;
pub mod rwm;
pub mod slice_billiards;
pub mod smc;
pub mod smo_sadp;
pub mod snell_billiard;
pub mod speculative;
pub mod sticky_zigzag;
pub mod svgd;
pub mod teleport;

/// Every method key the page may request.
pub const METHOD_KEYS: &[&str] = &[
    "rwm", "hmc", "nuts", "mams", "slice_billiards", "snell_billiard", "bps", "sticky_zigzag",
    "smc", "svgd", "nested", "flat_histogram", "teleport", "kelvin_mobius", "mbar",
    "pathfinder", "psis_is", "jet_is", "laguerre_sdot", "fermi_sea", "inla", "crown_os",
    "beckmann_coulomb", "att_psm", "litho_ilt", "smo_sadp",
    "cascade_v08", "cascade_v04", "reparam_hmc", "coalescence", "speculative", "levy_curl",
];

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
        "cascade_v04" => Box::new(cascade_v04::CascadeV04::new(o, params, rng)),
        "reparam_hmc" => Box::new(reparam_hmc::ReparamHmc::new(o, params)),
        "inla" => Box::new(inla::Inla::new(o, params)),
        "mbar" => Box::new(mbar::Mbar::new(o, params)),
        "mams" => Box::new(mams::Mams::new(o, params, rng)),
        "bps" => Box::new(bps::Bps::new(o, params, rng)),
        "teleport" => Box::new(teleport::Teleport::new(o, params)),
        "nested" => Box::new(nested::Nested::new(o, params, rng)),
        "laguerre_sdot" => Box::new(laguerre_sdot::LaguerreSdot::new(o, params, rng)),
        "sticky_zigzag" => Box::new(sticky_zigzag::StickyZigZag::new(o, params, rng)),
        "fermi_sea" => Box::new(fermi_sea::FermiSea::new(o, params)),
        "smc" => Box::new(smc::Smc::new(o, params)),
        "slice_billiards" => Box::new(slice_billiards::SliceBilliards::new(o, params)),
        "svgd" => Box::new(svgd::Svgd::new(o, params)),
        "pathfinder" => Box::new(pathfinder::Pathfinder::new(o, params, rng)),
        "flat_histogram" => Box::new(flat_histogram::FlatHistogram::new(o, params)),
        "snell_billiard" => Box::new(snell_billiard::SnellBilliard::new(o, params)),
        "kelvin_mobius" => Box::new(kelvin_mobius::KelvinMobius::new(o, params)),
        "beckmann_coulomb" => Box::new(beckmann_coulomb::BeckmannCoulomb::new(o, params)),
        "att_psm" => Box::new(att_psm::AttPsm::new(o, params)),
        "litho_ilt" => Box::new(litho_ilt::LithoIlt::new(o, params)),
        "smo_sadp" => Box::new(smo_sadp::SmoSadp::new(o, params)),
        _ => return None,
    })
}
