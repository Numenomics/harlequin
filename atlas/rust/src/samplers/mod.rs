//! Method registry. Each method lives in its own module and implements `core::Sampler`.
//! `params` are the two slider values from the page; a non-finite value means "default".

use crate::core::{Oracle, Sampler};
use crate::rng::Rng;

pub mod ald_ale_conformal_shells;
pub mod att_psm;
pub mod beckmann_coulomb;
pub mod bohmian_pilot_wave;
pub mod bps;
pub mod breathing_mass_barostat;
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
pub mod lifted_ecmc_wolff_cluster;
pub mod litho_ilt;
pub mod lorentz_magnetic_hmc;
pub mod mams;
pub mod nested;
pub mod nuts;
pub mod pathfinder;
pub mod physarum_slime_mold;
pub mod pilot;
pub mod quark_chromodynamics;
pub mod reparam_hmc;
pub mod ring_polymer;
pub mod romanesco_phyllotaxis;
pub mod rwm;
pub mod slice_billiards;
pub mod smc;
pub mod smo_sadp;
pub mod snell_billiard;
pub mod sticky_zigzag;
pub mod svgd;
pub mod weights;
pub mod zonotope_cftp;

/// Every method key the page may request.
pub const METHOD_KEYS: &[&str] = &[
    "rwm", "hmc", "nuts", "mams", "lorentz_magnetic_hmc", "breathing_mass_barostat",
    "slice_billiards", "snell_billiard", "bps", "sticky_zigzag", "lifted_ecmc_wolff_cluster",
    "smc", "svgd", "nested", "flat_histogram", "kelvin_mobius",
    "bohmian_pilot_wave", "ring_polymer", "quark_chromodynamics", "zonotope_cftp",
    "pathfinder", "jet_is", "laguerre_sdot", "fermi_sea", "inla", "crown_os",
    "beckmann_coulomb", "att_psm", "litho_ilt", "smo_sadp",
    "physarum_slime_mold", "romanesco_phyllotaxis", "ald_ale_conformal_shells",
    "cascade_v08", "reparam_hmc", "coalescence", "levy_curl",
];

pub fn build(key: &str, o: &Oracle, params: [f64; 2], rng: &mut Rng) -> Option<Box<dyn Sampler>> {
    Some(match key {
        "nuts" => Box::new(nuts::Nuts::new(o, params)),
        "hmc" => Box::new(hmc::Hmc::new(o, params)),
        "rwm" => Box::new(rwm::Rwm::new(o, params)),
        "coalescence" => Box::new(coalescence::Coalescence::new(o, params, rng)),
        "jet_is" => Box::new(jet_is::JetIs::new(o, params, rng)),
        "crown_os" => Box::new(crown_os::CrownOs::new(o, params)),
        "levy_curl" => Box::new(levy_curl::LevyCurl::new(o, params, rng)),
        "cascade_v08" => Box::new(cascade_v08::CascadeV08::new(o, params, rng)),
        "reparam_hmc" => Box::new(reparam_hmc::ReparamHmc::new(o, params)),
        "inla" => Box::new(inla::Inla::new(o, params)),
        "mams" => Box::new(mams::Mams::new(o, params, rng)),
        "bps" => Box::new(bps::Bps::new(o, params, rng)),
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
        "bohmian_pilot_wave" => Box::new(bohmian_pilot_wave::BohmianPilotWave::new(o, params)),
        "physarum_slime_mold" => Box::new(physarum_slime_mold::PhysarumSlimeMold::new(o, params)),
        "ring_polymer" => Box::new(ring_polymer::RingPolymer::new(o, params)),
        "lorentz_magnetic_hmc" => Box::new(lorentz_magnetic_hmc::LorentzMagneticHmc::new(o, params)),
        "romanesco_phyllotaxis" => Box::new(romanesco_phyllotaxis::RomanescoPhyllotaxis::new(o, params)),
        "breathing_mass_barostat" => Box::new(breathing_mass_barostat::BreathingMassBarostat::new(o, params)),
        "quark_chromodynamics" => Box::new(quark_chromodynamics::QuarkChromodynamics::new(o, params)),
        "zonotope_cftp" => Box::new(zonotope_cftp::ZonotopeCftp::new(o, params)),
        "lifted_ecmc_wolff_cluster" => Box::new(lifted_ecmc_wolff_cluster::LiftedEcmcWolff::new(o, params, rng)),
        "ald_ale_conformal_shells" => Box::new(ald_ale_conformal_shells::AldAleConformalShells::new(o, params)),
        _ => return None,
    })
}
