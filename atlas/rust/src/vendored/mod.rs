//! Paper 04 (`levy_curl`) and Paper 07 (`compiler_reparam`) kernels vendored from
//! `numenomics-algo` prior to their removal in Numenomics v0.8.0 (PR #190), so the
//! Inference Atlas retains those interactive samplers while pinning the released
//! `numenomics-*` v0.8.0 crates.
#![allow(
    dead_code,
    unexpected_cfgs,
    unused_imports,
    clippy::all,
    clippy::pedantic
)]

pub(crate) mod math;

pub mod compiler_reparam;
pub mod levy_curl;
