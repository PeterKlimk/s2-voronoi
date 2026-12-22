//! Internal behavior and performance policy configuration.
//!
//! This module centralizes the crate's behavior-preserving tuning knobs so
//! implementation code can depend on named policy decisions instead of
//! scattered constants.

/// Realized normal-direction joggle used by `DegenerateMode::PerturbCoplanar`.
///
/// This dimensionless `f64` coefficient scales a stable signed value before
/// adding the plane normal and renormalizing the point. Its maximum magnitude
/// is approximately the angular offset in radians. This is an output-changing
/// robust-mode policy, not a coplanarity acceptance tolerance.
pub(crate) const COPLANAR_PERTURBATION_SCALE: f64 = 1.0e-2;

/// Absolute x-component below which an `f64` direction uses the X axis as a
/// well-separated reference; otherwise it uses Y. This is a deterministic
/// basis-conditioning policy, not a geometric acceptance tolerance.
pub(crate) const REFERENCE_AXIS_COMPONENT_SWITCH_F64: f64 = 0.9;

/// Target mean generators per point-locator grid cell.
pub(crate) const LOCATOR_GRID_TARGET_DENSITY: f64 = 16.0;
