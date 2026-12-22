//! Central registry of the crate's numerical tolerances.
//!
//! Every value here is **empirical**: tuned against the validator, the
//! adversarial corpus, and the coincidence margin probes
//! (`tests/coincidence_probes.rs`), not derived from error analysis. None of
//! them decides topology, which `tiled` settles with exact predicates.
//!
//! Grouped by pipeline stage. When changing any value, re-run the
//! coincidence probes to detect resolvability-boundary drift, and the
//! adversarial + fuzz suites.

// === Welding (coincident-generator preprocessing) ===

/// Treat generators as coincident when their dot product differs from 1 by
/// this amount. For unit vectors, `1 - dot ≈ (distance^2) / 2`; derived from
/// f32 rounding on normalized inputs with a small safety multiplier. This is
/// only for duplicate-generator handling; it does not address vertex
/// degeneracy.
pub(crate) const COINCIDENT_DOT_TOL: f32 = 64.0 * f32::EPSILON * f32::EPSILON;

/// Squared Euclidean distance threshold for coincident generators.
#[inline]
pub(crate) const fn coincident_distance_sq() -> f32 {
    2.0 * COINCIDENT_DOT_TOL
}

/// Euclidean distance threshold for coincident generators.
#[inline]
pub(crate) fn coincident_distance() -> f32 {
    coincident_distance_sq().sqrt()
}

/// Default weld radius (chord distance) for `PreprocessMode::Weld`.
///
/// Generators closer than this are welded into one cell before construction.
/// The value is the coincident-distance floor (~1.4e-6). Topology is exact at
/// any separation, but cells around generators ~1e-7 apart can round to fewer
/// than three distinct f32 vertices. This radius stays an order of magnitude
/// above that and far below the point spacing of any realistic well-spaced
/// input (~1e-6 spacing requires ~1e13 uniform points).
#[inline]
pub(crate) fn weld_radius() -> f32 {
    coincident_distance()
}

// === Degenerate-input compatibility classification ===

/// Maximum absolute point residual from the candidate great-circle plane.
///
/// For normalized inputs the dimensionless `f64` dot residual is the sine of
/// the off-plane angle. The compatibility classifier rejects the candidate
/// when the maximum residual is `>` this value; equality remains accepted.
pub(crate) const NEAR_GREAT_CIRCLE_MAX_PLANE_SIN_TOL: f64 = 2.0e-6;

/// Maximum root-mean-square point residual from the candidate great-circle
/// plane.
///
/// This is the dimensionless `f64` RMS of the same sine/dot residuals. The
/// compatibility classifier rejects the candidate when the RMS residual is
/// `>` this value; equality remains accepted. It is an independent aggregate
/// criterion, not a derived fraction of the maximum-residual tolerance.
pub(crate) const NEAR_GREAT_CIRCLE_RMS_PLANE_SIN_TOL: f64 = 5.0e-7;

// === Owner-conditioned spherical arcs ===

/// Maximum absolute endpoint residual from the owner-defined bisector plane.
///
/// For normalized inputs the dimensionless dot residual is the sine of the
/// off-plane angle. An owner-conditioned arc is rejected as inconsistent when
/// its maximum endpoint residual is `>` this value; equality remains valid.
pub(crate) const OWNER_ARC_PLANE_SIN_TOL: f64 = 2.0e-6;

/// Unsigned endpoint-cross sine at or below which an opposite-facing
/// owner-conditioned arc is classified as exactly pi and therefore ambiguous.
///
/// The exact-pi classification requires both `cosine < 0` and
/// `unsigned_sine <=` this dimensionless `f64` threshold.
pub(crate) const OWNER_ARC_EXACT_PI_SIN_TOL: f64 = 1.0e-12;

// === Geometric measures ===

/// Edge-cross length at or below which the spherical centroid integral skips
/// an edge rather than dividing by its cross length.
///
/// For unit endpoints this dimensionless `f64` magnitude is the unsigned sine
/// of the edge angle. The `<=` boundary deliberately treats one machine
/// epsilon as degenerate.
pub(crate) const CENTROID_EDGE_CROSS_LEN_FLOOR: f64 = f64::EPSILON;

/// Accumulated centroid-integral length at or below which the cell generator
/// is returned instead of normalizing the integral direction.
///
/// The comparison is performed in `f64` with `<=`. This fallback guard is
/// independent of the per-edge cross-length floor even though both currently
/// use one machine epsilon.
pub(crate) const CENTROID_INTEGRAL_LEN_FLOOR: f64 = f64::EPSILON;

// === Cube-grid conservative bounds ===

/// Angular inflation applied to per-cell cap sin-radii when precomputing
/// conservative cell bounds. This covers the forward-map/grid-wall
/// association error after the geometric corner radius is evaluated directly
/// in promoted f64 arithmetic.
pub(crate) const GRID_CAP_ANGULAR_PAD: f32 = 1e-5;

/// Relative deflation of squared-chord lower bounds derived from cell caps.
/// Ranking uses the raw f32 squared chord between once-rounded canonical
/// points, whose error against the ideal spherical chord is purely relative:
/// two norm slacks plus a few f32 roundings. A relative pad stays negligible
/// at every point spacing, unlike an absolute one.
pub(crate) const GRID_DIST_SQ_RELATIVE_PAD: f64 = 16.0 * f32::EPSILON as f64;

// === Validation (exact-invariant checks) ===

/// On-sphere check for output vertices. Loose relative to working precision
/// because vertices pass through f32 storage; this bounds representation error, not algorithm error.
pub(crate) const VERTEX_ON_SPHERE_EPS: f32 = 1e-4;

/// Edge endpoints with dot below `-1 + this` enter the near-pi conditioning
/// path. The endpoint cross product is unreliable in this band, so validation
/// uses the two owning generators to recover the supporting bisector plane.
/// This threshold does not by itself make an edge invalid.
pub(crate) const ANTIPODAL_DOT_EPS: f32 = 1e-5;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weld_radius_band() {
        let r = weld_radius();
        assert!(
            (1.0e-6..2.0e-6).contains(&r),
            "weld radius {r} should sit in the ~1e-6 band backed by the margin data"
        );
        assert!(r >= coincident_distance());
    }
}
