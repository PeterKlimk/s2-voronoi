//! Floating-point helpers and the 8-lane SIMD backend seam.
//!
//! All explicit SIMD in the crate goes through the helpers in this module,
//! so the backend is swappable for benchmarking and portability:
//!
//! - default: the `wide` crate (explicit SIMD on stable Rust)
//! - `simd_scalar`: plain arrays relying on autovectorization (debugging /
//!   comparison; a few percent slower on generic targets)
//!
//! All backends are lane-wise only (no horizontal reductions), so results
//! are bit-identical across them (see tests/backend_fingerprint.rs).
//!
//! Backend-selection measurements and the retired nightly implementation are
//! recorded in `docs/performance.md#source-pinned-performance-decisions`.

/// Evaluate `a * b + c` with the crate's non-fused, two-rounding contract.
pub(crate) fn mul_add_unfused_f32(a: f32, b: f32, c: f32) -> f32 {
    a * b + c
}

/// Evaluate `a * b + c` with the crate's non-fused, two-rounding contract.
pub(crate) fn mul_add_unfused_f64(a: f64, b: f64, c: f64) -> f64 {
    a * b + c
}

pub(crate) fn dot3_f32(ax: f32, ay: f32, az: f32, bx: f32, by: f32, bz: f32) -> f32 {
    // Match the baseline left-associative order:
    //   (ax*bx + ay*by) + az*bz
    let ab = mul_add_unfused_f32(ax, bx, ay * by);
    mul_add_unfused_f32(az, bz, ab)
}

/// Squared chord length between two f32 points.
///
/// Neighbor ranking uses this instead of a dot product: `1 - dot` is
/// `d^2 / 2`, so an f32 dot loses all neighbor ordering once spacing
/// approaches `sqrt(f32::EPSILON)`. Coordinate differences of nearby points
/// are exact or nearly so, which keeps the *relative* error at a few ulps.
#[inline]
pub(crate) fn dist_sq3_f32(ax: f32, ay: f32, az: f32, bx: f32, by: f32, bz: f32) -> f32 {
    let (dx, dy, dz) = (ax - bx, ay - by, az - bz);
    (dx * dx + dy * dy) + dz * dz
}

/// Eight candidate points in SoA form, loaded once and dotted against many
/// queries (the load hoisting is load-bearing in the packed kNN hot loops).
pub(crate) struct PointChunk8 {
    x: backend::V,
    y: backend::V,
    z: backend::V,
}

/// Eight dot products; mask extraction is cheap and `to_array` is deferred
/// until a mask is known to be non-empty.
pub(crate) struct Dots8(backend::V);

impl PointChunk8 {
    #[inline]
    pub(crate) fn from_arrays(x: [f32; 8], y: [f32; 8], z: [f32; 8]) -> Self {
        Self {
            x: backend::load_array(x),
            y: backend::load_array(y),
            z: backend::load_array(z),
        }
    }

    #[inline]
    pub(crate) fn from_array_refs(x: &[f32; 8], y: &[f32; 8], z: &[f32; 8]) -> Self {
        Self::from_arrays(*x, *y, *z)
    }

    /// Lane-wise dot products against a broadcast query point.
    #[inline]
    pub(crate) fn dots(&self, qx: f32, qy: f32, qz: f32) -> Dots8 {
        Dots8(backend::dot3(self.x, self.y, self.z, qx, qy, qz))
    }

    /// Lane-wise squared chord lengths (see [`dist_sq3_f32`]).
    #[inline]
    pub(crate) fn dist_sqs(&self, qx: f32, qy: f32, qz: f32) -> Dots8 {
        Dots8(backend::dist_sq3(self.x, self.y, self.z, qx, qy, qz))
    }

    /// Measure two candidate chunks against one query, sharing its broadcast
    /// values. The packed ring walk consumes adjacent chunks this way so the
    /// query coordinates and threshold setup are paid once per 16 candidates.
    #[inline]
    pub(crate) fn dist_sqs_pair(&self, other: &Self, qx: f32, qy: f32, qz: f32) -> (Dots8, Dots8) {
        let (a, b) = backend::dist_sq3_pair(
            self.x, self.y, self.z, other.x, other.y, other.z, qx, qy, qz,
        );
        (Dots8(a), Dots8(b))
    }
}

impl Dots8 {
    /// Bitmask of lanes strictly below `threshold` (lane i -> bit i).
    #[inline]
    pub(crate) fn mask_lt(&self, threshold: f32) -> u32 {
        backend::mask_lt(self.0, threshold)
    }

    #[inline]
    pub(crate) fn to_array(&self) -> [f32; 8] {
        backend::to_array(self.0)
    }
}

/// Bitmask of lanes whose computed-f32 squared delta from `value` is
/// strictly below `threshold_squared`. This is the lane-wise form of the
/// weld detector's exact scalar gate:
///
/// `let d = value - values[i]; d * d < threshold_squared`
#[inline]
pub(crate) fn squared_deltas_mask_lt8(
    values: &[f32; 8],
    value: f32,
    threshold_squared: f32,
) -> u32 {
    backend::squared_deltas_mask_lt8(backend::load_array(*values), value, threshold_squared)
}

/// Convert eight positive finite inward-plane distances to conservative
/// lower bounds on the squared chord to anything outside (`chord >= sine`). The returned mask marks lanes where this interior
/// formula is valid; callers retain their geometric fallback for other lanes.
#[inline]
#[cfg(any(test, all(target_feature = "avx2", not(feature = "simd_scalar"))))]
pub(crate) fn interior_security_thresholds8(s_min: [f32; 8], pad: f32) -> ([f32; 8], u32) {
    backend::interior_security_thresholds8(backend::load_array(s_min), pad)
}

/// Signed distances of the first 8 polygon vertices to a half-plane
/// (`mul_add_unfused_f64(a, u, mul_add_unfused_f64(b, v, c))`, lane-exact with the scalar formula)
/// plus the inside bitmask (`d >= neg_eps`, lane i -> bit i).
///
/// Callers may pass slices longer than the live vertex count; lanes past it
/// compute on stale-but-finite data and must be masked off by the caller.
#[inline]
pub(crate) fn signed_dists_mask8(
    a: f64,
    b: f64,
    c: f64,
    us: &[f64; 8],
    vs: &[f64; 8],
    neg_eps: f64,
) -> ([f64; 8], u32) {
    backend::signed_dists_mask8(a, b, c, us, vs, neg_eps)
}

/// Like `signed_dists_mask8` but only evaluates the first four lanes — used by
/// the N <= 4 clip kernels (triangles/quads) to halve the SIMD distance eval.
/// Reads `us[0..4]`/`vs[0..4]`; the result is bit-identical to lanes 0..4 of
/// the eight-lane path.
#[inline]
pub(crate) fn signed_dists_mask4(
    a: f64,
    b: f64,
    c: f64,
    us: &[f64; 8],
    vs: &[f64; 8],
    neg_eps: f64,
) -> ([f64; 4], u32) {
    backend::signed_dists_mask4(a, b, c, us, vs, neg_eps)
}

#[cfg(not(feature = "simd_scalar"))]
mod backend {
    #[cfg(any(test, target_feature = "avx2"))]
    use wide::CmpLe;
    use wide::{f32x8, f64x4, CmpGe, CmpGt, CmpLt};

    pub(super) type V = f32x8;

    #[inline]
    pub(super) fn load_array(a: [f32; 8]) -> V {
        f32x8::from(a)
    }

    #[inline]
    pub(super) fn dot3(x: V, y: V, z: V, qx: f32, qy: f32, qz: f32) -> V {
        let qx = f32x8::splat(qx);
        let qy = f32x8::splat(qy);
        let qz = f32x8::splat(qz);
        (x * qx + y * qy) + z * qz
    }

    #[inline]
    pub(super) fn dist_sq3(x: V, y: V, z: V, qx: f32, qy: f32, qz: f32) -> V {
        let dx = x - f32x8::splat(qx);
        let dy = y - f32x8::splat(qy);
        let dz = z - f32x8::splat(qz);
        (dx * dx + dy * dy) + dz * dz
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dist_sq3_pair(
        ax: V,
        ay: V,
        az: V,
        bx: V,
        by: V,
        bz: V,
        qx: f32,
        qy: f32,
        qz: f32,
    ) -> (V, V) {
        let qx = f32x8::splat(qx);
        let qy = f32x8::splat(qy);
        let qz = f32x8::splat(qz);
        let (adx, ady, adz) = (ax - qx, ay - qy, az - qz);
        let (bdx, bdy, bdz) = (bx - qx, by - qy, bz - qz);
        (
            (adx * adx + ady * ady) + adz * adz,
            (bdx * bdx + bdy * bdy) + bdz * bdz,
        )
    }

    #[inline]
    pub(super) fn mask_lt(v: V, threshold: f32) -> u32 {
        v.cmp_lt(f32x8::splat(threshold)).move_mask() as u32 & 0xff
    }

    #[inline]
    pub(super) fn squared_deltas_mask_lt8(values: V, value: f32, threshold_squared: f32) -> u32 {
        let delta = f32x8::splat(value) - values;
        f32x8::splat(threshold_squared)
            .cmp_gt(delta * delta)
            .move_mask() as u32
            & 0xff
    }

    #[inline]
    pub(super) fn to_array(v: V) -> [f32; 8] {
        v.to_array()
    }

    #[inline]
    #[cfg(any(test, target_feature = "avx2"))]
    pub(super) fn interior_security_thresholds8(v: V, pad: f32) -> ([f32; 8], u32) {
        let zero = f32x8::ZERO;
        let valid = v.cmp_gt(zero) & v.abs().cmp_le(f32x8::splat(f32::MAX));
        let s = (v - f32x8::splat(pad)).max(zero).min(f32x8::ONE);
        let threshold = s * s;
        (threshold.to_array(), valid.move_mask() as u32 & 0xff)
    }

    #[inline]
    fn dists4(a: f64, b: f64, c: f64, u: f64x4, v: f64x4) -> f64x4 {
        f64x4::splat(a) * u + (f64x4::splat(b) * v + f64x4::splat(c))
    }

    #[inline]
    pub(super) fn signed_dists_mask8(
        a: f64,
        b: f64,
        c: f64,
        us: &[f64; 8],
        vs: &[f64; 8],
        neg_eps: f64,
    ) -> ([f64; 8], u32) {
        let u_lo = f64x4::from([us[0], us[1], us[2], us[3]]);
        let u_hi = f64x4::from([us[4], us[5], us[6], us[7]]);
        let v_lo = f64x4::from([vs[0], vs[1], vs[2], vs[3]]);
        let v_hi = f64x4::from([vs[4], vs[5], vs[6], vs[7]]);
        let d_lo = dists4(a, b, c, u_lo, v_lo);
        let d_hi = dists4(a, b, c, u_hi, v_hi);
        let eps4 = f64x4::splat(neg_eps);
        let mask = (d_lo.cmp_ge(eps4).move_mask() as u32 & 0xf)
            | ((d_hi.cmp_ge(eps4).move_mask() as u32 & 0xf) << 4);
        let lo = d_lo.to_array();
        let hi = d_hi.to_array();
        (
            [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]],
            mask,
        )
    }

    /// Four-lane twin of `signed_dists_mask8` for clipping polygons with
    /// N <= 4 (triangles/quads): one `f64x4` instead of two, bit-identical to
    /// lanes 0..4 of the eight-lane path. Only `us[0..4]`/`vs[0..4]` are read.
    #[inline]
    pub(super) fn signed_dists_mask4(
        a: f64,
        b: f64,
        c: f64,
        us: &[f64; 8],
        vs: &[f64; 8],
        neg_eps: f64,
    ) -> ([f64; 4], u32) {
        let u = f64x4::from([us[0], us[1], us[2], us[3]]);
        let v = f64x4::from([vs[0], vs[1], vs[2], vs[3]]);
        let d = dists4(a, b, c, u, v);
        let mask = d.cmp_ge(f64x4::splat(neg_eps)).move_mask() as u32 & 0xf;
        (d.to_array(), mask)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        dist_sq3_f32, interior_security_thresholds8, squared_deltas_mask_lt8, PointChunk8,
    };

    #[test]
    fn point_chunk_dot_and_strict_mask_match_scalar_at_adjacent_thresholds() {
        let xs = [
            1.0,
            -1.0,
            0.577_350_26,
            -0.577_350_26,
            0.999_999_94,
            1.0e-7,
            -0.75,
            0.3125,
        ];
        let ys = [
            0.0,
            1.0e-7,
            -0.577_350_26,
            0.577_350_26,
            -3.0e-4,
            -1.0,
            0.5,
            -0.9375,
        ];
        let zs = [
            1.0e-7,
            0.0,
            0.577_350_26,
            0.577_350_26,
            2.0e-4,
            3.0e-7,
            -0.433_012_7,
            0.15625,
        ];
        let (qx, qy, qz) = (0.577_350_26, -0.707_106_77, 0.408_248_3);
        let dots = PointChunk8::from_arrays(xs, ys, zs).dist_sqs(qx, qy, qz);
        let other = PointChunk8::from_arrays(zs, xs, ys);
        let (paired_dots, paired_other) =
            PointChunk8::from_arrays(xs, ys, zs).dist_sqs_pair(&other, qx, qy, qz);
        let lanes = dots.to_array();

        assert_eq!(paired_dots.to_array(), lanes);
        assert_eq!(
            paired_other.to_array(),
            other.dist_sqs(qx, qy, qz).to_array()
        );

        for lane in 0..8 {
            let scalar = dist_sq3_f32(xs[lane], ys[lane], zs[lane], qx, qy, qz);
            assert_eq!(lanes[lane].to_bits(), scalar.to_bits(), "lane {lane}");

            let bit = 1u32 << lane;
            assert_eq!(dots.mask_lt(scalar.next_down()) & bit, 0, "lane {lane}");
            assert_eq!(dots.mask_lt(scalar) & bit, 0, "lane {lane}");
            assert_ne!(dots.mask_lt(scalar.next_up()) & bit, 0, "lane {lane}");
        }
    }

    #[test]
    fn interior_security_simd_matches_scalar_and_marks_fallback_lanes() {
        let pad = crate::tolerances::GRID_PLANE_PAD;
        let input = [
            0.5,
            pad * 0.5,
            1.0,
            2.0,
            f32::MIN_POSITIVE,
            0.0,
            -0.25,
            f32::INFINITY,
        ];
        let (actual, mask) = interior_security_thresholds8(input, pad);
        assert_eq!(mask, 0b0001_1111);
        for lane in 0..5 {
            let s = (input[lane] - pad).clamp(0.0, 1.0);
            let expected = s * s;
            assert_eq!(actual[lane].to_bits(), expected.to_bits(), "lane {lane}");
        }

        let (_, nan_mask) = interior_security_thresholds8([f32::NAN; 8], pad);
        assert_eq!(nan_mask, 0);
    }

    #[test]
    fn squared_delta_mask_matches_the_strict_scalar_predicate() {
        let threshold = 0.25f32;
        let threshold_squared = threshold * threshold;
        let value = 0.5f32;
        let values = [
            value,
            value + threshold_squared.sqrt().next_down(),
            value + threshold,
            value + threshold.next_up(),
            value - threshold.next_down(),
            value - threshold,
            value - threshold.next_up(),
            f32::NAN,
        ];
        let mask = squared_deltas_mask_lt8(&values, value, threshold_squared);
        for (lane, &candidate) in values.iter().enumerate() {
            let delta = value - candidate;
            let expected = delta * delta < threshold_squared;
            assert_eq!((mask & (1 << lane)) != 0, expected, "lane {lane}");
        }
    }
}

#[cfg(feature = "simd_scalar")]
mod backend {
    pub(super) type V = [f32; 8];

    #[inline]
    pub(super) fn load_array(a: [f32; 8]) -> V {
        a
    }

    #[inline]
    pub(super) fn dot3(x: V, y: V, z: V, qx: f32, qy: f32, qz: f32) -> V {
        let mut out = [0.0f32; 8];
        for i in 0..8 {
            out[i] = super::mul_add_unfused_f32(
                z[i],
                qz,
                super::mul_add_unfused_f32(x[i], qx, y[i] * qy),
            );
        }
        out
    }

    #[inline]
    pub(super) fn dist_sq3(x: V, y: V, z: V, qx: f32, qy: f32, qz: f32) -> V {
        std::array::from_fn(|i| super::dist_sq3_f32(x[i], y[i], z[i], qx, qy, qz))
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dist_sq3_pair(
        ax: V,
        ay: V,
        az: V,
        bx: V,
        by: V,
        bz: V,
        qx: f32,
        qy: f32,
        qz: f32,
    ) -> (V, V) {
        (
            dist_sq3(ax, ay, az, qx, qy, qz),
            dist_sq3(bx, by, bz, qx, qy, qz),
        )
    }

    #[inline]
    pub(super) fn mask_lt(v: V, threshold: f32) -> u32 {
        let mut bits = 0u32;
        for (i, &d) in v.iter().enumerate() {
            bits |= u32::from(d < threshold) << i;
        }
        bits
    }

    #[inline]
    pub(super) fn squared_deltas_mask_lt8(values: V, value: f32, threshold_squared: f32) -> u32 {
        let mut bits = 0u32;
        for (i, &candidate) in values.iter().enumerate() {
            let delta = value - candidate;
            bits |= u32::from(delta * delta < threshold_squared) << i;
        }
        bits
    }

    #[inline]
    pub(super) fn to_array(v: V) -> [f32; 8] {
        v
    }

    #[inline]
    #[cfg(test)]
    pub(super) fn interior_security_thresholds8(v: V, pad: f32) -> ([f32; 8], u32) {
        let mut out = [0.0; 8];
        let mut valid = 0u32;
        for i in 0..8 {
            if v[i] > 0.0 && v[i].is_finite() {
                let s = (v[i] - pad).clamp(0.0, 1.0);
                out[i] = s * s;
                valid |= 1 << i;
            }
        }
        (out, valid)
    }

    #[inline]
    pub(super) fn signed_dists_mask8(
        a: f64,
        b: f64,
        c: f64,
        us: &[f64; 8],
        vs: &[f64; 8],
        neg_eps: f64,
    ) -> ([f64; 8], u32) {
        let mut dists = [0.0f64; 8];
        let mut mask = 0u32;
        for i in 0..8 {
            let d = super::mul_add_unfused_f64(a, us[i], super::mul_add_unfused_f64(b, vs[i], c));
            dists[i] = d;
            mask |= u32::from(d >= neg_eps) << i;
        }
        (dists, mask)
    }

    /// Four-lane twin of `signed_dists_mask8` (scalar backend); see the wide
    /// backend's version. Bit-identical to lanes 0..4 of the eight-lane path.
    #[inline]
    pub(super) fn signed_dists_mask4(
        a: f64,
        b: f64,
        c: f64,
        us: &[f64; 8],
        vs: &[f64; 8],
        neg_eps: f64,
    ) -> ([f64; 4], u32) {
        let mut dists = [0.0f64; 4];
        let mut mask = 0u32;
        for i in 0..4 {
            let d = super::mul_add_unfused_f64(a, us[i], super::mul_add_unfused_f64(b, vs[i], c));
            dists[i] = d;
            mask |= u32::from(d >= neg_eps) << i;
        }
        (dists, mask)
    }
}
/// Four independent gnomonic projections, normalized in f64 and rounded once.
///
/// Arithmetic order matches the scalar extractor. The mask marks squared lengths
/// in `min_len2..=f32::MAX`; callers must mask off unused lanes. Norms are returned
/// for the checked scalar oracle and optimized away in production callers.
#[cfg(any(test, all(target_feature = "avx2", not(feature = "simd_scalar"))))]
#[inline]
pub(crate) fn project_normalize4(
    g: [f64; 3],
    t1: [f64; 3],
    t2: [f64; 3],
    us: [f64; 4],
    vs: [f64; 4],
    min_len2: f64,
) -> ([[f32; 4]; 3], [f64; 4], u32) {
    #[cfg(not(feature = "simd_scalar"))]
    {
        use wide::{f64x4, CmpGe, CmpLe};
        let u = f64x4::from(us);
        let v = f64x4::from(vs);
        let x = u * f64x4::splat(t1[0]) + (v * f64x4::splat(t2[0]) + f64x4::splat(g[0]));
        let y = u * f64x4::splat(t1[1]) + (v * f64x4::splat(t2[1]) + f64x4::splat(g[1]));
        let z = u * f64x4::splat(t1[2]) + (v * f64x4::splat(t2[2]) + f64x4::splat(g[2]));
        let len2 = (x * x + y * y) + z * z;
        let inv = f64x4::splat(1.0) / len2.sqrt();
        let valid = (len2.cmp_ge(f64x4::splat(min_len2))
            & len2.cmp_le(f64x4::splat(f32::MAX as f64)))
        .move_mask() as u32;
        (
            [
                (x * inv).to_array().map(|v| v as f32),
                (y * inv).to_array().map(|v| v as f32),
                (z * inv).to_array().map(|v| v as f32),
            ],
            len2.to_array(),
            valid,
        )
    }
    #[cfg(feature = "simd_scalar")]
    {
        let mut xyz = [[0.0; 4]; 3];
        let mut norms = [0.0; 4];
        for i in 0..4 {
            let x = us[i] * t1[0] + (vs[i] * t2[0] + g[0]);
            let y = us[i] * t1[1] + (vs[i] * t2[1] + g[1]);
            let z = us[i] * t1[2] + (vs[i] * t2[2] + g[2]);
            let len2 = (x * x + y * y) + z * z;
            let inv = len2.sqrt().recip();
            xyz[0][i] = (x * inv) as f32;
            xyz[1][i] = (y * inv) as f32;
            xyz[2][i] = (z * inv) as f32;
            norms[i] = len2;
        }
        let valid = norms.iter().enumerate().fold(0, |mask, (i, n)| {
            mask | (u32::from((min_len2..=f32::MAX as f64).contains(n)) << i)
        });
        (xyz, norms, valid)
    }
}

#[cfg(test)]
mod projection_tests {
    use super::project_normalize4;

    #[test]
    fn batched_projection_matches_scalar_bits_and_validity() {
        let min_len2 = crate::tolerances::EXTRACT_DEGENERATE_LEN2 as f64;
        let mut state = 0xdcc21f592834701bu64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state as i64 as f64) / (i64::MAX as f64)
        };
        for _ in 0..1024 {
            let g = std::array::from_fn(|_| next());
            let t1 = std::array::from_fn(|_| next());
            let t2 = std::array::from_fn(|_| next());
            let us = std::array::from_fn(|_| next() * 100.0);
            let vs = std::array::from_fn(|_| next() * 100.0);
            let (xyz, norms, mask) = project_normalize4(g, t1, t2, us, vs, min_len2);
            for i in 0..4 {
                let source = glam::DVec3::from_array(std::array::from_fn(|axis| {
                    super::mul_add_unfused_f64(
                        us[i],
                        t1[axis],
                        super::mul_add_unfused_f64(vs[i], t2[axis], g[axis]),
                    )
                }));
                let norm = source.length_squared();
                assert_eq!(norms[i].to_bits(), norm.to_bits());
                let valid = (min_len2..=f32::MAX as f64).contains(&norm);
                assert_eq!(mask & (1 << i) != 0, valid);
                if valid {
                    let expected =
                        crate::types::canonical_vec3_from_dvec3_with_len_squared(source, norm);
                    assert_eq!(
                        [xyz[0][i], xyz[1][i], xyz[2][i]].map(f32::to_bits),
                        expected.to_array().map(f32::to_bits)
                    );
                }
            }
        }
        for us in [
            [0.0, -0.0, f64::INFINITY, f64::NAN],
            [1.0, 1e-15, 1e20, f64::MAX],
            [
                min_len2.sqrt().next_down(),
                min_len2.sqrt(),
                min_len2.sqrt().next_up(),
                1.0,
            ],
        ] {
            let (xyz, norms, mask) = project_normalize4(
                [0.0; 3],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                us,
                [0.0; 4],
                min_len2,
            );
            for i in 0..4 {
                let source = glam::DVec3::new(us[i] + 0.0, us[i] * 0.0, us[i] * 0.0);
                let norm = source.length_squared();
                assert_eq!(
                    mask & (1 << i) != 0,
                    (min_len2..=f32::MAX as f64).contains(&norm)
                );
                if mask & (1 << i) != 0 {
                    assert_eq!(norms[i].to_bits(), norm.to_bits());
                    let expected =
                        crate::types::canonical_vec3_from_dvec3_with_len_squared(source, norm);
                    assert_eq!(
                        [xyz[0][i], xyz[1][i], xyz[2][i]].map(f32::to_bits),
                        expected.to_array().map(f32::to_bits)
                    );
                }
            }
        }
    }
}
