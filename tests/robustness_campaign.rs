#![cfg(feature = "manual_probes")]
//! Robustness evidence campaign (ignored by default): drive many seeds,
//! sizes, and distributions through `compute_with_report` and record, per
//! input, strict validity and peak memory.
//!
//! Motivation: the evidence for valid output must not rest on the handful of
//! historically known sites. Every new natural input either reaches
//! strict validity or surfaces a defect
//! class we have not characterized — which is exactly what we want to find
//! here rather than in the field.
//!
//! ## Execution model: ONE PROCESS PER CASE
//!
//! Running the whole sweep in a single process OOMs small-RAM boxes — not
//! because any one build is large (3M peaks at ~2.3 GB; memory is ~linear,
//! ~0.65 KB/point) but because glibc does not return freed arenas to the OS
//! between builds, so dozens of sequential builds pin a high-water mark
//! that climbs into swap-thrash and the OOM killer. The fix is process
//! isolation: each case runs in its own process via `campaign_case`
//! (parameterized by env vars), so the OS reclaims fully between cases and
//! peak RSS is bounded to a single build. `scripts/robustness_campaign.sh`
//! is the driver; it builds this binary once and invokes it per case.
//!
//! Run the full campaign:
//!   ./scripts/robustness_campaign.sh
//!
//! Run one case by hand:
//!   VORONOI_MESH_CASE_DIST=uniform VORONOI_MESH_CASE_N=2000000 VORONOI_MESH_CASE_SEED=1 \
//!     cargo test --release --features manual_probes --test robustness_campaign -- --ignored \
//!     campaign_case --nocapture

mod support;

use support::points::*;
use voronoi_mesh::{compute_with_report, VoronoiConfig};

/// Process peak RSS (high-water mark) in MB, from /proc/self/status.
fn peak_rss_mb() -> u64 {
    read_status_kb("VmHWM").map(|kb| kb / 1024).unwrap_or(0)
}

/// Current process RSS in MB, from /proc/self/status.
fn rss_mb() -> u64 {
    read_status_kb("VmRSS").map(|kb| kb / 1024).unwrap_or(0)
}

fn read_status_kb(field: &str) -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    s.lines()
        .find(|l| l.starts_with(field))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|kb| kb.parse::<u64>().ok())
}

fn env_str(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

fn env_parse<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Build the point set for a named distribution. `n` is the point count
/// (group count for `cocircular`, which emits 4*n points); `param` is the
/// distribution's shape knob (cap radius, perturbation, jitter), ignored by
/// `uniform`.
fn make_points(dist: &str, n: usize, seed: u64, param: f32) -> Vec<TestPoint> {
    match dist {
        "uniform" => random_sphere_points(n, seed),
        "clustered" => clustered_cap_points(n, param, seed),
        "bimodal" => bimodal_density_points(n, param, seed),
        "cube" => cube_vertex_stress_points(n, param, seed),
        "cocircular" => near_cocircular_stress_points(n, param, seed),
        "fibonacci" => fibonacci_sphere_points(n, param, seed),
        // `param` is the cap fraction; the only distribution dense enough to
        // drive the contested near-cocircular regime (which now errors loudly
        // per the valid-or-error contract).
        "mega" => mega_points(n, param, seed),
        // Clean structured quad grid: O(n) high-degree vertices at normal
        // density — the high-degeneracy/reconcile-load regime.
        "grid" => cubed_sphere_points(n, seed),
        other => panic!("unknown VORONOI_MESH_CASE_DIST '{other}'"),
    }
}

/// One campaign case, parameterized entirely by environment so the driver
/// script can fork a fresh process per case:
///   VORONOI_MESH_CASE_DIST  (uniform|clustered|bimodal|cube|cocircular|fibonacci|mega)
///   VORONOI_MESH_CASE_N     point count (group count for cocircular)
///   VORONOI_MESH_CASE_SEED  rng seed
///   VORONOI_MESH_CASE_PARAM shape knob (f32; default 0.3 — for mega it is the cap fraction)
///
/// Emits a single machine-parseable `CASERESULT` line. Every matrix case is a
/// supported finite/default-preprocessed input and therefore must succeed,
/// validate strictly. Errors are campaign failures, not accepted outcomes.
#[test]
#[ignore]
fn campaign_case() {
    let dist = env_str("VORONOI_MESH_CASE_DIST", "uniform");
    let n: usize = env_parse("VORONOI_MESH_CASE_N", 1_000_000usize);
    let seed: u64 = env_parse("VORONOI_MESH_CASE_SEED", 1u64);
    let param: f32 = env_parse("VORONOI_MESH_CASE_PARAM", 0.3f32);

    let points = make_points(&dist, n, seed, param);
    let actual_n = points.len();

    match compute_with_report(&points, VoronoiConfig::default()) {
        Ok(out) => {
            let valid = out.report.validation.is_strictly_valid();
            println!(
                "CASERESULT dist={dist} n={actual_n} seed={seed} param={param} \
                 result=ok valid={valid} peak_mb={}",
                peak_rss_mb()
            );
            assert!(
                valid,
                "{dist} n={actual_n} seed={seed}: default pipeline did not produce a \
                 strictly valid diagram: {}",
                out.report.validation.headline()
            );
        }
        Err(e) => {
            println!(
                "CASERESULT dist={dist} n={actual_n} seed={seed} param={param} \
                 result=err valid=- peak_mb={} error={e:?}",
                peak_rss_mb()
            );
            panic!("{dist} n={actual_n} seed={seed}: supported campaign case failed: {e}");
        }
    }
}

/// Memory-accumulation diagnostic: build several moderate diagrams in ONE
/// process, printing RSS after each. Flat RSS => per-case memory; rising
/// RSS => the process is not returning freed memory between cases (glibc
/// arena retention / fragmentation), the reason the campaign uses one
/// process per case. Bounded to 1M x 6 so peak stays well under any ceiling.
#[test]
#[ignore]
fn diag_memory_accumulation() {
    println!("baseline RSS: {} MB", rss_mb());
    for i in 0..6 {
        let pts = random_sphere_points(1_000_000, (i + 1) as u64);
        let out = compute_with_report(&pts, VoronoiConfig::default()).expect("compute");
        drop(out);
        drop(pts);
        println!("after build {} (1m s{}): RSS {} MB", i + 1, i + 1, rss_mb());
    }
    println!("final RSS: {} MB, peak {} MB", rss_mb(), peak_rss_mb());
}

#[test]
#[ignore]
fn diag_single_build_peak() {
    let n: usize = env_parse("VORONOI_MESH_CASE_N", 1_000_000usize);
    let pts = random_sphere_points(n, 1);
    let out = compute_with_report(&pts, VoronoiConfig::default()).expect("compute");
    let valid = out.report.validation.is_strictly_valid();
    println!(
        "PEAKPROBE n={n} peak_rss={} MB valid={valid}",
        peak_rss_mb()
    );
}
