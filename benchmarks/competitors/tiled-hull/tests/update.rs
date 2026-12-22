use bench_tiled_hull::{
    compute,
    update::{Moving, Step},
    verify::{audit, Audit},
    Diagram,
};

fn unit(p: [f64; 3]) -> [f32; 3] {
    let l = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    p.map(|x| (x / l) as f32)
}

struct Random(u64);
impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as f64 / (1u64 << 30) as f64 - 1.0
    }

    fn sites(&mut self, n: usize) -> Vec<[f32; 3]> {
        let mut out = Vec::new();
        while out.len() < n {
            let p = [self.next(), self.next(), self.next()];
            let l = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
            if l < 1.0 && l > 1e-3 {
                out.push(unit(p));
            }
        }
        out
    }

    /// Move each site by up to about `size` mean spacings.
    fn jitter(&mut self, sites: &mut [[f32; 3]], size: f64) {
        let d = size * (12.0 / sites.len() as f64).sqrt();
        for p in sites {
            *p = unit(p.map(|x| x as f64 + d * self.next()));
        }
    }
}

fn check(sites: &[[f32; 3]], d: &Diagram) -> Audit {
    let a = audit(sites, &d.vertices, |i| {
        let (s, l) = d.cells[i];
        d.indices[s as usize..(s + l) as usize].to_vec()
    });
    assert_eq!(a.vertices, 2 * sites.len() - 4);
    let incidences: usize = d.cells.iter().map(|c| c.1 as usize).sum();
    assert_eq!(incidences, 6 * sites.len() - 12);
    let wrong = (a.irregular, a.broken_edges, a.not_delaunay);
    assert_eq!(wrong, (0, 0, 0), "{a:?}");
    assert!(a.max_vertex_error < 1e-7, "{a:?}");
    a
}

/// Mean of each cell's corners, close enough to a Lloyd step.
fn relax(d: &Diagram) -> Vec<[f32; 3]> {
    let mean = |&(s, l): &(u32, u32)| {
        let mut m = [0.0; 3];
        for &i in &d.indices[s as usize..(s + l) as usize] {
            (0..3).for_each(|k| m[k] += d.vertices[i as usize][k] as f64);
        }
        unit(m)
    };
    d.cells.iter().map(mean).collect()
}

fn repairs(steps: &[Step]) -> usize {
    let repaired = |s: &&Step| matches!(s, Step::Repaired { .. });
    steps.iter().filter(repaired).count()
}

#[test]
fn relaxation_matches_fresh_diagrams() {
    for n in [24, 500, 20_000, 90_000] {
        let mut sites = Random(n as u64).sites(n);
        let mut m = Moving::new(&sites).unwrap();
        let mut steps = Vec::new();
        for _ in 0..12 {
            sites = relax(m.diagram());
            steps.push(m.update(&sites).unwrap());
            let fresh = compute(&sites).unwrap();
            let (a, b) = (check(&sites, m.diagram()), check(&sites, &fresh));
            assert_eq!(a.fingerprint, b.fingerprint);
        }
        assert!(repairs(&steps) >= 6, "{n}: {steps:?}");
    }
}

/// Small moves are repaired, even where they turn facets over; large ones are
/// rebuilt.
#[test]
fn random_motion_is_repaired_or_rebuilt() {
    let mut r = Random(5);
    for (size, least, most) in [(0.0, 8, 8), (1e-3, 8, 8), (0.02, 8, 8), (1.0, 0, 0)] {
        let mut sites = r.sites(40_000);
        let mut m = Moving::new(&sites).unwrap();
        let mut steps = Vec::new();
        for _ in 0..8 {
            r.jitter(&mut sites, size);
            steps.push(m.update(&sites).unwrap());
            let fresh = compute(&sites).unwrap();
            let (a, b) = (check(&sites, m.diagram()), check(&sites, &fresh));
            assert_eq!(a.fingerprint, b.fingerprint);
        }
        let count = repairs(&steps);
        assert!((least..=most).contains(&count), "{size}: {steps:?}");
        let held = |s: &Step| matches!(s, Step::Repaired { held, .. } if *held > 0);
        assert!(size != 0.02 || steps.iter().any(held), "{steps:?}");
    }
}

/// Grown loops move to the end of the index buffer until it is full.
#[test]
fn many_small_repairs_compact_the_loops() {
    let mut sites = Random(8).sites(3_000);
    let mut m = Moving::new(&sites).unwrap();
    for _ in 0..12 {
        sites = relax(m.diagram());
        m.update(&sites).unwrap();
    }
    let (mut r, mut grew, mut shrank) = (Random(9), false, false);
    for _ in 0..400 {
        let before = m.diagram().indices.len();
        r.jitter(&mut sites, 0.01);
        m.update(&sites).unwrap();
        let after = m.diagram().indices.len();
        assert!(after <= 8 * sites.len());
        (grew, shrank) = (grew | (after > before), shrank | (after < before));
        check(&sites, m.diagram());
    }
    assert!(grew && shrank);
}

/// Turning a grid keeps many near ties, which rounding decides anew each time.
#[test]
fn rotated_cocircular_grid() {
    let k = 40i32;
    let mut grid = Vec::new();
    for x in -k..=k {
        for y in -k..=k {
            for z in -k..=k {
                if x.abs().max(y.abs()).max(z.abs()) == k {
                    grid.push([x as f64, y as f64, z as f64]);
                }
            }
        }
    }
    let turned = |a: f64| -> Vec<_> {
        let (s, c) = a.sin_cos();
        let turn = |p: &[f64; 3]| unit([c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]]);
        grid.iter().map(turn).collect()
    };
    let mut m = Moving::new(&turned(0.0)).unwrap();
    for i in 1..10 {
        let sites = turned(0.1 * i as f64);
        assert!(matches!(m.update(&sites).unwrap(), Step::Repaired { .. }));
        check(&sites, m.diagram());
    }
}

/// A few sites jump across many others, which only moving them one at a time
/// can repair.
#[test]
fn long_jumps_are_repaired() {
    let mut r = Random(11);
    for n in [3_000, 40_000] {
        let mut sites = r.sites(n);
        let mut m = Moving::new(&sites).unwrap();
        for step in 0..6 {
            for i in 0..4 {
                let p = &mut sites[(step * 97 + i * 31) % n];
                *p = unit(p.map(|x| x as f64 + 0.1 * r.next()));
            }
            let how = m.update(&sites).unwrap();
            assert!(matches!(how, Step::Repaired { held: 1.., .. }), "{how:?}");
            let fresh = compute(&sites).unwrap();
            let (a, b) = (check(&sites, m.diagram()), check(&sites, &fresh));
            assert_eq!(a.fingerprint, b.fingerprint);
        }
    }
}

/// Hopeless motion soon stops being tried, but not for good.
#[test]
fn repair_resumes_after_rebuilds() {
    let mut r = Random(12);
    let mut sites = r.sites(5_000);
    let mut m = Moving::new(&sites).unwrap();
    for _ in 0..20 {
        r.jitter(&mut sites, 1.0);
        assert_eq!(m.update(&sites).unwrap(), Step::Rebuilt);
        check(&sites, m.diagram());
    }
    let still = |_| m.update(&sites).unwrap();
    let steps: Vec<_> = (0..20).map(still).collect();
    assert!(repairs(&steps) >= 4, "{steps:?}");
    assert!(matches!(steps[19], Step::Repaired { .. }));
}

/// A mirrored sphere has every facet inside out, and one squashed to a
/// hemisphere no diagram at all; a change of size cannot be repaired either.
#[test]
fn unrelated_sites_are_rebuilt_or_refused() {
    let sites = Random(1).sites(30_000);
    let mut m = Moving::new(&sites).unwrap();
    let mirrored: Vec<_> = sites.iter().map(|p| [p[0], p[1], -p[2]]).collect();
    assert_eq!(m.update(&mirrored).unwrap(), Step::Rebuilt);
    check(&mirrored, m.diagram());
    let half: Vec<_> = sites.iter().map(|p| [p[0], p[1], p[2].abs()]).collect();
    assert!(m.update(&half).is_err());
    let mut bad = sites.clone();
    bad[3][0] = f32::NAN;
    assert!(m.update(&bad).is_err());
    assert_eq!(m.update(&sites).unwrap(), Step::Rebuilt);
    let mut twins = sites.clone();
    twins[7] = twins[8];
    assert!(m.update(&twins).is_err());
    assert_eq!(m.update(&sites[..9_000]).unwrap(), Step::Rebuilt);
    check(&sites[..9_000], m.diagram());
}

#[test]
fn repairs_do_not_depend_on_thread_count() {
    let run = |t| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(t).build();
        pool.unwrap().install(|| {
            let mut m = Moving::new(&Random(2).sites(60_000)).unwrap();
            for _ in 0..5 {
                let sites = relax(m.diagram());
                m.update(&sites).unwrap();
            }
            m
        })
    };
    let (a, b) = (run(1), run(7));
    assert_eq!(a.diagram().vertices, b.diagram().vertices);
    assert_eq!(a.diagram().cells, b.diagram().cells);
    assert_eq!(a.diagram().indices, b.diagram().indices);
}
