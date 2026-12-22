//! Moving sites, by Lloyd relaxation or at random: repairing each diagram
//! against rebuilding it.
use bench_tiled_hull::{
    geom::*,
    update::{Moving, Step},
    verify::{audit, Audit},
    Diagram, Workspace,
};
use rayon::prelude::*;
use std::time::Instant;

fn centroids(d: &Diagram, out: &mut Vec<[f32; 3]>) {
    let vertex = |i: u32| d.vertices[i as usize].map(|x| x as f64);
    d.cells
        .par_iter()
        .map(|&(s, l)| {
            let c = &d.indices[s as usize..(s + l) as usize];
            let mut m = [0.0f64; 3];
            for (i, &a) in c.iter().enumerate() {
                let (x, y) = (vertex(a), vertex(c[(i + 1) % c.len()]));
                let n = cross(x, y);
                let sin = dot(n, n).sqrt();
                if sin > 0.0 {
                    let f = sin.atan2(dot(x, y)) / sin;
                    (0..3).for_each(|k| m[k] += f * n[k]);
                }
            }
            let l = dot(m, m).sqrt();
            m.map(|x| (x / l) as f32)
        })
        .collect_into_vec(out);
}

/// Move each site in the direction `mix(site, step)` by up to `size`.
fn jitter(sites: &mut [[f32; 3]], step: u64, size: f64) {
    sites.par_iter_mut().enumerate().for_each(|(i, p)| {
        let mut h = (i as u64) << 20 | step;
        let q = p.map(|x| {
            h = h.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let z = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x as f64 + size * ((z >> 32) as f64 / (1u64 << 31) as f64 - 1.0)
        });
        let l = dot(q, q).sqrt();
        *p = q.map(|x| (x / l) as f32);
    });
}

fn check(sites: &[[f32; 3]], d: &Diagram) -> Audit {
    audit(sites, &d.vertices, |i| {
        let (s, l) = d.cells[i];
        d.indices[s as usize..(s + l) as usize].to_vec()
    })
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage: INPUT.f32 STEPS [--jitter SPACINGS] [--verify] [--rebuild]";
    let input = args.first().ok_or(usage)?;
    let steps: usize = args.get(1).and_then(|s| s.parse().ok()).ok_or(usage)?;
    let verify = args.iter().any(|a| a == "--verify");
    let random: Option<f64> = match args.iter().position(|a| a == "--jitter") {
        Some(i) => Some(args.get(i + 1).and_then(|s| s.parse().ok()).ok_or(usage)?),
        None => None,
    };
    let bytes = std::fs::read(input).map_err(|e| e.to_string())?;
    let mut sites: Vec<[f32; 3]> = bytes
        .chunks_exact(12)
        .map(|c| {
            std::array::from_fn(|i| f32::from_le_bytes(c[4 * i..4 * i + 4].try_into().unwrap()))
        })
        .collect();
    let mut moving = Moving::new(&sites)?;
    // Each method is timed in its own process, with its own data in cache.
    let rebuild = args.iter().any(|a| a == "--rebuild");
    let (mut space, mut fresh) = (Workspace::default(), Diagram::default());
    space.compute_into(&sites, &mut fresh)?;
    let mut total = 0.0;
    for step in 1..=steps {
        if let Some(size) = random {
            let spacing = (4.0 * std::f64::consts::PI / sites.len() as f64).sqrt();
            jitter(&mut sites, step as u64, size * spacing);
        } else {
            centroids(if rebuild { &fresh } else { moving.diagram() }, &mut sites);
        }
        let start = Instant::now();
        let how = if rebuild {
            space.compute_into(&sites, &mut fresh)?;
            Step::Rebuilt
        } else {
            moving.update(&sites)?
        };
        let ms = start.elapsed().as_secs_f64() * 1e3;
        total += ms;
        println!("step={step} ms={ms:.3} {how:?}");
        if verify && !rebuild {
            space.compute_into(&sites, &mut fresh)?;
            let (a, b) = (check(&sites, moving.diagram()), check(&sites, &fresh));
            let clean = (a.irregular, a.broken_edges, a.not_delaunay) == (0, 0, 0);
            println!(
                "AUDIT step={step} clean={clean} same_as_fresh={} max_vertex_error={:.1e}",
                a.fingerprint == b.fingerprint,
                a.max_vertex_error
            );
        }
    }
    println!("TOTAL n={} steps={steps} ms={total:.1}", sites.len());
    Ok(())
}
