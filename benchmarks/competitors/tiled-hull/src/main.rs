use bench_tiled_hull::{compute, verify::audit, Diagram, Workspace};
use std::{hint::black_box, time::Instant};

fn mix(hash: u64, value: u64) -> u64 {
    hash ^ value
        .wrapping_add(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(hash << 6)
        .wrapping_add(hash >> 2)
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let input = args
        .first()
        .ok_or("usage: INPUT.f32 [--repeat N] [--reuse] [--verify] [--compare-crate]")?;
    let flag = |f: &str| args.iter().position(|a| a == f);
    let repeat: usize = match flag("--repeat") {
        Some(i) => args
            .get(i + 1)
            .and_then(|s| s.parse().ok())
            .ok_or("bad --repeat")?,
        None => 1,
    };
    let bytes = std::fs::read(input).map_err(|e| e.to_string())?;
    let sites: Vec<[f32; 3]> = bytes
        .chunks_exact(12)
        .map(|c| {
            std::array::from_fn(|i| f32::from_le_bytes(c[4 * i..4 * i + 4].try_into().unwrap()))
        })
        .collect();
    let reuse = flag("--reuse").is_some();
    let (mut space, mut d) = (Workspace::default(), Diagram::default());
    for iteration in 1..=repeat {
        if !reuse {
            d = Diagram::default();
        }
        let start = Instant::now();
        if reuse {
            space.compute_into(&sites, &mut d)?;
        } else {
            d = compute(&sites)?;
        }
        let construct = start.elapsed().as_secs_f64() * 1e3;
        let start = Instant::now();
        let mut checksum = 0x082e_fa98_ec4e_6c89_u64;
        for v in &d.vertices {
            checksum = v.iter().fold(checksum, |h, x| mix(h, x.to_bits() as u64));
        }
        for &(s, l) in &d.cells {
            checksum = mix(checksum, l as u64);
            for &i in &d.indices[s as usize..(s + l) as usize] {
                checksum = mix(checksum, i as u64);
            }
        }
        black_box(checksum);
        let materialize = start.elapsed().as_secs_f64() * 1e3;
        println!(
            "RESULT backend=tiled-hull n={} iteration={iteration} construct_ms={construct:.6} materialize_ms={materialize:.6} total_ms={:.6} vertices={} cells={} incidences={} inserted={} searched={} checksum={checksum:x}",
            sites.len(), construct + materialize, d.vertices.len(), d.cells.len(), d.indices.len(), d.inserted, d.searched,
        );
        if flag("--verify").is_some() && iteration == 1 {
            let a = audit(&sites, &d.vertices, |i| {
                let (s, l) = d.cells[i];
                d.indices[s as usize..(s + l) as usize].to_vec()
            });
            println!("AUDIT tiled-hull {a:?}");
        }
    }
    if flag("--compare-crate").is_some() {
        let config = voronoi_mesh::VoronoiConfig::default()
            .with_preprocess_mode(voronoi_mesh::PreprocessMode::Disabled);
        let d = voronoi_mesh::compute_with(&sites, config).map_err(|e| e.to_string())?;
        let verts: Vec<[f32; 3]> = d.vertices().iter().map(|v| [v.x(), v.y(), v.z()]).collect();
        let cells: Vec<Vec<u32>> = d.iter_cells().map(|c| c.vertex_indices.to_vec()).collect();
        println!(
            "AUDIT s2-voronoi {:?}",
            audit(&sites, &verts, |i| cells[i].clone())
        );
    }
    Ok(())
}
