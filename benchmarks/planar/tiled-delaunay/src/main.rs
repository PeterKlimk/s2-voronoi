use bench_tiled_delaunay::{triangulate, verify::*};
use std::time::Instant;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.first().ok_or("usage: INPUT.f64 [REPEAT] [--verify]")?;
    let p = read_points(path)?;
    let repeat = args.get(1).and_then(|a| a.parse().ok()).unwrap_or(1);
    for _ in 0..repeat {
        let start = Instant::now();
        let t = triangulate(&p)?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        if args.iter().any(|a| a == "--verify") {
            audit(&p, &t)?;
            println!("AUDIT ok inserted={} searched={}", t.inserted, t.searched);
        }
        report("tiled", p.len(), ms, t.triangles);
    }
    Ok(())
}
