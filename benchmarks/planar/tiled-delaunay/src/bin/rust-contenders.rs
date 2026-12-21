//! Rust contenders. Input conversion stays outside the timed region.
use bench_tiled_delaunay::verify::{read_points, report};
use std::time::Instant;

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [path, backend] = &args[..] else {
        return Err("usage: INPUT.f64 delaunator|spade".into());
    };
    let p = read_points(path)?;
    let n = p.len();
    if backend == "delaunator" {
        let q: Vec<_> = p
            .iter()
            .map(|p| delaunator::Point { x: p[0], y: p[1] })
            .collect();
        let start = Instant::now();
        let t = delaunator::triangulate(&q);
        let ms = start.elapsed().as_secs_f64() * 1e3;
        let t = t
            .triangles
            .chunks_exact(3)
            .map(|t| [t[0] as u32, t[1] as u32, t[2] as u32]);
        report(backend, n, ms, t.collect());
    } else {
        use spade::Triangulation;
        let q: Vec<_> = p.iter().map(|p| spade::Point2::new(p[0], p[1])).collect();
        let start = Instant::now();
        let t = spade::DelaunayTriangulation::<_>::bulk_load(q).map_err(|e| e.to_string())?;
        let ms = start.elapsed().as_secs_f64() * 1e3;
        // Bulk loading reorders vertices; recover input ids by coordinates.
        let id: std::collections::HashMap<_, _> = p
            .iter()
            .enumerate()
            .map(|(i, p)| ((p[0].to_bits(), p[1].to_bits()), i as u32))
            .collect();
        let t = t.inner_faces().map(|f| {
            f.vertices()
                .map(|v| id[&(v.position().x.to_bits(), v.position().y.to_bits())])
        });
        report(backend, n, ms, t.collect());
    }
    Ok(())
}
