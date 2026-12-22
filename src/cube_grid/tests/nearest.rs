use super::super::*;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn direction(rng: &mut ChaCha8Rng) -> Vec3 {
    Vec3::from_array(std::array::from_fn(|_| rng.gen_range(-1.0f32..1.0))).normalize()
}

/// The distance is compared rather than the index, which may be tied.
fn check(points: &[Vec3], res: usize, queries: &[Vec3]) {
    let grid = CubeMapGrid::new(points, res);
    let mut scratch = grid.make_scratch();
    for &q in queries {
        let found = grid.nearest(q, &mut scratch).unwrap();
        let best = points.iter().map(|&p| (q - p).length_squared());
        assert_eq!(
            (q - points[found]).length_squared(),
            best.fold(f32::INFINITY, f32::min),
            "n={} res={res} query={q:?}",
            points.len()
        );
    }
}

#[test]
fn nearest_matches_brute_force() {
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    let mut queries: Vec<Vec3> = (0..200).map(|_| direction(&mut rng)).collect();
    // Axes, cube edges and cube corners.
    for k in (0..27).filter(|&k| k != 13) {
        let q = Vec3::new((k % 3) as f32, (k / 3 % 3) as f32, (k / 9) as f32);
        queries.push((q - Vec3::ONE).normalize());
    }
    for (n, res) in [(1, 4), (30, 1), (30, 2), (500, 4), (3000, 16), (50, 40)] {
        let points: Vec<Vec3> = (0..n).map(|_| direction(&mut rng)).collect();
        check(&points, res, &queries);
        // All in one small cap, far from most queries.
        let cap: Vec<Vec3> = points
            .iter()
            .map(|&p| (Vec3::ONE + 0.1 * p).normalize())
            .collect();
        check(&cap, res, &queries);
        check(&cap, res, &points);
        // Duplicates.
        let twice: Vec<Vec3> = cap.iter().chain(&cap).copied().collect();
        check(&twice, res, &queries);
    }
}

#[test]
fn an_empty_grid_has_no_nearest_point() {
    let grid = CubeMapGrid::new(&[], 4);
    assert_eq!(grid.nearest(Vec3::X, &mut grid.make_scratch()), None);
}
