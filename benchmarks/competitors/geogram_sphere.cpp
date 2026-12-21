//! Spherical Delaunay construction with Geogram, which has no native spherical
//! mode. Two exact reductions are offered:
//!
//!  --mode 3d  Parallel (PDEL) or serial (BDEL) 3D Delaunay of the sites plus
//!             the sphere centre. The ball through the centre and a site
//!             triangle meets the sphere in that triangle's circumscribed cap,
//!             so every tetrahedron is centre + one spherical Delaunay face.
//!  --mode 2d  Serial 2D Delaunay (BDEL2d) of the stereographic projection;
//!             each hull edge closes up with the projection pole.

#include "common.hpp"

#include <geogram/basic/command_line.h>
#include <geogram/basic/command_line_args.h>
#include <geogram/basic/common.h>
#include <geogram/basic/logger.h>
#include <geogram/basic/process.h>
#include <geogram/delaunay/delaunay.h>
#include <geogram/mesh/mesh_reorder.h>

#include <cmath>

namespace {

using V = std::array<double, 3>;

double dot(const V& a, const V& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
V sub(const V& a, const V& b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
V cross(const V& a, const V& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
V unit(const V& a) {
  const double s = 1.0 / std::sqrt(dot(a, a));
  return {a[0] * s, a[1] * s, a[2] * s};
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      throw std::runtime_error(
          "usage: BENCH INPUT.f32 [--mode 2d|3d] [--threads N] [--repeat N]");
    }
    std::string mode = "3d";
    int threads = 1;
    int repeat = 1;
    for (int i = 2; i + 1 < argc; i += 2) {
      const std::string option = argv[i];
      if (option == "--mode") {
        mode = argv[i + 1];
      } else if (option == "--threads") {
        threads = std::stoi(argv[i + 1]);
      } else if (option == "--repeat") {
        repeat = std::stoi(argv[i + 1]);
      } else {
        throw std::runtime_error("unknown option: " + option);
      }
    }
    if ((mode != "2d" && mode != "3d") || threads < 1 || repeat < 1) {
      throw std::runtime_error("invalid option value");
    }
    if (mode == "2d" && threads != 1) {
      throw std::runtime_error("Geogram's 2D Delaunay is serial");
    }
    GEO::initialize(GEO::GEOGRAM_INSTALL_NONE);
    GEO::CmdLine::import_arg_group("standard");
    GEO::CmdLine::import_arg_group("algo");
    GEO::Logger::instance()->set_quiet(true);
    GEO::Process::set_max_threads(static_cast<GEO::index_t>(threads));
    GEO::Process::enable_multithreading(threads > 1);

    const auto input = read_points(argv[1]);
    const auto n = static_cast<GEO::index_t>(input.size());
    std::vector<V> points(n);
    for (GEO::index_t i = 0; i < n; ++i) {
      points[i] = unit({input[i].x, input[i].y, input[i].z});
    }

    for (int iteration = 1; iteration <= repeat; ++iteration) {
      const auto start = std::chrono::steady_clock::now();
      GEO::vector<GEO::index_t> order;
      std::vector<double> coords;
      GEO::Delaunay_var delaunay;
      if (mode == "3d") {
        // Geogram's own BRIO order, but with the centre first. Letting it be
        // inserted at random would first triangulate cospherical points alone.
        GEO::vector<GEO::index_t> levels;
        GEO::compute_BRIO_order(n, points[0].data(), order, 3, 3, 64, 0.125,
                                &levels);
        coords.resize(3 * (std::size_t(n) + 1));
        coords[0] = coords[1] = coords[2] = 0.0;
        for (GEO::index_t i = 0; i < n; ++i) {
          for (GEO::index_t c = 0; c < 3; ++c) {
            coords[3 * (std::size_t(i) + 1) + c] = points[order[i]][c];
          }
        }
        for (std::size_t l = 1; l < levels.size(); ++l) {
          ++levels[GEO::index_t(l)];
        }
        delaunay = GEO::Delaunay::create(3, threads > 1 ? "PDEL" : "BDEL");
        delaunay->set_reorder(false);
        delaunay->set_BRIO_levels(levels);
        delaunay->set_vertices(n + 1, coords.data());
      } else {
        const V pole = points[0];
        const V e1 = unit(cross(pole, std::abs(pole[0]) < 0.8 ? V{1, 0, 0}
                                                              : V{0, 1, 0}));
        const V e2 = cross(pole, e1);
        coords.resize(2 * (std::size_t(n) - 1));
        for (GEO::index_t i = 1; i < n; ++i) {
          const double s = 1.0 / (1.0 - dot(points[i], pole));
          coords[2 * (std::size_t(i) - 1)] = dot(points[i], e1) * s;
          coords[2 * (std::size_t(i) - 1) + 1] = dot(points[i], e2) * s;
        }
        delaunay = GEO::Delaunay::create(2, "BDEL2d");
        delaunay->set_keeps_infinite(true);
        delaunay->set_vertices(n - 1, coords.data());
      }
      const double construct_ms = elapsed_ms(start);

      const auto materialize = std::chrono::steady_clock::now();
      std::uint64_t checksum = 0x6a09e667f3bcc909ULL;
      TopologyFingerprint topology;
      std::vector<std::uint32_t> degree(n, 0);
      const GEO::index_t cells = delaunay->nb_cells();
      const GEO::index_t corners = mode == "3d" ? 4 : 3;
      for (GEO::index_t t = 0; t < cells; ++t) {
        std::array<std::uint32_t, 3> face{};
        int k = 0;
        bool closed = false;
        for (GEO::index_t c = 0; c < corners; ++c) {
          const GEO::index_t v = delaunay->cell_vertex(t, c);
          if (mode == "3d" && v == 0) {
            closed = true;
          } else if (mode == "3d" && k < 3) {
            face[k++] = order[v - 1];
          } else if (mode == "2d") {
            face[k++] = v == GEO::NO_INDEX ? 0 : v + 1;
          }
        }
        if (mode == "3d" && !closed) {
          throw std::runtime_error("tetrahedron does not contain the centre");
        }
        const V &a = points[face[0]], &b = points[face[1]],
                &c = points[face[2]];
        V dual = unit(cross(sub(b, a), sub(c, a)));
        if (dot(dual, a) < 0.0) {
          dual = {-dual[0], -dual[1], -dual[2]};
        }
        for (const double x : dual) {
          checksum = hash_double(checksum, x);
        }
        topology.observe(face[0], face[1], face[2]);
        for (const std::uint32_t v : face) {
          ++degree[v];
        }
      }
      const double materialize_ms = elapsed_ms(materialize);
      if (cells != 2 * n - 4 ||
          std::any_of(degree.begin(), degree.end(),
                      [](std::uint32_t d) { return d < 3; })) {
        throw std::runtime_error("incomplete spherical triangulation: " +
                                 std::to_string(cells) + " faces");
      }
      std::cout << "RESULT backend=geogram-" << mode << " n=" << n
                << " iteration=" << iteration
                << " construct_ms=" << construct_ms
                << " materialize_ms=" << materialize_ms
                << " total_ms=" << construct_ms + materialize_ms
                << " vertices=" << cells << " cells=" << n
                << " incidences=" << 3 * std::size_t(cells)
                << " workers=" << threads << " topology_sum=" << std::hex
                << topology.sum << " topology_xor=" << topology.xor_value
                << " checksum=" << checksum << std::dec << '\n';
    }
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 2;
  }
}
