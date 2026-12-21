//! Planar Delaunay contenders behind one command line. Each is compiled into
//! its own binary by defining one of USE_TRIANGLE, USE_CGAL, USE_FADE2D,
//! USE_GEOGRAM or USE_PBBS. Conversion to a library's own point type and
//! reading the triangles back stay outside the timed region.

#include "../competitors/common.hpp"

#include <functional>
#include <memory>

using P2 = std::array<double, 2>;
using Face = std::array<std::uint32_t, 3>;
struct Run {
  double ms;
  std::vector<Face> faces;
};

#if defined(USE_TRIANGLE)
#define REAL double
#define VOID int
#define ANSI_DECLARATORS
extern "C" {
#include "triangle.h"
}
static const char* kName = "triangle";
Run run(const std::vector<P2>& p, int) {
  auto q = p;
  triangulateio in{}, out{};
  in.pointlist = q[0].data();
  in.numberofpoints = static_cast<int>(q.size());
  char flags[] = "zQNBP";
  const auto start = std::chrono::steady_clock::now();
  triangulate(flags, &in, &out, nullptr);
  Run r{elapsed_ms(start), {}};
  for (int i = 0; i < out.numberoftriangles; ++i) {
    const int* t = out.trianglelist + 3 * i;
    r.faces.push_back({std::uint32_t(t[0]), std::uint32_t(t[1]), std::uint32_t(t[2])});
  }
  std::free(out.trianglelist);
  return r;
}

#elif defined(USE_CGAL)
#include <CGAL/Delaunay_triangulation_2.h>
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Triangulation_vertex_base_with_info_2.h>
static const char* kName = "cgal";
Run run(const std::vector<P2>& p, int) {
  using K = CGAL::Exact_predicates_inexact_constructions_kernel;
  using Vb = CGAL::Triangulation_vertex_base_with_info_2<std::uint32_t, K>;
  using Dt = CGAL::Delaunay_triangulation_2<K, CGAL::Triangulation_data_structure_2<Vb>>;
  std::vector<std::pair<K::Point_2, std::uint32_t>> q;
  for (std::size_t i = 0; i < p.size(); ++i) {
    q.emplace_back(K::Point_2(p[i][0], p[i][1]), std::uint32_t(i));
  }
  const auto start = std::chrono::steady_clock::now();
  Dt dt;
  dt.insert(q.begin(), q.end());
  Run r{elapsed_ms(start), {}};
  for (auto f = dt.finite_faces_begin(); f != dt.finite_faces_end(); ++f) {
    r.faces.push_back({f->vertex(0)->info(), f->vertex(1)->info(), f->vertex(2)->info()});
  }
  return r;
}

#elif defined(USE_FADE2D)
#include <Fade_2D.h>
static const char* kName = "fade2d";
Run run(const std::vector<P2>& p, int threads) {
  using namespace GEOM_FADE2D;
  std::vector<Point2> q;
  for (std::size_t i = 0; i < p.size(); ++i) {
    q.emplace_back(p[i][0], p[i][1]);
    q.back().setCustomIndex(int(i));
  }
  std::vector<Point2*> handles;
  const auto start = std::chrono::steady_clock::now();
  Fade_2D dt(unsigned(q.size()));
  dt.setNumCPU(threads);
  dt.insert(q, handles);
  Run r{elapsed_ms(start), {}};
  std::vector<Triangle2*> triangles;
  dt.getTrianglePointers(triangles);
  for (const Triangle2* t : triangles) {
    Face f;
    for (int k = 0; k < 3; ++k) f[k] = std::uint32_t(t->getCorner(k)->getCustomIndex());
    r.faces.push_back(f);
  }
  return r;
}

#elif defined(USE_GEOGRAM)
#include <geogram/basic/command_line.h>
#include <geogram/basic/command_line_args.h>
#include <geogram/basic/common.h>
#include <geogram/basic/logger.h>
#include <geogram/delaunay/delaunay.h>
static const char* kName = "geogram";
Run run(const std::vector<P2>& p, int) {
  static const bool ready = [] {
    GEO::initialize(GEO::GEOGRAM_INSTALL_NONE);
    GEO::CmdLine::import_arg_group("standard");
    GEO::CmdLine::import_arg_group("algo");
    GEO::Logger::instance()->set_quiet(true);
    return true;
  }();
  (void)ready;
  const auto start = std::chrono::steady_clock::now();
  GEO::Delaunay_var dt = GEO::Delaunay::create(2, "BDEL2d");
  dt->set_vertices(GEO::index_t(p.size()), p[0].data());
  Run r{elapsed_ms(start), {}};
  for (GEO::index_t t = 0; t < dt->nb_cells(); ++t) {
    r.faces.push_back({dt->cell_vertex(t, 0), dt->cell_vertex(t, 1), dt->cell_vertex(t, 2)});
  }
  return r;
}

#elif defined(USE_PBBS)
// Inexact predicates; surrounds the sites with ten far points of its own.
#include "delaunay.h"
static const char* kName = "pbbs";
Run run(const std::vector<P2>& p, int) {
  auto q = parlay::tabulate(p.size(), [&](std::size_t i) { return point(p[i][0], p[i][1]); });
  const auto start = std::chrono::steady_clock::now();
  auto out = delaunay(q);
  Run r{elapsed_ms(start), {}};
  for (const auto& t : out.T) {
    if (std::all_of(t.begin(), t.end(), [&](int v) { return std::size_t(v) < p.size(); })) {
      r.faces.push_back({std::uint32_t(t[0]), std::uint32_t(t[1]), std::uint32_t(t[2])});
    }
  }
  return r;
}
#endif

int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::runtime_error("usage: BENCH INPUT.f64 THREADS REPEAT");
    std::vector<P2> p(std::filesystem::file_size(argv[1]) / sizeof(P2));
    std::ifstream(argv[1], std::ios::binary)
        .read(reinterpret_cast<char*>(p.data()), std::streamsize(p.size() * sizeof(P2)));
    for (int i = 1; i <= std::stoi(argv[3]); ++i) {
      const Run r = run(p, std::stoi(argv[2]));
      TopologyFingerprint topology;
      for (const Face& f : r.faces) topology.observe(f[0], f[1], f[2]);
      std::cout << "RESULT backend=" << kName << " n=" << p.size() << " iteration=" << i
                << " construct_ms=" << r.ms << " triangles=" << r.faces.size()
                << " topology=" << std::hex << topology.sum << ':' << topology.xor_value
                << std::dec << std::endl;
    }
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 2;
  }
}
