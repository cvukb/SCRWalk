#include "scrwalk/complex.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <map>
#include <numbers>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

namespace scrwalk {
namespace {
void for_each_subset(int n, int size, const std::function<void(const std::vector<int>&)>& visit) {
  std::vector<int> s(size);
  std::iota(s.begin(), s.end(), 0);
  if (size > n) return;
  while (true) {
    visit(s);
    int i = size - 1;
    while (i >= 0 && s[i] == n - size + i) --i;
    if (i < 0) return;
    ++s[i];
    for (int j = i + 1; j < size; ++j) s[j] = s[j - 1] + 1;
  }
}

std::vector<std::vector<char>> random_graph(int n, double p, std::mt19937_64& rng) {
  std::vector<std::vector<char>> adjacent(n, std::vector<char>(n, 0));
  std::bernoulli_distribution edge(p);
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j) adjacent[i][j] = adjacent[j][i] = edge(rng);
  return adjacent;
}

std::vector<std::vector<int>> cliques(const std::vector<std::vector<char>>& adjacent) {
  const int n = static_cast<int>(adjacent.size());
  std::vector<std::vector<int>> out;
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j)
      if (adjacent[i][j])
        for (int l = j + 1; l < n; ++l)
          if (adjacent[i][l] && adjacent[j][l]) out.push_back({i, j, l});
  return out;
}

std::vector<std::vector<int>> edges_of(const std::vector<std::vector<char>>& adjacent) {
  std::vector<std::vector<int>> out;
  const int n = static_cast<int>(adjacent.size());
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j)
      if (adjacent[i][j]) out.push_back({i, j});
  return out;
}
}  // namespace

Complex from_cofaces(int order, int vertices, std::vector<std::vector<int>> cofaces,
                     std::vector<std::vector<int>> extra_faces) {
  Complex c;
  c.order = order;
  c.vertices = vertices;
  for (auto& s : cofaces) {
    std::sort(s.begin(), s.end());
    if (static_cast<int>(s.size()) != order + 2 || std::adjacent_find(s.begin(), s.end()) != s.end() || s.front() < 0 ||
        s.back() >= vertices)
      throw std::invalid_argument("a coface must have k + 2 distinct vertices in range");
  }
  std::sort(cofaces.begin(), cofaces.end());
  cofaces.erase(std::unique(cofaces.begin(), cofaces.end()), cofaces.end());
  c.faces = std::move(extra_faces);
  for (const auto& s : cofaces)
    for (int i = 0; i < order + 2; ++i) {
      auto f = s;
      f.erase(f.begin() + i);
      c.faces.push_back(std::move(f));
    }
  std::sort(c.faces.begin(), c.faces.end());
  c.faces.erase(std::unique(c.faces.begin(), c.faces.end()), c.faces.end());
  c.cofaces = std::move(cofaces);

  std::vector<u32> degree(c.faces.size() + 1, 0);
  for (const auto& s : c.cofaces)
    for (int i = 0; i < order + 2; ++i) {
      auto f = s;
      f.erase(f.begin() + i);
      const auto e = std::lower_bound(c.faces.begin(), c.faces.end(), f) - c.faces.begin();
      c.incidence.push_back(static_cast<i32>(e + 1) * (i % 2 ? -1 : 1));
      ++degree[e + 1];
    }
  std::partial_sum(degree.begin(), degree.end(), degree.begin());
  c.star_begin = degree;
  c.star.resize(c.incidence.size());
  auto cursor = degree;
  for (std::size_t i = 0; i < c.incidence.size(); ++i)
    c.star[cursor[std::abs(c.incidence[i]) - 1]++] = static_cast<u32>(i / (order + 2));
  return c;
}

Complex linial_meshulam(int n, double p, int order, u64 seed) {
  std::mt19937_64 rng(seed);
  std::bernoulli_distribution keep(p);
  std::vector<std::vector<int>> cofaces, faces;
  for_each_subset(n, order + 2, [&](const auto& s) {
    if (p >= 1 || keep(rng)) cofaces.push_back(s);
  });
  for_each_subset(n, order + 1, [&](const auto& s) { faces.push_back(s); });
  return from_cofaces(order, n, std::move(cofaces), std::move(faces));
}

Complex flag_triangles(int n, double p, u64 seed) {
  std::mt19937_64 rng(seed);
  std::vector<std::vector<int>> all;
  for_each_subset(n, 2, [&](const auto& s) { all.push_back(s); });
  return from_cofaces(1, n, cliques(random_graph(n, p, rng)), std::move(all));
}

Complex clique_complex(int n, double p, u64 seed) {
  std::mt19937_64 rng(seed);
  const auto adjacent = random_graph(n, p, rng);
  return from_cofaces(1, n, cliques(adjacent), edges_of(adjacent));
}

Complex vietoris_rips(int n, double threshold, std::span<const Disc> holes, u64 seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> uniform(-1, 1);
  std::vector<std::array<double, 2>> points;
  while (static_cast<int>(points.size()) < n) {
    const double x = uniform(rng), y = uniform(rng);
    if (std::none_of(holes.begin(), holes.end(),
                     [&](const Disc& h) { return std::hypot(x - h.x, y - h.y) < h.radius; }))
      points.push_back({x, y});
  }
  std::vector<std::vector<char>> adjacent(n, std::vector<char>(n, 0));
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      adjacent[i][j] = i != j && std::hypot(points[i][0] - points[j][0], points[i][1] - points[j][1]) <= threshold;
  auto c = from_cofaces(1, n, cliques(adjacent), edges_of(adjacent));
  c.points = std::move(points);
  return c;
}

Complex torus_triangulation(int columns, int rows) {
  if (columns < 4 || rows < 4 || rows % 2) throw std::invalid_argument("torus: at least 4 x 4, even number of rows");
  // Row j is shifted by half a step when j is odd, so that the torus is a rectangle.
  const auto id = [&](int i, int j) {
    return ((j % rows + rows) % rows) * columns + (i % columns + columns) % columns;
  };
  std::vector<std::vector<int>> triangles;
  Complex c;
  std::vector<std::array<double, 2>> points;
  const double height = std::numbers::sqrt3 / 2;
  for (int j = 0; j < rows; ++j)
    for (int i = 0; i < columns; ++i) {
      points.push_back({i + 0.5 * (j % 2), j * height});
      const int s = j % 2;
      triangles.push_back({id(i, j), id(i + 1, j), id(i + s, j + 1)});
      triangles.push_back({id(i, j), id(i + s, j + 1), id(i + s - 1, j + 1)});
    }
  c = from_cofaces(1, columns * rows, std::move(triangles));
  c.points = std::move(points);
  c.period = {static_cast<double>(columns), rows * height};
  return c;
}

Complex read_triangles(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read " + path);
  std::vector<std::vector<int>> triangles;
  int a, b, d, top = -1;
  while (in >> a >> b >> d) {
    triangles.push_back({a, b, d});
    top = std::max({top, a, b, d});
  }
  return from_cofaces(1, top + 1, std::move(triangles));
}

Chain boundary_of(const Complex& c, std::size_t coface) {
  if (coface >= c.coface_count()) throw std::invalid_argument("no such coface");
  Chain z(c.face_count(), 0);
  for (int i = 0; i < c.arity(); ++i) {
    const i32 f = c.incidence[coface * c.arity() + i];
    z[std::abs(f) - 1] += f > 0 ? 1 : -1;
  }
  return z;
}

Chain disc_boundary(const Complex& c, double radius) {
  if (c.points.empty() || c.order != 1) throw std::invalid_argument("disc: needs a triangulation with points");
  const auto wrap = [&](double d, int axis) {
    return c.period[axis] > 0 ? d - c.period[axis] * std::round(d / c.period[axis]) : d;
  };
  const std::array<double, 2> centre{c.period[0] / 2, c.period[1] / 2};
  Chain z(c.face_count(), 0);
  for (std::size_t t = 0; t < c.coface_count(); ++t) {
    std::array<std::array<double, 2>, 3> q;
    for (int i = 0; i < 3; ++i)
      for (int a = 0; a < 2; ++a) {
        const double origin = i ? q[0][a] : centre[a];
        q[i][a] = origin + wrap(c.points[c.cofaces[t][i]][a] - origin, a);
      }
    const double gx = (q[0][0] + q[1][0] + q[2][0]) / 3 - centre[0], gy = (q[0][1] + q[1][1] + q[2][1]) / 3 - centre[1];
    if (std::hypot(gx, gy) > radius) continue;
    const double area = (q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[2][0] - q[0][0]) * (q[1][1] - q[0][1]);
    for (int i = 0; i < 3; ++i) {
      const i32 f = c.incidence[3 * t + i];
      z[std::abs(f) - 1] += (f > 0) == (area > 0) ? 1 : -1;
    }
  }
  return z;
}

std::vector<Chain> hole_cycles(const Complex& c) {
  if (c.order != 1) throw std::invalid_argument("hole_cycles: order 1 only");
  const int n = c.vertices;
  const std::size_t m = c.face_count();
  // Spanning forest: edges that join two components, in index order.
  std::vector<int> root(n);
  std::iota(root.begin(), root.end(), 0);
  const std::function<int(int)> find = [&](int v) { return root[v] == v ? v : root[v] = find(root[v]); };
  std::vector<char> creates(m, 0);
  std::vector<std::vector<std::pair<int, int>>> tree(n);  // neighbour, signed edge
  for (std::size_t e = 0; e < m; ++e) {
    const int a = c.faces[e][0], b = c.faces[e][1];
    if (find(a) == find(b)) {
      creates[e] = 1;
      continue;
    }
    root[find(a)] = find(b);
    tree[a].push_back({b, static_cast<int>(e + 1)});
    tree[b].push_back({a, -static_cast<int>(e + 1)});
  }
  // Column reduction of the boundary of the triangles in Z/2Z: a pivot edge bounds.
  std::vector<std::vector<int>> pivot(m);
  for (std::size_t t = 0; t < c.coface_count(); ++t) {
    std::vector<int> column;
    for (int i = 0; i < 3; ++i) column.push_back(std::abs(c.incidence[3 * t + i]) - 1);
    std::sort(column.begin(), column.end());
    while (!column.empty() && !pivot[column.back()].empty()) {
      std::vector<int> sum;
      const auto& other = pivot[column.back()];
      std::set_symmetric_difference(column.begin(), column.end(), other.begin(), other.end(), std::back_inserter(sum));
      column = std::move(sum);
    }
    if (!column.empty()) pivot[column.back()] = column;
  }
  std::vector<Chain> cycles;
  for (std::size_t e = 0; e < m; ++e) {
    if (!creates[e] || !pivot[e].empty()) continue;
    const int a = c.faces[e][0], b = c.faces[e][1];
    std::vector<int> parent(n, -1), via(n, 0), queue{b};  // path from b back to a in the forest
    parent[b] = b;
    for (std::size_t q = 0; q < queue.size() && parent[a] < 0; ++q)
      for (const auto& [v, edge] : tree[queue[q]])
        if (parent[v] < 0) parent[v] = queue[q], via[v] = edge, queue.push_back(v);
    Chain z(m, 0);
    z[e] = 1;
    for (int v = a; v != b; v = parent[v]) z[std::abs(via[v]) - 1] += via[v] > 0 ? 1 : -1;
    cycles.push_back(std::move(z));
  }
  return cycles;
}

bool is_cycle(const Complex& c, std::span<const i32> z) {
  std::map<std::vector<int>, long> boundary;
  for (std::size_t e = 0; e < c.face_count(); ++e)
    if (z[e])
      for (std::size_t i = 0; i < c.faces[e].size(); ++i) {
        auto f = c.faces[e];
        f.erase(f.begin() + static_cast<long>(i));
        boundary[f] += i % 2 ? -z[e] : z[e];
      }
  return std::all_of(boundary.begin(), boundary.end(), [](const auto& b) { return b.second == 0; });
}
}  // namespace scrwalk
