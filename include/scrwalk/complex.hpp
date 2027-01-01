// Simplicial complexes, reduced to what the walk of order k needs: the k-faces, the (k+1)-faces
// and the signed incidence between them.
#pragma once
#include <array>
#include <cstdlib>
#include <new>
#include <span>
#include <string>
#include <vector>

#include "scrwalk/kernel_core.h"

namespace scrwalk {

// Page-aligned storage: Metal can wrap it without a copy (unified memory).
template <class T>
struct PageAllocator {
  using value_type = T;
  static constexpr std::size_t page = 16384;
  PageAllocator() = default;
  template <class U>
  PageAllocator(const PageAllocator<U>&) {}
  static std::size_t bytes(std::size_t n) { return (n * sizeof(T) + page - 1) / page * page; }
  T* allocate(std::size_t n) {
    void* p = nullptr;
    if (posix_memalign(&p, page, bytes(n ? n : 1))) throw std::bad_alloc();
    return static_cast<T*>(p);
  }
  void deallocate(T* p, std::size_t) { std::free(p); }
  template <class U>
  bool operator==(const PageAllocator<U>&) const {
    return true;
  }
};
template <class T>
using PageVector = std::vector<T, PageAllocator<T>>;

struct Complex {
  int order = 1;  // k: the walk lives on k-chains
  int vertices = 0;
  std::vector<std::vector<int>> faces;        // k-faces, sorted vertices, lexicographic order
  std::vector<std::vector<int>> cofaces;      // (k+1)-faces, sorted vertices
  PageVector<i32> incidence;                  // cofaces x (k+2): sign * (face index + 1)
  std::vector<u32> star_begin, star;          // compressed list of the cofaces of each face
  std::vector<std::array<double, 2>> points;  // optional, for the figures
  std::array<double, 2> period{0, 0};         // periods of a flat torus, 0 if none

  int arity() const { return order + 2; }
  std::size_t face_count() const { return faces.size(); }
  std::size_t coface_count() const { return cofaces.size(); }
};

// Builds the incidence. `extra_faces` are k-faces that no coface contains.
Complex from_cofaces(int order, int vertices, std::vector<std::vector<int>> cofaces,
                     std::vector<std::vector<int>> extra_faces = {});
Complex linial_meshulam(int vertices, double p, int order, u64 seed);  // p = 1: full skeleton
Complex flag_triangles(int vertices, double p, u64 seed);              // all edges, triangles = cliques of G(n, p)
Complex clique_complex(int vertices, double p, u64 seed);              // edges and cliques of G(n, p)
struct Disc {
  double x, y, radius;
};
Complex vietoris_rips(int vertices, double threshold, std::span<const Disc> holes, u64 seed);
Complex torus_triangulation(int columns, int rows);
Complex read_triangles(const std::string& path);  // one "a b c" per line

using Chain = std::vector<i32>;
Chain boundary_of(const Complex& c, std::size_t coface);
Chain disc_boundary(const Complex& c, double radius);  // planar or flat-torus triangulations
// One integral 1-cycle, with coefficients 0 and +-1, per class of a basis of H_1(Z/2Z).
std::vector<Chain> hole_cycles(const Complex& c);
bool is_cycle(const Complex& c, std::span<const i32> z);  // order 1 and above
}  // namespace scrwalk
