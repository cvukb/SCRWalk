// C interface used by python/scrwalk (ctypes). Every function returns 0, or -1 and sets scr_error().
#include <cstring>
#include <exception>

#include "scrwalk/ensemble.hpp"

using namespace scrwalk;
namespace {
thread_local std::string last_error;
template <class F>
int guard(F&& f) {
  try {
    f();
    return 0;
  } catch (const std::exception& e) {
    last_error = e.what();
    return -1;
  }
}
}  // namespace

extern "C" {
const char* scr_error() { return last_error.c_str(); }
const char* scr_metal_device() {
  static const std::string name = MetalBackend::device_name();
  return name.c_str();
}

int scr_complex(const char* kind, const double* a, int count, int order, u64 seed, const char* path, Complex** out) {
  return guard([&] {
    const std::string k = kind;
    const auto n = [&](int i) { return static_cast<int>(a[i]); };
    Complex c;
    if (k == "linial_meshulam")
      c = linial_meshulam(n(0), a[1], order, seed);
    else if (k == "flag_triangles")
      c = flag_triangles(n(0), a[1], seed);
    else if (k == "clique")
      c = clique_complex(n(0), a[1], seed);
    else if (k == "torus")
      c = torus_triangulation(n(0), n(1));
    else if (k == "file")
      c = read_triangles(path);
    else if (k == "rips") {
      std::vector<Disc> holes;
      for (int i = 2; i + 2 < count; i += 3) holes.push_back({a[i], a[i + 1], a[i + 2]});
      c = vietoris_rips(n(0), a[1], holes, seed);
    } else
      throw std::invalid_argument("unknown complex: " + k);
    *out = new Complex(std::move(c));
  });
}
void scr_complex_free(Complex* c) { delete c; }
void scr_complex_sizes(const Complex* c, u64* out) {
  out[0] = static_cast<u64>(c->vertices);
  out[1] = c->face_count();
  out[2] = c->coface_count();
  out[3] = c->points.size();
}
void scr_complex_export(const Complex* c, i32* faces, i32* cofaces, double* points) {
  for (const auto& s : c->faces)
    for (int v : s) *faces++ = v;
  for (const auto& s : c->cofaces)
    for (int v : s) *cofaces++ = v;
  for (const auto& p : c->points) *points++ = p[0], *points++ = p[1];
}
int scr_boundary(const Complex* c, u64 coface, i32* out) {
  return guard([&] {
    const auto z = boundary_of(*c, coface);
    std::copy(z.begin(), z.end(), out);
  });
}
int scr_disc(const Complex* c, double radius, i32* out) {
  return guard([&] {
    const auto z = disc_boundary(*c, radius);
    std::copy(z.begin(), z.end(), out);
  });
}
// Number of classes; writes at most `capacity` cycles.
int scr_holes(const Complex* c, i32* out, int capacity, int* found) {
  return guard([&] {
    const auto cycles = hole_cycles(*c);
    *found = static_cast<int>(cycles.size());
    for (int i = 0; i < std::min(capacity, *found); ++i) out = std::copy(cycles[i].begin(), cycles[i].end(), out);
  });
}
int scr_is_cycle(const Complex* c, const i32* z) { return is_cycle(*c, {z, c->face_count()}); }

int scr_ensemble(const Complex* c, u64 chains, u64 seed, double rate_scale, int mod2, int metal, u32 first_chain,
                 Ensemble** out) {
  return guard([&] {
    *out = new Ensemble(*c, chains, seed, rate_scale, mod2, metal ? Device::metal : Device::cpu, first_chain);
  });
}
void scr_ensemble_free(Ensemble* e) { delete e; }
i32* scr_state(Ensemble* e) { return e->state(); }
int scr_set_random(Ensemble* e, double density) {
  return guard([&] { e->set_random(density); });
}
int scr_advance(Ensemble* e, double duration, int engine, double step) {
  return guard([&] { e->advance(duration, static_cast<Engine>(engine), step); });
}
void scr_counters(const Ensemble* e, u64* proposals, u64* jumps, u64* overflows) {
  for (std::size_t i = 0; i < e->chains(); ++i) proposals[i] = e->head(i).proposals, jumps[i] = e->head(i).jumps;
  *overflows = e->overflows();
}

int scr_anneal(const Complex* c, const i32* start, u64 restarts, u64 seed, double t0, double alpha, u64 steps,
               u64 samples, i32* best, i32* energy) {
  return guard([&] {
    const auto b =
        anneal(*c, {start, c->face_count()}, restarts, seed, t0, alpha, steps, samples, {energy, restarts * samples});
    std::copy(b.begin(), b.end(), best);
  });
}
int scr_langevin(const Complex* c, float* z, u64 chains, u64 seed, double scale, double duration, double step,
                 u64 first) {
  return guard([&] { langevin(*c, {z, chains * c->face_count()}, chains, seed, scale, duration, step, first); });
}
int scr_expected(const Complex* c, const i32* z0, double scale, double duration, double* out) {
  return guard([&] {
    const auto m = expected_chain(*c, {z0, c->face_count()}, scale, duration);
    std::copy(m.begin(), m.end(), out);
  });
}
int scr_mean_field(double* law, u64 size, int order, double p, double duration, double step) {
  return guard([&] { mean_field({law, size}, order, p, duration, step); });
}
void scr_philox(const u32* counter, const u32* key, u32* out) {
  const auto r = philox(counter[0], counter[1], counter[2], counter[3], key[0], key[1]);
  std::memcpy(out, r.v, sizeof r.v);
}
}
