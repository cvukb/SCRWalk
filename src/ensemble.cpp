#include "scrwalk/ensemble.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <numbers>
#include <stdexcept>
#include <thread>

namespace scrwalk {
namespace {
constexpr double kOne = 16777216.0;  // 2^24

template <class F>
void parallel_for(std::size_t n, F&& f) {
  const char* asked = std::getenv("SCRWALK_THREADS");  // to share a server
  const long limit = asked ? std::atol(asked) : static_cast<long>(std::thread::hardware_concurrency());
  const std::size_t workers = std::min<std::size_t>(n, static_cast<std::size_t>(std::max(1L, limit)));
  std::atomic<std::size_t> next{0};
  const auto work = [&] {
    for (std::size_t i; (i = next.fetch_add(1)) < n;) f(i);
  };
  std::vector<std::thread> pool;
  for (std::size_t w = 1; w < workers; ++w) pool.emplace_back(work);
  work();
  for (auto& t : pool) t.join();
}

// Philox on W consecutive counters; every line is a loop over lanes, which the compiler vectorises.
template <int W>
struct Batch {
  u32 v[4][W];
  void fill(u64 counter, u32 c2, u32 c3, u32 key0, u32 key1) {
    for (int i = 0; i < W; ++i) {
      const u64 c = counter + static_cast<u64>(i);
      v[0][i] = static_cast<u32>(c);
      v[1][i] = static_cast<u32>(c >> 32);
      v[2][i] = c2;
      v[3][i] = c3;
    }
    for (int round = 0; round < 10; ++round) {
      for (int i = 0; i < W; ++i) {
        const u64 p0 = static_cast<u64>(0xD2511F53u) * v[0][i], p1 = static_cast<u64>(0xCD9E8D57u) * v[2][i];
        v[0][i] = static_cast<u32>(p1 >> 32) ^ v[1][i] ^ key0;
        v[2][i] = static_cast<u32>(p0 >> 32) ^ v[3][i] ^ key1;
        v[1][i] = static_cast<u32>(p1);
        v[3][i] = static_cast<u32>(p0);
      }
      key0 += 0x9E3779B9u;
      key1 += 0xBB67AE85u;
    }
  }
  Draw4 operator[](int i) const { return {{v[0][i], v[1][i], v[2][i], v[3][i]}}; }
};

Draw4 draw(u64 counter, u32 chain, u32 stream, const WalkParams& p) {
  return philox(static_cast<u32>(counter), static_cast<u32>(counter >> 32), chain, stream, p.seed0, p.seed1);
}

// Binary indexed tree over the weights |<boundary(tau), sigma>|.
class WeightTree {
 public:
  explicit WeightTree(std::size_t n) : tree_(n + 1, 0), weight_(n, 0), top_(std::bit_floor(n)) {}
  void set(std::size_t i, u32 w) {
    const auto delta = static_cast<std::int64_t>(w) - weight_[i];
    if (!delta) return;
    weight_[i] = w;
    total_ += delta;
    for (++i; i < tree_.size(); i += i & (~i + 1)) tree_[i] += delta;
  }
  u64 total() const { return static_cast<u64>(total_); }
  std::size_t find(u64 target) const {  // index whose cumulated weight first exceeds target
    std::size_t at = 0;
    auto left = static_cast<std::int64_t>(target);
    for (std::size_t step = top_; step; step >>= 1)
      if (at + step < tree_.size() && tree_[at + step] <= left) left -= tree_[at += step];
    return at;
  }

 private:
  std::vector<std::int64_t> tree_;
  std::vector<u32> weight_;
  std::size_t top_;
  std::int64_t total_ = 0;
};

u64 scale_to(u32 high, u32 low, u64 range) {  // uniform on [0, range), range < 2^63
  const u64 r = (static_cast<u64>(high) << 32) | low;
  return static_cast<u64>((static_cast<unsigned __int128>(r) * range) >> 64);
}

WalkParams make_params(const Complex& c, u64 seed, bool mod2) {
  if (c.coface_count() == 0 || c.coface_count() > 0xFFFFFFFFull) throw std::invalid_argument("no coface, or too many");
  WalkParams p{};
  p.cofaces = static_cast<u32>(c.coface_count());
  p.faces = static_cast<u32>(c.face_count());
  p.arity = static_cast<u32>(c.arity());
  p.mod2 = mod2;
  p.seed0 = static_cast<u32>(seed);
  p.seed1 = static_cast<u32>(seed >> 32);
  p.budget = 1u << 20;
  return p;
}

void refresh_star(const Complex& c, const WalkParams& p, u32 tau, const i32* z, WeightTree& tree) {
  for (u32 i = 0; i < p.arity; ++i) {
    const auto e = static_cast<std::size_t>(std::abs(c.incidence[tau * p.arity + i])) - 1;
    for (u32 s = c.star_begin[e]; s < c.star_begin[e + 1]; ++s)
      tree.set(c.star[s], static_cast<u32>(std::abs(overlap(c.star[s], p, c.incidence.data(), z))));
  }
}

WeightTree full_tree(const Complex& c, const WalkParams& p, const i32* z) {
  WeightTree tree(p.cofaces);
  for (u32 t = 0; t < p.cofaces; ++t) tree.set(t, static_cast<u32>(std::abs(overlap(t, p, c.incidence.data(), z))));
  return tree;
}
}  // namespace

Ensemble::Ensemble(const Complex& c, std::size_t chains, u64 seed, double rate_scale, bool mod2, Device device,
                   u32 first_chain)
    : complex_(c),
      rate_scale_(rate_scale),
      params_(make_params(c, seed, mod2)),
      z_(chains * c.face_count(), 0),
      heads_(chains, ChainHead{}),
      log_table_((1u << LOG_TABLE_BITS) + 2, 0),
      poisson_table_((TAU_MAX_WEIGHT + 1) * TAU_MAX_COUNT, 0xFFFFFFFFu) {
  if (!chains || !(rate_scale > 0)) throw std::invalid_argument("need chains > 0 and rate_scale > 0");
  params_.chain0 = first_chain;
  for (u32 i = 0; i <= 1u << LOG_TABLE_BITS; ++i)
    log_table_[i] = static_cast<u32>(std::lround(kOne * std::log1p(i / double(1u << LOG_TABLE_BITS))));
  log_table_.back() = log_table_[1u << LOG_TABLE_BITS];
  if (device == Device::metal) {
    if (MetalBackend::device_name().empty()) throw std::runtime_error("Metal is not available here");
    metal_ = std::make_unique<MetalBackend>(c, z_, heads_, log_table_, poisson_table_);
  }
}
Ensemble::~Ensemble() = default;

void Ensemble::set_all(std::span<const i32> z) {
  if (z.size() != faces()) throw std::invalid_argument("initial chain of the wrong size");
  for (std::size_t i = 0; i < chains(); ++i)
    for (std::size_t e = 0; e < faces(); ++e) z_[i * faces() + e] = params_.mod2 ? std::abs(z[e]) % 2 : z[e];
}

void Ensemble::set_random(double density) {
  const double cut = density * 4294967296.0;
  parallel_for(chains(), [&](std::size_t i) {
    for (std::size_t e = 0; e < faces(); ++e) {
      const auto r = draw(e, params_.chain0 + static_cast<u32>(i), STREAM_INIT, params_);
      z_[i * faces() + e] = r.v[0] < cut ? (params_.mod2 || r.v[1] >> 31 ? 1 : -1) : 0;
    }
  });
}

void Ensemble::synchronise() {  // tightens the bound, which may only grow during a run
  parallel_for(chains(), [&](std::size_t i) {
    i32 length = 0, top = 1;
    for (std::size_t e = 0; e < faces(); ++e) {
      const i32 a = std::abs(z_[i * faces() + e]);
      length += a;
      top = std::max(top, a);
    }
    heads_[i].length = length;
    heads_[i].bound = top;
  });
}

void Ensemble::advance(double duration, Engine engine, double tau_step) {
  if (!(duration > 0)) throw std::invalid_argument("duration must be positive");
  synchronise();
  if (engine == Engine::tau_leap) {
    tau_leap(duration, tau_step);
  } else {
    const double exact = duration * rate_scale_ * params_.cofaces * kOne + tick_remainder_;
    if (exact > 9e18) throw std::invalid_argument("duration too long for one call");
    const double ticks = std::floor(exact);
    tick_remainder_ = exact - ticks;
    for (auto& h : heads_) h.clock = 0;
    if (engine == Engine::rejection)
      rejection(static_cast<u64>(ticks));
    else
      gillespie(static_cast<u64>(ticks));
  }
  synchronise();
  time_ += duration;
}

void Ensemble::rejection(u64 horizon) {
  params_.horizon = horizon;
  if (metal_) return metal_->rejection(params_);
  parallel_for(chains(), [&](std::size_t i) {
    Batch<16> batch;
    ChainHead head = heads_[i];
    i32* z = z_.data() + i * faces();
    for (bool running = true; running;) {
      batch.fill(head.proposals, params_.chain0 + static_cast<u32>(i), STREAM_JUMP, params_.seed0, params_.seed1);
      for (int b = 0; b < 16 && running; ++b)
        running = propose(batch[b], params_, complex_.incidence.data(), log_table_.data(), z, head);
    }
    heads_[i] = head;
  });
}

void Ensemble::gillespie(u64 horizon) {
  parallel_for(chains(), [&](std::size_t i) {
    ChainHead head = heads_[i];
    i32* z = z_.data() + i * faces();
    auto tree = full_tree(complex_, params_, z);
    while (tree.total()) {
      const auto r = draw(head.proposals++, params_.chain0 + static_cast<u32>(i), STREAM_JUMP, params_);
      head.clock += static_cast<u64>(exponential_q24(r.v[0], log_table_.data())) * params_.cofaces / tree.total();
      if (head.clock >= horizon) break;
      const u32 tau = static_cast<u32>(tree.find(scale_to(r.v[1], r.v[2], tree.total())));
      apply_jump(tau, overlap(tau, params_, complex_.incidence.data(), z), params_, complex_.incidence.data(), z, head);
      refresh_star(complex_, params_, tau, z, tree);
    }
    head.clock = horizon;
    heads_[i] = head;
  });
}

void Ensemble::tau_leap(double duration, double step) {
  if (params_.mod2) throw std::invalid_argument("tau-leaping needs integer coefficients");
  if (!(step > 0)) throw std::invalid_argument("tau-leaping needs a positive step");
  const u64 steps = static_cast<u64>(std::ceil(duration / step - 1e-9));
  const double mean = duration / static_cast<double>(steps) * rate_scale_;
  for (u32 w = 0; w <= TAU_MAX_WEIGHT; ++w) {
    double mass = std::exp(-mean * w), sum = mass;
    for (u32 j = 0; j < TAU_MAX_COUNT; ++j) {
      poisson_table_[w * TAU_MAX_COUNT + j] = static_cast<u32>(std::min(4294967295.0, sum * 4294967296.0));
      sum += mass *= mean * w / (j + 1);
    }
  }
  if (metal_) {
    metal_->tau_leap(params_, tau_steps_, steps);
  } else {
    std::atomic<u64> overflow{0};
    parallel_for(chains(), [&](std::size_t i) {
      std::vector<i32> delta(faces());
      i32* z = z_.data() + i * faces();
      Batch<16> batch;
      u64 clipped = 0;
      const u32 blocks = (params_.cofaces + 3) / 4, k = params_.arity;
      for (u64 s = 0; s < steps; ++s) {
        std::fill(delta.begin(), delta.end(), 0);
        for (u32 b = 0; b < blocks; b += 16) {
          // counter = (block, step), so that one Philox call serves four consecutive cofaces
          batch.fill(((tau_steps_ + s) << 32) | b, params_.chain0 + static_cast<u32>(i), STREAM_TAU, params_.seed0,
                     params_.seed1);
          for (u32 j = 0; j < 64; ++j) {
            const u32 t = 4 * b + j;
            if (t >= params_.cofaces) break;
            const i32 w = overlap(t, params_, complex_.incidence.data(), z);
            if (!w) continue;
            const u32 a = static_cast<u32>(std::abs(w));
            clipped += a > TAU_MAX_WEIGHT;
            const i32 count = static_cast<i32>(
                poisson_count(batch.v[j % 4][j / 4], std::min<u32>(a, TAU_MAX_WEIGHT), poisson_table_.data()));
            if (!count) continue;
            const i32 fire = w > 0 ? count : -count;
            for (u32 q = 0; q < k; ++q) {
              const i32 f = complex_.incidence[t * k + q];
              delta[std::abs(f) - 1] -= f > 0 ? fire : -fire;
            }
            heads_[i].jumps += static_cast<u64>(count);
          }
        }
        for (std::size_t e = 0; e < faces(); ++e) z[e] += delta[e];
      }
      overflow += clipped;
    });
    overflows_ += overflow;
  }
  tau_steps_ += steps;
}

std::vector<i32> anneal(const Complex& c, std::span<const i32> start, std::size_t restarts, u64 seed, double t0,
                        double alpha, u64 steps, std::size_t samples, std::span<i32> energy) {
  if (start.size() != c.face_count() || energy.size() != restarts * samples || !(t0 > 0) || !(alpha > 0 && alpha <= 1))
    throw std::invalid_argument("anneal: bad arguments");
  const auto p = make_params(c, seed, false);
  std::vector<i32> best(restarts * c.face_count());
  parallel_for(restarts, [&](std::size_t i) {
    std::vector<i32> z(start.begin(), start.end());
    ChainHead head{0, 0, 0, 0, 1};
    for (const i32 x : z) head.length += std::abs(x);
    auto tree = full_tree(c, p, z.data());
    i32 best_energy = head.length;
    auto keep = [&] { std::copy(z.begin(), z.end(), best.begin() + static_cast<long>(i * z.size())); };
    keep();
    double log_t = std::log(t0);
    std::size_t sample = 0;
    for (u64 s = 0; s < steps; ++s) {
      while (sample < samples && sample * steps <= s * samples) energy[i * samples + sample++] = head.length;
      if (!tree.total()) break;
      const auto r = draw(s, static_cast<u32>(i), STREAM_ANNEAL, p);
      const u32 tau = static_cast<u32>(tree.find(scale_to(r.v[1], r.v[2], tree.total())));
      const i32 w = overlap(tau, p, c.incidence.data(), z.data());
      const ChainHead before = head;
      apply_jump(tau, w, p, c.incidence.data(), z.data(), head);
      log_t += std::log(alpha);
      const i32 rise = head.length - before.length;
      if (rise > 0 && r.v[0] / 4294967296.0 >= std::exp(-rise / std::exp(log_t))) {
        for (u32 q = 0; q < p.arity; ++q) {  // refused: put the boundary back
          const i32 f = c.incidence[tau * p.arity + q];
          z[std::abs(f) - 1] += (f > 0) == (w > 0) ? 1 : -1;
        }
        head = before;
        continue;
      }
      refresh_star(c, p, tau, z.data(), tree);
      if (head.length < best_energy) best_energy = head.length, keep();
    }
    while (sample < samples) energy[i * samples + sample++] = head.length;
  });
  return best;
}

void langevin(const Complex& c, std::span<float> z, std::size_t chains, u64 seed, double rate_scale, double duration,
              double step, u64 first_step) {
  const auto p = make_params(c, seed, false);
  if (z.size() != chains * c.face_count() || !(step > 0)) throw std::invalid_argument("langevin: bad arguments");
  const u64 steps = static_cast<u64>(std::ceil(duration / step - 1e-9));
  const float h = static_cast<float>(duration / static_cast<double>(steps) * rate_scale), root = std::sqrt(h);
  parallel_for(chains, [&](std::size_t i) {
    std::vector<float> delta(p.faces);
    float* x = z.data() + i * p.faces;
    for (u64 s = 0; s < steps; ++s) {
      std::fill(delta.begin(), delta.end(), 0.f);
      for (u32 t = 0; t < p.cofaces; ++t) {
        float w = 0;
        for (u32 q = 0; q < p.arity; ++q) {
          const i32 f = c.incidence[t * p.arity + q];
          w += f > 0 ? x[f - 1] : -x[-f - 1];
        }
        const auto r = draw(((first_step + s) << 32) | t, static_cast<u32>(i), STREAM_GAUSS, p);
        const float radius = std::sqrt(-2.f * std::log((r.v[0] + 1.f) / 4294967296.f));
        const float normal = radius * std::cos(2.f * std::numbers::pi_v<float> * (r.v[1] / 4294967296.f));
        const float fire = w * h + std::sqrt(std::abs(w)) * root * normal;
        for (u32 q = 0; q < p.arity; ++q) {
          const i32 f = c.incidence[t * p.arity + q];
          delta[std::abs(f) - 1] -= f > 0 ? fire : -fire;
        }
      }
      for (u32 e = 0; e < p.faces; ++e) x[e] += delta[e];
    }
  });
}

std::vector<double> expected_chain(const Complex& c, std::span<const i32> z0, double rate_scale, double duration) {
  const std::size_t m = c.face_count(), k = static_cast<std::size_t>(c.arity());
  if (z0.size() != m) throw std::invalid_argument("initial chain of the wrong size");
  std::vector<double> x(z0.begin(), z0.end()), y(m), sum(m), slope(m);
  const auto minus_laplacian = [&](const std::vector<double>& in, std::vector<double>& out) {
    std::fill(out.begin(), out.end(), 0.0);
    for (std::size_t t = 0; t < c.coface_count(); ++t) {
      double w = 0;
      for (std::size_t q = 0; q < k; ++q) {
        const i32 f = c.incidence[t * k + q];
        w += f > 0 ? in[f - 1] : -in[-f - 1];
      }
      for (std::size_t q = 0; q < k; ++q) {
        const i32 f = c.incidence[t * k + q];
        out[std::abs(f) - 1] -= f > 0 ? w : -w;
      }
    }
  };
  u32 degree = 0;
  for (std::size_t e = 0; e < m; ++e) degree = std::max(degree, c.star_begin[e + 1] - c.star_begin[e]);
  const double largest = rate_scale * static_cast<double>(k * degree);  // bound of the spectrum
  const auto steps = static_cast<std::size_t>(std::ceil(duration * largest * 10)) + 1;
  const double h = duration / static_cast<double>(steps) * rate_scale;
  constexpr double at[4] = {0, 0.5, 0.5, 1}, weight[4] = {1. / 6, 1. / 3, 1. / 3, 1. / 6};
  for (std::size_t s = 0; s < steps; ++s) {
    std::fill(sum.begin(), sum.end(), 0.0);
    for (int stage = 0; stage < 4; ++stage) {
      for (std::size_t e = 0; e < m; ++e) y[e] = x[e] + at[stage] * h * slope[e];
      if (stage == 0) y = x;
      minus_laplacian(y, slope);
      for (std::size_t e = 0; e < m; ++e) sum[e] += weight[stage] * slope[e];
    }
    for (std::size_t e = 0; e < m; ++e) x[e] += h * sum[e];
  }
  return x;
}

void mean_field(std::span<double> law, int order, double p, double duration, double step) {
  const int size = static_cast<int>(law.size() / 2), others = order + 1;
  if (law.size() % 2 == 0 || size < 1 || order < 0) throw std::invalid_argument("mean_field: bad arguments");
  const auto steps = static_cast<std::size_t>(std::ceil(duration / step));
  const double h = duration / static_cast<double>(steps) * p;
  std::vector<double> flow(law.size());
  for (std::size_t s = 0; s < steps; ++s) {
    std::vector<double> sum{1.0};  // law of the sum of the k + 1 other coefficients
    for (int o = 0; o < others; ++o) {
      std::vector<double> next(sum.size() + law.size() - 1, 0.0);
      for (std::size_t i = 0; i < sum.size(); ++i)
        for (std::size_t j = 0; j < law.size(); ++j) next[i + j] += sum[i] * law[j];
      sum = std::move(next);
    }
    std::fill(flow.begin(), flow.end(), 0.0);
    for (int z = -size; z <= size; ++z) {
      double down = 0, up = 0;
      for (std::size_t i = 0; i < sum.size(); ++i) {
        const int w = z + static_cast<int>(i) - others * size;
        (w > 0 ? down : up) += std::abs(w) * sum[i];
      }
      if (z == -size) down = 0;
      if (z == size) up = 0;
      const double mass = law[z + size];
      flow[z + size] -= (down + up) * mass;
      if (down > 0) flow[z + size - 1] += down * mass;
      if (up > 0) flow[z + size + 1] += up * mass;
    }
    for (std::size_t i = 0; i < law.size(); ++i) law[i] += h * flow[i];
  }
}
}  // namespace scrwalk
