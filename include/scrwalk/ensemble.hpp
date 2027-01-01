// Many independent copies of the cycle-valued walk on one complex, and the ways to advance them.
#pragma once
#include <memory>

#include "scrwalk/complex.hpp"

namespace scrwalk {

enum class Engine { rejection, gillespie, tau_leap };
enum class Device { cpu, metal };

class MetalBackend;  // src/metal_backend.mm, or a stub where Metal does not exist

class Ensemble {
 public:
  // rate_scale multiplies every rate: 1/n in the dense regime, 1 for the walk of the article.
  Ensemble(const Complex& c, std::size_t chains, u64 seed, double rate_scale, bool mod2, Device device,
           u32 first_chain = 0);
  ~Ensemble();

  void set_all(std::span<const i32> z);
  void set_random(double density);  // independent signs: a chain, usually not a cycle
  void advance(double duration, Engine engine, double tau_step = 0);

  std::size_t chains() const { return heads_.size(); }
  std::size_t faces() const { return params_.faces; }
  double time() const { return time_; }
  i32* state() { return z_.data(); }  // chains x faces
  const ChainHead& head(std::size_t i) const { return heads_[i]; }
  u64 overflows() const { return overflows_; }  // tau-leaping: weights beyond the table

 private:
  void synchronise();
  void rejection(u64 horizon);
  void gillespie(u64 horizon);
  void tau_leap(double duration, double step);

  const Complex& complex_;
  double rate_scale_, time_ = 0, tick_remainder_ = 0;
  u64 tau_steps_ = 0, overflows_ = 0;
  WalkParams params_{};
  PageVector<i32> z_;
  PageVector<ChainHead> heads_;
  PageVector<u32> log_table_, poisson_table_;
  std::unique_ptr<MetalBackend> metal_;
};

class MetalBackend {
 public:
  static std::string device_name();  // empty when there is no usable GPU
  MetalBackend(const Complex& c, PageVector<i32>& z, PageVector<ChainHead>& heads, PageVector<u32>& log_table,
               PageVector<u32>& poisson_table);
  ~MetalBackend();
  void rejection(WalkParams params);
  void tau_leap(const WalkParams& params, u64 first_step, u64 steps);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Simulated annealing of Section 5 of the article, independent restarts in parallel. Returns the best chain
// of each restart (chains x faces); `energy` receives the current energy, restarts x samples.
std::vector<i32> anneal(const Complex& c, std::span<const i32> start, std::size_t restarts, u64 seed, double t0,
                        double alpha, u64 steps, std::size_t samples, std::span<i32> energy);

// Gaussian (Langevin) approximation with real coefficients, Euler-Maruyama. z: chains x faces, in place.
void langevin(const Complex& c, std::span<float> z, std::size_t chains, u64 seed, double rate_scale, double duration,
              double step, u64 first_step);

// Exact mean of the walk: solves dm/dt = -rate_scale * L_up m by fourth-order Runge-Kutta.
std::vector<double> expected_chain(const Complex& c, std::span<const i32> z0, double rate_scale, double duration);

// Mean-field law of one coefficient, for a full skeleton with coface density p. law: 2 * size + 1 masses,
// rates already divided by n. In place.
void mean_field(std::span<double> law, int order, double p, double duration, double step);
}  // namespace scrwalk
