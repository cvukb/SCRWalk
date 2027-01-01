// Integer-only core of the samplers, compiled BOTH as C++ and as Metal Shading Language.
// No floating point is used to decide a jump, so a CPU run and a GPU run with the same seed
// follow the same trajectory bit for bit.
#ifndef SCRWALK_KERNEL_CORE_H
#define SCRWALK_KERNEL_CORE_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
typedef uint u32;
typedef ulong u64;
typedef int i32;
#define SCR_FN inline
#define SCR_RO constant
#define SCR_RW device
SCR_FN u32 scr_mulhi(u32 a, u32 b) { return mulhi(a, b); }
SCR_FN u32 scr_clz(u32 a) { return clz(a); }
#else
#include <bit>
#include <cstdint>
namespace scrwalk {
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i32 = std::int32_t;
#define SCR_FN inline
#define SCR_RO const
#define SCR_RW
SCR_FN u32 scr_mulhi(u32 a, u32 b) { return static_cast<u32>((static_cast<u64>(a) * b) >> 32); }
SCR_FN u32 scr_clz(u32 a) { return static_cast<u32>(std::countl_zero(a)); }
#endif

enum : u32 { STREAM_JUMP = 0u, STREAM_TAU = 1u, STREAM_GAUSS = 2u, STREAM_INIT = 3u, STREAM_ANNEAL = 4u };
enum : u32 { LOG_TABLE_BITS = 10u, LN2_Q24 = 11629080u };
enum : u32 { TAU_MAX_WEIGHT = 64u, TAU_MAX_COUNT = 16u };

struct Draw4 {
  u32 v[4];
};

// Philox4x32-10 (Salmon, Moraes, Dror, Shaw, SC'11): a keyed bijection of a 128-bit counter.
SCR_FN Draw4 philox(u32 c0, u32 c1, u32 c2, u32 c3, u32 k0, u32 k1) {
  for (int round = 0; round < 10; ++round) {
    const u32 hi0 = scr_mulhi(0xD2511F53u, c0), lo0 = 0xD2511F53u * c0;
    const u32 hi1 = scr_mulhi(0xCD9E8D57u, c2), lo1 = 0xCD9E8D57u * c2;
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  Draw4 out;
  out.v[0] = c0;
  out.v[1] = c1;
  out.v[2] = c2;
  out.v[3] = c3;
  return out;
}

// Unit exponential in fixed point (24 fractional bits): -log(r / 2^32), from a table of log(1 + i/1024)
// with linear interpolation (error below 2e-7).
SCR_FN u32 exponential_q24(u32 r, SCR_RO u32* log_table) {
  r |= 1u;
  const u32 zeros = scr_clz(r);
  const u32 mantissa = (r << zeros) << 1;  // fraction bits of 1.f
  const u32 index = mantissa >> (32u - LOG_TABLE_BITS);
  const u32 fraction = (mantissa << LOG_TABLE_BITS) >> 16;  // 16 bits
  const u32 low = log_table[index], high = log_table[index + 1u];
  const u32 log_f = low + (((high - low) * fraction) >> 16);
  return (zeros + 1u) * LN2_Q24 - log_f;
}

// Per-chain bookkeeping, shared by the CPU and the GPU.
struct ChainHead {
  u64 clock;      // elapsed time, in ticks of 1 / (cofaces * rate_scale * 2^24)
  u64 proposals;  // index of the next random block: the whole state of the generator
  u64 jumps;
  i32 length;  // sum of |coefficient|
  i32 bound;   // upper bound of |coefficient|, non-decreasing between two synchronisations
};

struct WalkParams {
  u64 horizon;
  u32 cofaces;
  u32 faces;
  u32 arity;  // k + 2 faces per coface
  u32 mod2;   // 1 for coefficients in Z/2Z
  u32 seed0, seed1;
  u32 budget;  // maximal number of proposals in one call
  u32 chain0;  // global index of the first chain
};

SCR_FN i32 scr_abs(i32 x) { return x < 0 ? -x : x; }

// <boundary(tau), sigma>, or the number of common faces in Z/2Z.
SCR_FN i32 overlap(u32 tau, SCR_RO WalkParams& p, SCR_RO i32* faces, SCR_RW const i32* z) {
  i32 w = 0;
  for (u32 i = 0; i < p.arity; ++i) {
    const i32 f = faces[tau * p.arity + i];  // face index + 1, with the sign of the incidence
    w += f > 0 ? z[f - 1] : (p.mod2 ? z[-f - 1] : -z[-f - 1]);
  }
  return w;
}

// sigma <- sigma - sign(w) boundary(tau), or the symmetric difference in Z/2Z.
SCR_FN void apply_jump(u32 tau, i32 w, SCR_RO WalkParams& p, SCR_RO i32* faces, SCR_RW i32* z, SCR_RW ChainHead& head) {
  const i32 sign = w > 0 ? 1 : -1;
  i32 length = head.length, bound = head.bound;
  for (u32 i = 0; i < p.arity; ++i) {
    const i32 f = faces[tau * p.arity + i];
    const u32 e = static_cast<u32>(f > 0 ? f : -f) - 1u;
    const i32 before = z[e];
    const i32 after = p.mod2 ? 1 - before : before - (f > 0 ? sign : -sign);
    z[e] = after;
    length += scr_abs(after) - scr_abs(before);
    bound = scr_abs(after) > bound ? scr_abs(after) : bound;
  }
  head.length = length;
  head.bound = bound;
  head.jumps += 1;
}

// One proposal of the thinned Poisson clock. Returns false once the chain has reached the horizon.
SCR_FN bool propose(Draw4 r, SCR_RO WalkParams& p, SCR_RO i32* faces, SCR_RO u32* log_table, SCR_RW i32* z,
                    SCR_RW ChainHead& head) {
  if (head.length == 0) {  // the null chain is absorbing
    head.clock = p.horizon;
    return false;
  }
  const u32 cap = p.arity * static_cast<u32>(head.bound);
  const u64 next = head.clock + exponential_q24(r.v[0], log_table) / cap;
  head.proposals += 1;  // even when the horizon is crossed: fresh numbers afterwards (memoryless)
  if (next >= p.horizon) {
    head.clock = p.horizon;
    return false;
  }
  head.clock = next;
  const u32 tau = scr_mulhi(r.v[1], p.cofaces);
  const i32 w = overlap(tau, p, faces, z);
  if (scr_mulhi(r.v[2], cap) < static_cast<u32>(scr_abs(w))) apply_jump(tau, w, p, faces, z, head);
  return true;
}

// Poisson count by inversion, from one 32-bit number and a table of cumulative probabilities.
SCR_FN u32 poisson_count(u32 r, u32 weight, SCR_RO u32* table) {
  u32 count = 0;
  while (count < TAU_MAX_COUNT - 1u && r >= table[weight * TAU_MAX_COUNT + count]) ++count;
  return count;
}

#ifndef __METAL_VERSION__
}  // namespace scrwalk
#endif
#endif
