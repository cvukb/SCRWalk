// Appended to include/scrwalk/kernel_core.h and compiled at run time: no Xcode needed.

// One thread = one chain. Runs at most `budget` proposals, so that a command buffer stays short.
kernel void rejection(constant WalkParams& p [[buffer(0)]], constant int* faces [[buffer(1)]],
                      constant uint* log_table [[buffer(2)]], device int* z [[buffer(3)]],
                      device ChainHead* heads [[buffer(4)]], device atomic_uint* unfinished [[buffer(5)]],
                      uint chain [[thread_position_in_grid]]) {
  device int* mine = z + ulong(chain) * p.faces;
  device ChainHead& head = heads[chain];
  if (head.clock >= p.horizon) return;
  bool running = true;
  for (uint i = 0; i < p.budget && running; ++i) {
    const ulong n = head.proposals;
    running = propose(philox(uint(n), uint(n >> 32), p.chain0 + chain, STREAM_JUMP, p.seed0, p.seed1), p, faces,
                      log_table, mine, head);
  }
  if (running) atomic_fetch_add_explicit(unfinished, 1u, memory_order_relaxed);
}

struct TauStep {
  uint step_low, step_high;
};

// One thread = four consecutive cofaces of one chain, which share one Philox block.
kernel void tau_fire(constant WalkParams& p [[buffer(0)]], constant int* faces [[buffer(1)]],
                     constant uint* table [[buffer(2)]], device const int* z [[buffer(3)]],
                     device atomic_int* delta [[buffer(4)]], constant TauStep& step [[buffer(5)]],
                     uint2 at [[thread_position_in_grid]]) {
  const ulong offset = ulong(at.y) * p.faces;
  const Draw4 r = philox(at.x, step.step_low, p.chain0 + at.y, STREAM_TAU, p.seed0, p.seed1);
  for (uint j = 0; j < 4; ++j) {
    const uint t = 4 * at.x + j;
    if (t >= p.cofaces) return;
    int w = 0;
    for (uint q = 0; q < p.arity; ++q) {
      const int f = faces[t * p.arity + q];
      w += f > 0 ? z[offset + f - 1] : -z[offset - f - 1];
    }
    if (w == 0) continue;
    const int count = int(poisson_count(r.v[j], min(uint(abs(w)), uint(TAU_MAX_WEIGHT)), table));
    if (count == 0) continue;
    const int fire = w > 0 ? count : -count;
    for (uint q = 0; q < p.arity; ++q) {
      const int f = faces[t * p.arity + q];
      atomic_fetch_add_explicit(&delta[offset + abs(f) - 1], f > 0 ? -fire : fire, memory_order_relaxed);
    }
  }
}

kernel void tau_apply(device int* z [[buffer(3)]], device int* delta [[buffer(4)]],
                      uint i [[thread_position_in_grid]]) {
  z[i] += delta[i];
  delta[i] = 0;
}
