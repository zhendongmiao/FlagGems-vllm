// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// FP8 W13/W2 device tiles, embedded in the persistent kernel through TLE-Raw.
// No inline assembly or fixed physical register declarations. The compiler
// chooses the MMAC, LDS copy, memory wait and BF16 conversion instructions.
// W13 reuses channel scales across M16 groups and skips activation work for
// completely empty groups. Both projections share the same MMAC pipeline.

#include <stdint.h>

using u32x4 = unsigned __attribute__((ext_vector_type(4)));
using i32x2 = int __attribute__((ext_vector_type(2)));
using f32x4 = float __attribute__((ext_vector_type(4)));
using shared_byte = unsigned char __attribute__((address_space(3)));
union Fragment {
  u32x4 words;
  i32x2 half[2];
};

static __device__ __forceinline__ unsigned pack_bf16x2(float x, float y) {
  const __bf16 lo = (__bf16)x, hi = (__bf16)y;
  unsigned short lo_bits, hi_bits;
  __builtin_memcpy(&lo_bits, &lo, sizeof(lo_bits));
  __builtin_memcpy(&hi_bits, &hi, sizeof(hi_bits));
  return (unsigned)lo_bits | ((unsigned)hi_bits << 16);
}

struct Tile {
  f32x4 acc[4][4];
};
// Select 0/2/4 M16 fragments once per wave, before the K loop.
// The descriptor bound prevents reads beyond the padded live rows. Empty
// waves still copy B and join every CTA barrier.
// The caller uses waves_per_eu=4 for the cooperative launch register budget.
template <int M>
static __device__ __forceinline__ Tile compute_tile(
    const unsigned char *a, const unsigned char *b, int compute_row0, int expert,
    int valid_rows, int col0, int n, int k, unsigned weight_bytes, unsigned lds_base) {
  const unsigned thread_id = threadIdx.x;
  const unsigned wave = __builtin_amdgcn_readfirstlane(thread_id / 64);
  const unsigned lane = thread_id % 64;
  const unsigned m_group = wave / 2, n_group = wave % 2;
  k = __builtin_amdgcn_readfirstlane(k);
  n = __builtin_amdgcn_readfirstlane(n);
  valid_rows = __builtin_amdgcn_readfirstlane(valid_rows);
  auto *shared = reinterpret_cast<shared_byte *>((uintptr_t)lds_base);
  u32x4 resource;
  const uintptr_t b_address = (uintptr_t)b;
  resource[0] = __builtin_amdgcn_readfirstlane((unsigned)b_address);
  resource[1] = __builtin_amdgcn_readfirstlane((unsigned)(b_address >> 32));
  resource[2] = __builtin_amdgcn_readfirstlane(weight_bytes);
  resource[3] = 0x20000;
  const unsigned b_tile = (uintptr_t)expert * n * k + (col0 / 16 + wave) * 1024;
  const unsigned write_offset = wave * 1024;
  const unsigned read_offset = n_group * 4096 + lane * 16;
  Tile result = {};
  auto &acc = result.acc;
  const uintptr_t a_base = (uintptr_t)a + (uintptr_t)(compute_row0 + m_group * 64) * k;
  u32x4 a_resource;
  a_resource[0] = __builtin_amdgcn_readfirstlane((unsigned)a_base);
  a_resource[1] = __builtin_amdgcn_readfirstlane((unsigned)(a_base >> 32));
  const int live = valid_rows - (int)m_group * 64;
  const unsigned padded_rows = live <= 0 ? 0 : live >= 64 ? 64 : (live + 15) / 16 * 16;
  a_resource[2] = k * padded_rows;
  a_resource[3] = 0x20000;
  Fragment a0[4], a1[4];
#pragma unroll
  for (int mi = 0; mi < M; ++mi) {

    a0[mi].words = __builtin_hcu_buffer_load_dwordx4(
        a_resource, 0, lane * 16 + mi * 16 * k, false, false);
    if (k > 64)
      a1[mi].words = __builtin_hcu_buffer_load_dwordx4(
          a_resource, 0, lane * 16 + mi * 16 * k + 1024, false, false);
  }
  __builtin_hcu_raw_buffer_load_lds(resource, shared + write_offset, 16, lane * 16,
                                    b_tile, 0, 0);
  __builtin_hcu_s_waitcnt(0);
  __builtin_hcu_s_waitcnt(0xc07f);
  __builtin_hcu_s_barrier();
  for (int kb = 0; kb < k / 64; kb += 2) {
#pragma unroll
    for (int phase = 0; phase < 2; ++phase) {
      const int kk = kb + phase;
      if (kk < k / 64) {
        Fragment br[4];
        if constexpr (M > 0) {

#pragma unroll
          for (int ni = 0; ni < 4; ++ni)
            br[ni].words = *reinterpret_cast<__attribute__((address_space(3))) u32x4 *>(
                shared + phase * 8192 + read_offset + ni * 1024);
          __builtin_hcu_sched_group_barrier(0x100, 4, 0);
          __builtin_hcu_sched_barrier(0);
          __builtin_hcu_s_waitcnt(0xc27f);
        }
        if (kk + 1 < k / 64) {
          __builtin_hcu_raw_buffer_load_lds(
              resource, shared + (1 - phase) * 8192 + write_offset, 16, lane * 16,
              b_tile + (kk + 1) * (n / 16) * 1024, 0, 0);
        }
#pragma unroll
        for (int mi = 0; mi < M; ++mi) {

          const Fragment ar = phase == 0 ? a0[mi] : a1[mi];
#pragma unroll
          for (int ni = 0; ni < 2; ++ni) {
            acc[mi][ni] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
                ar.half[0], br[ni].half[0], acc[mi][ni], true, false);
            acc[mi][ni] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
                ar.half[1], br[ni].half[1], acc[mi][ni], true, false);
          }
        }
        __builtin_hcu_sched_barrier(0);
#pragma unroll
        for (int mi = 0; mi < M; ++mi) {

          const Fragment ar = phase == 0 ? a0[mi] : a1[mi];
#pragma unroll
          for (int ni = 2; ni < 4; ++ni) {
            acc[mi][ni] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
                ar.half[0], br[ni].half[0], acc[mi][ni], true, false);
            acc[mi][ni] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
                ar.half[1], br[ni].half[1], acc[mi][ni], true, false);
          }
        }
        if (kk + 2 < k / 64) {
#pragma unroll
          for (int mi = 0; mi < M; ++mi) {

            const u32x4 value = __builtin_hcu_buffer_load_dwordx4(
                a_resource, 0, lane * 16 + mi * 16 * k + (kk + 2) * 1024, false, false);
            if (phase == 0)
              a0[mi].words = value;
            else
              a1[mi].words = value;
          }
        }
        __builtin_hcu_sched_barrier(0);
        // The M newly issued A reads may stay in flight after B is ready.
        __builtin_hcu_s_waitcnt(0xf70 | M);
        if (kk + 2 >= k / 64)
          __builtin_hcu_s_waitcnt(0xf70);
        __builtin_hcu_s_waitcnt(0xc07f);
        __builtin_hcu_s_barrier();
      }
    }
  }
  __builtin_hcu_s_waitcnt(0xc07f);
  __builtin_hcu_s_barrier();
  return result;
}

static __device__ __forceinline__ Tile mmac_tile(
    const unsigned char *a, const unsigned char *b, int compute_row0, int expert,
    int valid_rows, int col0, int n, int k, unsigned weight_bytes, unsigned lds_base) {
  const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
  const int rows = __builtin_amdgcn_readfirstlane(valid_rows) - (wave / 2) * 64;
  Tile tile;
  // Round work to groups of M16 fragments; the buffer bound zero-fills padding.
  if (rows <= 0)
    tile = compute_tile<0>(a, b, compute_row0, expert, valid_rows, col0, n, k,
                           weight_bytes, lds_base);
  else if (rows <= 32)
    tile = compute_tile<2>(a, b, compute_row0, expert, valid_rows, col0, n, k,
                           weight_bytes, lds_base);
  else
    tile = compute_tile<4>(a, b, compute_row0, expert, valid_rows, col0, n, k,
                           weight_bytes, lds_base);
  return tile;
}

extern "C" __device__ void
megamoe_w2(const unsigned char *a, const float *a_scale, const unsigned char *b,
           const float *b_scale, unsigned short *output, int compute_row0,
           int expert, int valid_rows, int col0,
           int n, int k, unsigned weight_bytes, int output_stride, int staging_row0,
           int staging_col0, unsigned lds_base) {
  Tile tile = mmac_tile(a, b, compute_row0, expert, valid_rows, col0, n, k,
                        weight_bytes, lds_base);
  auto &acc = tile.acc;
  const unsigned thread_id = threadIdx.x;
  const unsigned wave = thread_id / 64, lane = thread_id % 64;
  const unsigned m_group = wave / 2, n_group = wave % 2;
  const unsigned col = col0 + n_group * 64 + (lane / 16) * 16;
  f32x4 scales[4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni)
    scales[ni] = *reinterpret_cast<const f32x4 *>(b_scale + (uintptr_t)expert * n +
                                                  col + ni * 4);
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const unsigned row = m_group * 64 + lane % 16 + mi * 16;
    {
      const float scale =
          row < (unsigned)valid_rows ? a_scale[compute_row0 + row] : 0.0f;
      const uintptr_t output_row = (unsigned)staging_row0 + row;
      auto *dst = reinterpret_cast<u32x4 *>(output + output_row * output_stride +
                                            staging_col0 + (col - col0));
      u32x4 packed[2];
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const f32x4 values = (acc[mi][ni] * scale) * scales[ni];
        packed[ni / 2][(ni % 2) * 2] = pack_bf16x2(values[0], values[1]);
        packed[ni / 2][(ni % 2) * 2 + 1] = pack_bf16x2(values[2], values[3]);
      }
      if (row < (unsigned)valid_rows) {
        dst[0] = packed[0];
        dst[1] = packed[1];
      }
    }
  }
}

static __device__ __forceinline__ float round_bf16(float value) {
  return (float)(__bf16)value;
}

extern "C" __device__ void megamoe_w13(const unsigned char *a, const float *a_scale,
                                       const unsigned char *b, const float *b_scale,
                                       unsigned short *activation, float *amax_partials,
                                       int compute_row0, int route_row0, int expert,
                                       int valid_rows, int col0, int n, int k,
                                       unsigned weight_bytes, unsigned lds_base) {
  Tile tile = mmac_tile(a, b, compute_row0, expert, valid_rows, col0, n, k,
                        weight_bytes, lds_base);
  const unsigned thread_id = threadIdx.x;
  const unsigned wave = thread_id / 64, lane = thread_id % 64;
  const unsigned row_base = (wave / 2) * 64 + lane % 16;
  const unsigned col = col0 + (wave % 2) * 64 + (lane / 16) * 4;
  // Channel scales are invariant across this tile's M16 groups.
  f32x4 b_scales[4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni)
    b_scales[ni] = *reinterpret_cast<const f32x4 *>(b_scale + (uintptr_t)expert * n +
                                                    col + ni * 16);
  float amax[4] = {};
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const unsigned row = row_base + mi * 16;
    // Wave-uniform: an empty M16 group needs no SiLU or BF16 conversions.
    // Partially live groups retain the original per-lane load/store masks.
    if (__builtin_amdgcn_readfirstlane(valid_rows) > (int)((wave / 2) * 64 + mi * 16)) {
      const float as = row < (unsigned)valid_rows ? a_scale[compute_row0 + row] : 0.0f;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const f32x4 bs = b_scales[ni];
        const f32x4 value = (tile.acc[mi][ni] * as) * bs;
        const float gate0 = round_bf16(value[0]), up0 = round_bf16(value[1]);
        const float gate1 = round_bf16(value[2]), up1 = round_bf16(value[3]);
        const float silu0 =
            round_bf16(gate0 / (1.0f + __builtin_exp2f(-gate0 * 1.4426950408889634f)));
        const float silu1 =
            round_bf16(gate1 / (1.0f + __builtin_exp2f(-gate1 * 1.4426950408889634f)));
        const float value0 = round_bf16(silu0 * up0), value1 = round_bf16(silu1 * up1);
        amax[mi] = __builtin_fmaxf(amax[mi], __builtin_fmaxf(__builtin_fabsf(value0),
                                                             __builtin_fabsf(value1)));
        if (row < (unsigned)valid_rows) {
          auto *dst = reinterpret_cast<unsigned *>(
              activation + (uintptr_t)(route_row0 + row) * (n / 2) +
              (col + ni * 16) / 2);
          *dst = pack_bf16x2(value0, value1);
        }
      }
    }
    amax[mi] = __builtin_fmaxf(amax[mi], __shfl_xor(amax[mi], 16, 64));
    amax[mi] = __builtin_fmaxf(amax[mi], __shfl_xor(amax[mi], 32, 64));
  }
  auto *shared =
      reinterpret_cast<__attribute__((address_space(3))) float *>((uintptr_t)lds_base);
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
    if (lane < 16)
      shared[wave * 64 + mi * 16 + lane] = amax[mi];
  __syncthreads();
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const unsigned row = (wave / 2) * 64 + mi * 16 + lane;
    if (wave % 2 == 0 && lane < 16 && row < (unsigned)valid_rows) {
      const float maximum = __builtin_fmaxf(shared[wave * 64 + mi * 16 + lane],
                                            shared[(wave + 1) * 64 + mi * 16 + lane]);
      amax_partials[(uintptr_t)(route_row0 + row) * (n / 128) + col0 / 128] = maximum;
    }
  }
  __syncthreads();
}
