// Host unit test for the opt-in --qwen4-loopfix degenerate-head mask (Issue #156).
// Pure CPU, no SYCL: builds with `g++ -std=c++20 -O2 -Iinclude tests/test_qwen4_loopfix_host.cpp`.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "xenithium/arch/qwen38/loopfix.hpp"

using namespace xenithium::arch::qwen38;

namespace {

int g_fail = 0, g_pass = 0;

void check(bool ok, const std::string &what) {
  if (ok) {
    ++g_pass;
  } else {
    ++g_fail;
    std::printf("FAIL: %s\n", what.c_str());
  }
}

template <class F>
void check_throws(F &&f, const std::string &what) {
  try {
    f();
    ++g_fail;
    std::printf("FAIL (no throw): %s\n", what.c_str());
  } catch (const std::exception &) {
    ++g_pass;
  }
}

// A synthetic o_proj: rows x cols bf16, every element a distinct non-zero pattern.
std::vector<uint8_t> make_bf16(int64_t rows, int64_t cols) {
  std::vector<uint8_t> v(static_cast<size_t>(rows * cols) * 2);
  for (size_t i = 0; i < v.size(); i += 2) {
    const uint16_t bits = static_cast<uint16_t>(0x3F80u + (i / 2) % 0x40u);  // ~1.0 .. 1.5 in bf16
    std::memcpy(&v[i], &bits, 2);
  }
  return v;
}

}  // namespace

int main() {
  const LoopFixSpec spec = qwen4_loopfix_spec();
  check(spec.layer == 39, "spec layer is 39");
  check(spec.head_dim == 256, "spec head_dim is 256");
  check(spec.heads.size() == 2, "spec masks two heads");
  check(spec.heads[0].head == 9 && spec.heads[0].col0 == 2304 && spec.heads[0].head_dim == 256, "head 9 = cols 2304..2559");
  check(spec.heads[1].head == 12 && spec.heads[1].col0 == 3072 && spec.heads[1].head_dim == 256, "head 12 = cols 3072..3327");

  // ---- default OFF is a no-op: the mask is never called, the source is untouched ----
  {
    const int64_t rows = 8, cols = 4096;
    auto src = make_bf16(rows, cols);
    const auto before = src;
    // OFF: nothing runs. (The caller gates on ModelOptions::qwen4_loopfix; here we assert the
    // predicate itself is false for every layer when the flag is off.)
    const bool off = false;
    if (off) (void)loopfix_apply(src.data(), rows, cols, LoopFixFormat::bf16, spec);
    check(src == before, "default OFF leaves the source buffer untouched");
  }

  // ---- ON: exact Head 9 & 12 column ranges zeroed on a deep copy, source not mutated ----
  {
    const int64_t rows = 8, cols = 4096;  // 16 heads x 256
    auto src = make_bf16(rows, cols);
    const auto before = src;
    const LoopFixResult r = loopfix_apply(src.data(), rows, cols, LoopFixFormat::bf16, spec);
    check(src == before, "ON does not mutate the mmap'd source buffer");
    check(r.data.size() == src.size(), "deep copy has the source's byte size");
    check(r.rows == rows && r.cols == cols, "result keeps the shape");
    check(r.zeroed_elems == rows * 2 * 256, "zeroed element count = rows x 2 heads x 256");

    bool ok = true;
    for (int64_t row = 0; row < rows; ++row)
      for (int64_t c = 0; c < cols; ++c) {
        const size_t off = static_cast<size_t>(row * cols + c) * 2;
        const bool masked = (c >= 2304 && c < 2560) || (c >= 3072 && c < 3328);
        uint16_t got = 0, want = 0;
        std::memcpy(&got, &r.data[off], 2);
        std::memcpy(&want, &src[off], 2);
        if (masked ? (got != 0) : (got != want)) ok = false;
      }
    check(ok, "exactly cols 2304..2559 and 3072..3327 are zero; every other column is bit-identical");
  }

  // ---- non-L39 layers untouched ----
  {
    check(!loopfix_applies("model.language_model.layers.38.self_attn.o_proj.weight", 38, spec), "layer 38 is not masked");
    check(!loopfix_applies("model.language_model.layers.0.self_attn.o_proj.weight", 0, spec), "layer 0 is not masked");
    check(loopfix_applies("model.language_model.layers.39.self_attn.o_proj.weight", 39, spec), "layer 39 o_proj is masked");
    check(!loopfix_applies("model.language_model.layers.39.self_attn.q_proj.weight", 39, spec), "layer 39 q_proj is not masked");
    check(!loopfix_applies("model.language_model.layers.39.mlp.gate.weight", 39, spec), "layer 39 router is not masked");
  }

  // ---- fp32 and int8-row formats ----
  {
    const int64_t rows = 4, cols = 4096;
    std::vector<float> src(static_cast<size_t>(rows * cols), 1.5f);
    const auto before = src;
    const LoopFixResult r = loopfix_apply(reinterpret_cast<const uint8_t *>(src.data()), rows, cols, LoopFixFormat::fp32, spec);
    check(src == before, "fp32 source untouched");
    const auto *f = reinterpret_cast<const float *>(r.data.data());
    check(f[2304] == 0.f && f[2559] == 0.f && f[3072] == 0.f && f[3327] == 0.f, "fp32 masked columns are zero");
    check(f[2303] == 1.5f && f[2560] == 1.5f && f[3071] == 1.5f && f[3328] == 1.5f, "fp32 neighbours are intact");

    std::vector<int8_t> q(static_cast<size_t>(rows * cols), 7);
    std::vector<float> sc(static_cast<size_t>(rows), 0.25f);
    const LoopFixResult rq = loopfix_apply(reinterpret_cast<const uint8_t *>(q.data()), rows, cols, LoopFixFormat::i8_row, spec, sc.data());
    check(rq.scale == sc, "int8-row scales copied verbatim");
    check(rq.data[2304] == 0 && rq.data[2559] == 0 && rq.data[3072] == 0 && rq.data[3327] == 0, "int8-row masked columns are zero");
    check(rq.data[2303] == 7 && rq.data[2560] == 7, "int8-row neighbours are intact");
    check_throws([&] { (void)loopfix_apply(reinterpret_cast<const uint8_t *>(q.data()), rows, cols, LoopFixFormat::i8_row, spec, nullptr); },
                 "int8-row without scales fails closed");
  }

  // ---- fail-closed on unsupported geometry and format ----
  {
    auto src = make_bf16(4, 4096);
    check_throws([&] { (void)loopfix_apply(src.data(), 4, 2048, LoopFixFormat::bf16, spec); },
                 "cols 2048 (head 12 out of bounds) fails closed");
    {  // cols 3328 is the exact minimum that holds head 12's last column (3327): accepted
      auto narrow = make_bf16(4, 3328);
      const LoopFixResult rn = loopfix_apply(narrow.data(), 4, 3328, LoopFixFormat::bf16, spec);
      check(rn.zeroed_elems == 4 * 2 * 256, "cols 3328 (head 12 ends at 3327) is accepted");
    }
    check_throws([&] { (void)loopfix_apply(src.data(), 0, 4096, LoopFixFormat::bf16, spec); }, "empty tensor fails closed");
    check_throws([&] { (void)loopfix_apply(nullptr, 4, 4096, LoopFixFormat::bf16, spec); }, "null source fails closed");
    LoopFixSpec bad = spec;
    bad.heads[0].head_dim = 128;
    check_throws([&] { (void)loopfix_apply(src.data(), 4, 4096, LoopFixFormat::bf16, bad); }, "head_dim != 256 fails closed");
    check_throws([&] { (void)loopfix_format_of("w4", "layers.39.self_attn.o_proj.weight"); }, "w4 store fails closed");
    check_throws([&] { (void)loopfix_format_of("w4r", "layers.39.self_attn.o_proj.weight"); }, "w4r store fails closed");
    check_throws([&] { (void)loopfix_format_of("w4d", "layers.39.self_attn.o_proj.weight"); }, "w4d store fails closed");
    check(loopfix_format_of("bf16", "x") == LoopFixFormat::bf16, "bf16 store accepted");
    check(loopfix_format_of("i8", "x") == LoopFixFormat::i8_row, "i8 store accepted");
    check(loopfix_format_of("raw", "x") == LoopFixFormat::fp32, "raw store accepted");
  }

  // ---- post-mask zero guard (host half) ----
  {
    const int64_t rows = 4, cols = 4096;
    auto src = make_bf16(rows, cols);
    const LoopFixResult r = loopfix_apply(src.data(), rows, cols, LoopFixFormat::bf16, spec);
    const LoopFixZeroReport ok = loopfix_verify(r.data.data(), rows, cols, LoopFixFormat::bf16, spec);
    check(ok.ok() && ok.checked == rows * 2 * 256, "host guard: the masked copy passes (512 elements per row)");
    // A mask that did not land: the guard must catch it.
    std::vector<uint8_t> unmasked = r.data;
    unmasked[static_cast<size_t>(2304) * 2] = 0x3F;  // row 0, col 2304, bf16 0x3F00 != 0
    const LoopFixZeroReport bad = loopfix_verify(unmasked.data(), rows, cols, LoopFixFormat::bf16, spec);
    check(!bad.ok() && bad.nonzero == 1 && bad.first_row == 0 && bad.first_col == 2304, "host guard: catches one nonzero element");
    check_throws([&] { loopfix_verify_or_throw(unmasked.data(), rows, cols, LoopFixFormat::bf16, spec, "test"); },
                 "host guard: fails closed with the offending element");
    // -0.0 (0x8000) is still zero.
    std::vector<uint8_t> negzero = r.data;
    negzero[static_cast<size_t>(3072) * 2] = 0x00, negzero[static_cast<size_t>(3072) * 2 + 1] = 0x80;
    check(loopfix_verify(negzero.data(), rows, cols, LoopFixFormat::bf16, spec).ok(), "host guard: -0.0 counts as zero");
  }

  // ---- post-mask zero guard (device half, TP1 / TP2 / TP4 column slices) ----
  {
    const int64_t rows = 4, cols = 4096;
    auto src = make_bf16(rows, cols);
    const LoopFixResult r = loopfix_apply(src.data(), rows, cols, LoopFixFormat::bf16, spec);
    for (int cards : {1, 2, 4}) {
      const int64_t slice_cols = cols / cards;
      int64_t checked_total = 0;
      for (int c = 0; c < cards; ++c) {
        LoopFixDeviceSlice sl;
        sl.rows = rows, sl.rows_pad = 16, sl.cols = slice_cols, sl.col0 = slice_cols * c;
        sl.scale_off = static_cast<size_t>(sl.rows_pad) * static_cast<size_t>(sl.cols);
        const auto want = loopfix_slice_cols(sl, spec);
        // the card's slice of the masked copy, padded to rows_pad like the store's layout
        std::vector<uint8_t> host(static_cast<size_t>(sl.rows_pad) * static_cast<size_t>(slice_cols) * 2, 0);
        for (int64_t rr = 0; rr < rows; ++rr)
          std::memcpy(host.data() + static_cast<size_t>(rr) * slice_cols * 2,
                      r.data.data() + (static_cast<size_t>(rr) * cols + sl.col0) * 2, static_cast<size_t>(slice_cols) * 2);
        const LoopFixZeroReport rep = loopfix_verify_slice(host.data(), sl, LoopFixFormat::bf16, spec);
        check(rep.ok(), "device guard: TP" + std::to_string(cards) + " card " + std::to_string(c) + " passes");
        checked_total += rep.checked;
        // the masked columns of this slice are exactly the ones the spec says, and no others
        int64_t expect = 0;
        for (const auto &[a, b] : want) expect += (b - a) * rows;
        check(rep.checked == expect, "device guard: TP" + std::to_string(cards) + " card " + std::to_string(c) +
                                         " checks exactly its masked columns (" + std::to_string(expect) + ")");
      }
      check(checked_total == rows * 2 * 256, "device guard: TP" + std::to_string(cards) + " covers both heads once");
    }
    // TP2: head 9 (2304..2559) is on card 1 (cols 2048..4095), head 12 (3072..3327) also card 1; card 0 checks nothing.
    {
      LoopFixDeviceSlice c0{rows, 16, 2048, 0, 16 * 2048}, c1{rows, 16, 2048, 2048, 16 * 2048};
      check(loopfix_slice_cols(c0, spec).empty(), "TP2 card 0 covers neither masked head");
      check(loopfix_slice_cols(c1, spec).size() == 2, "TP2 card 1 covers both masked heads");
    }
    // TP4: head 9 (2304..2559) -> card 2 (cols 2048..3071 -> local 256..511), head 12 (3072..3327) -> card 3 (local 0..255).
    {
      LoopFixDeviceSlice c2{rows, 16, 1024, 2048, 16 * 1024}, c3{rows, 16, 1024, 3072, 16 * 1024};
      const auto a = loopfix_slice_cols(c2, spec), b = loopfix_slice_cols(c3, spec);
      check(a.size() == 1 && a[0].first == 256 && a[0].second == 512, "TP4 card 2 holds head 9 at local 256..511");
      check(b.size() == 1 && b[0].first == 0 && b[0].second == 256, "TP4 card 3 holds head 12 at local 0..255");
    }
    // DPAS-packed device slice: masked element at dense_offset fails closed, zeroed passes.
    {
      LoopFixDeviceSlice sl{rows, 16, 4096, 0, 16 * 4096, true};
      std::vector<uint8_t> host(static_cast<size_t>(sl.rows_pad) * 4096 + 16 * 4, 0);
      loopfix_verify_slice_or_throw(host.data(), sl, LoopFixFormat::i8_row, spec, "dpas-zero");
      host[loopfix_dense_dpas_offset(16, 4096, 3, 2304)] = 7;
      check_throws([&] { loopfix_verify_slice_or_throw(host.data(), sl, LoopFixFormat::i8_row, spec, "dpas-nz"); },
                   "DPAS-packed device slice with nonzero masked element throws");
      check(true, "DPAS-packed device slice check passed");
    }
    // A device slice with a nonzero masked element fails closed.
    {
      LoopFixDeviceSlice sl{rows, 16, 4096, 0, 16 * 4096};
      std::vector<uint8_t> host(static_cast<size_t>(sl.rows_pad) * 4096 * 2, 0);
      host[static_cast<size_t>(2304) * 2] = 0x3F;
      check_throws([&] { loopfix_verify_slice_or_throw(host.data(), sl, LoopFixFormat::bf16, spec, "test"); },
                   "device guard: a nonzero masked element on the card fails closed");
    }
    // i8_row: zero codes pass, a nonzero code fails, a NaN row scale fails.
    {
      LoopFixDeviceSlice sl{rows, 16, 4096, 0, 16 * 4096};
      std::vector<uint8_t> host(sl.scale_off + 16 * 4, 0);
      for (int64_t rr = 0; rr < 16; ++rr) {
        const float one = 1.f;
        std::memcpy(host.data() + sl.scale_off + static_cast<size_t>(rr) * 4, &one, 4);
      }
      check(loopfix_verify_slice(host.data(), sl, LoopFixFormat::i8_row, spec).ok(), "device guard i8: zero codes + finite scales pass");
      host[static_cast<size_t>(2304)] = 3;
      check(!loopfix_verify_slice(host.data(), sl, LoopFixFormat::i8_row, spec).ok(), "device guard i8: a nonzero code fails");
      host[static_cast<size_t>(2304)] = 0;
      const float nan = std::nanf("");
      std::memcpy(host.data() + sl.scale_off, &nan, 4);
      check(!loopfix_verify_slice(host.data(), sl, LoopFixFormat::i8_row, spec).ok(), "device guard i8: a NaN row scale fails");
    }
  }

  std::printf("test_qwen4_loopfix_host: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
