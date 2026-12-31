// Xenithium · qwen38 opt-in degenerate-head masking (--qwen4-loopfix, Issue #156).
//
// A verified model-specific attention-head repetition bug is addressed by zeroing the output
// projection columns of the affected heads at load time. The mask is opt-in (default OFF, no
// allocation and no work when OFF), applied to a deep copy of the tensor (the checkpoint's
// mmap'd source is never mutated), and fails closed on any geometry or weight format it was
// not written for.
//
// Pure host code (no SYCL): the host unit test compiles this header directly.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace xenithium::arch::qwen38 {

// The weight formats the mask can rewrite. Anything else is refused (fail-closed).
enum class LoopFixFormat : uint8_t { bf16, fp32, i8_row };

// One masked head: `head` of the attention output, its `head_dim` columns starting at `col0`
// in the o_proj weight's k dimension (o_proj is [hidden][q_heads * head_dim]).
struct LoopFixHead {
  int head = 0;
  int col0 = 0;
  int head_dim = 0;
};

// The verified Qwen4-35B-A3B geometry: layer 39, head 9 (cols 2304..2559) and head 12
// (cols 3072..3327), head_dim 256.
struct LoopFixSpec {
  int layer = 39;
  int head_dim = 256;
  std::vector<LoopFixHead> heads;
};

inline LoopFixSpec qwen4_loopfix_spec() {
  LoopFixSpec s;
  s.layer = 39;
  s.head_dim = 256;
  s.heads = {{9, 2304, 256}, {12, 3072, 256}};
  return s;
}

// The tensor name the mask applies to (exact match; any other tensor is left alone).
inline constexpr const char *kLoopFixTensorSuffix = "self_attn.o_proj.weight";

// True when `name` is the o_proj weight of `layer` (the only tensor the mask ever touches).
inline bool loopfix_applies(const std::string &name, int layer, const LoopFixSpec &spec) {
  if (layer != spec.layer) return false;
  const std::string want = "layers." + std::to_string(spec.layer) + "." + kLoopFixTensorSuffix;
  if (name.size() < want.size()) return false;
  return name.compare(name.size() - want.size(), want.size(), want) == 0;
}

// Bytes per element of a format.
inline int loopfix_esize(LoopFixFormat f) { return f == LoopFixFormat::i8_row ? 1 : f == LoopFixFormat::bf16 ? 2 : 4; }

// Validate the geometry against the tensor's [rows][cols] shape. Throws with the exact reason.
inline void loopfix_check_geometry(int64_t rows, int64_t cols, const LoopFixSpec &spec) {
  if (rows <= 0 || cols <= 0)
    throw std::invalid_argument("qwen4-loopfix: o_proj shape " + std::to_string(rows) + "x" + std::to_string(cols) + " is empty");
  for (const LoopFixHead &h : spec.heads) {
    if (h.head_dim != spec.head_dim)
      throw std::invalid_argument("qwen4-loopfix: head " + std::to_string(h.head) + " has head_dim " + std::to_string(h.head_dim) +
                                  ", the mask is built for head_dim " + std::to_string(spec.head_dim));
    if (h.col0 < 0 || h.col0 + h.head_dim > cols)
      throw std::invalid_argument("qwen4-loopfix: head " + std::to_string(h.head) + " columns " + std::to_string(h.col0) + ".." +
                                  std::to_string(h.col0 + h.head_dim - 1) + " are outside the o_proj k dimension (" +
                                  std::to_string(cols) + "): this is not the Qwen4-35B-A3B geometry the mask was verified on");
  }
}

// The mask's own copy of the tensor: a deep copy of `src` (rows x cols, `esize` bytes per
// element) with the masked heads' columns zeroed. `src` is never written.
// `row_scale` (i8_row only): the per-row fp32 scales, copied verbatim (a zeroed column is
// zero under any scale).
struct LoopFixResult {
  std::vector<uint8_t> data;   // the masked deep copy
  std::vector<float> scale;    // i8_row: the copied row scales (empty otherwise)
  int64_t rows = 0, cols = 0;
  int64_t zeroed_elems = 0;    // elements written to zero
};

inline LoopFixResult loopfix_apply(const uint8_t *src, int64_t rows, int64_t cols, LoopFixFormat fmt,
                                   const LoopFixSpec &spec, const float *row_scale = nullptr) {
  if (!src) throw std::invalid_argument("qwen4-loopfix: null source tensor");
  loopfix_check_geometry(rows, cols, spec);
  const int esize = loopfix_esize(fmt);
  LoopFixResult out;
  out.rows = rows;
  out.cols = cols;
  out.data.assign(src, src + static_cast<size_t>(rows) * static_cast<size_t>(cols) * static_cast<size_t>(esize));
  if (fmt == LoopFixFormat::i8_row) {
    if (!row_scale) throw std::invalid_argument("qwen4-loopfix: int8-row weights need their per-row fp32 scales");
    out.scale.assign(row_scale, row_scale + static_cast<size_t>(rows));
  }
  for (const LoopFixHead &h : spec.heads)
    for (int64_t r = 0; r < rows; ++r) {
      uint8_t *row = out.data.data() + static_cast<size_t>(r) * static_cast<size_t>(cols) * static_cast<size_t>(esize);
      std::memset(row + static_cast<size_t>(h.col0) * static_cast<size_t>(esize), 0,
                  static_cast<size_t>(h.head_dim) * static_cast<size_t>(esize));
      out.zeroed_elems += h.head_dim;
    }
  return out;
}

// ---- post-mask zero guard (fail-closed) ---------------------------------------------------------
//
// The mask is only correct if the masked columns are EXACTLY zero in the bytes the store will read.
// This re-reads the masked copy (host side, after loopfix_apply) and counts any nonzero element in
// the masked columns. It is the cheap half of the guard: it catches a mask that did not land, a
// geometry that drifted, or a caller that handed the store the wrong buffer.
//
// The device half (loopfix_verify_device) is the same check on the bytes the card actually holds
// after the store quantised / packed them: for i8_row the codes of a zeroed column must be 0 and
// the row scale must be finite (a zeroed column is 0 under any scale); for bf16 the 16-bit pattern
// must be 0x0000 (or -0.0, 0x8000, which is still zero).
struct LoopFixZeroReport {
  int64_t nonzero = 0;      // masked elements that are not zero
  int64_t checked = 0;      // masked elements examined
  int64_t first_row = -1;   // the first offending (row, col), for the error message
  int64_t first_col = -1;
  bool ok() const { return nonzero == 0; }
};

// Host-side: count nonzero elements in the masked columns of `data` (rows x cols, `fmt`).
// `data` is the masked copy (or the store's packed bytes for i8_row / bf16, see the note above).
inline LoopFixZeroReport loopfix_verify(const uint8_t *data, int64_t rows, int64_t cols, LoopFixFormat fmt,
                                        const LoopFixSpec &spec) {
  if (!data) throw std::invalid_argument("qwen4-loopfix: null buffer in the post-mask zero guard");
  loopfix_check_geometry(rows, cols, spec);
  const int esize = loopfix_esize(fmt);
  LoopFixZeroReport rep;
  for (const LoopFixHead &h : spec.heads)
    for (int64_t r = 0; r < rows; ++r) {
      const uint8_t *row = data + static_cast<size_t>(r) * static_cast<size_t>(cols) * static_cast<size_t>(esize);
      for (int64_t c = h.col0; c < h.col0 + h.head_dim; ++c) {
        const uint8_t *e = row + static_cast<size_t>(c) * static_cast<size_t>(esize);
        bool zero;
        if (esize == 1) {
          zero = *e == 0;
        } else if (esize == 2) {  // bf16: 0x0000 and -0.0 (0x8000) are both zero
          uint16_t v;
          std::memcpy(&v, e, 2);
          zero = (v & 0x7FFFu) == 0;
        } else {  // fp32
          uint32_t v;
          std::memcpy(&v, e, 4);
          zero = (v & 0x7FFFFFFFu) == 0;
        }
        ++rep.checked;
        if (!zero) {
          if (rep.nonzero == 0) rep.first_row = r, rep.first_col = c;
          ++rep.nonzero;
        }
      }
    }
  return rep;
}

// Fail-closed wrapper: throws with the exact offending element when the guard finds anything.
inline void loopfix_verify_or_throw(const uint8_t *data, int64_t rows, int64_t cols, LoopFixFormat fmt,
                                    const LoopFixSpec &spec, const char *who) {
  const LoopFixZeroReport rep = loopfix_verify(data, rows, cols, fmt, spec);
  if (!rep.ok())
    throw std::runtime_error(std::string("qwen4-loopfix: post-mask zero guard FAILED in ") + who + ": " +
                             std::to_string(rep.nonzero) + " of " + std::to_string(rep.checked) +
                             " masked elements are nonzero (first at row " + std::to_string(rep.first_row) + ", col " +
                             std::to_string(rep.first_col) + "): the mask did not land on the bytes the store reads");
}

// ---- the device half of the guard ---------------------------------------------------------------
//
// After the store has quantised / packed the masked copy and shipped it to the cards, the bytes the
// card actually holds are what matters. This reads the masked columns back from the device and
// checks them: for i8_row the codes must be 0 (a zeroed column is 0 under any row scale) and the
// row scale must be finite; for bf16 the 16-bit pattern must be 0x0000 or 0x8000 (-0.0).
//
// The store's i8 layout is [rows_pad][cols] codes followed by [rows_pad] fp32 scales, and the bf16
// layout is [rows_pad][cols] 16-bit elements (dense_store.cpp: it.bytes / it.scale_off). The
// masked columns of a card's slice are the head's columns minus the slice's col0, so a card whose
// slice does not cover a head checks nothing for it (the other card's slice does).
//
// `read_back` is the caller's device->host copy (a blocking copy of `bytes` from `dev` to `host`);
// keeping it a callback leaves this header free of SYCL / Level Zero so the host test compiles it.
struct LoopFixDeviceSlice {
  int64_t rows = 0;         // this card's slice rows (unpadded)
  int64_t rows_pad = 0;     // rows padded to 16 (the store's layout)
  int64_t cols = 0;         // this card's slice columns
  int64_t col0 = 0;         // this slice's first source column
  size_t scale_off = 0;     // i8_row: byte offset of the [rows_pad] fp32 scales
  bool packed_dpas = false; // true: device payload uses src/kernels/pack.cpp dense_offset() DPAS tiles
};

// Exact element index of W[row][col] inside src/kernels/pack.cpp's packed DPAS dense layout
// (kDenseCalls = 8, kDenseCallElems = 256; rows padded to 16, cols a multiple of 16).
inline size_t loopfix_dense_dpas_offset(int64_t rows_pad, int64_t cols, int64_t row, int64_t col) {
  constexpr int64_t kCalls = 8;
  constexpr int64_t kCallElems = 256;
  const int64_t tiles = rows_pad / 16, full = cols / 128;
  const int64_t t = row / 16, lane = row % 16;
  const int64_t g = col / 128, kk = col % 128, j = kk / 16, kin = kk % 16;
  const size_t in_call = static_cast<size_t>(j * kCallElems + (kin / 2) * 32 + lane * 2 + (kin & 1));
  if (g < full) return static_cast<size_t>(g * tiles + t) * static_cast<size_t>(kCalls * kCallElems) + in_call;
  const int64_t calls = (cols % 128) / 16;
  return static_cast<size_t>(full * tiles * kCalls * kCallElems) +
         static_cast<size_t>(t * calls * kCallElems) + in_call;
}

// The masked columns of one card's slice, in slice-local column indices.
inline std::vector<std::pair<int64_t, int64_t>> loopfix_slice_cols(const LoopFixDeviceSlice &sl, const LoopFixSpec &spec) {
  std::vector<std::pair<int64_t, int64_t>> out;
  for (const LoopFixHead &h : spec.heads) {
    const int64_t a = std::max<int64_t>(h.col0, sl.col0), b = std::min<int64_t>(h.col0 + h.head_dim, sl.col0 + sl.cols);
    if (a < b) out.push_back({a - sl.col0, b - sl.col0});
  }
  return out;
}

// Check the masked columns of a card's slice, given the slice's bytes already copied to `host`.
// `host` holds the whole slice payload (codes then scales for i8_row; 16-bit elements for bf16).
inline LoopFixZeroReport loopfix_verify_slice(const uint8_t *host, const LoopFixDeviceSlice &sl, LoopFixFormat fmt,
                                              const LoopFixSpec &spec) {
  if (!host) throw std::invalid_argument("qwen4-loopfix: null device read-back in the post-mask zero guard");
  if (sl.rows <= 0 || sl.cols <= 0 || sl.rows_pad < sl.rows)
    throw std::invalid_argument("qwen4-loopfix: bad device slice geometry in the post-mask zero guard");
  const int esize = loopfix_esize(fmt);
  const auto cols = loopfix_slice_cols(sl, spec);
  LoopFixZeroReport rep;
  for (const auto &[c0, c1] : cols)
    for (int64_t r = 0; r < sl.rows; ++r) {
      for (int64_t c = c0; c < c1; ++c) {
        const size_t idx = sl.packed_dpas
                               ? loopfix_dense_dpas_offset(sl.rows_pad, sl.cols, r, c)
                               : static_cast<size_t>(r) * static_cast<size_t>(sl.cols) + static_cast<size_t>(c);
        const uint8_t *e = host + idx * static_cast<size_t>(esize);
        bool zero;
        if (esize == 1) {
          zero = *e == 0;
        } else if (esize == 2) {
          uint16_t v;
          std::memcpy(&v, e, 2);
          zero = (v & 0x7FFFu) == 0;
        } else {
          uint32_t v;
          std::memcpy(&v, e, 4);
          zero = (v & 0x7FFFFFFFu) == 0;
        }
        ++rep.checked;
        if (!zero) {
          if (rep.nonzero == 0) rep.first_row = r, rep.first_col = sl.col0 + c;
          ++rep.nonzero;
        }
      }
    }
  if (fmt == LoopFixFormat::i8_row) {  // the row scales must be finite (a zeroed column is 0 under any scale)
    for (int64_t r = 0; r < sl.rows; ++r) {
      float sc;
      std::memcpy(&sc, host + sl.scale_off + static_cast<size_t>(r) * 4, 4);
      if (!(sc == sc) || sc > 3.4e38f || sc < -3.4e38f) {
        if (rep.nonzero == 0) rep.first_row = r, rep.first_col = -1;
        ++rep.nonzero;
      }
    }
  }
  return rep;
}

// Fail-closed wrapper for the device half.
inline void loopfix_verify_slice_or_throw(const uint8_t *host, const LoopFixDeviceSlice &sl, LoopFixFormat fmt,
                                          const LoopFixSpec &spec, const char *who) {
  const LoopFixZeroReport rep = loopfix_verify_slice(host, sl, fmt, spec);
  if (!rep.ok())
    throw std::runtime_error(std::string("qwen4-loopfix: DEVICE post-mask zero guard FAILED in ") + who + ": " +
                             std::to_string(rep.nonzero) + " of " + std::to_string(rep.checked) +
                             " masked elements on the card are nonzero (first at row " + std::to_string(rep.first_row) +
                             ", col " + std::to_string(rep.first_col) + "): the masked columns did not survive the store");
}

// The format of a dense plan store, or a fail-closed error naming the exact remedy.
// `store_name` is the plan's store spelling ("i8", "bf16", "raw", "w4", "w4r", "w4d").
inline LoopFixFormat loopfix_format_of(const std::string &store_name, const std::string &tensor_name) {
  if (store_name == "bf16") return LoopFixFormat::bf16;
  if (store_name == "i8") return LoopFixFormat::i8_row;
  if (store_name == "raw") return LoopFixFormat::fp32;
  throw std::invalid_argument(
      "qwen4-loopfix: " + tensor_name + " is stored as '" + store_name +
      "', which the mask cannot rewrite in place. Supported: bf16, i8 (per-row int8), raw (fp32). "
      "Remedy: load this tensor as bf16 or int8 (drop the --w4-tensors / --gdn-w4 pattern that matched it, or "
      "add its name to --bf16-tensors) and retry; the mask never silently skips a tensor it was asked to fix.");
}

}  // namespace xenithium::arch::qwen38
