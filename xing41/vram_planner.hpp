// Clean-room host-only VRAM planner for Xing4.1-Flash (CPU only; no device queries).
// Public-safe: no closed-source implementation code is included in this module.
#pragma once

#include <cstdint>
#include <string>

#include "arch_xing41.hpp"

namespace xing41 {

enum class QuantFormat : uint8_t { IQ2_S, IQ3_S, MXFP4, FP8 };
const char *quant_format_name(QuantFormat fmt) noexcept;
// Explicit ggml/MX block definitions used by the planner:
//   IQ2_S : 82 bytes / 256 weights  = 2.5625 bpw
//   IQ3_S : 110 bytes / 256 weights = 3.4375 bpw
//   MXFP4 : 17 bytes / 32 weights   = 4.25 bpw (e2m1 + E8M0)
//   FP8   : 1 byte / weight         = 8.0 bpw (block scales not counted)
double quant_bits_per_weight(QuantFormat fmt) noexcept;
uint64_t quant_bytes_for_params(uint64_t params, QuantFormat fmt) noexcept;

enum class KvShardMode : uint8_t { SplitByTp, Replicated };
const char *kv_shard_mode_name(KvShardMode mode) noexcept;

// Parameter breakdown from config.json (MTP layer included by default; see
// WeightPolicy.include_mtp).  All matrix weights are counted; 1-D norms,
// biases, embeddings and lm_head are separated into the BF16-sensitive pool.
struct ParamBreakdown {
  uint64_t embedding_params = 0;
  uint64_t lm_head_params = 0;
  uint64_t attention_matrix_params = 0;
  uint64_t dense_ffn_params = 0;
  uint64_t moe_routed_expert_params = 0;
  uint64_t moe_shared_expert_params = 0;
  uint64_t router_gate_params = 0;
  uint64_t indexer_matrix_params = 0;
  uint64_t mtp_matrix_params = 0;
  uint64_t norms_and_biases_params = 0;
  uint64_t total_params = 0;
  uint32_t dense_layers = 0;
  uint32_t moe_layers = 0;
  uint32_t full_indexer_layers = 0;
  uint32_t mtp_layers = 0;
};

struct WeightPolicy {
  bool keep_embed_and_head_bf16 = true;
  bool keep_router_gates_bf16 = true;
  bool keep_norms_bf16 = true;
  bool include_mtp = true;
  uint32_t bf16_bytes = 2;
};

struct WeightBytes {
  uint64_t quantized_params = 0;
  uint64_t bf16_params = 0;
  uint64_t quantized_bytes = 0;
  uint64_t bf16_bytes = 0;
  uint64_t total_bytes = 0;
  double bits_per_weight_effective = 0.0;
};

ParamBreakdown param_breakdown(const Config &cfg, bool include_mtp = true);
WeightBytes weight_bytes(const Config &cfg, QuantFormat fmt,
                         const WeightPolicy &policy = WeightPolicy{});

struct VramPlanRequest {
  uint32_t tp = 8;
  uint32_t slots = 1;
  uint64_t ctx_tokens = 1048576;
  QuantFormat quant = QuantFormat::IQ2_S;
  KvShardMode kv_shard = KvShardMode::SplitByTp;
  double vram_gib = 31.25;      // usable VRAM budget per GPU
  double reserve_gib = 2.0;     // per-rank workspace/graph/activation reserve
  bool include_index_cache = true;
  uint32_t mla_elem_bytes = 2;  // bf16
  uint32_t index_elem_bytes = 2;  // bf16
  WeightPolicy policy;
};

struct VramPlanResult {
  uint32_t tp = 0;
  uint32_t slots = 0;
  uint64_t ctx_tokens = 0;
  QuantFormat quant = QuantFormat::IQ2_S;
  KvShardMode kv_shard = KvShardMode::SplitByTp;
  double budget_gib_per_rank = 0.0;
  double reserve_gib_per_rank = 0.0;
  uint64_t weight_bytes_total = 0;
  uint64_t weight_bytes_per_rank = 0;
  double weight_gib_per_rank = 0.0;
  uint64_t kv_bytes_per_token_total = 0;
  uint64_t kv_bytes_per_slot_total = 0;
  uint64_t kv_bytes_per_slot_per_rank = 0;
  double kv_gib_per_slot_per_rank = 0.0;
  double used_gib_per_rank = 0.0;
  double headroom_gib_per_rank = 0.0;
  bool fits = false;
  uint32_t max_slots_fit = 0;  // over slots 1..64 for this request's budget/mode
};

VramPlanResult plan_vram(const Config &cfg, const VramPlanRequest &req);
// Returns how many of slots 1..64 fit with the request's budget, TP, quant, ctx
// and KV shard mode (slots field of req is ignored).
uint32_t max_slots_fit_1_to_64(const Config &cfg, const VramPlanRequest &req);

// Human-readable table helpers used by the CLI and tests.
std::string format_plan_table(const Config &cfg, const VramPlanRequest &base,
                              uint32_t slots_min = 1, uint32_t slots_max = 64);
std::string format_slot_grid_csv(const Config &cfg, const VramPlanRequest &base,
                                 uint32_t slots_min = 1, uint32_t slots_max = 64);

double bytes_to_gib(uint64_t bytes) noexcept;
uint64_t ceil_div_u64(uint64_t a, uint64_t b) noexcept;

}  // namespace xing41
