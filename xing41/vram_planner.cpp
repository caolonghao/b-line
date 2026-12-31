// Clean-room host-only VRAM planner for Xing4.1-Flash (CPU only; no device queries).
// Public-safe: no closed-source implementation code is included in this module.
#include "vram_planner.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <vector>

namespace xing41 {

namespace {

struct QuantSpec {
  const char *name;
  uint32_t block_weights;
  uint32_t block_bytes;
};

constexpr QuantSpec kQuantSpecs[] = {
    {"IQ2_S", 256, 82},
    {"IQ3_S", 256, 110},
    {"MXFP4", 32, 17},
    {"FP8", 1, 1},
};

const QuantSpec &quant_spec(QuantFormat fmt) noexcept {
  switch (fmt) {
    case QuantFormat::IQ2_S: return kQuantSpecs[0];
    case QuantFormat::IQ3_S: return kQuantSpecs[1];
    case QuantFormat::MXFP4: return kQuantSpecs[2];
    case QuantFormat::FP8: return kQuantSpecs[3];
  }
  return kQuantSpecs[0];
}

}  // namespace

const char *quant_format_name(QuantFormat fmt) noexcept {
  return quant_spec(fmt).name;
}

double quant_bits_per_weight(QuantFormat fmt) noexcept {
  const QuantSpec &s = quant_spec(fmt);
  return static_cast<double>(s.block_bytes) * 8.0 /
         static_cast<double>(s.block_weights);
}

uint64_t quant_bytes_for_params(uint64_t params, QuantFormat fmt) noexcept {
  const QuantSpec &s = quant_spec(fmt);
  if (params == 0 || s.block_weights == 0 || s.block_bytes == 0) return 0;
  // Values are <= ~3e11 params and <= 110 bytes/block, so uint64 is ample here.
  const uint64_t num = params * static_cast<uint64_t>(s.block_bytes);
  const uint64_t den = static_cast<uint64_t>(s.block_weights);
  return (num + den - 1) / den;
}

const char *kv_shard_mode_name(KvShardMode mode) noexcept {
  return mode == KvShardMode::SplitByTp ? "split_by_tp" : "replicated";
}

double bytes_to_gib(uint64_t bytes) noexcept {
  return static_cast<double>(bytes) / static_cast<double>(1ull << 30);
}

uint64_t ceil_div_u64(uint64_t a, uint64_t b) noexcept {
  if (b == 0) return a;
  return (a + b - 1) / b;
}

ParamBreakdown param_breakdown(const Config &cfg, bool include_mtp) {
  ParamBreakdown p;
  const uint64_t h = cfg.hidden_size;
  const uint64_t h_layers = cfg.num_hidden_layers;
  p.dense_layers = std::min(cfg.first_k_dense_replace, cfg.num_hidden_layers);
  p.moe_layers = cfg.num_hidden_layers - p.dense_layers;
  p.full_indexer_layers = 0;
  for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
    const bool full = cfg.indexer_types.size() == cfg.num_hidden_layers
                          ? cfg.indexer_types[i] == IndexerType::Full
                          : ((std::max<int64_t>(
                                  static_cast<int64_t>(i) -
                                      static_cast<int64_t>(cfg.index_skip_topk_offset) + 1,
                                  0) %
                              static_cast<int64_t>(cfg.index_topk_freq == 0
                                                       ? 1
                                                       : cfg.index_topk_freq)) == 0);
    if (full) ++p.full_indexer_layers;
  }
  p.mtp_layers = include_mtp ? cfg.num_nextn_predict_layers : 0;

  const uint64_t qk_head_dim =
      static_cast<uint64_t>(cfg.qk_nope_head_dim) + cfg.qk_rope_head_dim;
  const uint64_t attn_per_layer =
      h * cfg.q_lora_rank +
      static_cast<uint64_t>(cfg.q_lora_rank) * cfg.num_attention_heads * qk_head_dim +
      h * (static_cast<uint64_t>(cfg.kv_lora_rank) + cfg.qk_rope_head_dim) +
      static_cast<uint64_t>(cfg.kv_lora_rank) * cfg.num_attention_heads *
          (static_cast<uint64_t>(cfg.qk_nope_head_dim) + cfg.v_head_dim) +
      static_cast<uint64_t>(cfg.num_attention_heads) * cfg.v_head_dim * h;

  const uint64_t dense_ffn_per_layer =
      3ull * h * static_cast<uint64_t>(cfg.intermediate_size);
  const uint64_t moe_per_expert =
      3ull * h * static_cast<uint64_t>(cfg.moe_intermediate_size);
  const uint64_t moe_routed_per_layer =
      static_cast<uint64_t>(cfg.n_routed_experts) * moe_per_expert;
  const uint64_t moe_shared_per_layer =
      static_cast<uint64_t>(cfg.n_shared_experts) * moe_per_expert;
  const uint64_t router_gate_per_layer =
      static_cast<uint64_t>(cfg.n_routed_experts) * h;
  const uint64_t indexer_per_full_layer =
      static_cast<uint64_t>(cfg.q_lora_rank) * cfg.index_n_heads * cfg.index_head_dim +
      h * cfg.index_head_dim + h * cfg.index_n_heads;
  const uint64_t mtp_proj = h * (2ull * h);  // eh_proj concatenated hidden -> hidden

  p.embedding_params = static_cast<uint64_t>(cfg.vocab_size) * h;
  p.lm_head_params = cfg.tie_word_embeddings ? 0 : static_cast<uint64_t>(cfg.vocab_size) * h;
  p.attention_matrix_params = attn_per_layer * h_layers;
  p.dense_ffn_params = dense_ffn_per_layer * p.dense_layers;
  p.moe_routed_expert_params = moe_routed_per_layer * p.moe_layers;
  p.moe_shared_expert_params = moe_shared_per_layer * p.moe_layers;
  p.router_gate_params = router_gate_per_layer * p.moe_layers;
  p.indexer_matrix_params = indexer_per_full_layer * p.full_indexer_layers;
  p.mtp_matrix_params =
      static_cast<uint64_t>(p.mtp_layers) *
      (attn_per_layer + moe_routed_per_layer + moe_shared_per_layer +
       router_gate_per_layer + mtp_proj);

  // 1-D norms and biases (router e_score_correction_bias etc.).
  const uint64_t attn_norms_per_layer =
      static_cast<uint64_t>(cfg.q_lora_rank) + cfg.kv_lora_rank;
  const uint64_t layer_norms_per_layer = 2ull * h;
  p.norms_and_biases_params =
      attn_norms_per_layer * h_layers + layer_norms_per_layer * h_layers +
      static_cast<uint64_t>(cfg.hidden_size) +  // final norm
      static_cast<uint64_t>(cfg.n_routed_experts) * p.moe_layers +
      static_cast<uint64_t>(cfg.index_head_dim) * p.full_indexer_layers +
      static_cast<uint64_t>(p.mtp_layers) * 3ull * h;

  p.total_params = p.embedding_params + p.lm_head_params + p.attention_matrix_params +
                   p.dense_ffn_params + p.moe_routed_expert_params +
                   p.moe_shared_expert_params + p.router_gate_params +
                   p.indexer_matrix_params + p.mtp_matrix_params +
                   p.norms_and_biases_params;
  return p;
}

WeightBytes weight_bytes(const Config &cfg, QuantFormat fmt, const WeightPolicy &policy) {
  const ParamBreakdown pb = param_breakdown(cfg, policy.include_mtp);
  WeightBytes wb;
  uint64_t sensitive = 0;
  if (policy.keep_embed_and_head_bf16) {
    sensitive += pb.embedding_params + pb.lm_head_params;
  }
  if (policy.keep_router_gates_bf16) sensitive += pb.router_gate_params;
  if (policy.keep_norms_bf16) sensitive += pb.norms_and_biases_params;
  if (sensitive > pb.total_params) sensitive = pb.total_params;
  wb.bf16_params = sensitive;
  wb.quantized_params = pb.total_params - sensitive;
  wb.quantized_bytes = quant_bytes_for_params(wb.quantized_params, fmt);
  wb.bf16_bytes = wb.bf16_params * static_cast<uint64_t>(policy.bf16_bytes);
  wb.total_bytes = wb.quantized_bytes + wb.bf16_bytes;
  wb.bits_per_weight_effective =
      pb.total_params == 0
          ? 0.0
          : static_cast<double>(wb.total_bytes) * 8.0 /
                static_cast<double>(pb.total_params);
  return wb;
}

VramPlanResult plan_vram(const Config &cfg, const VramPlanRequest &req) {
  VramPlanResult r;
  r.tp = req.tp == 0 ? 1 : req.tp;
  r.slots = req.slots;
  r.quant = req.quant;
  r.kv_shard = req.kv_shard;
  r.ctx_tokens = req.ctx_tokens == 0 ? cfg.max_position_embeddings : req.ctx_tokens;
  r.budget_gib_per_rank = req.vram_gib;
  r.reserve_gib_per_rank = req.reserve_gib;

  const WeightBytes wb = weight_bytes(cfg, req.quant, req.policy);
  r.weight_bytes_total = wb.total_bytes;
  r.weight_bytes_per_rank = ceil_div_u64(wb.total_bytes, r.tp);
  r.weight_gib_per_rank = bytes_to_gib(r.weight_bytes_per_rank);

  const KvLayout kl =
      kv_layout(cfg, req.mla_elem_bytes, req.index_elem_bytes, r.ctx_tokens);
  r.kv_bytes_per_token_total =
      req.include_index_cache ? kl.total_bytes_per_token : kl.mla_bytes_per_token;
  r.kv_bytes_per_slot_total = r.kv_bytes_per_token_total * r.ctx_tokens;
  if (req.kv_shard == KvShardMode::SplitByTp) {
    r.kv_bytes_per_slot_per_rank = ceil_div_u64(r.kv_bytes_per_slot_total, r.tp);
  } else {
    r.kv_bytes_per_slot_per_rank = r.kv_bytes_per_slot_total;
  }
  r.kv_gib_per_slot_per_rank = bytes_to_gib(r.kv_bytes_per_slot_per_rank);

  const double budget_bytes = req.vram_gib * static_cast<double>(1ull << 30);
  const double reserve_bytes = req.reserve_gib * static_cast<double>(1ull << 30);
  const double used_bytes =
      static_cast<double>(r.weight_bytes_per_rank) +
      static_cast<double>(r.slots) * static_cast<double>(r.kv_bytes_per_slot_per_rank) +
      reserve_bytes;
  r.used_gib_per_rank = used_bytes / static_cast<double>(1ull << 30);
  r.headroom_gib_per_rank =
      (budget_bytes - used_bytes) / static_cast<double>(1ull << 30);
  r.fits = r.slots > 0 && used_bytes <= budget_bytes;
  r.max_slots_fit = max_slots_fit_1_to_64(cfg, req);
  return r;
}

uint32_t max_slots_fit_1_to_64(const Config &cfg, const VramPlanRequest &req) {
  const uint64_t tp = req.tp == 0 ? 1 : req.tp;
  const WeightBytes wb = weight_bytes(cfg, req.quant, req.policy);
  const uint64_t weight_per_rank = ceil_div_u64(wb.total_bytes, tp);
  const uint64_t ctx = req.ctx_tokens == 0 ? cfg.max_position_embeddings : req.ctx_tokens;
  const KvLayout kl = kv_layout(cfg, req.mla_elem_bytes, req.index_elem_bytes, ctx);
  const uint64_t per_token =
      req.include_index_cache ? kl.total_bytes_per_token : kl.mla_bytes_per_token;
  const uint64_t kv_slot_total = per_token * ctx;
  const uint64_t kv_slot_rank =
      req.kv_shard == KvShardMode::SplitByTp ? ceil_div_u64(kv_slot_total, tp)
                                             : kv_slot_total;
  const double budget = req.vram_gib * static_cast<double>(1ull << 30);
  const double reserve = req.reserve_gib * static_cast<double>(1ull << 30);
  uint32_t max_slots = 0;
  for (uint32_t s = 1; s <= 64; ++s) {
    const double used = static_cast<double>(weight_per_rank) +
                        static_cast<double>(s) * static_cast<double>(kv_slot_rank) +
                        reserve;
    if (used <= budget) {
      max_slots = s;
    } else {
      break;  // monotonic in slots
    }
  }
  return max_slots;
}

std::string format_plan_table(const Config &cfg, const VramPlanRequest &base,
                              uint32_t slots_min, uint32_t slots_max) {
  (void)slots_min;
  (void)slots_max;
  std::ostringstream os;
  os << std::fixed << std::setprecision(3);
  os << "VRAM budget=" << base.vram_gib << " GiB/rank, reserve=" << base.reserve_gib
     << " GiB/rank, ctx=" << base.ctx_tokens << ", kv_shard="
     << kv_shard_mode_name(base.kv_shard)
     << ", index_cache=" << (base.include_index_cache ? "on" : "off")
     << ", slots range=1..64\n";
  os << "| quant | TP | weights_GiB/rank | KV+idx_GiB/slot/rank | max_slots(1..64) | fits_slot1 | headroom@1_GiB |\n";
  os << "|---|---:|---:|---:|---:|---|---:|\n";
  for (int qi = 0; qi < 4; ++qi) {
    const QuantFormat fmt = static_cast<QuantFormat>(qi);
    for (uint32_t tp : {2u, 3u, 4u, 6u, 8u}) {
      VramPlanRequest req = base;
      req.tp = tp;
      req.quant = fmt;
      req.slots = 1;
      const VramPlanResult r = plan_vram(cfg, req);
      os << "| " << quant_format_name(fmt) << " | " << tp << " | "
         << r.weight_gib_per_rank << " | " << r.kv_gib_per_slot_per_rank << " | "
         << r.max_slots_fit << " | " << (r.fits ? "yes" : "no") << " | "
         << r.headroom_gib_per_rank << " |\n";
    }
  }
  return os.str();
}

std::string format_slot_grid_csv(const Config &cfg, const VramPlanRequest &base,
                                 uint32_t slots_min, uint32_t slots_max) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(6);
  os << "quant,tp,slots,ctx_tokens,kv_shard,weights_gib_per_rank,"
        "kv_gib_per_slot_per_rank,reserve_gib,used_gib_per_rank,"
        "headroom_gib_per_rank,fits\n";
  if (slots_min < 1) slots_min = 1;
  if (slots_max > 64) slots_max = 64;
  for (int qi = 0; qi < 4; ++qi) {
    const QuantFormat fmt = static_cast<QuantFormat>(qi);
    for (uint32_t tp : {2u, 3u, 4u, 6u, 8u}) {
      for (uint32_t s = slots_min; s <= slots_max; ++s) {
        VramPlanRequest req = base;
        req.tp = tp;
        req.quant = fmt;
        req.slots = s;
        const VramPlanResult r = plan_vram(cfg, req);
        os << quant_format_name(fmt) << "," << tp << "," << s << "," << r.ctx_tokens
           << "," << kv_shard_mode_name(r.kv_shard) << "," << r.weight_gib_per_rank
           << "," << r.kv_gib_per_slot_per_rank << "," << r.reserve_gib_per_rank << ","
           << r.used_gib_per_rank << "," << r.headroom_gib_per_rank << ","
           << (r.fits ? 1 : 0) << "\n";
      }
    }
  }
  return os.str();
}

}  // namespace xing41
