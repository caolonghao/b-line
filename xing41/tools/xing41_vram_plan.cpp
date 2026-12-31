// Clean-room host-only CLI: Xing4.1-Flash config summary + pure-VRAM planner.
// CPU only: reads config.json and does arithmetic; never opens a device.
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>

#include "arch_xing41.hpp"
#include "vram_planner.hpp"

namespace {

void usage(const char *argv0) {
  std::cout
      << "usage: " << argv0
      << " [--config PATH] [--vram-gib 31.25] [--reserve-gib 2.0]\n"
         "       [--kv-shard split|replicated] [--ctx 1048576]\n"
         "       [--emit table|slot-csv] [--slots-min 1] [--slots-max 64]\n";
}

}  // namespace

int main(int argc, char **argv) {
  std::string config_path = "config.json";
  xing41::VramPlanRequest req;
  std::string emit = "table";
  uint32_t slots_min = 1;
  uint32_t slots_max = 64;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_value = [&](const char *name) -> const char * {
      if (i + 1 >= argc) {
        std::cerr << "missing value for " << name << "\n";
        std::exit(2);
      }
      return argv[++i];
    };
    try {
      if (arg == "--config") {
        config_path = need_value("--config");
      } else if (arg == "--vram-gib") {
        req.vram_gib = std::stod(need_value("--vram-gib"));
      } else if (arg == "--reserve-gib") {
        req.reserve_gib = std::stod(need_value("--reserve-gib"));
      } else if (arg == "--ctx") {
        req.ctx_tokens = std::stoull(need_value("--ctx"));
      } else if (arg == "--kv-shard") {
        const std::string v = need_value("--kv-shard");
        if (v == "split" || v == "split_by_tp") {
          req.kv_shard = xing41::KvShardMode::SplitByTp;
        } else if (v == "replicated" || v == "replicate") {
          req.kv_shard = xing41::KvShardMode::Replicated;
        } else {
          std::cerr << "unknown --kv-shard value: " << v << "\n";
          return 2;
        }
      } else if (arg == "--emit") {
        emit = need_value("--emit");
      } else if (arg == "--slots-min") {
        slots_min = static_cast<uint32_t>(std::stoul(need_value("--slots-min")));
      } else if (arg == "--slots-max") {
        slots_max = static_cast<uint32_t>(std::stoul(need_value("--slots-max")));
      } else if (arg == "--help" || arg == "-h") {
        usage(argv[0]);
        return 0;
      } else {
        std::cerr << "unknown argument: " << arg << "\n";
        usage(argv[0]);
        return 2;
      }
    } catch (const std::exception &e) {
      std::cerr << "bad numeric argument: " << e.what() << "\n";
      return 2;
    }
  }

  xing41::Config cfg;
  std::string err;
  if (!xing41::parse_config_file(config_path, cfg, &err)) {
    std::cerr << "config parse error: " << err << "\n";
    return 1;
  }
  if (!xing41::validate_config(cfg, &err)) {
    std::cerr << "config validation error: " << err << "\n";
    return 1;
  }
  if (emit == "slot-csv") {
    std::cout << xing41::format_slot_grid_csv(cfg, req, slots_min, slots_max);
    return 0;
  }
  if (emit != "table") {
    std::cerr << "unknown --emit value: " << emit << "\n";
    return 2;
  }

  const xing41::MlaDims mla = xing41::mla_dims(cfg);
  const xing41::ParamBreakdown pb = xing41::param_breakdown(cfg, req.policy.include_mtp);
  const xing41::KvLayout kl =
      xing41::kv_layout(cfg, req.mla_elem_bytes, req.index_elem_bytes, req.ctx_tokens);

  std::cout << std::fixed << std::setprecision(3);
  std::cout << "== Xing4.1-Flash host config (CPU-only, no device queried) ==\n";
  std::cout << "model_type=" << cfg.model_type << " arch=" << cfg.architecture
            << " dtype=" << cfg.dtype << " shards=" << xing41::kSafetensorsShards << "\n";
  std::cout << "layers=" << cfg.num_hidden_layers << " dense=" << pb.dense_layers
            << " moe=" << pb.moe_layers << " mtp=" << cfg.num_nextn_predict_layers
            << " hidden=" << cfg.hidden_size << " dense_inter=" << cfg.intermediate_size
            << " moe_inter=" << cfg.moe_intermediate_size << "\n";
  std::cout << "experts=" << cfg.n_routed_experts << " active="
            << cfg.num_experts_per_tok << " shared=" << cfg.n_shared_experts
            << " scoring=" << cfg.scoring_func << " topk_method=" << cfg.topk_method
            << " norm_topk_prob=" << (cfg.norm_topk_prob ? "true" : "false")
            << " routed_scaling_factor=" << cfg.routed_scaling_factor << "\n";
  std::cout << "MLA: heads=" << mla.heads << " q_lora=" << mla.q_lora_rank
            << " kv_lora=" << mla.kv_lora_rank << " qk_nope=" << mla.qk_nope
            << " qk_rope=" << mla.qk_rope << " qk_head_dim=" << mla.qk_head_dim
            << " v_head_dim=" << mla.v_head_dim << " q_b_out=" << mla.q_b_out
            << " kv_a_out=" << mla.kv_a_out << " kv_b_out=" << mla.kv_b_out
            << " o_in=" << mla.o_in << "\n";
  std::cout << "IndexShare: freq=" << cfg.index_topk_freq
            << " skip_offset=" << cfg.index_skip_topk_offset
            << " index_topk=" << cfg.index_topk
            << " full_layers=" << kl.full_indexer_layers
            << " shared_layers=" << (cfg.num_hidden_layers - kl.full_indexer_layers)
            << " use_index_cache=" << (cfg.use_index_cache ? "true" : "false") << "\n";
  std::cout << "tokens: bos=" << cfg.bos_token_id << " eos=" << cfg.eos_token_id
            << " pad=" << cfg.pad_token_id << " vocab=" << cfg.vocab_size
            << " tie_word_embeddings=" << (cfg.tie_word_embeddings ? "true" : "false")
            << " max_pos=" << cfg.max_position_embeddings << "\n";
  std::cout << "params_total=" << (static_cast<double>(pb.total_params) / 1e9)
            << "B (embed=" << (static_cast<double>(pb.embedding_params) / 1e9)
            << "B head=" << (static_cast<double>(pb.lm_head_params) / 1e9)
            << "B attn_mat=" << (static_cast<double>(pb.attention_matrix_params) / 1e9)
            << "B dense_ffn=" << (static_cast<double>(pb.dense_ffn_params) / 1e9)
            << "B moe_routed=" << (static_cast<double>(pb.moe_routed_expert_params) / 1e9)
            << "B moe_shared=" << (static_cast<double>(pb.moe_shared_expert_params) / 1e9)
            << "B router_gate=" << (static_cast<double>(pb.router_gate_params) / 1e9)
            << "B indexer_mat=" << (static_cast<double>(pb.indexer_matrix_params) / 1e9)
            << "B mtp_mat=" << (static_cast<double>(pb.mtp_matrix_params) / 1e9)
            << "B norms/bias=" << (static_cast<double>(pb.norms_and_biases_params) / 1e6)
            << "M)\n";
  std::cout << "KV/ctx: mla_per_layer=" << kl.mla_bytes_per_token_per_layer
            << " B/tok mla=" << kl.mla_bytes_per_token << " B/tok index="
            << kl.index_bytes_per_token << " B/tok total=" << kl.total_bytes_per_token
            << " B/tok; ctx=" << kl.ctx_tokens << " -> mla="
            << (static_cast<double>(kl.mla_bytes_per_slot) / (1ull << 30))
            << " GiB/slot index="
            << (static_cast<double>(kl.index_bytes_per_slot) / (1ull << 30))
            << " GiB/slot total="
            << (static_cast<double>(kl.total_bytes_per_slot) / (1ull << 30))
            << " GiB/slot\n";

  std::cout << "weight bytes (policy: embed+lm_head+router gates+norms BF16, rest quant):\n";
  for (int qi = 0; qi < 4; ++qi) {
    const xing41::QuantFormat fmt = static_cast<xing41::QuantFormat>(qi);
    const xing41::WeightBytes wb = xing41::weight_bytes(cfg, fmt, req.policy);
    std::cout << "  " << xing41::quant_format_name(fmt)
              << " bpw=" << xing41::quant_bits_per_weight(fmt)
              << " raw_bytes=" << wb.total_bytes
              << " GiB=" << xing41::bytes_to_gib(wb.total_bytes)
              << " effective_bpw=" << wb.bits_per_weight_effective << "\n";
  }
  std::cout << "\n";
  std::cout << xing41::format_plan_table(cfg, req, slots_min, slots_max);
  return 0;
}
