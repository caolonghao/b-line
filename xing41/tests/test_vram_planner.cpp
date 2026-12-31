// Host-only tests for Xing4.1-Flash VRAM planner (pure arithmetic, no GPU).
#include <cmath>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "arch_xing41.hpp"
#include "vram_planner.hpp"

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    ++g_checks;                                                                \
    if (!(cond)) {                                                             \
      ++g_failures;                                                            \
      std::cerr << "FAIL line " << __LINE__ << ": " << msg << "\n";            \
    }                                                                          \
  } while (0)

#define CHECK_NEAR(a, b, eps, msg)                                             \
  do {                                                                         \
    ++g_checks;                                                                \
    if (!(std::fabs(static_cast<double>(a) - static_cast<double>(b)) <=        \
          static_cast<double>(eps))) {                                         \
      ++g_failures;                                                            \
      std::cerr << "FAIL line " << __LINE__ << ": " << msg << " (got " << (a)  \
                << ", want " << (b) << ")\n";                                  \
    }                                                                          \
  } while (0)

size_t count_lines(const std::string &s) {
  size_t n = 0;
  for (char c : s) {
    if (c == '\n') ++n;
  }
  return n;
}

void test_params(const xing41::Config &cfg) {
  const xing41::ParamBreakdown pb = xing41::param_breakdown(cfg, true);
  const uint64_t H = cfg.hidden_size;
  const uint64_t V = cfg.vocab_size;
  CHECK(pb.dense_layers == 3, "3 dense layers");
  CHECK(pb.moe_layers == 42, "42 moe layers");
  CHECK(pb.full_indexer_layers == 12, "12 full indexers");
  CHECK(pb.mtp_layers == 1, "1 MTP layer");
  CHECK(pb.embedding_params == V * H, "embed params");
  CHECK(pb.lm_head_params == V * H, "separate lm_head params (tie=false)");
  CHECK(pb.embedding_params == 536870912ull, "embed=536,870,912");
  CHECK(pb.dense_ffn_params == 3ull * 3ull * H * 18432ull, "dense FFN params");
  CHECK(pb.moe_routed_expert_params ==
            42ull * 256ull * 3ull * H * 2048ull,
        "routed expert params");
  CHECK(pb.moe_shared_expert_params == 42ull * 1ull * 3ull * H * 2048ull,
        "shared expert params");
  CHECK(pb.router_gate_params == 42ull * 256ull * H, "router gate params");
  CHECK(pb.attention_matrix_params == 130285568ull * 45ull,
        "attention matrix params");
  CHECK(pb.indexer_matrix_params == 13369344ull * 12ull,
        "indexer matrix params on 12 full layers only");
  CHECK(pb.mtp_matrix_params == 6632505344ull, "MTP matrix params");
  const uint64_t sum = pb.embedding_params + pb.lm_head_params +
                       pb.attention_matrix_params + pb.dense_ffn_params +
                       pb.moe_routed_expert_params + pb.moe_shared_expert_params +
                       pb.router_gate_params + pb.indexer_matrix_params +
                       pb.mtp_matrix_params + pb.norms_and_biases_params;
  CHECK(pb.total_params == sum, "total params equals component sum");
  CHECK(pb.total_params > 286090000000ull && pb.total_params < 286100000000ull,
        "total params ~286.09B including MTP");
  const xing41::ParamBreakdown no_mtp = xing41::param_breakdown(cfg, false);
  CHECK(no_mtp.mtp_matrix_params == 0, "include_mtp=false drops MTP matrices");
  CHECK(no_mtp.total_params < pb.total_params, "MTP increases total params");
}

void test_quant(const xing41::Config &cfg) {
  CHECK(xing41::quant_format_name(xing41::QuantFormat::IQ2_S) ==
            std::string("IQ2_S"),
        "IQ2_S name");
  CHECK_NEAR(xing41::quant_bits_per_weight(xing41::QuantFormat::IQ2_S), 2.5625,
             1e-12, "IQ2_S bpw=2.5625");
  CHECK_NEAR(xing41::quant_bits_per_weight(xing41::QuantFormat::IQ3_S), 3.4375,
             1e-12, "IQ3_S bpw=3.4375");
  CHECK_NEAR(xing41::quant_bits_per_weight(xing41::QuantFormat::MXFP4), 4.25,
             1e-12, "MXFP4 bpw=4.25");
  CHECK_NEAR(xing41::quant_bits_per_weight(xing41::QuantFormat::FP8), 8.0,
             1e-12, "FP8 bpw=8.0");
  CHECK(xing41::quant_bytes_for_params(256, xing41::QuantFormat::IQ2_S) == 82,
        "IQ2_S 82B/256w");
  CHECK(xing41::quant_bytes_for_params(256, xing41::QuantFormat::IQ3_S) == 110,
        "IQ3_S 110B/256w");
  CHECK(xing41::quant_bytes_for_params(32, xing41::QuantFormat::MXFP4) == 17,
        "MXFP4 17B/32w");
  CHECK(xing41::quant_bytes_for_params(1, xing41::QuantFormat::FP8) == 1,
        "FP8 1B/w");

  const uint64_t prev[4] = {0, 0, 0, 0};
  uint64_t last = 0;
  for (int qi = 0; qi < 4; ++qi) {
    const xing41::QuantFormat fmt = static_cast<xing41::QuantFormat>(qi);
    const xing41::WeightBytes wb = xing41::weight_bytes(cfg, fmt);
    (void)prev;
    CHECK(wb.total_bytes > last, "weight size increases with format bits");
    CHECK(wb.quantized_params + wb.bf16_params ==
              xing41::param_breakdown(cfg, true).total_params,
          "weight policy partitions all params");
    CHECK(wb.bf16_bytes == wb.bf16_params * 2, "BF16 pool = 2 bytes/param");
    CHECK(wb.total_bytes == wb.quantized_bytes + wb.bf16_bytes,
          "weights = quant + bf16 bytes");
    CHECK(wb.bits_per_weight_effective > 2.0 &&
              wb.bits_per_weight_effective < 9.0,
          "effective bpw sane");
    last = wb.total_bytes;
  }
  const xing41::WeightBytes iq2 = xing41::weight_bytes(cfg, xing41::QuantFormat::IQ2_S);
  CHECK_NEAR(xing41::bytes_to_gib(iq2.total_bytes), 87.1, 0.2,
             "IQ2_S total ~87 GiB");
  const xing41::WeightBytes fp8 = xing41::weight_bytes(cfg, xing41::QuantFormat::FP8);
  CHECK_NEAR(xing41::bytes_to_gib(fp8.total_bytes), 267.5, 0.3,
             "FP8 total ~267.5 GiB");
  xing41::WeightPolicy all_quant = xing41::WeightPolicy{};
  all_quant.keep_embed_and_head_bf16 = false;
  all_quant.keep_router_gates_bf16 = false;
  all_quant.keep_norms_bf16 = false;
  const xing41::WeightBytes aq =
      xing41::weight_bytes(cfg, xing41::QuantFormat::IQ2_S, all_quant);
  CHECK(aq.bf16_params == 0, "all-quant policy has zero bf16 params");
  CHECK(aq.total_bytes < iq2.total_bytes, "all-quant is smaller than mixed policy");
}

void test_plans(const xing41::Config &cfg) {
  const xing41::KvLayout kl = xing41::kv_layout(cfg);
  CHECK(kl.total_bytes_per_slot == 57579405312ull, "1M slot KV bytes");

  xing41::VramPlanRequest req;
  req.vram_gib = 80.0;
  req.reserve_gib = 2.0;
  req.ctx_tokens = 1048576;
  req.kv_shard = xing41::KvShardMode::SplitByTp;
  req.quant = xing41::QuantFormat::IQ2_S;
  req.tp = 8;
  req.slots = 1;
  const xing41::VramPlanResult r = xing41::plan_vram(cfg, req);
  const xing41::WeightBytes wb =
      xing41::weight_bytes(cfg, xing41::QuantFormat::IQ2_S);
  CHECK(r.tp == 8, "plan tp");
  CHECK(r.weight_bytes_total == wb.total_bytes, "plan weight total");
  CHECK(r.weight_bytes_per_rank == xing41::ceil_div_u64(wb.total_bytes, 8),
        "weights split across TP");
  CHECK(r.kv_bytes_per_slot_total == 57579405312ull, "KV per slot total");
  CHECK(r.kv_bytes_per_slot_per_rank ==
            xing41::ceil_div_u64(57579405312ull, 8),
        "KV split by token across TP");
  CHECK_NEAR(r.kv_gib_per_slot_per_rank, 6.703125, 1e-9, "KV/slot/rank TP8 = 6.703 GiB");
  CHECK(r.fits, "IQ2_S TP8 80GiB 1 slot fits");
  CHECK(r.max_slots_fit == 10, "IQ2_S TP8 80GiB split max slots=10");
  CHECK_NEAR(r.used_gib_per_rank,
             r.weight_gib_per_rank + 6.703125 + 2.0, 1e-9,
             "used = weights + 1*KV + reserve");
  CHECK_NEAR(r.headroom_gib_per_rank,
             80.0 - r.used_gib_per_rank, 1e-9, "headroom accounting");

  // B70-like 31.25 GiB budget: TP8 IQ2_S fits 2 slots, TP4 fits 0.
  req.vram_gib = 31.25;
  req.tp = 8;
  const xing41::VramPlanResult b70_8 = xing41::plan_vram(cfg, req);
  CHECK(b70_8.max_slots_fit == 2, "B70 IQ2_S TP8 split max slots=2");
  req.tp = 4;
  const xing41::VramPlanResult b70_4 = xing41::plan_vram(cfg, req);
  CHECK(b70_4.max_slots_fit == 0, "B70 IQ2_S TP4 split cannot fit 1M slot");
  CHECK(!b70_4.fits, "B70 IQ2_S TP4 1 slot does not fit");

  // TP=3 uses the same balanced ceil-division approximation.
  req.vram_gib = 80.0;
  req.tp = 3;
  req.quant = xing41::QuantFormat::IQ2_S;
  const xing41::VramPlanResult tp3 = xing41::plan_vram(cfg, req);
  CHECK(tp3.weight_bytes_per_rank == xing41::ceil_div_u64(wb.total_bytes, 3),
        "TP3 ceil weights");
  CHECK(tp3.kv_bytes_per_slot_per_rank ==
            xing41::ceil_div_u64(57579405312ull, 3),
        "TP3 ceil KV");
  CHECK(tp3.max_slots_fit == 2, "IQ2_S TP3 80GiB split max slots=2");

  // Replicated KV cannot be split by TP.
  req.tp = 8;
  req.kv_shard = xing41::KvShardMode::Replicated;
  const xing41::VramPlanResult rep = xing41::plan_vram(cfg, req);
  CHECK(rep.kv_bytes_per_slot_per_rank == 57579405312ull,
        "replicated KV per rank equals full slot");
  CHECK_NEAR(rep.kv_gib_per_slot_per_rank, 53.625, 1e-9,
             "replicated KV/slot=53.625 GiB");
  CHECK(rep.max_slots_fit == 1, "80GiB TP8 replicated max slots=1");
  req.tp = 2;
  const xing41::VramPlanResult rep2 = xing41::plan_vram(cfg, req);
  CHECK(rep2.max_slots_fit == 0, "80GiB TP2 replicated cannot fit a 1M slot");

  // Index cache toggle changes KV budget.
  req.tp = 8;
  req.kv_shard = xing41::KvShardMode::SplitByTp;
  req.include_index_cache = false;
  const xing41::VramPlanResult no_idx = xing41::plan_vram(cfg, req);
  CHECK(no_idx.kv_bytes_per_token_total == 51840, "MLA-only per token=51840");
  CHECK(no_idx.kv_bytes_per_slot_total == 54358179840ull,
        "MLA-only 1M slot bytes");
  CHECK_NEAR(no_idx.kv_gib_per_slot_per_rank, 50.625 / 8.0, 1e-9,
             "MLA-only TP8 KV/slot/rank");

  // Explicit slot count drives fits flag; zero ctx falls back to max_position.
  req = xing41::VramPlanRequest{};
  req.tp = 8;
  req.vram_gib = 80.0;
  req.reserve_gib = 2.0;
  req.quant = xing41::QuantFormat::IQ2_S;
  req.kv_shard = xing41::KvShardMode::SplitByTp;
  req.slots = 10;
  CHECK(xing41::plan_vram(cfg, req).fits, "10 slots fit at 80GiB TP8 IQ2_S");
  req.slots = 11;
  CHECK(!xing41::plan_vram(cfg, req).fits, "11 slots exceed at 80GiB TP8 IQ2_S");
  req.ctx_tokens = 0;
  req.slots = 1;
  CHECK(xing41::plan_vram(cfg, req).ctx_tokens == 1048576,
        "ctx=0 falls back to max_position_embeddings");
  req.ctx_tokens = 32768;
  const xing41::VramPlanResult short_ctx = xing41::plan_vram(cfg, req);
  CHECK(short_ctx.kv_bytes_per_slot_total == 54912ull * 32768ull,
        "32768 ctx slot KV bytes");
  CHECK(short_ctx.max_slots_fit > 10, "smaller ctx fits more slots");

  // FP8 at 80GiB TP8 split has max 6 slots.
  req.ctx_tokens = 1048576;
  req.quant = xing41::QuantFormat::FP8;
  CHECK(xing41::max_slots_fit_1_to_64(cfg, req) == 6,
        "FP8 TP8 80GiB split max slots=6");

  // Table helpers: all TP/quant entries present.
  xing41::VramPlanRequest base;
  base.vram_gib = 31.25;
  base.reserve_gib = 2.0;
  base.ctx_tokens = 1048576;
  base.kv_shard = xing41::KvShardMode::SplitByTp;
  const std::string table = xing41::format_plan_table(cfg, base);
  for (const char *name : {"IQ2_S", "IQ3_S", "MXFP4", "FP8"}) {
    CHECK(table.find(name) != std::string::npos,
          std::string("table has ") + name);
  }
  for (const char *tp : {"| 2 |", "| 3 |", "| 4 |", "| 6 |", "| 8 |"}) {
    CHECK(table.find(tp) != std::string::npos,
          std::string("table has TP row ") + tp);
  }
  const std::string csv = xing41::format_slot_grid_csv(cfg, base, 1, 64);
  CHECK(count_lines(csv) == 1 + 4 * 5 * 64, "CSV has header + 1280 slot rows");
  CHECK(csv.find("IQ2_S,8,64,") != std::string::npos, "CSV has TP8 slot64 row");
}

}  // namespace

int main(int argc, char **argv) {
  const std::string config_path = argc > 1 ? argv[1] : "config.json";
  xing41::Config cfg;
  std::string err;
  if (!xing41::parse_config_file(config_path, cfg, &err)) {
    std::cerr << "FAIL config parse: " << err << "\n";
    return 1;
  }
  test_params(cfg);
  test_quant(cfg);
  test_plans(cfg);
  std::cout << "test_vram_planner: checks=" << g_checks
            << " failures=" << g_failures << "\n";
  return g_failures == 0 ? 0 : 1;
}
