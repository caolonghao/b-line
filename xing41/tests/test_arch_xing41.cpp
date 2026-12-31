// Host-only unit tests for clean-room Xing4.1-Flash architecture module.
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "arch_xing41.hpp"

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

double ref_sigmoid(double x) {
  if (x >= 0.0) {
    const double z = std::exp(-x);
    return 1.0 / (1.0 + z);
  }
  const double z = std::exp(x);
  return z / (1.0 + z);
}

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

void test_config(const std::string &config_path) {
  const std::string raw = read_file(config_path);
  CHECK(!raw.empty(), "config.json readable and non-empty");

  xing41::Config cfg;
  std::string err;
  CHECK(xing41::parse_config_file(config_path, cfg, &err), "parse config: " + err);
  CHECK(xing41::validate_config(cfg, &err), "validate config: " + err);
  CHECK(err.empty(), "no validation error");

  CHECK(cfg.model_type == "xing4_1_flash", "model_type");
  CHECK(cfg.architecture == "Xing4_1FlashForCausalLM", "architecture");
  CHECK(cfg.dtype == "bfloat16", "dtype");
  CHECK(xing41::kSafetensorsShards == 46, "46 safetensors shards");
  CHECK(cfg.num_hidden_layers == 45, "45 layers");
  CHECK(cfg.first_k_dense_replace == 3, "3 dense layers");
  CHECK(cfg.num_hidden_layers - cfg.first_k_dense_replace == 42, "42 MoE layers");
  CHECK(cfg.hidden_size == 4096, "H=4096");
  CHECK(cfg.intermediate_size == 18432, "dense_inter=18432");
  CHECK(cfg.moe_intermediate_size == 2048, "moe_inter=2048");
  CHECK(cfg.n_routed_experts == 256, "256 routed experts");
  CHECK(cfg.num_experts_per_tok == 8, "8 active experts");
  CHECK(cfg.n_shared_experts == 1, "1 shared expert");
  CHECK(cfg.scoring_func == "sigmoid", "sigmoid scoring");
  CHECK(cfg.topk_method == "noaux_tc", "noaux_tc topk");
  CHECK(cfg.norm_topk_prob, "norm_topk_prob=true");
  CHECK_NEAR(cfg.routed_scaling_factor, 2.5, 1e-12, "routed_scaling_factor=2.5");
  CHECK(cfg.n_group == 1 && cfg.topk_group == 1, "n_group=topk_group=1");

  CHECK(cfg.num_attention_heads == 128, "128 heads");
  CHECK(cfg.num_key_value_heads == 128, "128 kv heads in config");
  CHECK(cfg.kv_lora_rank == 512, "kv_lora_rank=512");
  CHECK(cfg.q_lora_rank == 1536, "q_lora_rank=1536");
  CHECK(cfg.qk_rope_head_dim == 64, "qk_rope=64");
  CHECK(cfg.qk_nope_head_dim == 128, "qk_nope=128");
  CHECK(cfg.v_head_dim == 128, "v_head_dim=128");
  CHECK_NEAR(cfg.rms_norm_eps, 1e-5, 1e-12, "rms_norm_eps=1e-5");
  CHECK_NEAR(cfg.rope_theta, 100000.0, 1e-9, "rope_theta=100000");
  CHECK(cfg.rope_scaling.type == "yarn", "yarn rope");
  CHECK_NEAR(cfg.rope_scaling.factor, 32.0, 1e-12, "yarn factor=32");
  CHECK(cfg.rope_scaling.original_max_position_embeddings == 32768,
        "yarn original=32768");
  CHECK_NEAR(cfg.rope_scaling.beta_fast, 32.0, 1e-12, "beta_fast=32");
  CHECK_NEAR(cfg.rope_scaling.beta_slow, 1.0, 1e-12, "beta_slow=1");
  CHECK_NEAR(cfg.rope_scaling.mscale, 1.0, 1e-12, "mscale=1");
  CHECK_NEAR(cfg.rope_scaling.mscale_all_dim, 1.0, 1e-12, "mscale_all_dim=1");
  CHECK(!cfg.attention_bias, "attention_bias=false");

  CHECK(cfg.index_n_heads == 64, "index_n_heads=64");
  CHECK(cfg.index_head_dim == 128, "index_head_dim=128");
  CHECK(cfg.index_topk == 2048, "index_topk=2048");
  CHECK(cfg.index_topk_freq == 4, "index_topk_freq=4");
  CHECK(cfg.index_skip_topk_offset == 2, "index_skip_topk_offset=2");
  CHECK(cfg.use_index_cache, "use_index_cache=true");
  CHECK(cfg.indexer_types.size() == 45, "indexer_types length 45");

  const std::vector<uint32_t> expected_full = {0, 1, 5, 9, 13, 17, 21,
                                               25, 29, 33, 37, 41};
  std::vector<uint32_t> full_layers;
  for (uint32_t i = 0; i < cfg.indexer_types.size(); ++i) {
    if (cfg.indexer_types[i] == xing41::IndexerType::Full) full_layers.push_back(i);
  }
  CHECK(full_layers == expected_full, "full indexer layers = 0,1,5..41");
  CHECK(full_layers.size() == 12, "12 full indexer layers");
  CHECK(cfg.indexer_types.size() - full_layers.size() == 33, "33 shared layers");
  const std::vector<xing41::IndexerType> derived =
      xing41::derive_indexer_types(45, 4, 2);
  CHECK(derived == cfg.indexer_types, "derived IndexShare schedule matches config");
  for (uint32_t i = 0; i < 45; ++i) {
    const bool expected_full =
        (i == 0 || i == 1 || (i >= 5 && ((i - 1) % 4) == 0));
    CHECK((cfg.indexer_types[i] == xing41::IndexerType::Full) == expected_full,
          "indexer type at layer " + std::to_string(i));
  }

  CHECK(cfg.vocab_size == 131072, "vocab=131072");
  CHECK(!cfg.tie_word_embeddings, "tie_word_embeddings=false");
  CHECK(cfg.bos_token_id == 0, "bos=0");
  CHECK(cfg.eos_token_id == 1, "eos=1");
  CHECK(cfg.pad_token_id == 2, "pad=2");
  CHECK(cfg.max_position_embeddings == 1048576, "1M native ctx");
  CHECK(cfg.num_nextn_predict_layers == 1, "1 built-in MTP layer");
  CHECK(raw.find("engram") == std::string::npos, "no Engram key in config.json");

  // Default constructor matches verified config.
  const xing41::Config def = xing41::make_xing41_flash_config();
  CHECK(def.indexer_types == cfg.indexer_types, "default schedule matches parsed");

  // Mutated configs must be rejected.
  {
    xing41::Config bad = cfg;
    bad.indexer_types[2] = xing41::IndexerType::Full;
    std::string e;
    CHECK(!xing41::validate_config(bad, &e), "reject mismatched indexer_types");
  }
  {
    xing41::Config bad = cfg;
    bad.index_skip_topk_offset = 0;
    std::string e;
    CHECK(!xing41::validate_config(bad, &e), "reject zero skip_topk_offset");
  }
  {
    xing41::Config bad = cfg;
    bad.model_type = "other";
    std::string e;
    CHECK(!xing41::validate_config(bad, &e), "reject wrong model_type");
  }
  {
    xing41::Config bad = cfg;
    bad.attention_bias = true;
    std::string e;
    CHECK(!xing41::validate_mla(bad, &e), "reject attention_bias=true");
  }
  {
    xing41::Config bad = cfg;
    bad.kv_lora_rank = 0;
    std::string e;
    CHECK(!xing41::validate_mla(bad, &e), "reject kv_lora_rank=0");
  }
}

void test_mla() {
  const xing41::Config cfg = xing41::make_xing41_flash_config();
  const xing41::MlaDims d = xing41::mla_dims(cfg);
  CHECK(d.heads == 128, "MLA heads");
  CHECK(d.q_lora_rank == 1536, "MLA q_lora");
  CHECK(d.kv_lora_rank == 512, "MLA kv_lora");
  CHECK(d.qk_nope == 128 && d.qk_rope == 64, "MLA qk dims");
  CHECK(d.qk_head_dim == 192, "MLA qk_head_dim=192");
  CHECK(d.v_head_dim == 128, "MLA v_head_dim=128");
  CHECK(d.q_a_out == 1536, "MLA q_a_out");
  CHECK(d.q_b_out == 128ull * 192ull, "MLA q_b_out=24576");
  CHECK(d.q_dim == 24576, "MLA q_dim=24576");
  CHECK(d.kv_a_out == 512 + 64, "MLA kv_a_out=576");
  CHECK(d.kv_b_out == 128ull * (128 + 128), "MLA kv_b_out=32768");
  CHECK(d.o_in == 128ull * 128, "MLA o_in=16384");
  CHECK(d.kv_cache_row == 576, "MLA KV row=576 values");
  CHECK(d.q_dim == 128ull * (128 + 64), "MLA q_dim identity");
  CHECK(d.kv_b_out == 128ull * (128 + 128), "MLA kv_b identity");
}

void test_router() {
  xing41::Config cfg = xing41::make_xing41_flash_config();
  CHECK(cfg.n_routed_experts == 256, "router 256 experts");
  CHECK(cfg.num_experts_per_tok == 8, "router topk 8");

  // All logits zero: sigmoid=0.5; tie-break by lower expert id.
  {
    std::vector<float> logits(256, 0.0f);
    xing41::RouterResult r;
    std::string err;
    CHECK(xing41::router_forward(cfg, logits.data(), nullptr, r, &err),
          "router zero logits: " + err);
    CHECK(r.indices.size() == 8, "router returns 8 indices");
    CHECK(r.weights.size() == 8, "router returns 8 weights");
    for (uint32_t i = 0; i < 8; ++i) CHECK(r.indices[i] == i, "tie order 0..7");
    double sum = 0.0;
    for (float w : r.weights) sum += w;
    CHECK_NEAR(sum, 2.5, 1e-5, "normalized weights sum to 2.5");
    for (float w : r.weights) CHECK_NEAR(w, 2.5 / 8.0, 1e-6, "equal weight 0.3125");
    CHECK_NEAR(r.raw_weight_sum, 4.0, 1e-9, "raw sigmoid sum=4.0");
  }

  // Distinct logits: top-8 selection and exact normalized sigmoid weights.
  {
    std::vector<float> logits(256, -10.0f);
    for (uint32_t j = 0; j < 8; ++j) {
      logits[200 + j] = 10.0f - static_cast<float>(j);
    }
    xing41::RouterResult r;
    std::string err;
    CHECK(xing41::router_forward(cfg, logits.data(), nullptr, r, &err),
          "router distinct logits: " + err);
    double raw = 0.0;
    for (uint32_t j = 0; j < 8; ++j) raw += ref_sigmoid(logits[200 + j]);
    for (uint32_t j = 0; j < 8; ++j) {
      CHECK(r.indices[j] == 200 + j, "distinct top-8 order");
      const double want = ref_sigmoid(logits[200 + j]) / raw * 2.5;
      CHECK_NEAR(r.weights[j], want, 2e-6, "distinct router weight");
    }
    double sum = 0.0;
    for (float w : r.weights) sum += w;
    CHECK_NEAR(sum, 2.5, 1e-5, "distinct weights sum to 2.5");
  }

  // noaux_tc bias affects selection only, never the gathered weight.
  {
    std::vector<float> logits(256, 0.0f);
    logits[255] = -4.0f;
    std::vector<float> bias(256, 0.0f);
    bias[255] = 10.0f;
    xing41::RouterResult r;
    std::string err;
    CHECK(xing41::router_forward(cfg, logits.data(), bias.data(), r, &err),
          "router bias selection: " + err);
    CHECK(r.indices[0] == 255, "bias promotes expert 255");
    double raw = ref_sigmoid(-4.0) + 7.0 * ref_sigmoid(0.0);
    CHECK_NEAR(r.raw_weight_sum, raw, 1e-9, "bias excluded from raw weight sum");
    const double want0 = ref_sigmoid(-4.0) / raw * 2.5;
    const double want_rest = ref_sigmoid(0.0) / raw * 2.5;
    CHECK_NEAR(r.weights[0], want0, 2e-6, "bias-selected expert weight uses sigmoid");
    for (uint32_t i = 1; i < 8; ++i) {
      CHECK(r.indices[i] == i - 1, "remaining tie order 0..6");
      CHECK_NEAR(r.weights[i], want_rest, 2e-6, "remaining weights");
    }
  }

  // norm_topk_prob=false: scale still applied, no normalization.
  {
    std::vector<float> logits(256, 0.0f);
    std::vector<float> bias(256, 0.0f);
    xing41::RouterResult r;
    std::string err;
    CHECK(xing41::router_sigmoid_noaux_topk(logits.data(), bias.data(), 256, 8, 1, 1,
                                            false, 2.5, r, &err),
          "router no norm: " + err);
    for (float w : r.weights) CHECK_NEAR(w, 0.5 * 2.5, 2e-6, "unnormalized weight=1.25");
  }

  // Group-limited top-k (n_group>1) selects only experts in the best group.
  {
    std::vector<float> logits(8, 0.0f);
    for (uint32_t i = 4; i < 8; ++i) logits[i] = 5.0f;
    xing41::RouterResult r;
    std::string err;
    CHECK(xing41::router_sigmoid_noaux_topk(logits.data(), nullptr, 8, 2, 2, 1, true,
                                            2.5, r, &err),
          "router group topk: " + err);
    CHECK(r.indices.size() == 2, "group topk returns 2");
    CHECK(r.indices[0] >= 4 && r.indices[1] >= 4, "only best group selected");
    CHECK(r.indices[0] < r.indices[1], "group tie order ascending");
  }

  // Validation errors.
  {
    std::vector<float> logits(8, 0.0f);
    xing41::RouterResult r;
    std::string err;
    CHECK(!xing41::router_sigmoid_noaux_topk(logits.data(), nullptr, 8, 9, 1, 1, true,
                                            2.5, r, &err),
          "reject topk>n_experts");
  }
  {
    xing41::Config bad = cfg;
    bad.scoring_func = "softmax";
    std::vector<float> logits(256, 0.0f);
    xing41::RouterResult r;
    std::string err;
    CHECK(!xing41::router_forward(bad, logits.data(), nullptr, r, &err),
          "reject non-sigmoid config");
  }
}

void test_kv() {
  const xing41::Config cfg = xing41::make_xing41_flash_config();
  const xing41::KvLayout k = xing41::kv_layout(cfg);
  CHECK(k.layers == 45, "KV 45 layers");
  CHECK(k.full_indexer_layers == 12, "KV 12 full indexer layers");
  CHECK(k.mla_bytes_per_token_per_layer == (512 + 64) * 2, "MLA/row=1152 B");
  CHECK(k.mla_bytes_per_token == 1152ull * 45ull, "MLA/token=51840 B");
  CHECK(k.mla_bytes_per_token == 51840, "MLA/token exact 51840");
  CHECK(k.index_bytes_per_token_per_full_layer == 128ull * 2ull, "index row=256 B");
  CHECK(k.index_bytes_per_token == 256ull * 12ull, "index/token=3072 B");
  CHECK(k.total_bytes_per_token == 54912, "KV+index/token=54912 B");
  CHECK(k.ctx_tokens == 1048576, "default ctx=1M");

  const uint64_t one_m = 1048576ull;
  CHECK(k.mla_bytes_per_slot == 51840ull * one_m, "MLA 1M bytes");
  CHECK(k.mla_bytes_per_slot == 54358179840ull, "MLA 1M exact 54,358,179,840 B");
  CHECK(k.index_bytes_per_slot == 3072ull * one_m, "index 1M bytes");
  CHECK(k.index_bytes_per_slot == 3221225472ull, "index 1M exact 3,221,225,472 B");
  CHECK(k.total_bytes_per_slot == 54912ull * one_m, "total 1M bytes");
  CHECK(k.total_bytes_per_slot == 57579405312ull, "total 1M exact 57,579,405,312 B");

  CHECK_NEAR(static_cast<double>(k.mla_bytes_per_slot) / (1ull << 30), 50.625, 1e-9,
             "MLA 1M = 50.625 GiB");
  CHECK_NEAR(static_cast<double>(k.index_bytes_per_slot) / (1ull << 30), 3.0, 1e-9,
             "index 1M = 3.0 GiB");
  CHECK_NEAR(static_cast<double>(k.total_bytes_per_slot) / (1ull << 30), 53.625, 1e-9,
             "total 1M = 53.625 GiB");

  const xing41::KvLayout fp8_index = xing41::kv_layout(cfg, 2, 1);
  CHECK(fp8_index.index_bytes_per_token == 1536, "fp8 index/token=1536 B");
  CHECK(fp8_index.total_bytes_per_token == 53376, "fp8 index total/token=53376 B");
  CHECK_NEAR(static_cast<double>(fp8_index.total_bytes_per_slot) / (1ull << 30), 52.125,
             1e-9, "fp8 index total 1M = 52.125 GiB");

  const xing41::KvLayout small = xing41::kv_layout(cfg, 2, 2, 4096);
  CHECK(small.ctx_tokens == 4096, "explicit ctx respected");
  CHECK(small.mla_bytes_per_slot == 51840ull * 4096ull, "MLA 4096 ctx bytes");
  CHECK(small.index_bytes_per_slot == 3072ull * 4096ull, "index 4096 ctx bytes");
}

}  // namespace

int main(int argc, char **argv) {
  const std::string config_path = argc > 1 ? argv[1] : "config.json";
  test_config(config_path);
  test_mla();
  test_router();
  test_kv();
  std::cout << "test_arch_xing41: checks=" << g_checks
            << " failures=" << g_failures << "\n";
  return g_failures == 0 ? 0 : 1;
}
