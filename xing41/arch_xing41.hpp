// Clean-room host-only Xing4.1-Flash architecture scaffolding.
// Public-safe: no closed-source implementation code is included in this module.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace xing41 {

// The verified Xing4.1-Flash checkpoint is distributed as 46 safetensors shards.
inline constexpr uint32_t kSafetensorsShards = 46;

enum class IndexerType : uint8_t { Full, Shared };
const char *indexer_type_name(IndexerType type) noexcept;

struct RopeScaling {
  std::string type = "yarn";
  double factor = 32.0;
  uint32_t original_max_position_embeddings = 32768;
  double beta_fast = 32.0;
  double beta_slow = 1.0;
  double mscale = 1.0;
  double mscale_all_dim = 1.0;
};

// All fields mirror config.json for Xing4.1-Flash.  Defaults are the verified
// Xing4.1-Flash values; parse_config_json() overwrites them from a real file.
struct Config {
  std::string model_type = "xing4_1_flash";
  std::string architecture = "Xing4_1FlashForCausalLM";
  std::string dtype = "bfloat16";

  uint32_t num_hidden_layers = 45;
  uint32_t first_k_dense_replace = 3;
  uint32_t hidden_size = 4096;
  uint32_t intermediate_size = 18432;
  uint32_t moe_intermediate_size = 2048;
  uint32_t n_routed_experts = 256;
  uint32_t num_experts_per_tok = 8;
  uint32_t n_shared_experts = 1;
  uint32_t n_group = 1;
  uint32_t topk_group = 1;
  std::string scoring_func = "sigmoid";
  std::string topk_method = "noaux_tc";
  bool norm_topk_prob = true;
  double routed_scaling_factor = 2.5;

  uint32_t num_attention_heads = 128;
  uint32_t num_key_value_heads = 128;
  uint32_t q_lora_rank = 1536;
  uint32_t kv_lora_rank = 512;
  uint32_t qk_nope_head_dim = 128;
  uint32_t qk_rope_head_dim = 64;
  uint32_t v_head_dim = 128;
  double rms_norm_eps = 1e-5;
  double rope_theta = 100000.0;
  RopeScaling rope_scaling;
  bool attention_bias = false;

  uint32_t index_n_heads = 64;
  uint32_t index_head_dim = 128;
  uint32_t index_topk = 2048;
  uint32_t index_topk_freq = 4;
  uint32_t index_skip_topk_offset = 2;
  bool use_index_cache = true;
  std::vector<IndexerType> indexer_types;

  uint32_t vocab_size = 131072;
  bool tie_word_embeddings = false;
  uint32_t bos_token_id = 0;
  uint32_t eos_token_id = 1;
  uint32_t pad_token_id = 2;
  uint32_t max_position_embeddings = 1048576;
  uint32_t num_nextn_predict_layers = 1;
};

// Verified Xing4.1-Flash defaults, including indexer_types derived from
// index_topk_freq=4 / index_skip_topk_offset=2.
Config make_xing41_flash_config();

// Minimal recursive-descent JSON parse of config.json into Config.
bool parse_config_json(const std::string &json, Config &out, std::string *err = nullptr);
bool parse_config_file(const std::string &path, Config &out, std::string *err = nullptr);

// Checks Xing4.1 structural invariants, including that indexer_types matches
// the IndexShare schedule derived from freq/offset.
bool validate_config(const Config &cfg, std::string *err = nullptr);

// IndexShare schedule used by Xing4.1 (and GLM-5.x DSA configs):
// full iff max(layer - skip_offset + 1, 0) % freq == 0, else shared.
// With freq=4, offset=2 this yields full at 0,1,5,9,...,41 for 45 layers.
std::vector<IndexerType> derive_indexer_types(uint32_t layers, uint32_t freq,
                                              uint32_t skip_offset);

// ---- MLA geometry ---------------------------------------------------------
struct MlaDims {
  uint32_t heads = 0;
  uint32_t q_lora_rank = 0;
  uint32_t kv_lora_rank = 0;
  uint32_t qk_nope = 0;
  uint32_t qk_rope = 0;
  uint32_t qk_head_dim = 0;
  uint32_t v_head_dim = 0;
  uint64_t q_a_out = 0;        // q_lora_rank
  uint64_t q_b_out = 0;        // heads * (qk_nope + qk_rope)
  uint64_t q_dim = 0;          // heads * qk_head_dim
  uint64_t kv_a_out = 0;       // kv_lora_rank + qk_rope
  uint64_t kv_b_out = 0;       // heads * (qk_nope + v_head_dim)
  uint64_t o_in = 0;           // heads * v_head_dim
  uint64_t kv_cache_row = 0;   // kv_lora_rank + qk_rope values per token/layer
};
MlaDims mla_dims(const Config &cfg);
bool validate_mla(const Config &cfg, std::string *err = nullptr);

// ---- Router reference (sigmoid + noaux_tc) --------------------------------
struct RouterResult {
  std::vector<uint32_t> indices;  // top-k expert ids, descending choice score
  std::vector<float> weights;     // gathered sigmoid scores; normalized/scaled
  double raw_weight_sum = 0.0;    // sum of selected sigmoid scores pre-scale
};

bool router_sigmoid_noaux_topk(const float *logits, const float *correction_bias,
                               uint32_t n_experts, uint32_t topk, uint32_t n_group,
                               uint32_t topk_group, bool norm_topk_prob,
                               double routed_scaling_factor, RouterResult &out,
                               std::string *err = nullptr);

bool router_forward(const Config &cfg, const float *logits,
                    const float *correction_bias, RouterResult &out,
                    std::string *err = nullptr);

// ---- IndexShare scheduler -------------------------------------------------
enum class IndexShareStatus : uint8_t {
  Ok,
  NeedFullIndexer,
  InvalidLayer,
  InvalidSlot,
  ChunkMismatch,
  BadIndices,
  CacheDisabled,
};
const char *index_share_status_name(IndexShareStatus status) noexcept;

struct IndexShareStats {
  uint64_t resets = 0;
  uint64_t produces = 0;
  uint64_t reuses = 0;
  uint64_t misses = 0;
};

// Scheduler for DSA IndexShare.  Full layers own an indexer and call produce();
// shared layers carry no indexer weights and call acquire().  State is per
// slot, is invalidated on slot eviction, and is reset at chunk boundaries.
// Shared layers may NEVER recompute with a missing indexer: a miss returns
// NeedFullIndexer / ChunkMismatch rather than stale indices.
class IndexShareScheduler {
 public:
  explicit IndexShareScheduler(const Config &cfg, uint32_t max_slots = 64);

  const std::vector<IndexerType> &layer_types() const noexcept { return types_; }
  IndexerType type_for_layer(uint32_t layer) const noexcept;
  uint32_t producer_for_layer(uint32_t layer) const noexcept;
  uint32_t full_layer_count() const noexcept { return full_count_; }
  uint32_t shared_layer_count() const noexcept { return shared_count_; }
  uint32_t max_slots() const noexcept { return static_cast<uint32_t>(slots_.size()); }

  // Call once at the start of every prefill/decode chunk for a slot.  Always
  // invalidates the slot's cached top-k and records the new chunk id.
  bool begin_chunk(uint32_t slot, uint64_t chunk_id) noexcept;
  // Drops cached top-k and chunk association for one slot (other slots stay).
  bool evict_slot(uint32_t slot) noexcept;

  // Full layer publishes its freshly computed top-k: indices is rows*index_topk.
  IndexShareStatus produce(uint32_t slot, uint32_t layer, uint64_t chunk_id,
                           uint32_t rows, const int32_t *indices, size_t count);

  // Shared layer borrows the cached top-k.  Full layers get NeedFullIndexer.
  IndexShareStatus acquire(uint32_t slot, uint32_t layer, uint64_t chunk_id,
                           uint32_t rows, const int32_t *&out_indices,
                           size_t &out_count);

  bool has_valid_cache(uint32_t slot) const noexcept;
  uint32_t cached_producer(uint32_t slot) const noexcept;
  uint64_t chunk_id_of(uint32_t slot) const noexcept;
  uint64_t reset_count(uint32_t slot) const noexcept;
  const IndexShareStats &stats() const noexcept { return stats_; }

 private:
  struct SlotState {
    bool valid = false;
    uint64_t chunk_id = 0;
    uint32_t producer = 0;
    uint32_t rows = 0;
    uint64_t resets = 0;
    std::vector<int32_t> topk;
  };

  std::vector<IndexerType> types_;
  std::vector<uint32_t> producers_;
  std::vector<SlotState> slots_;
  uint32_t index_topk_ = 0;
  bool use_index_cache_ = false;
  uint32_t full_count_ = 0;
  uint32_t shared_count_ = 0;
  IndexShareStats stats_;
};

// ---- KV cache layout ------------------------------------------------------
// Xing4.1 standard MLA cache per layer/token:
//   kv_lora_rank (512) + qk_rope_head_dim (64) = 576 elements.
// DSA indexer keys are cached only on the 12 full indexer layers.
struct KvLayout {
  uint32_t layers = 0;
  uint32_t full_indexer_layers = 0;
  uint32_t mla_elem_bytes = 2;
  uint32_t index_elem_bytes = 2;
  uint64_t mla_bytes_per_token_per_layer = 0;
  uint64_t mla_bytes_per_token = 0;
  uint64_t index_bytes_per_token_per_full_layer = 0;
  uint64_t index_bytes_per_token = 0;
  uint64_t total_bytes_per_token = 0;
  uint64_t ctx_tokens = 0;
  uint64_t mla_bytes_per_slot = 0;
  uint64_t index_bytes_per_slot = 0;
  uint64_t total_bytes_per_slot = 0;
};

KvLayout kv_layout(const Config &cfg, uint32_t mla_elem_bytes = 2,
                   uint32_t index_elem_bytes = 2,
                   uint64_t ctx_tokens = 0);

}  // namespace xing41
