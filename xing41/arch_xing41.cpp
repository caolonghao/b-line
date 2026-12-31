// Clean-room host-only Xing4.1-Flash architecture scaffolding.
// Public-safe: no closed-source implementation code is included in this module.
#include "arch_xing41.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <utility>

namespace xing41 {

const char *indexer_type_name(IndexerType type) noexcept {
  return type == IndexerType::Full ? "full" : "shared";
}

const char *index_share_status_name(IndexShareStatus status) noexcept {
  switch (status) {
    case IndexShareStatus::Ok: return "ok";
    case IndexShareStatus::NeedFullIndexer: return "need_full_indexer";
    case IndexShareStatus::InvalidLayer: return "invalid_layer";
    case IndexShareStatus::InvalidSlot: return "invalid_slot";
    case IndexShareStatus::ChunkMismatch: return "chunk_mismatch";
    case IndexShareStatus::BadIndices: return "bad_indices";
    case IndexShareStatus::CacheDisabled: return "cache_disabled";
  }
  return "unknown";
}

std::vector<IndexerType> derive_indexer_types(uint32_t layers, uint32_t freq,
                                              uint32_t skip_offset) {
  const uint32_t f = freq == 0 ? 1 : freq;
  std::vector<IndexerType> out;
  out.reserve(layers);
  for (uint32_t i = 0; i < layers; ++i) {
    const int64_t adjusted =
        std::max<int64_t>(static_cast<int64_t>(i) - static_cast<int64_t>(skip_offset) + 1, 0);
    out.push_back((adjusted % static_cast<int64_t>(f)) == 0 ? IndexerType::Full
                                                            : IndexerType::Shared);
  }
  return out;
}

Config make_xing41_flash_config() {
  Config cfg;
  cfg.indexer_types = derive_indexer_types(cfg.num_hidden_layers, cfg.index_topk_freq,
                                           cfg.index_skip_topk_offset);
  return cfg;
}

namespace {

struct Json {
  enum class Type { Null, Bool, Number, String, Array, Object };
  Type type = Type::Null;
  bool bool_val = false;
  double num_val = 0.0;
  bool has_exact_int = false;
  int64_t int_val = 0;
  std::string str_val;
  std::vector<Json> arr_val;
  // Object members kept as parallel vectors (portable across GCC/Clang libstdc++ versions:
  // std::pair<std::string, Json> inside an incomplete Json is rejected by Clang's stricter traits).
  std::vector<std::string> obj_keys;
  std::vector<Json> obj_vals;

  bool is_object() const { return type == Type::Object; }
  bool is_array() const { return type == Type::Array; }
  bool is_string() const { return type == Type::String; }
  bool is_number() const { return type == Type::Number; }
  bool is_bool() const { return type == Type::Bool; }

  const Json *find(const std::string &key) const {
    if (type != Type::Object) return nullptr;
    for (size_t i = 0; i < obj_keys.size(); ++i) {
      if (obj_keys[i] == key) return &obj_vals[i];
    }
    return nullptr;
  }
};

class JsonParser {
 public:
  explicit JsonParser(const std::string &src) : src_(src) {}

  bool parse(Json &out, std::string &err) {
    skip_ws();
    if (!parse_value(out, err)) return false;
    skip_ws();
    if (pos_ != src_.size()) {
      err = "trailing data in config.json at byte " + std::to_string(pos_);
      return false;
    }
    return true;
  }

 private:
  void skip_ws() {
    while (pos_ < src_.size()) {
      const char c = src_[pos_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  bool fail(const std::string &msg, std::string &err) {
    err = msg + " at byte " + std::to_string(pos_);
    return false;
  }

  bool parse_value(Json &out, std::string &err) {
    skip_ws();
    if (pos_ >= src_.size()) return fail("unexpected end of JSON", err);
    const char c = src_[pos_];
    switch (c) {
      case '{': return parse_object(out, err);
      case '[': return parse_array(out, err);
      case '"':
        out.type = Json::Type::String;
        return parse_string(out.str_val, err);
      case 't':
        if (src_.compare(pos_, 4, "true") == 0) {
          pos_ += 4;
          out.type = Json::Type::Bool;
          out.bool_val = true;
          return true;
        }
        return fail("invalid literal", err);
      case 'f':
        if (src_.compare(pos_, 5, "false") == 0) {
          pos_ += 5;
          out.type = Json::Type::Bool;
          out.bool_val = false;
          return true;
        }
        return fail("invalid literal", err);
      case 'n':
        if (src_.compare(pos_, 4, "null") == 0) {
          pos_ += 4;
          out.type = Json::Type::Null;
          return true;
        }
        return fail("invalid literal", err);
      default:
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out, err);
        return fail("unexpected character", err);
    }
  }

  bool parse_object(Json &out, std::string &err) {
    out.type = Json::Type::Object;
    ++pos_;  // '{'
    skip_ws();
    if (pos_ < src_.size() && src_[pos_] == '}') {
      ++pos_;
      return true;
    }
    while (true) {
      skip_ws();
      if (pos_ >= src_.size() || src_[pos_] != '"') return fail("expected object key", err);
      std::string key;
      if (!parse_string(key, err)) return false;
      skip_ws();
      if (pos_ >= src_.size() || src_[pos_] != ':') return fail("expected ':'", err);
      ++pos_;
      Json val;
      if (!parse_value(val, err)) return false;
      out.obj_keys.push_back(std::move(key));
      out.obj_vals.push_back(std::move(val));
      skip_ws();
      if (pos_ >= src_.size()) return fail("unterminated object", err);
      if (src_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (src_[pos_] == '}') {
        ++pos_;
        return true;
      }
      return fail("expected ',' or '}'", err);
    }
  }

  bool parse_array(Json &out, std::string &err) {
    out.type = Json::Type::Array;
    ++pos_;  // '['
    skip_ws();
    if (pos_ < src_.size() && src_[pos_] == ']') {
      ++pos_;
      return true;
    }
    while (true) {
      Json val;
      if (!parse_value(val, err)) return false;
      out.arr_val.push_back(std::move(val));
      skip_ws();
      if (pos_ >= src_.size()) return fail("unterminated array", err);
      if (src_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (src_[pos_] == ']') {
        ++pos_;
        return true;
      }
      return fail("expected ',' or ']'", err);
    }
  }

  bool parse_string(std::string &out, std::string &err) {
    if (pos_ >= src_.size() || src_[pos_] != '"') return fail("expected string", err);
    ++pos_;
    out.clear();
    while (pos_ < src_.size()) {
      const char c = src_[pos_++];
      if (c == '"') return true;
      if (c == '\\') {
        if (pos_ >= src_.size()) return fail("bad string escape", err);
        const char e = src_[pos_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            if (pos_ + 4 > src_.size()) return fail("bad unicode escape", err);
            unsigned code = 0;
            for (int i = 0; i < 4; ++i) {
              const char h = src_[pos_++];
              code <<= 4;
              if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
              else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(h - 'A' + 10);
              else return fail("bad unicode digit", err);
            }
            if (code < 0x80) {
              out.push_back(static_cast<char>(code));
            } else if (code < 0x800) {
              out.push_back(static_cast<char>(0xC0 | (code >> 6)));
              out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            } else {
              out.push_back(static_cast<char>(0xE0 | (code >> 12)));
              out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
              out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            }
            break;
          }
          default: return fail("unknown string escape", err);
        }
      } else {
        out.push_back(c);
      }
    }
    return fail("unterminated string", err);
  }

  bool parse_number(Json &out, std::string &err) {
    const size_t start = pos_;
    bool is_float = false;
    if (src_[pos_] == '-') ++pos_;
    if (pos_ >= src_.size()) return fail("bad number", err);
    while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
    if (pos_ < src_.size() && src_[pos_] == '.') {
      is_float = true;
      ++pos_;
      while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
    }
    if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
      while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
    }
    const std::string token = src_.substr(start, pos_ - start);
    if (token.empty() || token == "-") return fail("bad number", err);
    try {
      out.num_val = std::stod(token);
    } catch (...) {
      return fail("bad number", err);
    }
    out.type = Json::Type::Number;
    if (!is_float) {
      try {
        out.int_val = std::stoll(token);
        out.has_exact_int = true;
      } catch (...) {
        out.has_exact_int = false;
      }
    }
    return true;
  }

  const std::string &src_;
  size_t pos_ = 0;
};

bool assign_u32(const Json &obj, const char *key, uint32_t &field, std::string &err) {
  const Json *v = obj.find(key);
  if (!v) return true;
  if (!v->is_number() || v->num_val < 0.0 ||
      v->num_val > static_cast<double>(std::numeric_limits<uint32_t>::max())) {
    err = std::string("invalid unsigned integer config key '") + key + "'";
    return false;
  }
  field = static_cast<uint32_t>(v->num_val);
  return true;
}

bool assign_f64(const Json &obj, const char *key, double &field, std::string &err) {
  const Json *v = obj.find(key);
  if (!v) return true;
  if (!v->is_number()) {
    err = std::string("invalid number config key '") + key + "'";
    return false;
  }
  field = v->num_val;
  return true;
}

bool assign_bool(const Json &obj, const char *key, bool &field, std::string &err) {
  const Json *v = obj.find(key);
  if (!v) return true;
  if (!v->is_bool()) {
    err = std::string("invalid boolean config key '") + key + "'";
    return false;
  }
  field = v->bool_val;
  return true;
}

bool assign_str(const Json &obj, const char *key, std::string &field, std::string &err) {
  const Json *v = obj.find(key);
  if (!v) return true;
  if (!v->is_string()) {
    err = std::string("invalid string config key '") + key + "'";
    return false;
  }
  field = v->str_val;
  return true;
}

}  // namespace

bool parse_config_json(const std::string &json, Config &out, std::string *err) {
  std::string local_err;
  Json root;
  JsonParser parser(json);
  if (!parser.parse(root, local_err)) {
    if (err) *err = local_err;
    return false;
  }
  if (!root.is_object()) {
    if (err) *err = "config.json root must be an object";
    return false;
  }

  out = Config{};
  bool ok = true;
  ok = ok && assign_str(root, "model_type", out.model_type, local_err);
  ok = ok && assign_str(root, "dtype", out.dtype, local_err);
  ok = ok && assign_u32(root, "num_hidden_layers", out.num_hidden_layers, local_err);
  ok = ok && assign_u32(root, "first_k_dense_replace", out.first_k_dense_replace, local_err);
  ok = ok && assign_u32(root, "hidden_size", out.hidden_size, local_err);
  ok = ok && assign_u32(root, "intermediate_size", out.intermediate_size, local_err);
  ok = ok && assign_u32(root, "moe_intermediate_size", out.moe_intermediate_size, local_err);
  ok = ok && assign_u32(root, "n_routed_experts", out.n_routed_experts, local_err);
  ok = ok && assign_u32(root, "num_experts_per_tok", out.num_experts_per_tok, local_err);
  ok = ok && assign_u32(root, "n_shared_experts", out.n_shared_experts, local_err);
  ok = ok && assign_u32(root, "n_group", out.n_group, local_err);
  ok = ok && assign_u32(root, "topk_group", out.topk_group, local_err);
  ok = ok && assign_str(root, "scoring_func", out.scoring_func, local_err);
  ok = ok && assign_str(root, "topk_method", out.topk_method, local_err);
  ok = ok && assign_bool(root, "norm_topk_prob", out.norm_topk_prob, local_err);
  ok = ok && assign_f64(root, "routed_scaling_factor", out.routed_scaling_factor, local_err);
  ok = ok && assign_u32(root, "num_attention_heads", out.num_attention_heads, local_err);
  ok = ok && assign_u32(root, "num_key_value_heads", out.num_key_value_heads, local_err);
  ok = ok && assign_u32(root, "q_lora_rank", out.q_lora_rank, local_err);
  ok = ok && assign_u32(root, "kv_lora_rank", out.kv_lora_rank, local_err);
  ok = ok && assign_u32(root, "qk_nope_head_dim", out.qk_nope_head_dim, local_err);
  ok = ok && assign_u32(root, "qk_rope_head_dim", out.qk_rope_head_dim, local_err);
  ok = ok && assign_u32(root, "v_head_dim", out.v_head_dim, local_err);
  ok = ok && assign_f64(root, "rms_norm_eps", out.rms_norm_eps, local_err);
  ok = ok && assign_f64(root, "rope_theta", out.rope_theta, local_err);
  ok = ok && assign_bool(root, "attention_bias", out.attention_bias, local_err);
  ok = ok && assign_u32(root, "index_n_heads", out.index_n_heads, local_err);
  ok = ok && assign_u32(root, "index_head_dim", out.index_head_dim, local_err);
  ok = ok && assign_u32(root, "index_topk", out.index_topk, local_err);
  ok = ok && assign_u32(root, "index_topk_freq", out.index_topk_freq, local_err);
  ok = ok && assign_u32(root, "index_skip_topk_offset", out.index_skip_topk_offset, local_err);
  ok = ok && assign_bool(root, "use_index_cache", out.use_index_cache, local_err);
  ok = ok && assign_u32(root, "vocab_size", out.vocab_size, local_err);
  ok = ok && assign_bool(root, "tie_word_embeddings", out.tie_word_embeddings, local_err);
  ok = ok && assign_u32(root, "bos_token_id", out.bos_token_id, local_err);
  ok = ok && assign_u32(root, "eos_token_id", out.eos_token_id, local_err);
  ok = ok && assign_u32(root, "pad_token_id", out.pad_token_id, local_err);
  ok = ok && assign_u32(root, "max_position_embeddings", out.max_position_embeddings, local_err);
  ok = ok && assign_u32(root, "num_nextn_predict_layers", out.num_nextn_predict_layers,
                        local_err);
  if (!ok) {
    if (err) *err = local_err;
    return false;
  }

  if (const Json *archs = root.find("architectures");
      archs && archs->is_array() && !archs->arr_val.empty() &&
      archs->arr_val[0].is_string()) {
    out.architecture = archs->arr_val[0].str_val;
  }

  if (const Json *rs = root.find("rope_scaling"); rs && rs->is_object()) {
    ok = ok && assign_str(*rs, "type", out.rope_scaling.type, local_err);
    ok = ok && assign_f64(*rs, "factor", out.rope_scaling.factor, local_err);
    ok = ok && assign_u32(*rs, "original_max_position_embeddings",
                          out.rope_scaling.original_max_position_embeddings, local_err);
    ok = ok && assign_f64(*rs, "beta_fast", out.rope_scaling.beta_fast, local_err);
    ok = ok && assign_f64(*rs, "beta_slow", out.rope_scaling.beta_slow, local_err);
    ok = ok && assign_f64(*rs, "mscale", out.rope_scaling.mscale, local_err);
    ok = ok && assign_f64(*rs, "mscale_all_dim", out.rope_scaling.mscale_all_dim, local_err);
    if (!ok) {
      if (err) *err = local_err;
      return false;
    }
  }

  if (const Json *it = root.find("indexer_types"); it && it->is_array()) {
    out.indexer_types.clear();
    out.indexer_types.reserve(it->arr_val.size());
    for (const Json &v : it->arr_val) {
      if (!v.is_string()) {
        if (err) *err = "indexer_types entries must be strings";
        return false;
      }
      if (v.str_val == "full") {
        out.indexer_types.push_back(IndexerType::Full);
      } else if (v.str_val == "shared") {
        out.indexer_types.push_back(IndexerType::Shared);
      } else {
        if (err) *err = "unknown indexer_types entry '" + v.str_val + "'";
        return false;
      }
    }
  }

  if (out.indexer_types.empty()) {
    out.indexer_types = derive_indexer_types(out.num_hidden_layers, out.index_topk_freq,
                                             out.index_skip_topk_offset);
  }
  return true;
}

bool parse_config_file(const std::string &path, Config &out, std::string *err) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (err) *err = "cannot open config file: " + path;
    return false;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return parse_config_json(ss.str(), out, err);
}

bool validate_mla(const Config &cfg, std::string *err) {
  auto fail = [&](const std::string &msg) {
    if (err) *err = msg;
    return false;
  };
  if (cfg.num_attention_heads == 0) return fail("num_attention_heads must be > 0");
  if (cfg.q_lora_rank == 0) return fail("q_lora_rank must be > 0");
  if (cfg.kv_lora_rank == 0) return fail("kv_lora_rank must be > 0");
  if (cfg.qk_nope_head_dim == 0) return fail("qk_nope_head_dim must be > 0");
  if (cfg.qk_rope_head_dim == 0) return fail("qk_rope_head_dim must be > 0");
  if (cfg.v_head_dim == 0) return fail("v_head_dim must be > 0");
  if ((cfg.qk_rope_head_dim % 2) != 0) return fail("qk_rope_head_dim must be even");
  if (cfg.attention_bias) return fail("Xing4.1 MLA expects attention_bias=false");
  return true;
}

bool validate_config(const Config &cfg, std::string *err) {
  auto fail = [&](const std::string &msg) {
    if (err) *err = msg;
    return false;
  };
  if (cfg.model_type != "xing4_1_flash") return fail("model_type must be xing4_1_flash");
  if (cfg.architecture != "Xing4_1FlashForCausalLM")
    return fail("architecture must be Xing4_1FlashForCausalLM");
  if (cfg.dtype != "bfloat16") return fail("dtype must be bfloat16");
  if (cfg.num_hidden_layers == 0) return fail("num_hidden_layers must be > 0");
  if (cfg.first_k_dense_replace > cfg.num_hidden_layers)
    return fail("first_k_dense_replace exceeds num_hidden_layers");
  if (cfg.hidden_size == 0) return fail("hidden_size must be > 0");
  if (cfg.intermediate_size == 0) return fail("intermediate_size must be > 0");
  if (cfg.moe_intermediate_size == 0) return fail("moe_intermediate_size must be > 0");
  if (cfg.vocab_size == 0) return fail("vocab_size must be > 0");
  if (cfg.bos_token_id >= cfg.vocab_size || cfg.eos_token_id >= cfg.vocab_size ||
      cfg.pad_token_id >= cfg.vocab_size) {
    return fail("special token id out of vocab range");
  }
  if (cfg.bos_token_id == cfg.eos_token_id || cfg.bos_token_id == cfg.pad_token_id ||
      cfg.eos_token_id == cfg.pad_token_id) {
    return fail("bos/eos/pad ids must be distinct");
  }
  if (cfg.max_position_embeddings == 0) return fail("max_position_embeddings must be > 0");
  if (!(cfg.rms_norm_eps > 0.0)) return fail("rms_norm_eps must be > 0");
  if (!(cfg.rope_theta > 0.0)) return fail("rope_theta must be > 0");
  if (cfg.rope_scaling.type != "yarn") return fail("rope_scaling.type must be yarn");
  if (!(cfg.rope_scaling.factor > 0.0)) return fail("rope_scaling.factor must be > 0");
  if (cfg.rope_scaling.original_max_position_embeddings == 0)
    return fail("rope_scaling.original_max_position_embeddings must be > 0");

  if (cfg.n_routed_experts == 0) return fail("n_routed_experts must be > 0");
  if (cfg.num_experts_per_tok == 0 || cfg.num_experts_per_tok > cfg.n_routed_experts)
    return fail("num_experts_per_tok must be in (0, n_routed_experts]");
  if (cfg.n_group == 0 || (cfg.n_routed_experts % cfg.n_group) != 0)
    return fail("n_group must divide n_routed_experts");
  if (cfg.topk_group == 0 || cfg.topk_group > cfg.n_group)
    return fail("topk_group must be in (0, n_group]");
  if (cfg.scoring_func != "sigmoid") return fail("scoring_func must be sigmoid");
  if (cfg.topk_method != "noaux_tc") return fail("topk_method must be noaux_tc");
  if (!(cfg.routed_scaling_factor > 0.0)) return fail("routed_scaling_factor must be > 0");

  if (!validate_mla(cfg, err)) return false;

  if (cfg.index_topk == 0) return fail("index_topk must be > 0");
  if (cfg.index_topk > cfg.max_position_embeddings)
    return fail("index_topk exceeds max_position_embeddings");
  if (cfg.index_n_heads == 0) return fail("index_n_heads must be > 0");
  if (cfg.index_head_dim == 0) return fail("index_head_dim must be > 0");
  if (cfg.index_topk_freq == 0) return fail("index_topk_freq must be > 0");
  if (cfg.index_skip_topk_offset == 0)
    return fail("index_skip_topk_offset must be > 0");
  if (cfg.indexer_types.size() != cfg.num_hidden_layers)
    return fail("indexer_types length must equal num_hidden_layers");
  const std::vector<IndexerType> derived = derive_indexer_types(
      cfg.num_hidden_layers, cfg.index_topk_freq, cfg.index_skip_topk_offset);
  for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
    if (cfg.indexer_types[i] != derived[i]) {
      return fail("indexer_types[" + std::to_string(i) + "] disagrees with freq/offset schedule");
    }
  }
  return true;
}

MlaDims mla_dims(const Config &cfg) {
  MlaDims d;
  d.heads = cfg.num_attention_heads;
  d.q_lora_rank = cfg.q_lora_rank;
  d.kv_lora_rank = cfg.kv_lora_rank;
  d.qk_nope = cfg.qk_nope_head_dim;
  d.qk_rope = cfg.qk_rope_head_dim;
  d.qk_head_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
  d.v_head_dim = cfg.v_head_dim;
  d.q_a_out = cfg.q_lora_rank;
  d.q_b_out = static_cast<uint64_t>(cfg.num_attention_heads) * d.qk_head_dim;
  d.q_dim = d.q_b_out;
  d.kv_a_out = static_cast<uint64_t>(cfg.kv_lora_rank) + cfg.qk_rope_head_dim;
  d.kv_b_out = static_cast<uint64_t>(cfg.num_attention_heads) *
               (static_cast<uint64_t>(cfg.qk_nope_head_dim) + cfg.v_head_dim);
  d.o_in = static_cast<uint64_t>(cfg.num_attention_heads) * cfg.v_head_dim;
  d.kv_cache_row = static_cast<uint64_t>(cfg.kv_lora_rank) + cfg.qk_rope_head_dim;
  return d;
}

namespace {

double stable_sigmoid(double x) noexcept {
  if (x >= 0.0) {
    const double z = std::exp(-x);
    return 1.0 / (1.0 + z);
  }
  const double z = std::exp(x);
  return z / (1.0 + z);
}

}  // namespace

bool router_sigmoid_noaux_topk(const float *logits, const float *correction_bias,
                               uint32_t n_experts, uint32_t topk, uint32_t n_group,
                               uint32_t topk_group, bool norm_topk_prob,
                               double routed_scaling_factor, RouterResult &out,
                               std::string *err) {
  auto fail = [&](const std::string &msg) {
    if (err) *err = msg;
    return false;
  };
  if (!logits) return fail("router logits pointer is null");
  if (n_experts == 0) return fail("n_experts must be > 0");
  if (topk == 0 || topk > n_experts) return fail("topk must be in (0, n_experts]");
  if (n_group == 0 || (n_experts % n_group) != 0)
    return fail("n_group must divide n_experts");
  if (topk_group == 0 || topk_group > n_group)
    return fail("topk_group must be in (0, n_group]");
  if (!(routed_scaling_factor > 0.0)) return fail("routed_scaling_factor must be > 0");

  std::vector<double> scores(n_experts);
  std::vector<double> choice(n_experts);
  for (uint32_t i = 0; i < n_experts; ++i) {
    scores[i] = stable_sigmoid(static_cast<double>(logits[i]));
    choice[i] = scores[i] + (correction_bias ? static_cast<double>(correction_bias[i]) : 0.0);
  }

  if (n_group > 1) {
    const uint32_t group_size = n_experts / n_group;
    std::vector<double> group_scores(n_group, 0.0);
    for (uint32_t g = 0; g < n_group; ++g) {
      std::vector<double> vals;
      vals.reserve(group_size);
      for (uint32_t j = 0; j < group_size; ++j) {
        vals.push_back(choice[g * group_size + j]);
      }
      std::sort(vals.begin(), vals.end(), std::greater<double>());
      const uint32_t take = std::min<uint32_t>(2, group_size);
      double sum = 0.0;
      for (uint32_t j = 0; j < take; ++j) sum += vals[j];
      group_scores[g] = sum;
    }
    std::vector<uint32_t> groups(n_group);
    std::iota(groups.begin(), groups.end(), 0);
    std::stable_sort(groups.begin(), groups.end(), [&](uint32_t a, uint32_t b) {
      if (group_scores[a] != group_scores[b]) return group_scores[a] > group_scores[b];
      return a < b;
    });
    std::vector<uint8_t> keep(n_experts, 0);
    for (uint32_t k = 0; k < topk_group; ++k) {
      const uint32_t base = groups[k] * group_size;
      for (uint32_t j = 0; j < group_size; ++j) keep[base + j] = 1;
    }
    for (uint32_t i = 0; i < n_experts; ++i) {
      if (!keep[i]) choice[i] = -std::numeric_limits<double>::infinity();
    }
  }

  std::vector<uint32_t> order(n_experts);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    if (choice[a] != choice[b]) return choice[a] > choice[b];
    return a < b;
  });
  order.resize(topk);

  out.indices = order;
  out.weights.resize(topk);
  double raw_sum = 0.0;
  for (uint32_t i = 0; i < topk; ++i) raw_sum += scores[order[i]];
  out.raw_weight_sum = raw_sum;
  if (norm_topk_prob && raw_sum <= 0.0) return fail("selected router weight sum is zero");
  for (uint32_t i = 0; i < topk; ++i) {
    double w = scores[order[i]];
    if (norm_topk_prob) w /= raw_sum;
    w *= routed_scaling_factor;
    out.weights[i] = static_cast<float>(w);
  }
  return true;
}

bool router_forward(const Config &cfg, const float *logits,
                    const float *correction_bias, RouterResult &out, std::string *err) {
  if (cfg.scoring_func != "sigmoid") {
    if (err) *err = "router_forward only implements scoring_func=sigmoid";
    return false;
  }
  if (cfg.topk_method != "noaux_tc") {
    if (err) *err = "router_forward only implements topk_method=noaux_tc";
    return false;
  }
  return router_sigmoid_noaux_topk(logits, correction_bias, cfg.n_routed_experts,
                                   cfg.num_experts_per_tok, cfg.n_group, cfg.topk_group,
                                   cfg.norm_topk_prob, cfg.routed_scaling_factor, out, err);
}

IndexShareScheduler::IndexShareScheduler(const Config &cfg, uint32_t max_slots) {
  index_topk_ = cfg.index_topk;
  use_index_cache_ = cfg.use_index_cache;
  if (cfg.indexer_types.size() == cfg.num_hidden_layers) {
    types_ = cfg.indexer_types;
  } else {
    types_ = derive_indexer_types(cfg.num_hidden_layers, cfg.index_topk_freq,
                                  cfg.index_skip_topk_offset);
  }
  producers_.assign(types_.size(), std::numeric_limits<uint32_t>::max());
  uint32_t last_full = std::numeric_limits<uint32_t>::max();
  for (uint32_t i = 0; i < types_.size(); ++i) {
    if (types_[i] == IndexerType::Full) {
      ++full_count_;
      last_full = i;
      producers_[i] = i;
    } else {
      ++shared_count_;
      producers_[i] = last_full;
    }
  }
  slots_.resize(max_slots);
}

IndexerType IndexShareScheduler::type_for_layer(uint32_t layer) const noexcept {
  return layer < types_.size() ? types_[layer] : IndexerType::Shared;
}

uint32_t IndexShareScheduler::producer_for_layer(uint32_t layer) const noexcept {
  return layer < producers_.size() ? producers_[layer] : std::numeric_limits<uint32_t>::max();
}

bool IndexShareScheduler::begin_chunk(uint32_t slot, uint64_t chunk_id) noexcept {
  if (slot >= slots_.size()) return false;
  SlotState &s = slots_[slot];
  s.valid = false;
  s.chunk_id = chunk_id;
  s.producer = 0;
  s.rows = 0;
  s.topk.clear();
  ++s.resets;
  ++stats_.resets;
  return true;
}

bool IndexShareScheduler::evict_slot(uint32_t slot) noexcept {
  if (slot >= slots_.size()) return false;
  SlotState &s = slots_[slot];
  s.valid = false;
  s.chunk_id = 0;
  s.producer = 0;
  s.rows = 0;
  s.topk.clear();
  ++s.resets;
  ++stats_.resets;
  return true;
}

IndexShareStatus IndexShareScheduler::produce(uint32_t slot, uint32_t layer,
                                              uint64_t chunk_id, uint32_t rows,
                                              const int32_t *indices, size_t count) {
  if (slot >= slots_.size()) return IndexShareStatus::InvalidSlot;
  if (layer >= types_.size()) return IndexShareStatus::InvalidLayer;
  if (!use_index_cache_) return IndexShareStatus::CacheDisabled;
  if (types_[layer] != IndexerType::Full) return IndexShareStatus::InvalidLayer;
  SlotState &s = slots_[slot];
  if (s.chunk_id != chunk_id) {
    s.valid = false;
    s.producer = 0;
    s.rows = 0;
    s.topk.clear();
    s.chunk_id = chunk_id;
    ++s.resets;
    ++stats_.resets;
  }
  if (rows == 0 || !indices) return IndexShareStatus::BadIndices;
  if (count != static_cast<size_t>(rows) * static_cast<size_t>(index_topk_))
    return IndexShareStatus::BadIndices;
  for (size_t i = 0; i < count; ++i) {
    if (indices[i] < 0) return IndexShareStatus::BadIndices;
  }
  s.topk.assign(indices, indices + count);
  s.valid = true;
  s.producer = layer;
  s.rows = rows;
  ++stats_.produces;
  return IndexShareStatus::Ok;
}

IndexShareStatus IndexShareScheduler::acquire(uint32_t slot, uint32_t layer,
                                              uint64_t chunk_id, uint32_t rows,
                                              const int32_t *&out_indices,
                                              size_t &out_count) {
  out_indices = nullptr;
  out_count = 0;
  if (slot >= slots_.size()) return IndexShareStatus::InvalidSlot;
  if (layer >= types_.size()) return IndexShareStatus::InvalidLayer;
  if (!use_index_cache_) return IndexShareStatus::CacheDisabled;
  const SlotState &s = slots_[slot];
  if (types_[layer] == IndexerType::Full) {
    ++stats_.misses;
    return IndexShareStatus::NeedFullIndexer;
  }
  if (s.chunk_id != chunk_id) {
    ++stats_.misses;
    return IndexShareStatus::ChunkMismatch;
  }
  const uint32_t expected = producers_[layer];
  if (!s.valid || expected == std::numeric_limits<uint32_t>::max() ||
      s.producer != expected || s.rows != rows) {
    ++stats_.misses;
    return IndexShareStatus::NeedFullIndexer;
  }
  out_indices = s.topk.data();
  out_count = s.topk.size();
  ++stats_.reuses;
  return IndexShareStatus::Ok;
}

bool IndexShareScheduler::has_valid_cache(uint32_t slot) const noexcept {
  return slot < slots_.size() && slots_[slot].valid;
}

uint32_t IndexShareScheduler::cached_producer(uint32_t slot) const noexcept {
  if (slot >= slots_.size() || !slots_[slot].valid) {
    return std::numeric_limits<uint32_t>::max();
  }
  return slots_[slot].producer;
}

uint64_t IndexShareScheduler::chunk_id_of(uint32_t slot) const noexcept {
  return slot < slots_.size() ? slots_[slot].chunk_id : 0;
}

uint64_t IndexShareScheduler::reset_count(uint32_t slot) const noexcept {
  return slot < slots_.size() ? slots_[slot].resets : 0;
}

KvLayout kv_layout(const Config &cfg, uint32_t mla_elem_bytes,
                   uint32_t index_elem_bytes, uint64_t ctx_tokens) {
  KvLayout k;
  k.layers = cfg.num_hidden_layers;
  k.mla_elem_bytes = mla_elem_bytes;
  k.index_elem_bytes = index_elem_bytes;
  const std::vector<IndexerType> types =
      cfg.indexer_types.size() == cfg.num_hidden_layers
          ? cfg.indexer_types
          : derive_indexer_types(cfg.num_hidden_layers, cfg.index_topk_freq,
                                 cfg.index_skip_topk_offset);
  k.full_indexer_layers = static_cast<uint32_t>(
      std::count(types.begin(), types.end(), IndexerType::Full));
  k.mla_bytes_per_token_per_layer =
      (static_cast<uint64_t>(cfg.kv_lora_rank) + cfg.qk_rope_head_dim) * mla_elem_bytes;
  k.mla_bytes_per_token =
      k.mla_bytes_per_token_per_layer * static_cast<uint64_t>(cfg.num_hidden_layers);
  k.index_bytes_per_token_per_full_layer =
      static_cast<uint64_t>(cfg.index_head_dim) * index_elem_bytes;
  k.index_bytes_per_token =
      k.index_bytes_per_token_per_full_layer * static_cast<uint64_t>(k.full_indexer_layers);
  k.total_bytes_per_token = k.mla_bytes_per_token + k.index_bytes_per_token;
  k.ctx_tokens = ctx_tokens == 0 ? cfg.max_position_embeddings : ctx_tokens;
  k.mla_bytes_per_slot = k.mla_bytes_per_token * k.ctx_tokens;
  k.index_bytes_per_slot = k.index_bytes_per_token * k.ctx_tokens;
  k.total_bytes_per_slot = k.total_bytes_per_token * k.ctx_tokens;
  return k;
}

}  // namespace xing41
