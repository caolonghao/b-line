// Xenithium · opt-in foreign-script logit filter (--script-filter off|auto|ban-cjk).
//
// Clean-room, host-only port of a simple vocabulary script filter. With mode off (the default)
// no mask is allocated and no sampling path changes; with auto/ban-cjk the vocabulary bitmask is
// built once at startup (1 byte per token) and applied to host logits as a soft -10.0 penalty on
// foreign-script tokens. ban-cjk hard-bans CJK + Hangul tokens (-inf) even on an unlocked prompt.
// Auto unlocks its soft penalty when the prompt asks for translation / names a foreign language or
// already contains non-Latin script characters.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace xenithium::text {

enum class ScriptFilterMode : uint8_t {
  Off = 0,
  Auto = 1,
  BanCjk = 2,
};

inline constexpr uint8_t kScriptFlagForeign = 0x01u;
inline constexpr uint8_t kScriptFlagCjkHangul = 0x02u;
inline constexpr float kScriptSoftPenalty = -10.0f;

inline bool script_is_latin_extra_range(uint32_t cp) {
  return (cp >= 0x00C0u && cp <= 0x024Fu) || (cp >= 0x1E00u && cp <= 0x1EFFu);
}

inline uint8_t script_flags_for_codepoint(uint32_t cp) {
  if (cp < 0x80u) return 0u;
  if (script_is_latin_extra_range(cp)) return 0u;
  // CJK + Hangul ranges (hard-banned under ban-cjk)
  if ((cp >= 0x2E80u && cp <= 0x33FFu) ||
      (cp >= 0x3400u && cp <= 0x4DBFu) ||
      (cp >= 0x4E00u && cp <= 0x9FFFu) ||
      (cp >= 0xF900u && cp <= 0xFAFFu) ||
      (cp >= 0x1100u && cp <= 0x11FFu) ||
      (cp >= 0x3130u && cp <= 0x318Fu) ||
      (cp >= 0xA960u && cp <= 0xA97Fu) ||
      (cp >= 0xAC00u && cp <= 0xD7FFu) ||
      (cp >= 0x20000u && cp <= 0x2FA1Fu)) {
    return static_cast<uint8_t>(kScriptFlagForeign | kScriptFlagCjkHangul);
  }
  // Other non-Latin scripts: soft penalty under auto / ban-cjk
  if ((cp >= 0x0370u && cp <= 0x03FFu) ||   // Greek
      (cp >= 0x0400u && cp <= 0x052Fu) ||   // Cyrillic
      (cp >= 0x0590u && cp <= 0x05FFu) ||   // Hebrew
      (cp >= 0x0600u && cp <= 0x06FFu) ||   // Arabic
      (cp >= 0x0700u && cp <= 0x074Fu) ||   // Syriac
      (cp >= 0x0900u && cp <= 0x0DFFu) ||   // Indic scripts
      (cp >= 0x0E00u && cp <= 0x0EFFu) ||   // Thai / Lao
      (cp >= 0x0F00u && cp <= 0x0FFFu) ||   // Tibetan
      (cp >= 0x1000u && cp <= 0x109Fu) ||   // Myanmar
      (cp >= 0x10A0u && cp <= 0x10FFu) ||   // Georgian
      (cp >= 0x1200u && cp <= 0x137Fu) ||   // Ethiopic
      (cp >= 0x1780u && cp <= 0x17FFu)) {   // Khmer
    return kScriptFlagForeign;
  }
  return 0u;
}

inline uint8_t script_flags_for_utf8(std::string_view s) {
  uint8_t flags = 0;
  size_t i = 0;
  const size_t n = s.size();
  while (i < n) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    uint32_t cp = 0;
    size_t len = 1;
    if (c < 0x80u) {
      cp = c;
    } else if ((c & 0xE0u) == 0xC0u && i + 1 < n) {
      cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
      len = 2;
    } else if ((c & 0xF0u) == 0xE0u && i + 2 < n) {
      cp = ((c & 0x0Fu) << 12) |
           ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
           (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
      len = 3;
    } else if ((c & 0xF8u) == 0xF0u && i + 3 < n) {
      cp = ((c & 0x07u) << 18) |
           ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
           ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
           (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
      len = 4;
    } else {
      cp = 0xFFFDu;
    }
    i += len;
    flags = static_cast<uint8_t>(flags | script_flags_for_codepoint(cp));
    if (flags == static_cast<uint8_t>(kScriptFlagForeign | kScriptFlagCjkHangul)) return flags;
  }
  return flags;
}

inline bool parse_script_filter_mode(std::string_view raw, ScriptFilterMode &out) {
  std::string low;
  low.reserve(raw.size());
  for (char ch : raw) {
    if (ch >= 'A' && ch <= 'Z') low.push_back(static_cast<char>(ch - 'A' + 'a'));
    else low.push_back(ch);
  }
  if (low == "off") {
    out = ScriptFilterMode::Off;
    return true;
  }
  if (low == "auto") {
    out = ScriptFilterMode::Auto;
    return true;
  }
  if (low == "ban-cjk") {
    out = ScriptFilterMode::BanCjk;
    return true;
  }
  return false;
}

inline const char *script_filter_mode_name(ScriptFilterMode mode) {
  switch (mode) {
    case ScriptFilterMode::Auto: return "auto";
    case ScriptFilterMode::BanCjk: return "ban-cjk";
    default: return "off";
  }
}

// Auto's prompt-aware unlock: the prompt asks for translation / names a foreign language, or it
// already contains foreign-script characters.
inline bool script_prompt_unlocks_auto(std::string_view prompt) {
  if ((script_flags_for_utf8(prompt) & kScriptFlagForeign) != 0u) return true;
  static const char *const kKeywords[] = {
      "translate", "translation", "translator",
      "in chinese", "to chinese", "mandarin", "chinese",
      "in japanese", "to japanese", "japanese",
      "in korean", "to korean", "korean", "hangul",
      "in russian", "to russian", "russian",
      "in arabic", "to arabic", "arabic",
      "in hindi", "to hindi", "hindi",
      "in thai", "to thai", "thai",
      "in hebrew", "to hebrew", "hebrew",
      "in greek", "to greek", "greek",
      "cjk", "unicode", "native language", "foreign language",
      "\xE4\xB8\xAD\xE6\x96\x87",       // 中文
      "\xE7\xBF\xBB\xE8\xAF\x91",       // 翻译
      "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E",  // 日本語
      "\xED\x95\x9C\xEA\xB5\xAD\xEC\x96\xB4",  // 한국어
  };
  std::string low;
  low.reserve(prompt.size());
  for (char ch : prompt) {
    if (ch >= 'A' && ch <= 'Z') low.push_back(static_cast<char>(ch - 'A' + 'a'));
    else low.push_back(ch);
  }
  for (const char *kw : kKeywords) {
    if (low.find(kw) != std::string::npos) return true;
  }
  return false;
}

inline float script_penalty_for_flags(uint8_t flags, ScriptFilterMode mode, bool unlocked) {
  if (mode == ScriptFilterMode::Off || flags == 0u) return 0.0f;
  if (mode == ScriptFilterMode::Auto) return unlocked ? 0.0f : kScriptSoftPenalty;
  if ((flags & kScriptFlagCjkHangul) != 0u) return -std::numeric_limits<float>::infinity();
  return kScriptSoftPenalty;
}

// Once-per-startup vocabulary mask + per-token penalty helpers.
class ScriptFilter {
 public:
  void set_mode(ScriptFilterMode mode) {
    mode_ = mode;
    if (mode_ == ScriptFilterMode::Off) mask_.clear();
  }
  ScriptFilterMode mode() const { return mode_; }
  bool active() const { return mode_ != ScriptFilterMode::Off && !mask_.empty(); }
  size_t mask_size() const { return mask_.size(); }
  const std::vector<uint8_t> &mask() const { return mask_; }

  // Build the 1-byte-per-token vocabulary bitmask once at startup. Off keeps no mask (no allocation,
  // no hot-path work); call set_mode() before build_mask().
  void build_mask(const std::vector<std::string> &vocab_pieces) {
    if (mode_ == ScriptFilterMode::Off) {
      mask_.clear();
      return;
    }
    mask_.assign(vocab_pieces.size(), 0u);
    for (size_t i = 0; i < vocab_pieces.size(); ++i)
      mask_[i] = script_flags_for_utf8(vocab_pieces[i]);
  }

  float token_penalty(int token_id, bool unlocked) const {
    if (mode_ == ScriptFilterMode::Off || token_id < 0 || static_cast<size_t>(token_id) >= mask_.size())
      return 0.0f;
    return script_penalty_for_flags(mask_[static_cast<size_t>(token_id)], mode_, unlocked);
  }

  // Apply the filter in place to one vocab-sized logit row. Returns the adjusted token count.
  int adjust_logits(float *logits, int vocab_size, bool unlocked) const {
    if (mode_ == ScriptFilterMode::Off || logits == nullptr || vocab_size <= 0) return 0;
    if (mask_.size() != static_cast<size_t>(vocab_size)) return 0;
    int changed = 0;
    for (int tid = 0; tid < vocab_size; ++tid) {
      const float pen = script_penalty_for_flags(mask_[static_cast<size_t>(tid)], mode_, unlocked);
      if (pen != 0.0f) {
        logits[tid] = logits[tid] + pen;
        ++changed;
      }
    }
    return changed;
  }

 private:
  ScriptFilterMode mode_ = ScriptFilterMode::Off;
  std::vector<uint8_t> mask_;
};

// Free helper for a pre-built mask and a host logit row.
inline int script_filter_adjust_logits(float *logits, int vocab_size, const uint8_t *mask, ScriptFilterMode mode, bool unlocked) {
  if (mode == ScriptFilterMode::Off || logits == nullptr || mask == nullptr || vocab_size <= 0) return 0;
  int changed = 0;
  for (int tid = 0; tid < vocab_size; ++tid) {
    const float pen = script_penalty_for_flags(mask[static_cast<size_t>(tid)], mode, unlocked);
    if (pen != 0.0f) {
      logits[tid] = logits[tid] + pen;
      ++changed;
    }
  }
  return changed;
}

}  // namespace xenithium::text
