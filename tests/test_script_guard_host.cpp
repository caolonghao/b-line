// Host unit test for the opt-in --script-filter foreign-script logit filter (ScriptGuard clean port).
// Pure CPU, no SYCL: builds with `g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iinclude tests/test_script_guard_host.cpp`.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "xenithium/text/script_guard.hpp"

using xenithium::text::ScriptFilter;
using xenithium::text::ScriptFilterMode;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool ok, const char *what) {
  if (ok) {
    ++g_pass;
  } else {
    ++g_fail;
    std::printf("FAIL: %s\n", what);
  }
}

}  // namespace

int main() {
  // ---- mode parser / names ----
  {
    ScriptFilterMode m = ScriptFilterMode::BanCjk;
    check(xenithium::text::parse_script_filter_mode("off", m) && m == ScriptFilterMode::Off, "parse off");
    check(xenithium::text::parse_script_filter_mode("AUTO", m) && m == ScriptFilterMode::Auto, "parse AUTO");
    check(xenithium::text::parse_script_filter_mode("ban-cjk", m) && m == ScriptFilterMode::BanCjk, "parse ban-cjk");
    check(!xenithium::text::parse_script_filter_mode("strict", m), "unknown mode refused");
    check(!xenithium::text::parse_script_filter_mode("", m), "empty mode refused");
    check(std::strcmp(xenithium::text::script_filter_mode_name(ScriptFilterMode::Off), "off") == 0, "name off");
    check(std::strcmp(xenithium::text::script_filter_mode_name(ScriptFilterMode::Auto), "auto") == 0, "name auto");
    check(std::strcmp(xenithium::text::script_filter_mode_name(ScriptFilterMode::BanCjk), "ban-cjk") == 0, "name ban-cjk");
  }

  std::vector<std::string> vocab = {
      "Hello", " world", " ", "\n", "translate", "to", "Chinese", "English",
      "\xE4\xB8\xAD\xE6\x96\x87",               // 中文
      "\xE4\xBD\xA0\xE5\xA5\xBD",               // 你好
      "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E",   // 日本語
      "\xED\x95\x9C\xEA\xB5\xAD\xEC\x96\xB4",   // 한국어
      "\xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82",  // Привет
      "\xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7",          // مرحبا
      "caf\xC3\xA9",                            // café
      "r\xC3\xA9sum\xC3\xA9",                   // résumé
      "na\xC3\xAFve",                           // naïve
      "\xF0\x9F\x98\x80",                       // emoji
      "```", "123",
  };

  // ---- default Off: zero mask allocation, zero logit work ----
  {
    ScriptFilter sf;
    sf.build_mask(vocab);
    check(sf.mode() == ScriptFilterMode::Off && sf.mask_size() == 0 && !sf.active(),
          "default off allocates no mask and is inactive");
    std::vector<float> logits(vocab.size(), 2.0f);
    check(sf.adjust_logits(logits.data(), static_cast<int>(vocab.size()), false) == 0, "off changes 0 tokens");
    check(logits[8] == 2.0f, "off leaves 中文 untouched");
  }

  // ---- mask build (one byte per token) ----
  {
    ScriptFilter sf;
    sf.set_mode(ScriptFilterMode::Auto);
    sf.build_mask(vocab);
    check(sf.active(), "auto with built mask is active");
    check(sf.mask_size() == vocab.size(), "mask is exactly 1 byte per token");
    for (uint8_t b : sf.mask()) check(b <= 3u, "mask values fit in 1 byte");
    check(sf.mask()[0] == 0u, "Hello not flagged");
    check(sf.mask()[7] == 0u, "English not flagged");
    check(sf.mask()[14] == 0u, "café Latin not flagged");
    check(sf.mask()[17] == 0u, "emoji not flagged");
    check((sf.mask()[8] & xenithium::text::kScriptFlagForeign) != 0u, "中文 flagged foreign");
    check((sf.mask()[8] & xenithium::text::kScriptFlagCjkHangul) != 0u, "中文 flagged CJK");
    check((sf.mask()[11] & xenithium::text::kScriptFlagCjkHangul) != 0u, "한국어 flagged Hangul");
    check((sf.mask()[12] & xenithium::text::kScriptFlagForeign) != 0u, "Привет flagged foreign");
    check((sf.mask()[12] & xenithium::text::kScriptFlagCjkHangul) == 0u, "Cyrillic not CJK");
  }

  // ---- Auto: soft -10.0 unless the prompt unlocks translation / names a foreign language ----
  {
    ScriptFilter sf;
    sf.set_mode(ScriptFilterMode::Auto);
    sf.build_mask(vocab);
    std::vector<float> logits(vocab.size(), 2.0f);
    const int changed = sf.adjust_logits(logits.data(), static_cast<int>(vocab.size()), false);
    check(changed > 0, "auto changes flagged tokens");
    check(std::fabs(logits[8] - (2.0f - 10.0f)) < 1e-5f, "auto soft -10.0 on 中文");
    check(std::fabs(logits[12] - (2.0f - 10.0f)) < 1e-5f, "auto soft -10.0 on Cyrillic");
    check(logits[0] == 2.0f && logits[14] == 2.0f, "auto leaves Latin untouched");
    check(sf.token_penalty(8, false) == -10.0f, "token_penalty auto locked");
    check(sf.token_penalty(8, true) == 0.0f, "token_penalty auto unlocked");

    check(!xenithium::text::script_prompt_unlocks_auto("Write a short story about a cat."),
          "English prompt stays locked");
    check(xenithium::text::script_prompt_unlocks_auto("Please translate this sentence to Chinese."),
          "translate to Chinese unlocks auto");
    check(xenithium::text::script_prompt_unlocks_auto("\xE8\xAF\xB7\xE7\xBF\xBB\xE8\xAF\x91\xE6\x88\x90\xE8\x8B\xB1\xE6\x96\x87"),
          "Chinese prompt unlocks auto");
    std::fill(logits.begin(), logits.end(), 2.0f);
    check(sf.adjust_logits(logits.data(), static_cast<int>(vocab.size()), true) == 0,
          "auto unlocked changes 0 tokens");
    check(logits[8] == 2.0f, "auto unlocked leaves 中文 untouched");
  }

  // ---- ban-cjk: hard -inf on CJK+Hangul even unlocked; soft -10.0 on other foreign scripts ----
  {
    ScriptFilter sf;
    sf.set_mode(ScriptFilterMode::BanCjk);
    sf.build_mask(vocab);
    std::vector<float> logits(vocab.size(), 2.0f);
    sf.adjust_logits(logits.data(), static_cast<int>(vocab.size()), true);
    check(std::isinf(logits[8]) && logits[8] < 0.0f, "ban-cjk bans 中文");
    check(std::isinf(logits[9]) && logits[9] < 0.0f, "ban-cjk bans 你好");
    check(std::isinf(logits[10]) && logits[10] < 0.0f, "ban-cjk bans 日本語");
    check(std::isinf(logits[11]) && logits[11] < 0.0f, "ban-cjk bans 한국어");
    check(std::fabs(logits[12] - (2.0f - 10.0f)) < 1e-5f, "ban-cjk soft -10.0 on Cyrillic");
    check(logits[0] == 2.0f && logits[14] == 2.0f, "ban-cjk leaves Latin untouched");

    std::vector<float> logits2(vocab.size(), 2.0f);
    const int n = xenithium::text::script_filter_adjust_logits(
        logits2.data(), static_cast<int>(vocab.size()), sf.mask().data(), ScriptFilterMode::BanCjk, true);
    check(n > 0 && std::isinf(logits2[8]) && logits2[8] < 0.0f, "free helper bans 中文");
  }

  std::printf("test_script_guard_host: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
