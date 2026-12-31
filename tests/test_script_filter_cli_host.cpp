// Host-only gate for --script-filter / XEN_SCRIPT_FILTER and the Sampler's opt-in ScriptGuard wiring.
// Pure CPU: exercises the real tools/server/options.cpp parser and core::Sampler on synthetic logits.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "../tools/server/options.hpp"
#include "xenithium/core/sampler.hpp"
#include "xenithium/serve/options.hpp"
#include "xenithium/text/script_guard.hpp"

using xenithium::core::Sampler;
using xenithium::core::SamplingParams;
using xenithium::text::ScriptFilter;
using xenithium::text::ScriptFilterMode;

namespace {
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
int parse_line(const std::vector<const char *> &args, xenithium::serve::Options &o) {
  std::vector<char *> argv;
  for (const char *a : args) argv.push_back(const_cast<char *>(a));
  return xenithium::server_cli::parse(static_cast<int>(argv.size()), argv.data(), o);
}
}  // namespace

int main() {
  unsetenv("XEN_SCRIPT_FILTER");
  // ---- CLI / env parsing ----
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && o.script_filter == "off",
           "default --script-filter is off");
  }
  for (const char *v : {"off", "auto", "ban-cjk"}) {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--script-filter", v}, o) == -1 && o.script_filter == v,
           std::string("--script-filter ") + v + " accepted");
  }
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--script-filter", "strict"}, o) == 2,
           "--script-filter strict refused (takes off|auto|ban-cjk)");
  }
  {
    setenv("XEN_SCRIPT_FILTER", "ban-cjk", 1);
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && o.script_filter == "ban-cjk",
           "XEN_SCRIPT_FILTER fallback accepted");
    xenithium::serve::Options o2;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--script-filter", "off"}, o2) == -1 && o2.script_filter == "off",
           "CLI --script-filter off wins over environment");
    unsetenv("XEN_SCRIPT_FILTER");
  }
  {
    setenv("XEN_SCRIPT_FILTER", "bogus", 1);
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == 2, "invalid XEN_SCRIPT_FILTER exits 2");
    unsetenv("XEN_SCRIPT_FILTER");
  }

  // ---- Sampler wiring (default off = unchanged; ban-cjk hard-bans CJK; auto soft-penalises / unlocks) ----
  const std::vector<std::string> vocab = {
      "\xE4\xB8\xAD\xE6\x96\x87",  // 中文
      "hello",
      "\xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82",  // Привет
      "world",
  };
  auto make_logits = [] { return std::vector<float>{5.0f, 4.0f, 3.0f, 2.0f}; };

  {  // off: no filter object -> same greedy pick, fast paths stay available
    SamplingParams sp;
    sp.temperature = 0.0f;
    Sampler s(sp, {});
    auto lg = make_logits();
    expect(s.sample(lg.data(), static_cast<int64_t>(lg.size()), nullptr, 0) == 0, "off: greedy pick 中文 unchanged");
    expect(sp.greedy() && s.gpu_sample_ok(), "off: greedy/GPU sampling paths unchanged");
    SamplingParams sp_cands;
    sp_cands.temperature = 0.7f;
    sp_cands.top_k = 20;
    Sampler s_cands(sp_cands, {});
    expect(s_cands.cands_ok(20), "off: candidate fast path available");
  }
  auto filter_of = [&](ScriptFilterMode mode) {
    auto sf = std::make_shared<ScriptFilter>();
    sf->set_mode(mode);
    sf->build_mask(vocab);
    return sf;
  };
  {  // ban-cjk: 中文 becomes -inf, greedy picks hello
    SamplingParams sp;
    sp.temperature = 0.0f;
    sp.script_filter = filter_of(ScriptFilterMode::BanCjk);
    Sampler s(sp, {});
    auto lg = make_logits();
    const int32_t pick = s.sample(lg.data(), static_cast<int64_t>(lg.size()), nullptr, 0);
    expect(pick == 1, "ban-cjk: CJK top logit banned, next token hello picked");
    expect(!sp.greedy() && !s.gpu_sample_ok(), "ban-cjk: request takes host path");
    SamplingParams sp_cands = sp;
    sp_cands.temperature = 0.7f;
    sp_cands.top_k = 20;
    Sampler s_cands(sp_cands, {});
    expect(!s_cands.cands_ok(20), "ban-cjk: candidate fast path disabled");
  }
  {  // auto locked: 中文 gets -10 -> hello wins; auto unlocked: 中文 stays on top
    SamplingParams sp;
    sp.temperature = 0.0f;
    sp.script_filter = filter_of(ScriptFilterMode::Auto);
    sp.script_unlocked = false;
    Sampler locked(sp, {});
    auto lg = make_logits();
    expect(locked.sample(lg.data(), static_cast<int64_t>(lg.size()), nullptr, 0) == 1,
           "auto locked: soft -10 drops 中文 below hello");
    sp.script_unlocked = true;
    Sampler unlocked(sp, {});
    auto lg2 = make_logits();
    expect(unlocked.sample(lg2.data(), static_cast<int64_t>(lg2.size()), nullptr, 0) == 0,
           "auto unlocked: 中文 stays top");
    expect(sp.greedy() && unlocked.gpu_sample_ok(), "auto unlocked: fast paths restored");
  }
  {  // ban-cjk soft-penalises Cyrillic but does not ban it (-inf only for CJK/Hangul)
    SamplingParams sp;
    sp.temperature = 0.0f;
    sp.script_filter = filter_of(ScriptFilterMode::BanCjk);
    Sampler s(sp, {});
    std::vector<float> lg = {0.0f, 1.0f, 2.0f, 0.0f};  // Cyrillic 2.0, hello 1.0
    expect(s.sample(lg.data(), static_cast<int64_t>(lg.size()), nullptr, 0) == 1,
           "ban-cjk: soft penalty drops Cyrillic 2.0-10 below hello 1.0");
  }

  std::printf("test_script_filter_cli_host: %d failure(s)\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
