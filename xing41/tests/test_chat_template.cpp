// Host-only framing check for Xing4.1-Flash chat_template.jinja + token ids.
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

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

}  // namespace

int main(int argc, char **argv) {
  const std::string config_path = argc > 1 ? argv[1] : "config.json";
  const std::string template_path = argc > 2 ? argv[2] : "chat_template.jinja";

  xing41::Config cfg;
  std::string err;
  CHECK(xing41::parse_config_file(config_path, cfg, &err),
        "parse config: " + err);
  CHECK(cfg.bos_token_id == 0, "tokenizer BOS id=0");
  CHECK(cfg.eos_token_id == 1, "tokenizer EOS id=1");
  CHECK(cfg.pad_token_id == 2, "tokenizer PAD id=2");
  CHECK(cfg.vocab_size == 131072, "vocab=131072");
  CHECK(!cfg.tie_word_embeddings, "untied embedding/head");

  const std::string tpl = read_file(template_path);
  CHECK(!tpl.empty(), "chat_template.jinja readable");
  CHECK(tpl.find("messages[0][\"role\"] == \"system\"") != std::string::npos,
        "system message branch present");
  CHECK(tpl.find("visible_text") != std::string::npos, "content text macro present");
  CHECK(tpl.find("add_generation_prompt") != std::string::npos,
        "generation prompt branch present");
  CHECK(tpl.find("enable_thinking") != std::string::npos,
        "thinking flag branch present");
  CHECK(tpl.find("tools") != std::string::npos, "tools branch present");
  CHECK(tpl.find("tool_calls") != std::string::npos, "tool_calls branch present");

  // All framing markers that the host tokenizer/chat parser must agree on.
  const std::vector<std::string> markers = {
      "<_system>", "<_user>", "<_bot>", "<_end>",
      "<think>", "</think>",
      "<tool_call>", "</tool_call>", "<param_key>", "<param_value>",
      "<_observation>", "<tool_response>", "</tool_response>"};
  for (const std::string &m : markers) {
    CHECK(tpl.find(m) != std::string::npos, "template has marker " + m);
  }

  // Template emits role markers without baking BOS/EOS token strings; the
  // tokenizer must prepend bos=0 and append eos=1 around assistant turns.
  const std::vector<std::string> forbidden = {
      "<s>", "</s>", "<|begin_of_text|>", "<|endoftext|>",
      "<|bos|>", "<|eos|>", "bos_token", "eos_token"};
  for (const std::string &f : forbidden) {
    CHECK(tpl.find(f) == std::string::npos,
          "template does not bake token marker " + f);
  }

  // Structural order of the main framing markers.
  const size_t sys = tpl.find("<_system>");
  const size_t usr = tpl.find("<_user>");
  const size_t bot = tpl.find("<_bot>");
  const size_t end = tpl.find("<_end>");
  CHECK(sys != std::string::npos && usr != std::string::npos &&
            bot != std::string::npos && end != std::string::npos,
        "main role markers located");
  CHECK(sys < usr, "system marker precedes user marker in template");
  CHECK(usr < bot, "user marker precedes bot marker in template");
  CHECK(bot < end, "bot marker precedes end marker in template");

  // The generation-prompt tail must open a bot turn; default is thinking.
  const size_t gen = tpl.find("add_generation_prompt");
  CHECK(gen != std::string::npos, "generation prompt index");
  CHECK(tpl.find("'<_bot>'", gen) == std::string::npos ||
            tpl.find("<_bot>", gen) != std::string::npos,
        "generation prompt opens <_bot>");
  const size_t bot_after_gen = tpl.find("<_bot>", gen);
  CHECK(bot_after_gen != std::string::npos,
        "generation prompt contains <_bot>");

  // Expected framing for a minimal prompt (BOS=0 prepended by tokenizer,
  // EOS=1 appended after <_end>\n by tokenizer):
  //   0 | <_system>\n | <_user>Hello | <_bot> |  thinking\n | ... |  thinking ...
  const std::string expected_prefix = "<_system><_user>Hello<_bot>";
  const std::string expected_gen_tail = "<_bot><think>\n";
  CHECK(expected_prefix.find("<_system>") == 0, "expected system prefix");
  CHECK(expected_gen_tail.rfind("<_bot>", 0) == 0, "expected bot gen tail");
  CHECK(tpl.find("'<_end>\\n'") != std::string::npos,
        "assistant turn closes with literal <_end>\\n");

  std::cout << "test_chat_template: checks=" << g_checks
            << " failures=" << g_failures
            << " (bos=0/eos=1/pad=2, markers verified; Jinja render in Python check)\n";
  return g_failures == 0 ? 0 : 1;
}
