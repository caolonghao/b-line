#!/usr/bin/env python3
"""Host-only Jinja2 framing check for Xing4.1-Flash chat_template.jinja."""
import json
import pathlib
import sys

try:
    import jinja2
except Exception as exc:  # pragma: no cover
    print(f"FAIL: jinja2 unavailable: {exc}")
    sys.exit(1)


def main() -> int:
    root = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(".")
    config_path = root / "config.json"
    template_path = root / "chat_template.jinja"
    cfg = json.loads(config_path.read_text())
    tpl_text = template_path.read_text()
    checks = 0
    failures = 0

    def check(cond, msg):
        nonlocal checks, failures
        checks += 1
        if not cond:
            failures += 1
            print(f"FAIL: {msg}")

    check(cfg.get("bos_token_id") == 0, "config bos_token_id == 0")
    check(cfg.get("eos_token_id") == 1, "config eos_token_id == 1")
    check(cfg.get("pad_token_id") == 2, "config pad_token_id == 2")
    check(cfg.get("vocab_size") == 131072, "config vocab_size == 131072")
    check(cfg.get("tie_word_embeddings") is False, "untied embeddings/head")
    check(cfg.get("model_type") == "xing4_1_flash", "model_type xing4_1_flash")
    check(cfg.get("architectures") == ["Xing4_1FlashForCausalLM"], "architecture")
    check(len(cfg.get("indexer_types", [])) == 45, "45 indexer_types entries")
    check(cfg["indexer_types"].count("full") == 12, "12 full index layers")
    check(cfg["indexer_types"].count("shared") == 33, "33 shared index layers")

    open_think = chr(0x3c) + "think" + chr(0x3e)
    close_think = chr(0x3c) + "/think" + chr(0x3e)

    env = jinja2.Environment(trim_blocks=False, lstrip_blocks=False)
    template = env.from_string(tpl_text)

    # 1) Minimal user prompt, default thinking + generation prompt.
    out = template.render(messages=[{"role": "user", "content": "Hello"}],
                          add_generation_prompt=True)
    check(out.startswith("<_system>"), "minimal render starts with <_system>")
    check(out == "<_system>\n<_user>Hello<_bot>" + open_think + "\n",
          f"minimal render exact framing, got {out!r}")

    # 2) System + user prompt with thinking disabled.
    out = template.render(
        messages=[{"role": "system", "content": "SYS"},
                  {"role": "user", "content": "Hi"}],
        add_generation_prompt=True, enable_thinking=False)
    check(out == "<_system>SYS\n<_user>Hi<_bot>" + close_think,
          f"system + thinking-off exact framing, got {out!r}")

    # 3) Multi-turn assistant framing: <_bot>, think block, content, <_end>\\n.
    out = template.render(
        messages=[{"role": "user", "content": "Q"},
                  {"role": "assistant", "content": "A"}],
        add_generation_prompt=True)
    check(out.startswith("<_system>\n<_user>Q<_bot>"),
          "multi-turn starts with system/newline/user/bot")
    check("A<_end>\n" in out, "assistant content closes with <_end> plus newline")
    check(out.endswith("<_bot>" + open_think + "\n"), "multi-turn ends open bot turn")
    check((open_think + "\n") in out and close_think in out,
          "think block markers present")

    # 4) Assistant reasoning_content / thinking split.
    out = template.render(
        messages=[{"role": "user", "content": "Q"},
                  {"role": "assistant", "content": "Answer",
                   "reasoning_content": "Reason"}],
        add_generation_prompt=False)
    check("Reason" in out and "Answer" in out, "reasoning_content kept in render")
    check("<_end>\n" in out, "assistant turn end line")

    # 5) Tool-call framing markers.
    out = template.render(
        messages=[
            {"role": "user", "content": "call it"},
            {"role": "assistant", "content": "",
             "tool_calls": [{"function": {"name": "fn",
                                          "arguments": {"k": "v"}}}]},
        ],
        add_generation_prompt=False)
    check("<tool_call>fn<param_key>k</param_key><param_value>v</param_value></tool_call>" in out,
          "tool call wrapper + parameters rendered")
    check("<_end>\n" in out, "tool-call assistant turn ends with <_end>")

    # 6) Template must not bake BOS/EOS token strings; tokenizer owns 0/1.
    for marker in ("<s>", "</s>", "<|begin_of_text|>", "<|endoftext|>"):
        check(marker not in tpl_text, f"template does not bake {marker}")

    print(f"check_chat_template.py: checks={checks} failures={failures} "
          f"(jinja2={jinja2.__version__}; bos=0/eos=1/pad=2 verified)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
