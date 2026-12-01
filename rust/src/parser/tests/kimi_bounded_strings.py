# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check Rust-built Kimi call grammars with the engine's XGrammar version."""

import json
import sys

import xgrammar as xgr

BEGIN = '<|open|>call tool="get_weather" index="1"<|sep|>'
ARG_BEGIN = '<|open|>argument key="value" type="string"<|sep|>'
ARG_END = "<|close|>argument<|sep|>"
END = "<|close|>call<|sep|>"
vocab = [chr(i) for i in range(32, 127)] + [
    "\n",
    "é",
    "🙂",
    "日本",
    BEGIN,
    ARG_BEGIN,
    ARG_END,
    END,
    "<eos>",
]
eos = len(vocab) - 1
compiler = xgr.GrammarCompiler(
    xgr.TokenizerInfo(vocab, vocab_type=xgr.VocabType.RAW, stop_token_ids=[eos]),
    max_threads=1,
)
checks = 0
for case in json.load(sys.stdin):
    compiled = compiler.compile_structural_tag(
        json.dumps({"type": "structural_tag", "format": case["format"]})
    )
    for value, expected in case["values"]:
        matcher = xgr.GrammarMatcher(compiled, max_rollback_tokens=4)
        text = BEGIN + ARG_BEGIN + value + ARG_END + END
        accepted = matcher.accept_string(text) and matcher.accept_token(eos)
        assert accepted == expected, (case["name"], repr(value), accepted, expected)
        checks += 1
    # No closure may be consumed as part of a short value to reach minLength.
    if case["name"] == "five":
        matcher = xgr.GrammarMatcher(compiled, max_rollback_tokens=4)
        assert matcher.accept_string(BEGIN + ARG_BEGIN + "5")
        mask = xgr.allocate_token_bitmask(1, len(vocab))
        matcher.fill_next_token_bitmask(mask)
        arg_end_id = vocab.index(ARG_END)
        assert not (int(mask[0, arg_end_id // 32]) >> (arg_end_id % 32)) & 1
        assert not matcher.accept_token(arg_end_id)
        # Speculative decoding rollback must restore the exact same mask.
        before = mask.clone()
        assert matcher.accept_token(vocab.index("a"))
        matcher.rollback(1)
        matcher.fill_next_token_bitmask(mask)
        assert before.equal(mask)
    # The same compiled call may recur without retaining prior string parses.
    matcher = xgr.GrammarMatcher(compiled, max_rollback_tokens=4)
    valid = next(value for value, ok in case["values"] if ok)
    text = BEGIN + ARG_BEGIN + valid + ARG_END + END
    assert matcher.accept_string(text)
    states = matcher._debug_print_internal_state().count("ParserState(")
    for _ in range(100):
        assert matcher.accept_string(text)
    assert matcher._debug_print_internal_state().count("ParserState(") == states
print(
    f"Kimi bounded strings: {checks} acceptance checks, closure masks, rollback and repeated calls passed"
)
