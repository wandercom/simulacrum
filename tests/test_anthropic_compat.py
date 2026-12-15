"""Anthropic request kwargs and text extraction."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'fly_v8'))

from types import SimpleNamespace  # noqa: E402

from agents.anthropic_compat import (  # noqa: E402
    TruncatedResponseError, anthropic_kwargs, first_text,
)

CLAUDE_5 = ('claude-opus-5', 'claude-sonnet-5', 'claude-haiku-5-5', 'claude-sonnet-5-5',
            'claude-opus-5-5', 'claude-fable-5-2')


def _resp(blocks, stop_reason='end_turn'):
    return SimpleNamespace(content=[SimpleNamespace(**b) for b in blocks],
                           stop_reason=stop_reason)


class AnthropicKwargsTest(unittest.TestCase):
    def test_never_sends_sampling_params(self):
        for model in ('claude-sonnet-4-6', 'claude-haiku-4-5') + CLAUDE_5:
            kwargs = anthropic_kwargs(model)
            for param in ('temperature', 'top_p', 'top_k'):
                self.assertNotIn(param, kwargs, model)

    def test_pre_5_models_get_no_extra_kwargs(self):
        self.assertEqual(anthropic_kwargs('claude-sonnet-4-6'), {})

    def test_claude_5_uses_low_effort_adaptive_thinking(self):
        for model in CLAUDE_5:
            self.assertEqual(anthropic_kwargs(model),
                             {'thinking': {'type': 'adaptive'}, 'output_config': {'effort': 'low'}}, model)


class FirstTextTest(unittest.TestCase):
    def test_skips_leading_thinking_block(self):
        resp = _resp([{'type': 'thinking', 'thinking': ''},
                      {'type': 'text', 'text': ' hi '}])
        self.assertEqual(first_text(resp), 'hi')

    def test_raises_when_truncated_before_text(self):
        resp = _resp([{'type': 'thinking', 'thinking': ''}], stop_reason='max_tokens')
        with self.assertRaises(TruncatedResponseError):
            first_text(resp)

    def test_empty_string_when_no_text_and_not_truncated(self):
        self.assertEqual(first_text(_resp([], stop_reason='end_turn')), '')


if __name__ == '__main__':
    unittest.main()
