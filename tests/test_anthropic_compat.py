"""Anthropic request kwargs: never send sampling params; thinking off only where allowed."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'fly_v8'))

from types import SimpleNamespace  # noqa: E402

from agents.anthropic_compat import (  # noqa: E402
    TruncatedResponseError, anthropic_kwargs, first_text,
)


def _resp(blocks, stop_reason='end_turn'):
    return SimpleNamespace(content=[SimpleNamespace(**b) for b in blocks],
                           stop_reason=stop_reason)


class AnthropicKwargsTest(unittest.TestCase):
    def test_never_sends_temperature(self):
        for model in ('claude-sonnet-4-6', 'claude-haiku-4-5', 'claude-opus-5',
                      'claude-opus-5-5', 'claude-fable-5-2'):
            self.assertNotIn('temperature', anthropic_kwargs(model, 0.7), model)

    def test_pre_5_models_get_no_extra_kwargs(self):
        self.assertEqual(anthropic_kwargs('claude-sonnet-4-6', 0.2), {})

    def test_disables_thinking_where_allowed(self):
        for model in ('claude-opus-5', 'claude-sonnet-5', 'claude-haiku-5-5'):
            self.assertEqual(anthropic_kwargs(model, 0.2),
                             {'thinking': {'type': 'disabled'}}, model)

    def test_sonnet_5_5_turns_thinking_off_with_between_tools(self):
        self.assertEqual(anthropic_kwargs('claude-sonnet-5-5', 0.2),
                         {'thinking': {'type': 'between_tools'}})

    def test_low_effort_where_thinking_cannot_be_turned_off(self):
        for model in ('claude-opus-5-5', 'claude-fable-5-2', 'claude-mythos-5-2'):
            self.assertEqual(anthropic_kwargs(model, 0.2),
                             {'output_config': {'effort': 'low'}}, model)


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
