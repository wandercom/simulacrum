"""Anthropic request kwargs and text extraction.

SdkRequestTest sends anthropic_kwargs() through the installed SDK's real
messages.create with a mocked HTTP transport, so an SDK that rejects a kwarg
fails here instead of on a live call. Run it under the version pinned in
fly_v8/requirements.txt.
"""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'fly_v8'))

from agents.anthropic_compat import (  # noqa: E402
    TruncatedResponseError, anthropic_kwargs, first_text,
)

try:
    import anthropic
    # SDK 1.x+ builds on httpx2 and rejects an httpx client; 0.x uses httpx.
    if int(anthropic.__version__.split('.')[0]) >= 1:
        import httpx2 as httpx
    else:
        import httpx
except ImportError:  # pragma: no cover - SDK not installed in this env
    anthropic = None

CLAUDE_5 = ('claude-opus-5', 'claude-sonnet-5', 'claude-haiku-5-5', 'claude-sonnet-5-5',
            'claude-opus-5-5', 'claude-fable-5-2')
MODELS = ('claude-sonnet-4-6', 'claude-haiku-4-5') + CLAUDE_5


def _resp(blocks, stop_reason='end_turn'):
    return SimpleNamespace(content=[SimpleNamespace(**b) for b in blocks],
                           stop_reason=stop_reason)


class AnthropicKwargsTest(unittest.TestCase):
    def test_never_sends_sampling_params(self):
        for model in MODELS:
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

    def test_blank_text_block_returns_empty_when_not_truncated(self):
        self.assertEqual(first_text(_resp([{'type': 'text', 'text': '   '}])), '')

    def test_blank_text_block_raises_when_truncated(self):
        resp = _resp([{'type': 'text', 'text': '   '}], stop_reason='max_tokens')
        with self.assertRaises(TruncatedResponseError):
            first_text(resp)


@unittest.skipIf(anthropic is None, 'anthropic SDK not installed')
class SdkRequestTest(unittest.TestCase):
    """anthropic_kwargs() through the installed SDK's messages.create."""

    def _send(self, model):
        sent = {}

        def handler(request):
            sent.update(json.loads(request.content))
            return httpx.Response(200, json={
                'id': 'msg_test', 'type': 'message', 'role': 'assistant', 'model': model,
                'content': [{'type': 'text', 'text': 'ok'}],
                'stop_reason': 'end_turn', 'stop_sequence': None,
                'usage': {'input_tokens': 1, 'output_tokens': 1},
            })

        client = anthropic.Anthropic(
            api_key='test', max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)))
        resp = client.messages.create(
            model=model, max_tokens=200,
            messages=[{'role': 'user', 'content': 'hi'}],
            **anthropic_kwargs(model),
        )
        self.assertEqual(first_text(resp), 'ok')
        return sent

    def test_every_model_is_accepted_and_serialized(self):
        for model in MODELS:
            with self.subTest(model=model, sdk=anthropic.__version__):
                body = self._send(model)
                for param in ('temperature', 'top_p', 'top_k'):
                    self.assertNotIn(param, body)
                for key, value in anthropic_kwargs(model).items():
                    self.assertEqual(body.get(key), value)


if __name__ == '__main__':
    unittest.main()
