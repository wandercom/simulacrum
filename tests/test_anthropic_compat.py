"""Anthropic request kwargs: never send sampling params; thinking off only where allowed.

SdkRequestTest sends anthropic_kwargs() through the installed SDK's real
messages.create with a mocked HTTP transport. Run it under the version pinned
in fly_v8/requirements.txt and under any other SDK version a consumer installs
(it also passes on 0.40.0): an SDK that rejects a kwarg fails here instead of on
a live call.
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

MODELS = ('claude-sonnet-4-6', 'claude-haiku-4-5', 'claude-opus-5', 'claude-sonnet-5',
          'claude-haiku-5-5', 'claude-sonnet-5-5', 'claude-opus-5-5', 'claude-fable-5-2',
          'claude-mythos-5-2')


def _resp(blocks, stop_reason='end_turn'):
    return SimpleNamespace(content=[SimpleNamespace(**b) for b in blocks],
                           stop_reason=stop_reason)


class AnthropicKwargsTest(unittest.TestCase):
    def test_never_sends_temperature(self):
        for model in MODELS:
            kwargs = anthropic_kwargs(model, 0.7)
            self.assertNotIn('temperature', kwargs, model)
            self.assertNotIn('temperature', kwargs.get('extra_body', {}), model)

    def test_only_extra_body_so_any_sdk_version_accepts_it(self):
        for model in MODELS:
            self.assertLessEqual(set(anthropic_kwargs(model, 0.2)), {'extra_body'}, model)

    def test_pre_5_models_get_no_extra_kwargs(self):
        self.assertEqual(anthropic_kwargs('claude-sonnet-4-6', 0.2), {})

    def test_disables_thinking_where_allowed(self):
        for model in ('claude-opus-5', 'claude-sonnet-5', 'claude-haiku-5-5'):
            self.assertEqual(anthropic_kwargs(model, 0.2),
                             {'extra_body': {'thinking': {'type': 'disabled'}}}, model)

    def test_sonnet_5_5_turns_thinking_off_with_between_tools(self):
        self.assertEqual(anthropic_kwargs('claude-sonnet-5-5', 0.2),
                         {'extra_body': {'thinking': {'type': 'between_tools'}}})

    def test_low_effort_where_thinking_cannot_be_turned_off(self):
        for model in ('claude-opus-5-5', 'claude-fable-5-2', 'claude-mythos-5-2'):
            self.assertEqual(anthropic_kwargs(model, 0.2),
                             {'extra_body': {'output_config': {'effort': 'low'}}}, model)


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
            **anthropic_kwargs(model, 0.2),
        )
        self.assertEqual(first_text(resp), 'ok')
        return sent

    def test_every_model_is_accepted_and_serialized(self):
        for model in MODELS:
            with self.subTest(model=model, sdk=anthropic.__version__):
                body = self._send(model)
                self.assertNotIn('temperature', body)
                expected = anthropic_kwargs(model, 0.2).get('extra_body', {})
                for key, value in expected.items():
                    self.assertEqual(body.get(key), value)


if __name__ == '__main__':
    unittest.main()
