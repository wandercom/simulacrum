"""Both classifiers reject truncated or tagless replies: one bounded retry, then an error.

Runs Dispatcher._classify (phase) and SpecialistAgent._classify (mode) through
the installed SDK's real messages.create with a mocked HTTP transport that
returns a scripted sequence of replies.
"""
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'fly_v8'))

try:
    import anthropic
    # SDK 1.x+ builds on httpx2 and rejects an httpx client; 0.x uses httpx.
    if int(anthropic.__version__.split('.')[0]) >= 1:
        import httpx2 as httpx
    else:
        import httpx
except ImportError:  # pragma: no cover - SDK not installed in this env
    anthropic = None

if anthropic is not None:
    from agents.anthropic_compat import (  # noqa: E402
        CLASSIFIER_MAX_TOKENS, CLASSIFIER_RETRY_MAX_TOKENS, ClassifierError,
    )


def _reply(text, stop_reason='end_turn'):
    content = [{'type': 'text', 'text': text}] if text is not None else []
    return {'text_content': content, 'stop_reason': stop_reason}


@unittest.skipIf(anthropic is None, 'anthropic SDK not installed')
class ClassifierRecoveryTest(unittest.TestCase):
    # (name, tag, valid label, other valid label)
    CASES = [('phase', 'PHASE', 'GENERALIST', 'SPECIALIST'),
             ('mode', 'MODE', 'A', 'DEFAULT')]

    def setUp(self):
        self.env = patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test-key'}, clear=True)
        self.env.start()
        from agents.dispatcher import Dispatcher
        self.dispatcher = Dispatcher()

    def tearDown(self):
        self.env.stop()

    def _client(self, replies):
        """SDK client whose transport returns `replies` in order and records requests."""
        self.sent = []
        queue = list(replies)

        def handler(request):
            body = json.loads(request.content)
            self.sent.append(body)
            reply = queue.pop(0)
            return httpx.Response(200, json={
                'id': 'msg_test', 'type': 'message', 'role': 'assistant',
                'model': body['model'], 'content': reply['text_content'],
                'stop_reason': reply['stop_reason'], 'stop_sequence': None,
                'usage': {'input_tokens': 1, 'output_tokens': 1},
            })

        return anthropic.Anthropic(
            api_key='test-key', max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)))

    def _classify(self, name, replies):
        client = self._client(replies)
        if name == 'phase':
            self.dispatcher._classifier = client
            return self.dispatcher._classify('Every team needs a strong manager.')
        self.dispatcher._specialist.client = client
        return self.dispatcher._specialist._classify('Every team needs a strong manager.')

    def test_valid_reply_needs_one_call(self):
        for name, tag, label, _ in self.CASES:
            with self.subTest(classifier=name):
                got = self._classify(name, [_reply(f'{tag}: {label}\nREASON: fits.')])
                self.assertEqual(got, (label, 'fits.'))
                self.assertEqual([b['max_tokens'] for b in self.sent], [CLASSIFIER_MAX_TOKENS])

    def test_partial_text_at_max_tokens_is_retried_with_larger_budget(self):
        for name, tag, label, _ in self.CASES:
            with self.subTest(classifier=name):
                got = self._classify(name, [
                    _reply(f'Thinking about whether this {tag.lower()} applies, the setup',
                           stop_reason='max_tokens'),
                    _reply(f'{tag}: {label}\nREASON: fits.'),
                ])
                self.assertEqual(got, (label, 'fits.'))
                self.assertEqual([b['max_tokens'] for b in self.sent],
                                 [CLASSIFIER_MAX_TOKENS, CLASSIFIER_RETRY_MAX_TOKENS])

    def test_truncated_reply_with_a_label_is_not_trusted(self):
        for name, tag, label, other in self.CASES:
            with self.subTest(classifier=name):
                got = self._classify(name, [
                    _reply(f'{tag}: {label}\nREASON: because the', stop_reason='max_tokens'),
                    _reply(f'{tag}: {other}\nREASON: on reflection.'),
                ])
                self.assertEqual(got, (other, 'on reflection.'))
                self.assertEqual(len(self.sent), 2)

    def test_partial_text_twice_raises_instead_of_defaulting(self):
        for name, tag, _, _ in self.CASES:
            with self.subTest(classifier=name):
                with self.assertRaisesRegex(ClassifierError, f'{name} classifier.*max_tokens'):
                    self._classify(name, [
                        _reply('The setup stakes out a', stop_reason='max_tokens'),
                        _reply('The setup stakes out a definition and', stop_reason='max_tokens'),
                    ])
                self.assertEqual(len(self.sent), 2)

    def test_complete_reply_without_a_tag_twice_raises(self):
        for name, tag, _, _ in self.CASES:
            with self.subTest(classifier=name):
                with self.assertRaisesRegex(ClassifierError, f'{name} classifier'):
                    self._classify(name, [_reply('I think it is a specialist question.'),
                                          _reply(f'{tag}: MAYBE\nREASON: unclear.')])

    def test_textless_truncation_is_retried(self):
        for name, tag, label, _ in self.CASES:
            with self.subTest(classifier=name):
                got = self._classify(name, [_reply(None, stop_reason='max_tokens'),
                                            _reply(f'{tag}: {label}\nREASON: fits.')])
                self.assertEqual(got[0], label)

    def test_label_must_be_a_whole_word(self):
        # "MODE: ADVERSARIAL" must not be read as Mode A.
        with self.assertRaises(ClassifierError):
            self._classify('mode', [_reply('MODE: ADVERSARIAL\nREASON: x'),
                                    _reply('MODE: ADVERSARIAL\nREASON: x')])


if __name__ == '__main__':
    unittest.main()
