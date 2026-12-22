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
    from agents.tokenconfig import SPECIALIST_DEFAULT as REPLY_MAX_TOKENS  # noqa: E402
    from agents.anthropic_compat import (  # noqa: E402
        CLASSIFIER_MAX_TOKENS, CLASSIFIER_RETRY_MAX_TOKENS, ClassifierError,
    )


def _reply(text, stop_reason='end_turn'):
    content = [{'type': 'text', 'text': text}] if text is not None else []
    return {'text_content': content, 'stop_reason': stop_reason}


def _blocks(*texts, stop_reason='end_turn'):
    """A completed reply made of several text blocks."""
    return {'text_content': [{'type': 'text', 'text': t} for t in texts], 'stop_reason': stop_reason}


class MockClientMixin:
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


@unittest.skipIf(anthropic is None, 'anthropic SDK not installed')
class ClassifierRecoveryTest(MockClientMixin, unittest.TestCase):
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

    def test_conflicting_labels_are_retried_then_valid_reply_wins(self):
        for name, tag, label, other in self.CASES:
            with self.subTest(classifier=name):
                got = self._classify(name, [
                    _reply(f'{tag}: {label}\nREASON: fits.\n{tag}: {other}'),
                    _reply(f'{tag}: {other}\nREASON: on reflection.'),
                ])
                self.assertEqual(got, (other, 'on reflection.'))
                self.assertEqual([b['max_tokens'] for b in self.sent],
                                 [CLASSIFIER_MAX_TOKENS, CLASSIFIER_RETRY_MAX_TOKENS])

    def test_conflicting_labels_twice_raise(self):
        for name, tag, label, other in self.CASES:
            with self.subTest(classifier=name):
                with self.assertRaisesRegex(ClassifierError, f'{name} classifier.*conflicting labels'):
                    self._classify(name, [
                        _reply(f'{tag}: {label}\nREASON: x\n{tag}: {other}'),
                        _reply(f'{tag}: {other}\nREASON: x\n{tag}: {label}'),
                    ])
                self.assertEqual(len(self.sent), 2)

    def test_label_mentioned_in_reason_is_not_a_conflict(self):
        # Only decision lines decide. A REASON that names the rejected label explains the decision.
        for name, tag, label, other in self.CASES:
            with self.subTest(classifier=name):
                got = self._classify(name, [_reply(f'{tag}: {label}\nREASON: close to {tag}: {other}, but no.')])
                self.assertEqual(got, (label, f'close to {tag}: {other}, but no.'))
                self.assertEqual(len(self.sent), 1)

    def test_crlf_reply_is_parsed_like_lf(self):
        for name, tag, label, other in self.CASES:
            with self.subTest(classifier=name):
                got = self._classify(name, [_reply(f'{tag}: {label}\r\nREASON: fits.\r\n')])
                self.assertEqual(got, (label, 'fits.'))
                self.assertEqual(len(self.sent), 1)
                got = self._classify(name, [_blocks(f'Considering.\r\n', f'\r\n{tag}: {label}\r\nREASON: fits.')])
                self.assertEqual(got, (label, 'fits.'))

    def test_crlf_does_not_hide_conflicts_or_malformed_lines(self):
        for name, tag, label, other in self.CASES:
            with self.subTest(classifier=name):
                with self.assertRaisesRegex(ClassifierError, 'conflicting labels'):
                    self._classify(name, [_reply(f'{tag}: {label}\r\n{tag}: {other}\r\n')] * 2)
                with self.assertRaisesRegex(ClassifierError, f'malformed {tag} line'):
                    self._classify(name, [_reply(f'{tag}: {label} | {other}\r\nREASON: x')] * 2)

    def test_errors_never_include_reply_text(self):
        secret = 'customer-email-jane@example.com'
        bad_replies = {
            'malformed line': f'MODE: A {secret}\nREASON: {secret}',
            'no decision line': f'User said {secret}. This does not match MODE: A.',
            'conflicting lines': f'MODE: A\nREASON: {secret}\nMODE: DEFAULT',
        }
        for kind, text in bad_replies.items():
            with self.subTest(kind=kind):
                with self.assertRaises(ClassifierError) as ctx:
                    self._classify('mode', [_reply(text), _reply(text)])
                self.assertNotIn(secret, str(ctx.exception))
                self.assertNotIn('jane', str(ctx.exception))
        with self.assertRaises(ClassifierError) as ctx:
            self._classify('mode', [_reply(f'MODE: A {secret}', stop_reason='refusal')] * 2)
        self.assertNotIn(secret, str(ctx.exception))

    def test_same_label_repeated_is_one_decision(self):
        for name, tag, label, _ in self.CASES:
            with self.subTest(classifier=name):
                got = self._classify(name, [_reply(f'{tag}: {label}\nREASON: fits.\n{tag}: {label}')])
                self.assertEqual(got[0], label)
                self.assertEqual(len(self.sent), 1)

    def test_conflict_split_across_blocks_is_retried_then_valid_reply_wins(self):
        for name, tag, label, other in self.CASES:
            with self.subTest(classifier=name):
                got = self._classify(name, [
                    _blocks(f'{tag}: {label}\nREASON: fits.', f'{tag}: {other}'),
                    _reply(f'{tag}: {other}\nREASON: on reflection.'),
                ])
                self.assertEqual(got, (other, 'on reflection.'))
                self.assertEqual([b['max_tokens'] for b in self.sent],
                                 [CLASSIFIER_MAX_TOKENS, CLASSIFIER_RETRY_MAX_TOKENS])

    def test_conflict_split_across_blocks_twice_raises(self):
        for name, tag, label, other in self.CASES:
            with self.subTest(classifier=name):
                with self.assertRaisesRegex(ClassifierError, f'{name} classifier.*conflicting labels'):
                    self._classify(name, [
                        _blocks(f'{tag}: {label}\nREASON: fits.', f'{tag}: {other}'),
                        _blocks(f'{tag}: {other}\nREASON: x', f'REASON: y', f'{tag}: {label}'),
                    ])
                self.assertEqual(len(self.sent), 2)

    def test_split_conflict_then_split_valid_reply_is_accepted(self):
        # A retry whose blocks agree is one decision, even split across blocks.
        for name, tag, label, other in self.CASES:
            with self.subTest(classifier=name):
                got = self._classify(name, [
                    _blocks(f'{tag}: {label}', f'{tag}: {other}'),
                    _blocks(f'{tag}: {other}', f'REASON: on reflection.', f'{tag}: {other}'),
                ])
                self.assertEqual(got, (other, 'on reflection.'))
                self.assertEqual(len(self.sent), 2)

    # --- what counts as a decision, and what counts as a normal finish ---

    def _retry_then_valid(self, name, tag, bad, other):
        got = self._classify(name, [bad, _reply(f'{tag}: {other}\nREASON: on reflection.')])
        self.assertEqual(got, (other, 'on reflection.'))
        self.assertEqual([b['max_tokens'] for b in self.sent],
                         [CLASSIFIER_MAX_TOKENS, CLASSIFIER_RETRY_MAX_TOKENS])

    def test_echoed_format_line_is_retried_then_raises(self):
        for name, tag, label, other in self.CASES:
            with self.subTest(classifier=name):
                bad = _reply(f'{tag}: {label} | {other}\nREASON: unsure.')
                self._retry_then_valid(name, tag, bad, other)
                with self.assertRaisesRegex(ClassifierError, f'{name} classifier.*malformed {tag} line'):
                    self._classify(name, [bad, _reply(f'{tag}: {other} or {label}\nREASON: x')])

    def test_negated_mention_without_a_decision_line_is_retried_then_raises(self):
        for name, tag, label, other in self.CASES:
            with self.subTest(classifier=name):
                bad = _reply(f'This does not match {tag}: {label}, since nothing invites debate.')
                self._retry_then_valid(name, tag, bad, other)
                with self.assertRaisesRegex(ClassifierError, f'{name} classifier.*no {tag} line'):
                    self._classify(name, [bad, bad])

    def test_label_mid_line_is_not_a_decision(self):
        for name, tag, label, other in self.CASES:
            with self.subTest(classifier=name):
                bad = _reply(f'REASON: close call. {tag}: {label}')
                self._retry_then_valid(name, tag, bad, other)
                with self.assertRaisesRegex(ClassifierError, f'no {tag} line'):
                    self._classify(name, [bad, bad])

    def test_tag_inside_another_word_is_not_a_decision(self):
        for name, tag, label, other in self.CASES:
            with self.subTest(classifier=name):
                bad = _reply(f'SUB{tag}: {label}\nREASON: x')
                self._retry_then_valid(name, tag, bad, other)
                with self.assertRaises(ClassifierError):
                    self._classify(name, [bad, bad])

    def test_mention_of_the_same_label_is_fine(self):
        for name, tag, label, _ in self.CASES:
            with self.subTest(classifier=name):
                got = self._classify(name, [_reply(f'{tag}: {label}\nREASON: clearly {tag}: {label}.')])
                self.assertEqual(got[0], label)
                self.assertEqual(len(self.sent), 1)

    def test_whitespace_around_a_decision_line_is_fine(self):
        for name, tag, label, _ in self.CASES:
            with self.subTest(classifier=name):
                got = self._classify(name, [_reply(f'  {tag}:   {label}  \nREASON: fits.')])
                self.assertEqual(got, (label, 'fits.'))

    def test_only_a_normal_finish_counts(self):
        # A valid label is never used unless stop_reason is end_turn.
        expected = {'refusal': 'refused',
                    'max_tokens': 'truncated at max_tokens',
                    'pause_turn': "unexpected stop_reason 'pause_turn'",
                    'stop_sequence': "unexpected stop_reason 'stop_sequence'",
                    None: 'unexpected stop_reason None'}
        for stop, message in expected.items():
            for name, tag, label, other in self.CASES:
                with self.subTest(classifier=name, stop_reason=stop):
                    bad = _reply(f'{tag}: {label}\nREASON: x', stop_reason=stop)
                    self._retry_then_valid(name, tag, bad, other)
                    with self.assertRaisesRegex(ClassifierError, f'{name} classifier.*{message}'):
                        self._classify(name, [bad, bad])

    def test_context_window_exceeded_raises_without_retrying(self):
        # Same prompt, bigger output budget frees no context: fail on the first call.
        for name, tag, label, other in self.CASES:
            with self.subTest(classifier=name):
                bad = _reply(f'{tag}: {label}\nREASON: x', stop_reason='model_context_window_exceeded')
                with self.assertRaisesRegex(ClassifierError,
                                            f'{name} classifier.*in 1 attempts.*context window exceeded'):
                    self._classify(name, [bad, _reply(f'{tag}: {other}\nREASON: would route.')])
                self.assertEqual([b['max_tokens'] for b in self.sent], [CLASSIFIER_MAX_TOKENS])

    def test_retryable_failure_then_context_window_exceeded_raises(self):
        for name, tag, label, other in self.CASES:
            with self.subTest(classifier=name):
                with self.assertRaisesRegex(ClassifierError, 'in 2 attempts.*no .* line.*context window exceeded'):
                    self._classify(name, [_reply('No decision here.'),
                                          _reply(f'{tag}: {other}', stop_reason='model_context_window_exceeded')])
                self.assertEqual(len(self.sent), 2)

    def test_label_only_in_a_later_block_is_found(self):
        for name, tag, label, _ in self.CASES:
            with self.subTest(classifier=name):
                got = self._classify(name, [_blocks('Considering the setup.', f'{tag}: {label}\nREASON: fits.')])
                self.assertEqual(got, (label, 'fits.'))
                self.assertEqual(len(self.sent), 1)


@unittest.skipIf(anthropic is None, 'anthropic SDK not installed')
class EntryPointTest(MockClientMixin, unittest.TestCase):
    """Conflicting labels through the public entry points: Dispatcher.utterance
    (with a generalist configured, so the phase classifier runs) and
    SpecialistAgent.utterance (mode classifier, then the reply)."""

    DIALOG = [('Interlocutor', 'I define done as merged to main. Prove me wrong.')]

    def setUp(self):
        self.env = patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test-key',
                                           'GENERALIST_MODEL': 'test-generalist',
                                           'OPENAI_API_KEY': 'test-openai-key'}, clear=True)
        self.env.start()
        from agents.dispatcher import Dispatcher
        self.dispatcher = Dispatcher()
        self.assertIsNotNone(self.dispatcher._generalist)
        # Never reach OpenAI from a test: record any routing to the generalist instead.
        self.generalist_calls = []
        # Dispatch calls reply(); stub it (not utterance) so a routing regression is recorded
        # here instead of reaching OpenAI.
        self.dispatcher._generalist.reply = lambda dialogue: self.generalist_calls.append(dialogue) or {
            'text': 'generalist', 'stop_reason': 'stop', 'refusal': None, 'complete': True, 'truncated': False,
            'max_tokens': 0, 'max_tokens_ceiling': None}

    def tearDown(self):
        self.env.stop()

    def _wire(self, replies):
        client = self._client(replies)
        self.dispatcher._classifier = client
        self.dispatcher._specialist.client = client

    def test_generalist_stub_is_the_path_dispatch_takes(self):
        # Guards the guard: if dispatch stopped going through reply(), the
        # "generalist never called" checks below would pass vacuously.
        self._wire([_reply('PHASE: GENERALIST\nREASON: recall.')])
        out = self.dispatcher.utterance(self.DIALOG)
        self.assertEqual((out['agent'], out['text']), ('v7-bare', 'generalist'))
        self.assertEqual(len(self.generalist_calls), 1)

    def test_dispatcher_retries_conflicting_phase_then_routes(self):
        self._wire([_reply('PHASE: GENERALIST\nREASON: x\nPHASE: SPECIALIST'),
                    _reply('PHASE: SPECIALIST\nREASON: asks for judgment.'),
                    _reply('MODE: DEFAULT\nREASON: no criterion.'),
                    _reply('Over what period?')])
        out = self.dispatcher.utterance(self.DIALOG)
        self.assertEqual((out['phase'], out['phase_reason']), ('SPECIALIST', 'asks for judgment.'))
        self.assertEqual((out['agent'], out['mode'], out['text']), ('v9.1', 'DEFAULT', 'Over what period?'))
        self.assertEqual([b['max_tokens'] for b in self.sent],
                         [CLASSIFIER_MAX_TOKENS, CLASSIFIER_RETRY_MAX_TOKENS, CLASSIFIER_MAX_TOKENS, REPLY_MAX_TOKENS])
        self.assertEqual(self.generalist_calls, [])

    def test_dispatcher_raises_when_phase_stays_ambiguous(self):
        self._wire([_reply('PHASE: GENERALIST\nPHASE: SPECIALIST'),
                    _reply('PHASE: SPECIALIST\nPHASE: GENERALIST')])
        with self.assertRaisesRegex(ClassifierError, 'phase classifier.*conflicting labels'):
            self.dispatcher.utterance(self.DIALOG)
        self.assertEqual(len(self.sent), 2)  # nothing routed, no reply generated
        self.assertEqual(self.generalist_calls, [])

    def test_dispatcher_retries_conflicting_mode_then_replies(self):
        self._wire([_reply('PHASE: SPECIALIST\nREASON: judgment.'),
                    _reply('MODE: A\nREASON: x\nMODE: DEFAULT'),
                    _reply('MODE: A\nREASON: criterion plus invitation.'),
                    _reply('Merged code nobody can use is not done.')])
        out = self.dispatcher.utterance(self.DIALOG)
        self.assertEqual((out['phase'], out['mode']), ('SPECIALIST', 'A'))
        self.assertEqual(out['text'], 'Merged code nobody can use is not done.')
        self.assertEqual([b['max_tokens'] for b in self.sent],
                         [CLASSIFIER_MAX_TOKENS, CLASSIFIER_MAX_TOKENS, CLASSIFIER_RETRY_MAX_TOKENS, REPLY_MAX_TOKENS])
        self.assertIn('MODE OVERRIDE', self.sent[-1]['system'][-1]['text'])
        self.assertEqual(self.generalist_calls, [])

    def test_specialist_retries_conflicting_mode_then_replies(self):
        self._wire([_reply('MODE: DEFAULT\nREASON: x\nMODE: A'),
                    _reply('MODE: A\nREASON: criterion plus invitation.'),
                    _reply('Merged code nobody can use is not done.')])
        out = self.dispatcher._specialist.utterance(self.DIALOG)
        self.assertEqual((out['mode'], out['mode_reason']), ('A', 'criterion plus invitation.'))
        self.assertEqual(out['text'], 'Merged code nobody can use is not done.')
        self.assertEqual([b['max_tokens'] for b in self.sent],
                         [CLASSIFIER_MAX_TOKENS, CLASSIFIER_RETRY_MAX_TOKENS, REPLY_MAX_TOKENS])
        self.assertIn('MODE OVERRIDE', self.sent[-1]['system'][-1]['text'])

    def test_specialist_raises_when_mode_stays_ambiguous(self):
        self._wire([_reply('MODE: A\nMODE: DEFAULT'), _reply('MODE: DEFAULT\nMODE: A')])
        with self.assertRaisesRegex(ClassifierError, 'mode classifier.*conflicting labels'):
            self.dispatcher._specialist.utterance(self.DIALOG)
        self.assertEqual(len(self.sent), 2)  # no reply request after the classifier failed

    def test_dispatcher_retries_phase_conflict_split_across_blocks(self):
        self._wire([_blocks('PHASE: GENERALIST\nREASON: recall.', 'PHASE: SPECIALIST'),
                    _reply('PHASE: SPECIALIST\nREASON: asks for judgment.'),
                    _reply('MODE: DEFAULT\nREASON: no criterion.'),
                    _reply('Over what period?')])
        out = self.dispatcher.utterance(self.DIALOG)
        self.assertEqual((out['phase'], out['mode'], out['text']), ('SPECIALIST', 'DEFAULT', 'Over what period?'))
        self.assertEqual([b['max_tokens'] for b in self.sent],
                         [CLASSIFIER_MAX_TOKENS, CLASSIFIER_RETRY_MAX_TOKENS, CLASSIFIER_MAX_TOKENS, REPLY_MAX_TOKENS])
        self.assertEqual(self.generalist_calls, [])

    def test_dispatcher_raises_when_split_phase_conflict_persists(self):
        self._wire([_blocks('PHASE: GENERALIST\nREASON: recall.', 'PHASE: SPECIALIST'),
                    _blocks('PHASE: SPECIALIST', 'PHASE: GENERALIST')])
        with self.assertRaisesRegex(ClassifierError, 'phase classifier.*conflicting labels'):
            self.dispatcher.utterance(self.DIALOG)
        self.assertEqual(len(self.sent), 2)
        self.assertEqual(self.generalist_calls, [])

    def test_specialist_retries_mode_conflict_split_across_blocks(self):
        self._wire([_blocks('MODE: A\nREASON: criterion.', 'MODE: DEFAULT'),
                    _reply('MODE: A\nREASON: criterion plus invitation.'),
                    _reply('Merged code nobody can use is not done.')])
        out = self.dispatcher._specialist.utterance(self.DIALOG)
        self.assertEqual((out['mode'], out['mode_reason'], out['text']),
                         ('A', 'criterion plus invitation.', 'Merged code nobody can use is not done.'))
        self.assertEqual([b['max_tokens'] for b in self.sent],
                         [CLASSIFIER_MAX_TOKENS, CLASSIFIER_RETRY_MAX_TOKENS, REPLY_MAX_TOKENS])

    def test_specialist_raises_when_split_mode_conflict_persists(self):
        self._wire([_blocks('MODE: A\nREASON: criterion.', 'MODE: DEFAULT'),
                    _blocks('MODE: DEFAULT', 'MODE: A')])
        with self.assertRaisesRegex(ClassifierError, 'mode classifier.*conflicting labels'):
            self.dispatcher._specialist.utterance(self.DIALOG)
        self.assertEqual(len(self.sent), 2)  # no reply request


    def test_dispatcher_retries_echoed_phase_line_then_routes(self):
        self._wire([_reply('PHASE: GENERALIST | SPECIALIST\nREASON: unsure.'),
                    _reply('PHASE: SPECIALIST\nREASON: asks for judgment.'),
                    _reply('MODE: DEFAULT\nREASON: no criterion.'),
                    _reply('Over what period?')])
        out = self.dispatcher.utterance(self.DIALOG)
        self.assertEqual((out['phase'], out['mode'], out['text']), ('SPECIALIST', 'DEFAULT', 'Over what period?'))
        self.assertEqual([b['max_tokens'] for b in self.sent],
                         [CLASSIFIER_MAX_TOKENS, CLASSIFIER_RETRY_MAX_TOKENS, CLASSIFIER_MAX_TOKENS, REPLY_MAX_TOKENS])
        self.assertEqual(self.generalist_calls, [])

    def test_dispatcher_raises_on_repeated_refusal(self):
        self._wire([_reply('PHASE: GENERALIST\nREASON: x', stop_reason='refusal'),
                    _reply('PHASE: GENERALIST\nREASON: x', stop_reason='refusal')])
        with self.assertRaisesRegex(ClassifierError, 'phase classifier.*refused'):
            self.dispatcher.utterance(self.DIALOG)
        self.assertEqual(len(self.sent), 2)
        self.assertEqual(self.generalist_calls, [])

    def test_specialist_retries_echoed_mode_line_then_replies(self):
        self._wire([_reply('MODE: A | DEFAULT\nREASON: unsure.'),
                    _reply('MODE: A\nREASON: criterion plus invitation.'),
                    _reply('Merged code nobody can use is not done.')])
        out = self.dispatcher._specialist.utterance(self.DIALOG)
        self.assertEqual((out['mode'], out['text']), ('A', 'Merged code nobody can use is not done.'))
        self.assertIn('MODE OVERRIDE', self.sent[-1]['system'][-1]['text'])

    def test_specialist_raises_when_only_a_negated_mention_is_given(self):
        bad = _reply('This does not match MODE: A, since nothing invites debate.')
        self._wire([bad, bad])
        with self.assertRaisesRegex(ClassifierError, 'mode classifier.*no MODE line'):
            self.dispatcher._specialist.utterance(self.DIALOG)
        self.assertEqual(len(self.sent), 2)  # no reply request

    # --- completion: only an end_turn result routes (refusal, context window) ---

    def test_dispatcher_context_window_exceeded_raises_without_routing(self):
        self._wire([_reply('PHASE: GENERALIST\nREASON: rec', stop_reason='model_context_window_exceeded'),
                    _reply('PHASE: SPECIALIST\nREASON: would route.')])
        with self.assertRaisesRegex(ClassifierError, 'phase classifier.*in 1 attempts.*context window exceeded'):
            self.dispatcher.utterance(self.DIALOG)
        self.assertEqual([b['max_tokens'] for b in self.sent], [CLASSIFIER_MAX_TOKENS])  # no retry
        self.assertEqual(self.generalist_calls, [])  # the truncated GENERALIST label never routed

    def test_dispatcher_refused_label_is_not_a_classification(self):
        self._wire([_reply('PHASE: GENERALIST\nREASON: x', stop_reason='refusal'),
                    _reply('PHASE: SPECIALIST\nREASON: asks for judgment.'),
                    _reply('MODE: DEFAULT\nREASON: no criterion.'),
                    _reply('Over what period?')])
        out = self.dispatcher.utterance(self.DIALOG)
        self.assertEqual(out['phase'], 'SPECIALIST')
        self.assertEqual(self.generalist_calls, [])  # the refused GENERALIST label never routed

    def test_specialist_refused_label_is_not_a_classification(self):
        self._wire([_reply('MODE: A\nREASON: x', stop_reason='refusal'),
                    _reply('MODE: DEFAULT\nREASON: no invitation.'),
                    _reply('Over what period?')])
        out = self.dispatcher._specialist.utterance(self.DIALOG)
        self.assertEqual((out['mode'], out['text']), ('DEFAULT', 'Over what period?'))
        self.assertNotIn('MODE OVERRIDE', self.sent[-1]['system'][-1]['text'])  # refused Mode A never applied

    def test_specialist_raises_on_refusal_twice_without_replying(self):
        bad = _reply('MODE: A\nREASON: x', stop_reason='refusal')
        self._wire([bad, bad])
        with self.assertRaisesRegex(ClassifierError, 'mode classifier.*refused'):
            self.dispatcher._specialist.utterance(self.DIALOG)
        self.assertEqual(len(self.sent), 2)  # no reply request

    def test_specialist_context_window_exceeded_raises_without_replying(self):
        self._wire([_reply('MODE: A\nREASON: crit', stop_reason='model_context_window_exceeded'),
                    _reply('MODE: DEFAULT\nREASON: would route.'),
                    _reply('Over what period?')])
        with self.assertRaisesRegex(ClassifierError, 'mode classifier.*in 1 attempts.*context window exceeded'):
            self.dispatcher._specialist.utterance(self.DIALOG)
        self.assertEqual([b['max_tokens'] for b in self.sent], [CLASSIFIER_MAX_TOKENS])  # no retry, no reply

    def test_specialist_routes_when_reason_mentions_the_rejected_label(self):
        self._wire([_reply('MODE: DEFAULT\nREASON: not MODE: A, nothing invites debate.'),
                    _reply('Over what period?')])
        out = self.dispatcher._specialist.utterance(self.DIALOG)
        self.assertEqual((out['mode'], out['text']), ('DEFAULT', 'Over what period?'))
        self.assertEqual([b['max_tokens'] for b in self.sent], [CLASSIFIER_MAX_TOKENS, REPLY_MAX_TOKENS])
        self.assertNotIn('MODE OVERRIDE', self.sent[-1]['system'][-1]['text'])

    def test_dispatcher_routes_crlf_phase_reply(self):
        self._wire([_reply('PHASE: SPECIALIST\r\nREASON: asks for judgment.\r\n'),
                    _reply('MODE: DEFAULT\r\nREASON: no criterion.\r\n'),
                    _reply('Over what period?')])
        out = self.dispatcher.utterance(self.DIALOG)
        self.assertEqual((out['phase'], out['phase_reason'], out['mode']),
                         ('SPECIALIST', 'asks for judgment.', 'DEFAULT'))
        self.assertEqual(len(self.sent), 3)
        self.assertEqual(self.generalist_calls, [])


@unittest.skipIf(anthropic is None, 'anthropic SDK not installed')
class ConfiguredClassifierLimitTest(MockClientMixin, unittest.TestCase):
    """A raised SIMULACRUM_CLASSIFIER_MAX_TOKENS reaches both requests of the retry."""

    DIALOG = [('Interlocutor', 'I define done as merged to main. Prove me wrong.')]

    def setUp(self):
        self.env = patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test-key', 'GENERALIST_MODEL': 'g',
                                           'OPENAI_API_KEY': 'o', 'SIMULACRUM_CLASSIFIER_MAX_TOKENS': '700'},
                              clear=True)
        self.env.start()
        from agents.dispatcher import Dispatcher  # limits are read at construction, not import
        self.dispatcher = Dispatcher()
        self.generalist_calls = []
        self.dispatcher._generalist.reply = lambda dialogue: self.generalist_calls.append(dialogue) or {
            'text': 'generalist', 'stop_reason': 'stop', 'refusal': None, 'complete': True, 'truncated': False,
            'max_tokens': 0, 'max_tokens_ceiling': None}

    def tearDown(self):
        self.env.stop()

    def test_dispatcher_retries_phase_at_twice_the_configured_limit(self):
        client = self._client([_reply('no decision here'), _reply('PHASE: SPECIALIST\nREASON: x'),
                               _reply('MODE: DEFAULT\nREASON: x'), _reply('Over what period?')])
        self.dispatcher._classifier = client
        self.dispatcher._specialist.client = client
        self.dispatcher.utterance(self.DIALOG)
        self.assertEqual([b['max_tokens'] for b in self.sent], [700, 1400, 700, REPLY_MAX_TOKENS])
        self.assertEqual(self.generalist_calls, [])

    def test_specialist_retries_mode_at_twice_the_configured_limit(self):
        self.dispatcher._specialist.client = self._client([
            _reply('MODE: A | DEFAULT'), _reply('MODE: A\nREASON: x'), _reply('Merged is not done.')])
        self.dispatcher._specialist.utterance(self.DIALOG)
        self.assertEqual([b['max_tokens'] for b in self.sent], [700, 1400, REPLY_MAX_TOKENS])

if __name__ == '__main__':
    unittest.main()
