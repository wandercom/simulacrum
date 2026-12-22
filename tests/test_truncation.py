"""Incomplete and blank replies are reported, not passed off as complete.

A reply that stops early (its output limit, a full context window, a refusal,
or another non-normal stop) still returns whatever text it has, and says so:
utterance() results carry complete, truncated, stop_reason, refusal,
max_tokens and max_tokens_ceiling; /chat returns complete, truncated,
stop_reason and refusal (the token limits stay in the dispatcher result).

The CLI separates usable text from none:
- a partial reply with text prints unchanged on stdout, one warning line on
  stderr, exit 0;
- a reply with no answer text at all (cut off before writing, a refusal, or a
  reply that finished blank) prints nothing on stdout, one warning line on
  stderr starting "sim: no usable reply;", and exits 3.
"""
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

try:  # anthropic SDK 1.x+ sends through httpx2; openai and starlette use httpx
    import httpx2
except ImportError:
    httpx2 = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'fly_v8'))

from agents.tokenconfig import GENERALIST_DEFAULT, SPECIALIST_DEFAULT  # noqa: E402


# Tests here import the product fresh (sys.modules entries removed) to pick up
# environment read at import. Put the original modules back afterwards, so other
# test files keep the classes they imported (e.g. ClassifierError) whatever the
# run order.
_SAVED_PRODUCT_MODULES = {}


def _is_product_module(name):
    return name == 'app' or name == 'agents' or name.startswith('agents.')


def setUpModule():
    _SAVED_PRODUCT_MODULES.update({n: m for n, m in sys.modules.items() if _is_product_module(n)})


def tearDownModule():
    for name in [n for n in sys.modules if _is_product_module(n)]:
        sys.modules.pop(name)
    sys.modules.update(_SAVED_PRODUCT_MODULES)


REPLY = 'A reply that stops mid-'
MODE_TEXT = 'MODE: DEFAULT\nREASON: no criterion.'
PHASE_TEXT = {'specialist': 'PHASE: SPECIALIST\nREASON: judgment.',
              'generalist': 'PHASE: GENERALIST\nREASON: recall.'}


def anthropic_reply(body, reply_stop, route='specialist', reply_blocks=None):
    text = body['messages'][0]['content']
    if text.startswith('Determine whether'):
        content, stop = MODE_TEXT, 'end_turn'
    elif text.startswith('Classify this dialog setup'):
        content, stop = PHASE_TEXT[route], 'end_turn'
    else:
        content, stop = REPLY, reply_stop
        if reply_blocks is not None:
            return {'id': 'msg_test', 'type': 'message', 'role': 'assistant', 'model': body['model'],
                    'content': reply_blocks, 'stop_reason': stop, 'stop_sequence': None,
                    'usage': {'input_tokens': 1, 'output_tokens': 1}}
    return {'id': 'msg_test', 'type': 'message', 'role': 'assistant', 'model': body['model'],
            'content': [{'type': 'text', 'text': content}], 'stop_reason': stop,
            'stop_sequence': None, 'usage': {'input_tokens': 1, 'output_tokens': 1}}


def openai_reply(body, finish_reason, refusal=None):
    message = {'role': 'assistant', 'content': None if refusal else REPLY}
    if refusal:
        message['refusal'] = refusal
    return {'id': 'chatcmpl-test', 'object': 'chat.completion', 'created': 0, 'model': body['model'],
            'choices': [{'index': 0, 'message': message, 'finish_reason': finish_reason}]}


class InProcessTest(unittest.TestCase):
    """Agents and /chat with both SDK transports patched in-process."""

    def setUp(self):
        self.env = patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test-key'}, clear=True)
        self.env.start()
        self.sent = []
        self.reply_stop, self.route, self.finish_reason = 'end_turn', 'specialist', 'stop'
        self.reply_blocks = None
        self.openai_refusal = None

        def make(http):
            original = http.Client.send

            def send(client, request, *args, **kwargs):
                if request.url.host == 'testserver':
                    return original(client, request, *args, **kwargs)
                body = json.loads(request.content)
                self.sent.append(body)
                payload = (openai_reply(body, self.finish_reason, self.openai_refusal)
                           if request.url.host == 'api.openai.com'
                           else anthropic_reply(body, self.reply_stop, self.route, self.reply_blocks))
                return http.Response(200, request=request, json=payload)
            return send

        self.patchers = [patch.object(h.Client, 'send', make(h)) for h in (httpx, httpx2) if h is not None]
        for p in self.patchers:
            p.start()
        for name in list(sys.modules):
            if name == 'app' or name.startswith('agents.'):
                del sys.modules[name]

    def tearDown(self):
        for p in self.patchers:
            p.stop()
        self.env.stop()

    def dispatcher(self):
        from agents.dispatcher import Dispatcher
        return Dispatcher()

    def test_complete_specialist_reply_is_not_truncated(self):
        out = self.dispatcher().utterance([('Interlocutor', 'q')])
        self.assertEqual((out['text'], out['truncated'], out['stop_reason']), (REPLY, False, 'end_turn'))

    def test_specialist_reply_at_max_tokens_is_truncated(self):
        self.reply_stop = 'max_tokens'
        out = self.dispatcher().utterance([('Interlocutor', 'q')])
        self.assertEqual((out['text'], out['truncated'], out['stop_reason'], out['max_tokens']),
                         (REPLY, True, 'max_tokens', SPECIALIST_DEFAULT))
        self.assertEqual(self.sent[-1]['max_tokens'], SPECIALIST_DEFAULT)

    def test_specialist_reply_at_context_window_is_truncated(self):
        self.reply_stop = 'model_context_window_exceeded'
        out = self.dispatcher().utterance([('Interlocutor', 'q')])
        self.assertEqual((out['truncated'], out['stop_reason']), (True, 'model_context_window_exceeded'))

    def test_generalist_reply_at_length_is_truncated(self):
        os.environ.update(GENERALIST_MODEL='test-generalist', OPENAI_API_KEY='test-openai-key')
        self.route, self.finish_reason = 'generalist', 'length'
        out = self.dispatcher().utterance([('Interlocutor', 'q')])
        self.assertEqual((out['agent'], out['text'], out['truncated'], out['stop_reason'], out['max_tokens']),
                         ('v7-bare', REPLY, True, 'length', GENERALIST_DEFAULT))

    def test_thinking_that_uses_the_whole_budget_is_a_truncated_empty_reply(self):
        self.reply_stop, self.reply_blocks = 'max_tokens', []
        out = self.dispatcher().utterance([('Interlocutor', 'q')])
        self.assertEqual((out['text'], out['truncated'], out['stop_reason']), ('', True, 'max_tokens'))

    def test_reply_split_across_text_blocks_is_returned_whole(self):
        for blocks in ([{'type': 'text', 'text': 'Part one. Part two: ver'}, {'type': 'text', 'text': 'dict.'}],
                       [{'type': 'text', 'text': 'Part one. '}, {'type': 'thinking', 'thinking': '', 'signature': 's'},
                        {'type': 'text', 'text': 'Part two: verdict.'}]):
            with self.subTest(blocks=[b['type'] for b in blocks]):
                self.reply_blocks = blocks
                out = self.dispatcher().utterance([('Interlocutor', 'q')])
                self.assertEqual(out['text'], 'Part one. Part two: verdict.')
                self.assertEqual((out['complete'], out['truncated']), (True, False))

    def test_only_end_turn_is_a_complete_specialist_reply(self):
        for stop, truncated in (('end_turn', False), ('max_tokens', True),
                                ('model_context_window_exceeded', True), ('refusal', False),
                                ('pause_turn', False), ('stop_sequence', False), (None, False)):
            with self.subTest(stop_reason=stop):
                self.reply_stop = stop
                out = self.dispatcher().utterance([('Interlocutor', 'q')])
                self.assertEqual((out['text'], out['stop_reason']), (REPLY, stop))
                self.assertEqual((out['complete'], out['truncated']), (stop == 'end_turn', truncated))

    def test_only_stop_is_a_complete_generalist_reply(self):
        os.environ.update(GENERALIST_MODEL='test-generalist', OPENAI_API_KEY='test-openai-key')
        self.route = 'generalist'
        for finish, truncated in (('stop', False), ('length', True), ('content_filter', False),
                                  ('tool_calls', False), (None, False)):
            with self.subTest(finish_reason=finish):
                self.finish_reason = finish
                out = self.dispatcher().utterance([('Interlocutor', 'q')])
                self.assertEqual((out['agent'], out['complete'], out['truncated']),
                                 ('v7-bare', finish == 'stop', truncated))

    def test_openai_refusal_with_finish_reason_stop_is_incomplete(self):
        os.environ.update(GENERALIST_MODEL='test-generalist', OPENAI_API_KEY='test-openai-key')
        self.route, self.finish_reason, self.openai_refusal = 'generalist', 'stop', "I can't help with that."
        out = self.dispatcher().utterance([('Interlocutor', 'q')])
        self.assertEqual((out['agent'], out['text'], out['refusal'], out['complete'], out['truncated'],
                          out['stop_reason']),
                         ('v7-bare', '', "I can't help with that.", False, False, 'refusal'))

    def test_openai_refusal_cut_off_at_the_limit_keeps_both_signals(self):
        os.environ.update(GENERALIST_MODEL='test-generalist', OPENAI_API_KEY='test-openai-key')
        self.route, self.finish_reason, self.openai_refusal = 'generalist', 'length', "I can't help with th"
        out = self.dispatcher().utterance([('Interlocutor', 'q')])
        self.assertEqual((out['stop_reason'], out['complete'], out['truncated']), ('refusal', False, True))

    def test_chat_reports_an_incomplete_reply_that_was_not_truncated(self):
        app = importlib.import_module('app')
        client = TestClient(app.app, base_url='https://testserver')
        dialog = {'dialog': [{'role': 'Interlocutor', 'text': 'q'}]}
        self.reply_stop = 'refusal'
        body = client.post('/chat', json=dialog).json()
        self.assertEqual((body['response'], body['complete'], body['truncated'], body['stop_reason']),
                         (REPLY, False, False, 'refusal'))
        self.reply_stop = 'end_turn'
        body = client.post('/chat', json=dialog).json()
        self.assertEqual((body['complete'], body['truncated'], body['stop_reason']), (True, False, 'end_turn'))
        client.close()

    def test_chat_forwards_the_refusal_message_separately(self):
        os.environ.update(GENERALIST_MODEL='test-generalist', OPENAI_API_KEY='test-openai-key')
        self.route, self.finish_reason, self.openai_refusal = 'generalist', 'stop', "I can't help with that."
        app = importlib.import_module('app')
        client = TestClient(app.app, base_url='https://testserver')
        body = client.post('/chat', json={'dialog': [{'role': 'Interlocutor', 'text': 'q'}]}).json()
        self.assertEqual((body['response'], body['refusal'], body['complete'], body['stop_reason']),
                         ('', "I can't help with that.", False, 'refusal'))
        self.openai_refusal = None
        body = client.post('/chat', json={'dialog': [{'role': 'Interlocutor', 'text': 'q'}]}).json()
        self.assertEqual((body['response'], body['refusal'], body['complete']), (REPLY, None, True))
        client.close()

    def test_chat_fails_loudly_when_any_status_field_is_missing(self):
        # Drop one field at a time, so a single lookup quietly given a default is caught.
        app = importlib.import_module('app')
        client = TestClient(app.app, base_url='https://testserver', raise_server_exceptions=False)
        full = {'text': REPLY, 'agent': 'v9.1', 'phase': 'SPECIALIST', 'mode': 'DEFAULT', 'complete': True,
                'truncated': False, 'stop_reason': 'end_turn', 'refusal': None,
                'max_tokens': 8192, 'max_tokens_ceiling': 21333}
        dialog = {'dialog': [{'role': 'Interlocutor', 'text': 'q'}]}
        with patch.object(app.dispatcher, 'utterance', return_value=full):
            self.assertEqual(client.post('/chat', json=dialog).status_code, 200)  # the full result is accepted
        for field in ('complete', 'truncated', 'stop_reason', 'refusal'):
            with self.subTest(missing=field):
                partial = {k: v for k, v in full.items() if k != field}
                with patch.object(app.dispatcher, 'utterance', return_value=partial):
                    self.assertEqual(client.post('/chat', json=dialog).status_code, 500)
        client.close()

    def test_complete_generalist_reply_is_not_truncated(self):
        os.environ.update(GENERALIST_MODEL='test-generalist', OPENAI_API_KEY='test-openai-key')
        self.route = 'generalist'
        out = self.dispatcher().utterance([('Interlocutor', 'q')])
        self.assertEqual((out['agent'], out['truncated']), ('v7-bare', False))

    def test_generalist_utterance_still_returns_text(self):
        os.environ.update(GENERALIST_MODEL='test-generalist', OPENAI_API_KEY='test-openai-key')
        self.finish_reason = 'length'
        self.assertEqual(self.dispatcher()._generalist.utterance([('Interlocutor', 'q')]), REPLY)

    def test_chat_reports_truncation(self):
        app = importlib.import_module('app')
        client = TestClient(app.app, base_url='https://testserver')
        dialog = {'dialog': [{'role': 'Interlocutor', 'text': 'q'}]}
        body = client.post('/chat', json=dialog).json()
        self.assertEqual((body['response'], body['truncated']), (REPLY, False))
        self.reply_stop = 'max_tokens'
        body = client.post('/chat', json=dialog).json()
        self.assertEqual((body['response'], body['truncated']), (REPLY, True))
        client.close()


class _Recorder(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path.endswith('/chat/completions'):
            oa = self.server.openai
            message = {'role': 'assistant', 'content': oa.get('content')}
            if oa.get('refusal'):
                message['refusal'] = oa['refusal']
            payload = {'id': 'c', 'object': 'chat.completion', 'created': 0, 'model': body['model'],
                       'choices': [{'index': 0, 'message': message, 'finish_reason': oa.get('finish', 'stop')}]}
        else:
            payload = anthropic_reply(body, self.server.reply_stop, self.server.route,
                                      reply_blocks=self.server.reply_blocks)
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        return


class CliTest(unittest.TestCase):
    """python run.py against a local stand-in for the Anthropic API."""

    def run_cli(self, reply_stop, reply_blocks=None, merge_stderr=False, openai=None, **extra_env):
        server = ThreadingHTTPServer(('127.0.0.1', 0), _Recorder)
        server.daemon_threads = True
        server.reply_stop = reply_stop
        server.reply_blocks = reply_blocks
        server.openai = openai or {}
        server.route = 'generalist' if openai is not None else 'specialist'
        if openai is not None:
            extra_env = {'GENERALIST_MODEL': 'test-generalist', 'OPENAI_API_KEY': 'test-openai-key',
                         'OPENAI_BASE_URL': f'http://127.0.0.1:{server.server_address[1]}/v1', **extra_env}
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as home:
                env = {'PATH': '/usr/bin:/bin', 'HOME': home, 'TMPDIR': home,
                       'ANTHROPIC_API_KEY': 'test-key',
                       'ANTHROPIC_BASE_URL': f'http://127.0.0.1:{server.server_address[1]}',
                       'PYTHONNOUSERSITE': '1', 'PYTHONSAFEPATH': '1', **extra_env}
                streams = ({'stdout': subprocess.PIPE, 'stderr': subprocess.STDOUT} if merge_stderr
                           else {'capture_output': True})
                return subprocess.run([sys.executable, str(ROOT / 'run.py'), 'q'], cwd=ROOT, env=env,
                                      text=True, timeout=60, check=False, **streams)
        finally:
            server.shutdown()
            server.server_close()

    def test_complete_reply_prints_no_warning(self):
        done = self.run_cli('end_turn')
        self.assertEqual((done.returncode, done.stdout, done.stderr), (0, REPLY + '\n', ''))

    def test_truncated_reply_prints_reply_then_warns_on_stderr(self):
        done = self.run_cli('max_tokens')
        self.assertEqual((done.returncode, done.stdout), (0, REPLY + '\n'))
        self.assertEqual(done.stderr.count('\n'), 1, done.stderr)
        self.assertIn(f'{SPECIALIST_DEFAULT}-token output limit', done.stderr)
        self.assertIn('SIMULACRUM_SPECIALIST_MAX_TOKENS', done.stderr)

    def test_context_window_truncation_says_to_shorten_the_dialog(self):
        done = self.run_cli('model_context_window_exceeded')
        self.assertEqual((done.returncode, done.stdout), (0, REPLY + '\n'))
        self.assertIn('context window', done.stderr)
        self.assertNotIn('MAX_TOKENS', done.stderr)


    # A textless incomplete reply is a machine-detectable failure (exit 3, empty stdout);
    # a partial reply with text is still exit 0 with the text on stdout.
    THINKING_ONLY = [{'type': 'thinking', 'thinking': '', 'signature': 's'}]

    def test_textless_incomplete_reply_exits_3_with_empty_stdout(self):
        cases = {'max_tokens': (self.THINKING_ONLY, 'output limit'),
                 'model_context_window_exceeded': ([], 'context window'),
                 'refusal': ([], 'refused partway'),
                 'pause_turn': ([{'type': 'text', 'text': '  \n'}], 'ended before finishing')}
        for stop, (blocks, reason) in cases.items():
            with self.subTest(stop_reason=stop):
                done = self.run_cli(stop, reply_blocks=blocks)
                self.assertEqual((done.returncode, done.stdout), (3, ''), done.stderr)
                self.assertEqual(done.stderr.count('\n'), 1, done.stderr)
                self.assertTrue(done.stderr.startswith('sim: no usable reply; '), done.stderr)
                self.assertIn(reason, done.stderr)
                self.assertNotIn('Traceback', done.stderr)

    def test_textless_incomplete_reply_with_stderr_merged_is_only_the_warning(self):
        done = self.run_cli('max_tokens', reply_blocks=self.THINKING_ONLY, merge_stderr=True)
        self.assertEqual(done.returncode, 3)
        self.assertEqual(done.stdout.splitlines(), [done.stdout.strip()])
        self.assertTrue(done.stdout.startswith('sim: no usable reply; '), done.stdout)

    def test_finished_but_blank_reply_exits_3(self):
        for blocks in ([], self.THINKING_ONLY, [{'type': 'text', 'text': '  \n'}]):
            with self.subTest(blocks=[b['type'] for b in blocks]):
                done = self.run_cli('end_turn', reply_blocks=blocks)
                self.assertEqual((done.returncode, done.stdout), (3, ''), done.stderr)
                self.assertEqual(done.stderr.strip(),
                                 'sim: no usable reply; the model finished without writing any text '
                                 '(stop_reason=end_turn).')

    def test_generalist_blank_reply_exits_3(self):
        for content in (None, '', '   '):
            with self.subTest(content=content):
                done = self.run_cli('end_turn', openai={'content': content, 'finish': 'stop'})
                self.assertEqual((done.returncode, done.stdout), (3, ''), done.stderr)
                self.assertIn('finished without writing any text (stop_reason=stop)', done.stderr)

    def test_generalist_refusal_message_goes_to_the_warning_not_stdout(self):
        done = self.run_cli('end_turn', openai={'content': None, 'refusal': "I can't help with that.",
                                                'finish': 'stop'})
        self.assertEqual((done.returncode, done.stdout), (3, ''), done.stderr)
        self.assertIn('sim: no usable reply; reply was refused partway (stop_reason=refusal)', done.stderr)
        self.assertIn("The model said: I can't help with that.", done.stderr)

    def test_multiline_refusal_is_one_stderr_line_even_when_merged(self):
        done = self.run_cli('end_turn', merge_stderr=True,
                            openai={'content': None, 'refusal': "I can't help.\nPlease ask something else.",
                                    'finish': 'stop'})
        self.assertEqual(done.returncode, 3)
        self.assertEqual(len(done.stdout.splitlines()), 1, done.stdout)
        self.assertTrue(done.stdout.startswith('sim: no usable reply; '), done.stdout)

    def test_generalist_complete_reply_exits_0(self):
        done = self.run_cli('end_turn', openai={'content': REPLY, 'finish': 'stop'})
        self.assertEqual((done.returncode, done.stdout, done.stderr), (0, REPLY + '\n', ''))

    def test_partial_reply_with_text_still_exits_0(self):
        done = self.run_cli('max_tokens')
        self.assertEqual((done.returncode, done.stdout), (0, REPLY + '\n'))
        self.assertTrue(done.stderr.startswith('sim: reply was cut off'), done.stderr)
        self.assertNotIn('no usable reply', done.stderr)

    def test_refusal_is_named_on_stderr(self):
        done = self.run_cli('refusal')
        self.assertEqual((done.returncode, done.stdout), (0, REPLY + '\n'))
        self.assertIn('refused partway (stop_reason=refusal)', done.stderr)
        self.assertNotIn('MAX_TOKENS', done.stderr)

    def test_other_early_stops_are_named_on_stderr(self):
        for stop in ('pause_turn', None):
            with self.subTest(stop_reason=stop):
                done = self.run_cli(stop)
                self.assertEqual((done.returncode, done.stdout), (0, REPLY + '\n'))
                self.assertIn(f'ended before finishing (stop_reason={stop})', done.stderr)

    def test_split_reply_prints_whole_without_warning(self):
        done = self.run_cli('end_turn', reply_blocks=[{'type': 'text', 'text': 'Part one. Part two: ver'},
                                                     {'type': 'text', 'text': 'dict.'}])
        self.assertEqual((done.returncode, done.stdout, done.stderr), (0, 'Part one. Part two: verdict.\n', ''))

    def test_warning_follows_the_reply_when_stderr_is_merged(self):
        done = self.run_cli('max_tokens', merge_stderr=True)
        self.assertEqual(done.returncode, 0)
        lines = done.stdout.splitlines()
        self.assertEqual(lines[0], REPLY)
        self.assertTrue(lines[1].startswith('sim: reply was cut off'), done.stdout)

    def test_at_the_ceiling_the_warning_does_not_suggest_a_rejected_limit(self):
        done = self.run_cli('max_tokens', SIMULACRUM_SPECIALIST_MAX_TOKENS='21333')
        self.assertEqual((done.returncode, done.stdout), (0, REPLY + '\n'))
        self.assertIn('21333-token output limit, the most sim can request without streaming', done.stderr)
        self.assertIn('ask for the rest', done.stderr)
        self.assertNotIn('set SIMULACRUM', done.stderr)

    def test_limit_above_the_non_streaming_ceiling_fails_before_any_request(self):
        done = self.run_cli('end_turn', SIMULACRUM_SPECIALIST_MAX_TOKENS='21334')
        self.assertNotEqual(done.returncode, 0)
        self.assertIn('SIMULACRUM_SPECIALIST_MAX_TOKENS must be at most 21333', done.stderr)
        self.assertEqual(done.stdout, '')


class WarningTextTest(unittest.TestCase):
    def warning(self, **out):
        sys.path.insert(0, str(ROOT))
        import run
        return run.incomplete_warning(out)

    def test_refusal_leads_even_when_also_cut_off(self):
        text = self.warning(stop_reason='refusal', truncated=True, agent='v7-bare', max_tokens=4096)
        self.assertIn('refused partway, and cut off at the output limit', text)
        self.assertNotIn('set SIMULACRUM', text)

    def test_refusal_alone(self):
        text = self.warning(stop_reason='refusal', truncated=False)
        self.assertIn('refused partway (stop_reason=refusal)', text)
        self.assertNotIn('The model said', text)

    def test_multiline_refusal_message_stays_on_one_warning_line(self):
        text = self.warning(stop_reason='refusal', truncated=False, refusal="I can't help.\n\nPlease ask\r\nsomething else.")
        self.assertNotIn('\n', text)
        self.assertNotIn('\r', text)
        self.assertTrue(text.endswith("The model said: I can't help. Please ask something else."), text)

    def test_refusal_message_is_quoted_in_the_warning(self):
        text = self.warning(stop_reason='refusal', truncated=False, refusal=" I can't help with that. ")
        self.assertTrue(text.endswith("The model said: I can't help with that."), text)

class TokenLimitBoundsTest(unittest.TestCase):
    def limit(self, fn, value):
        from agents import tokenconfig
        variable = {'specialist_max_tokens': 'SIMULACRUM_SPECIALIST_MAX_TOKENS',
                    'generalist_max_tokens': 'SIMULACRUM_GENERALIST_MAX_TOKENS',
                    'classifier_max_tokens': 'SIMULACRUM_CLASSIFIER_MAX_TOKENS'}[fn]
        with patch.dict(os.environ, {variable: str(value)}, clear=True):
            return getattr(tokenconfig, fn)()

    def test_anthropic_limits_stop_where_the_sdk_needs_streaming(self):
        from agents.tokenconfig import MAX_NON_STREAMING_TOKENS
        self.assertEqual(MAX_NON_STREAMING_TOKENS, 21333)
        self.assertEqual(self.limit('specialist_max_tokens', 21333), 21333)
        self.assertEqual(self.limit('classifier_max_tokens', 10666), 10666)
        with self.assertRaisesRegex(RuntimeError, 'SIMULACRUM_SPECIALIST_MAX_TOKENS must be at most 21333'):
            self.limit('specialist_max_tokens', 21334)
        with self.assertRaisesRegex(RuntimeError, 'SIMULACRUM_CLASSIFIER_MAX_TOKENS must be at most 10666'):
            self.limit('classifier_max_tokens', 10667)

    def test_cap_matches_the_installed_sdk(self):
        # Ask the SDK itself, so an upgrade that moves its threshold fails here.
        import anthropic
        client = anthropic.Anthropic(api_key='k', max_retries=0, http_client=(httpx2 or httpx).Client(
            transport=(httpx2 or httpx).MockTransport(lambda request: (httpx2 or httpx).Response(200, json={
                'id': 'm', 'type': 'message', 'role': 'assistant', 'model': 'claude-sonnet-4-6',
                'content': [{'type': 'text', 'text': 'ok'}], 'stop_reason': 'end_turn', 'stop_sequence': None,
                'usage': {'input_tokens': 1, 'output_tokens': 1}}))))
        from agents.tokenconfig import MAX_NON_STREAMING_TOKENS
        send = lambda n: client.messages.create(model='claude-sonnet-4-6', max_tokens=n,
                                                messages=[{'role': 'user', 'content': 'hi'}])
        send(MAX_NON_STREAMING_TOKENS)
        with self.assertRaisesRegex(ValueError, 'Streaming is required'):
            send(MAX_NON_STREAMING_TOKENS + 1)

    def test_models_the_sdk_caps_lower_get_a_lower_ceiling(self):
        from agents import tokenconfig
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(tokenconfig.anthropic_ceiling('claude-opus-4-0'), 8192)
            self.assertEqual(tokenconfig.specialist_max_tokens('claude-opus-4-0'), 8192)
            self.assertEqual(tokenconfig.classifier_max_tokens('claude-opus-4-0'), 200)
            self.assertEqual(tokenconfig.anthropic_ceiling('claude-sonnet-4-6'), 21333)
        with patch.dict(os.environ, {'SIMULACRUM_SPECIALIST_MAX_TOKENS': '8193'}, clear=True):
            with self.assertRaisesRegex(RuntimeError, 'at most 8192 for claude-opus-4-0'):
                tokenconfig.specialist_max_tokens('claude-opus-4-0')
        with patch.dict(os.environ, {'SIMULACRUM_CLASSIFIER_MAX_TOKENS': '4097'}, clear=True):
            with self.assertRaisesRegex(RuntimeError, 'at most 4096 for claude-opus-4-0'):
                tokenconfig.classifier_max_tokens('claude-opus-4-0')

    def test_every_per_model_ceiling_matches_the_installed_sdk(self):
        import anthropic
        from anthropic._constants import MODEL_NONSTREAMING_TOKENS
        from agents import tokenconfig
        http = httpx2 or httpx
        ok = lambda request: http.Response(200, json={
            'id': 'm', 'type': 'message', 'role': 'assistant', 'model': 'x',
            'content': [{'type': 'text', 'text': 'ok'}], 'stop_reason': 'end_turn', 'stop_sequence': None,
            'usage': {'input_tokens': 1, 'output_tokens': 1}})
        client = anthropic.Anthropic(api_key='k', max_retries=0, http_client=http.Client(transport=http.MockTransport(ok)))
        for model in list(MODEL_NONSTREAMING_TOKENS) + ['claude-sonnet-4-6', 'claude-opus-5-5']:
            with self.subTest(model=model):
                ceiling = tokenconfig.anthropic_ceiling(model)
                send = lambda n: client.messages.create(model=model, max_tokens=n,
                                                        messages=[{'role': 'user', 'content': 'hi'}])
                send(ceiling)
                self.assertLessEqual(1024, ceiling // 2 * 2)  # the classifier retry floor fits under this ceiling
                with self.assertRaisesRegex(ValueError, 'Streaming is required'):
                    send(ceiling + 1)

    def test_dispatcher_rejects_a_limit_above_the_configured_models_ceiling(self):
        # SIMULACRUM_MODEL is read at import, so import fresh, then put the original modules back.
        saved = {name: mod for name, mod in sys.modules.items() if name == 'agents' or name.startswith('agents.')}
        try:
            with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'k', 'SIMULACRUM_MODEL': 'claude-opus-4-0',
                                         'SIMULACRUM_SPECIALIST_MAX_TOKENS': '9000'}, clear=True):
                for name in saved:
                    sys.modules.pop(name, None)
                from agents.dispatcher import Dispatcher
                with self.assertRaisesRegex(RuntimeError, 'at most 8192 for claude-opus-4-0'):
                    Dispatcher()
        finally:
            for name in [n for n in sys.modules if n == 'agents' or n.startswith('agents.')]:
                sys.modules.pop(name)
            sys.modules.update(saved)

    def test_classifier_retry_at_the_cap_still_fits(self):
        # The largest classifier limit each model accepts still retries within that model's ceiling.
        from agents.anthropic_compat import retry_max_tokens
        from agents import tokenconfig
        for model in ('claude-sonnet-4-6', 'claude-opus-4-0'):
            with self.subTest(model=model):
                top = tokenconfig.anthropic_ceiling(model) // 2
                with patch.dict(os.environ, {'SIMULACRUM_CLASSIFIER_MAX_TOKENS': str(top)}, clear=True):
                    limit = tokenconfig.classifier_max_tokens(model)
                self.assertEqual(limit, top)
                self.assertLessEqual(retry_max_tokens(limit), tokenconfig.anthropic_ceiling(model))
                with patch.dict(os.environ, {'SIMULACRUM_CLASSIFIER_MAX_TOKENS': str(top + 1)}, clear=True):
                    with self.assertRaises(RuntimeError):
                        tokenconfig.classifier_max_tokens(model)

    def test_generalist_is_not_capped(self):
        self.assertEqual(self.limit('generalist_max_tokens', 30000), 30000)

    def test_over_limit_rejected_by_dispatcher_before_provider_call(self):
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'k', 'SIMULACRUM_CLASSIFIER_MAX_TOKENS': '10667'}, clear=True):
            for name in list(sys.modules):
                if name.startswith('agents.'):
                    del sys.modules[name]
            from agents.dispatcher import Dispatcher
            with self.assertRaisesRegex(RuntimeError, 'SIMULACRUM_CLASSIFIER_MAX_TOKENS'):
                Dispatcher()


class WebPageTest(unittest.TestCase):
    PAGE = (ROOT / 'fly_v8' / 'static' / 'index.html').read_text()

    def test_page_reads_the_flag_and_shows_a_note(self):
        self.assertIn('incomplete: data.complete === false', self.PAGE)
        self.assertIn('truncated: Boolean(data.truncated)', self.PAGE)
        self.assertIn('${t.incomplete ? `<div class="truncated-note">${incompleteNote(t)}</div>`', self.PAGE)
        self.assertIn('Reply ended before finishing.', self.PAGE)

    def test_page_names_a_refusal_like_the_cli(self):
        self.assertIn("stopReason: data.stop_reason || null", self.PAGE)
        self.assertIn("if (t.stopReason === 'refusal') {", self.PAGE)
        self.assertIn("'Reply was refused partway.'", self.PAGE)
        self.assertIn('${incompleteNote(t)}', self.PAGE)

    def test_note_logic_matches_the_cli(self):
        # Run the page's incompleteNote() for each combination, so the note is checked, not just its source.
        import shutil
        node = shutil.which('node')
        if not node:
            self.skipTest('node not installed')
        body = self.PAGE.split('function incompleteNote(t) {', 1)[1].split('\n    }\n', 1)[0]
        script = ('function incompleteNote(t) {' + body + '\n}\n' +
                  'for (const t of [{stopReason: "refusal", truncated: true}, {stopReason: "refusal", truncated: false},'
                  ' {stopReason: "max_tokens", truncated: true}, {stopReason: "pause_turn", truncated: false}])'
                  ' console.log(incompleteNote(t));')
        out = subprocess.run([node, '-e', script], capture_output=True, text=True, check=True).stdout.splitlines()
        self.assertEqual(out, ['Reply was refused partway, and cut off at the length limit.',
                               'Reply was refused partway.',
                               'Reply was cut off at the length limit.',
                               'Reply ended before finishing.'])

    def test_note_is_not_sent_back_as_dialog_text(self):
        # The page resends the whole dialog; only each turn's text goes back.
        self.assertIn("text: t.text }))", self.PAGE)
        self.assertNotIn('cut off', self.PAGE.split('dialog: dialog.map')[1].split('}),')[0])

if __name__ == '__main__':
    unittest.main()
