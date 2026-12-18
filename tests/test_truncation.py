"""Truncated replies are reported, not passed off as complete.

A reply that stops at its output limit (Anthropic stop_reason "max_tokens",
OpenAI finish_reason "length") or because the dialog filled the context window
("model_context_window_exceeded") still returns its text, and says so:
utterance() results carry truncated/stop_reason/max_tokens, /chat returns
"truncated", and the CLI prints the reply unchanged on stdout and one warning
line on stderr, exiting 0.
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

REPLY = 'A reply that stops mid-'
MODE_TEXT = 'MODE: DEFAULT\nREASON: no criterion.'
PHASE_TEXT = {'specialist': 'PHASE: SPECIALIST\nREASON: judgment.',
              'generalist': 'PHASE: GENERALIST\nREASON: recall.'}


def anthropic_reply(body, reply_stop, route='specialist'):
    text = body['messages'][0]['content']
    if text.startswith('Determine whether'):
        content, stop = MODE_TEXT, 'end_turn'
    elif text.startswith('Classify this dialog setup'):
        content, stop = PHASE_TEXT[route], 'end_turn'
    else:
        content, stop = REPLY, reply_stop
    return {'id': 'msg_test', 'type': 'message', 'role': 'assistant', 'model': body['model'],
            'content': [{'type': 'text', 'text': content}], 'stop_reason': stop,
            'stop_sequence': None, 'usage': {'input_tokens': 1, 'output_tokens': 1}}


def openai_reply(body, finish_reason):
    return {'id': 'chatcmpl-test', 'object': 'chat.completion', 'created': 0, 'model': body['model'],
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': REPLY},
                         'finish_reason': finish_reason}]}


class InProcessTest(unittest.TestCase):
    """Agents and /chat with both SDK transports patched in-process."""

    def setUp(self):
        self.env = patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test-key'}, clear=True)
        self.env.start()
        self.sent = []
        self.reply_stop, self.route, self.finish_reason = 'end_turn', 'specialist', 'stop'

        def make(http):
            original = http.Client.send

            def send(client, request, *args, **kwargs):
                if request.url.host == 'testserver':
                    return original(client, request, *args, **kwargs)
                body = json.loads(request.content)
                self.sent.append(body)
                payload = (openai_reply(body, self.finish_reason) if request.url.host == 'api.openai.com'
                           else anthropic_reply(body, self.reply_stop, self.route))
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
        data = json.dumps(anthropic_reply(body, self.server.reply_stop)).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        return


class CliTest(unittest.TestCase):
    """python run.py against a local stand-in for the Anthropic API."""

    def run_cli(self, reply_stop):
        server = ThreadingHTTPServer(('127.0.0.1', 0), _Recorder)
        server.daemon_threads = True
        server.reply_stop = reply_stop
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as home:
                env = {'PATH': '/usr/bin:/bin', 'HOME': home, 'TMPDIR': home,
                       'ANTHROPIC_API_KEY': 'test-key',
                       'ANTHROPIC_BASE_URL': f'http://127.0.0.1:{server.server_address[1]}',
                       'PYTHONNOUSERSITE': '1', 'PYTHONSAFEPATH': '1'}
                return subprocess.run([sys.executable, str(ROOT / 'run.py'), 'q'], cwd=ROOT, env=env,
                                      capture_output=True, text=True, timeout=60, check=False)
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


if __name__ == '__main__':
    unittest.main()
