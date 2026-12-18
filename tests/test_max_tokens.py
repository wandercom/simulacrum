"""Output-token limits on specialist, generalist, and classifier calls.

The expected numbers come straight from the lane task. A specialist reply sends
max_tokens 8192 unless SIMULACRUM_SPECIALIST_MAX_TOKENS is a positive integer.
A generalist reply sends 4096 unless SIMULACRUM_GENERALIST_MAX_TOKENS is a
positive integer. Every classifier call sends 200 unless
SIMULACRUM_CLASSIFIER_MAX_TOKENS is a positive integer. Empty or whitespace-only
is unset. Any other value is a RuntimeError that names that variable, raised
before a provider call, including the generalist variable when that branch is
off. Importing app fails the same way. python run.py exits non-zero, names the
variable on stderr, and makes no provider call. With the variables unset, the
CLI prints the reply text and exits 0.

The provider stand-in records the JSON body at httpx.Client.send (OpenAI) and
httpx2.Client.send (Anthropic SDK 2) and answers
with a fixture reply so the turn can finish. The assertions are the max_tokens
the product wrote and the reply text the caller receives. CLI tests point
ANTHROPIC_BASE_URL, and OPENAI_BASE_URL when a call should be observable, at a
local recorder. Nothing is asserted about prompt wording beyond the two
prefixes the task uses to identify classifier calls.

A wrong limit, a swapped variable, a blank treated as a number or as invalid,
an invalid value that is accepted or blamed on the wrong variable, a provider
call before the error, or a CLI that adds a banner or exits 0, turns these
red.
"""
import importlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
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

SPECIALIST_VAR = 'SIMULACRUM_SPECIALIST_MAX_TOKENS'
GENERALIST_VAR = 'SIMULACRUM_GENERALIST_MAX_TOKENS'
CLASSIFIER_VAR = 'SIMULACRUM_CLASSIFIER_MAX_TOKENS'
LIMIT_VARS = (SPECIALIST_VAR, GENERALIST_VAR, CLASSIFIER_VAR)

SPECIALIST_DEFAULT = 8192
GENERALIST_DEFAULT = 4096
CLASSIFIER_DEFAULT = 200

# Distinct from each other and from the defaults, so a swapped variable is visible.
SPECIALIST_OVERRIDE = 7001
GENERALIST_OVERRIDE = 7002
CLASSIFIER_OVERRIDE = 7003

QUESTION = 'Every team needs a strong manager.'
SPECIALIST_REPLY = 'specialist-reply'
GENERALIST_REPLY = 'generalist-reply'
# Fixture condition only: the published chat test already completes a turn on this text.
MODE_TEXT = 'MODE: A\nREASON: Explicit criterion and debate invitation'
PHASE_GENERALIST = 'PHASE: GENERALIST'
PHASE_SPECIALIST = 'PHASE: SPECIALIST'

INVALID_VALUES = ('abc', '1.5', '0', '-5')
# Empty or whitespace-only. Surrounding whitespace on a number is not specified.
BLANK_VALUES = ('', ' ', '\t', '\n', ' \t\n ')

ANTHROPIC_HOST = 'api.anthropic.com'
ANTHROPIC_PATH = '/v1/messages'
OPENAI_HOST = 'api.openai.com'
OPENAI_PATH = '/v1/chat/completions'
CLI_TIMEOUT_SECONDS = 30


def user_message_text(body):
    return body['messages'][0]['content']


def kind_of(host, path, body):
    """Identify a provider call from the host, path, and the task's prefixes."""
    if path == OPENAI_PATH:
        kind = 'generalist'
    elif path == ANTHROPIC_PATH:
        text = user_message_text(body)
        if text.startswith('Classify this dialog setup'):
            kind = 'phase'
        elif text.startswith('Determine whether'):
            kind = 'mode'
        elif 'system' in body:
            kind = 'specialist'
        else:
            return 'other'
    else:
        return 'other'
    # None means the CLI recorder, where the SDK base URL replaced the public host.
    if host is None:
        return kind
    if kind == 'generalist' and host != OPENAI_HOST:
        return 'other'
    if kind in ('phase', 'mode', 'specialist') and host != ANTHROPIC_HOST:
        return 'other'
    return kind


def reply_text(body, route):
    text = user_message_text(body)
    if text.startswith('Classify this dialog setup'):
        if route == 'generalist':
            return PHASE_GENERALIST
        return PHASE_SPECIALIST
    if text.startswith('Determine whether'):
        return MODE_TEXT
    return SPECIALIST_REPLY


def anthropic_message(body, text):
    return {
        'id': 'msg_test',
        'type': 'message',
        'role': 'assistant',
        'model': body.get('model') or 'claude-sonnet-4-6',
        'content': [{'type': 'text', 'text': text}],
        'stop_reason': 'end_turn',
        'stop_sequence': None,
        'usage': {'input_tokens': 10, 'output_tokens': 10},
    }


def openai_completion(body):
    return {
        'id': 'chatcmpl-test',
        'object': 'chat.completion',
        'created': 0,
        'model': body.get('model') or 'test-optional-model',
        'choices': [{
            'index': 0,
            'message': {'role': 'assistant', 'content': GENERALIST_REPLY},
            'finish_reason': 'stop',
        }],
    }


def base_env(**extra):
    env = {'ANTHROPIC_API_KEY': 'test-key'}
    env.update(extra)
    return env


def generalist_env(**extra):
    env = base_env(
        GENERALIST_MODEL='test-optional-model',
        OPENAI_API_KEY='test-openai-key',
    )
    env.update(extra)
    return env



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


def unload_product():
    for name in list(sys.modules):
        if name == 'app' or name.startswith('agents'):
            del sys.modules[name]


@contextmanager
def captured_provider(route):
    records = []

    def make_provider(http):
        original_send = http.Client.send

        def provider(client, request, *args, **kwargs):
            if request.url.host == 'testserver':
                return original_send(client, request, *args, **kwargs)
            return http.Response(200, request=request, json=respond(request))
        return provider

    def respond(request):
        body = json.loads(request.content)
        record = {
            'host': request.url.host,
            'path': request.url.path,
            'body': body,
            'kind': kind_of(request.url.host, request.url.path, body),
        }
        records.append(record)
        if record['kind'] == 'generalist':
            return openai_completion(body)
        return anthropic_message(body, reply_text(body, route))

    patchers = [patch.object(http.Client, 'send', make_provider(http))
                for http in (httpx, httpx2) if http is not None]
    for patcher in patchers:
        patcher.start()
    try:
        yield records
    finally:
        for patcher in patchers:
            patcher.stop()


class RecordingHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def do_POST(self):
        length = int(self.headers['Content-Length'])
        body = json.loads(self.rfile.read(length))
        kind = kind_of(None, self.path, body)
        self.server.records.append({
            'host': None,
            'path': self.path,
            'body': body,
            'kind': kind,
        })
        if kind == 'generalist':
            payload = openai_completion(body)
        else:
            payload = anthropic_message(body, reply_text(body, self.server.route))
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        return


class RecordingServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def wait_until_accepting(host, port):
    deadline = time.monotonic() + 2
    while True:
        try:
            with socket.create_connection((host, port), timeout=0.1):
                return
        except OSError:
            if time.monotonic() >= deadline:
                raise


@contextmanager
def recording_server(route):
    server = RecordingServer(('127.0.0.1', 0), RecordingHandler)
    server.records = []
    server.route = route
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        wait_until_accepting(host, port)
        origin = f'http://{host}:{port}'
        yield server, origin
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def cli_env(origin, home, **extra):
    # OpenAI's default base URL already includes /v1; the Anthropic default does not.
    env = {
        'PATH': '/usr/bin:/bin',
        'HOME': home,
        'TMPDIR': home,
        'ANTHROPIC_API_KEY': 'test-key',
        'ANTHROPIC_BASE_URL': origin,
        'OPENAI_BASE_URL': origin + '/v1',
        'PYTHONNOUSERSITE': '1',
        'PYTHONSAFEPATH': '1',
    }
    env.update(extra)
    return env


def run_cli(origin, home, **extra):
    return subprocess.run(
        [sys.executable, str(ROOT / 'run.py'), QUESTION],
        cwd=ROOT,
        env=cli_env(origin, home, **extra),
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
        timeout=CLI_TIMEOUT_SECONDS,
        check=False,
    )


def assert_limit(testcase, records, kind, expected, count):
    matched = [record for record in records if record['kind'] == kind]
    testcase.assertEqual(len(matched), count, records)
    for record in matched:
        value = record['body'].get('max_tokens')
        testcase.assertIs(type(value), int, record)
        testcase.assertEqual(value, expected, record)
    return matched


def assert_no_other(testcase, records):
    others = [record for record in records if record['kind'] == 'other']
    testcase.assertEqual(others, [], records)


def assert_specialist_turn(testcase, records, specialist_limit, classifier_limit):
    assert_no_other(testcase, records)
    assert_limit(testcase, records, 'mode', classifier_limit, 1)
    specialist = assert_limit(testcase, records, 'specialist', specialist_limit, 1)
    testcase.assertIn('system', specialist[0]['body'])
    assert_limit(testcase, records, 'phase', classifier_limit, 0)
    assert_limit(testcase, records, 'generalist', GENERALIST_DEFAULT, 0)


def assert_generalist_turn(testcase, records, generalist_limit, classifier_limit):
    assert_no_other(testcase, records)
    assert_limit(testcase, records, 'phase', classifier_limit, 1)
    assert_limit(testcase, records, 'generalist', generalist_limit, 1)
    assert_limit(testcase, records, 'specialist', SPECIALIST_DEFAULT, 0)
    # The task replaces the specialist reply. It does not say the mode call is skipped.
    mode = [record for record in records if record['kind'] == 'mode']
    testcase.assertLessEqual(len(mode), 1, records)
    for record in mode:
        value = record['body'].get('max_tokens')
        testcase.assertIs(type(value), int, record)
        testcase.assertEqual(value, classifier_limit, record)


def assert_both_classifiers(testcase, records, specialist_limit, classifier_limit):
    assert_no_other(testcase, records)
    assert_limit(testcase, records, 'phase', classifier_limit, 1)
    assert_limit(testcase, records, 'mode', classifier_limit, 1)
    specialist = assert_limit(testcase, records, 'specialist', specialist_limit, 1)
    testcase.assertIn('system', specialist[0]['body'])
    assert_limit(testcase, records, 'generalist', GENERALIST_DEFAULT, 0)


def assert_reply_stdout(testcase, completed, reply):
    # print() adds one trailing newline. Any banner or second line fails.
    testcase.assertEqual(completed.returncode, 0, completed.stderr)
    testcase.assertIn(completed.stdout, (reply, reply + '\n'), completed.stdout)


class DispatcherTokenLimitTest(unittest.TestCase):
    def run_turn(self, env, route):
        with captured_provider(route) as records:
            with patch.dict(os.environ, env, clear=True):
                unload_product()
                try:
                    module = importlib.import_module('agents.dispatcher')
                    dispatcher = module.Dispatcher()
                    init_records = list(records)
                    result = dispatcher.utterance(
                        [('Interlocutor', QUESTION)],
                        spice='tuned',
                    )
                    turn_records = records[len(init_records):]
                    return result, init_records, turn_records
                finally:
                    unload_product()

    def assert_rejected(self, env, variable):
        with captured_provider('specialist') as records:
            with patch.dict(os.environ, env, clear=True):
                unload_product()
                try:
                    with self.assertRaises(RuntimeError) as caught:
                        module = importlib.import_module('agents.dispatcher')
                        module.Dispatcher()
                    self.assertIn(variable, str(caught.exception))
                    self.assertEqual(records, [])
                finally:
                    unload_product()

    def test_unset_specialist_path_uses_defaults(self):
        """R1, R3. Unset sends 8192 on the specialist reply and 200 on the mode classifier."""
        result, init_records, turn = self.run_turn(base_env(), 'specialist')
        self.assertEqual(init_records, [])
        self.assertEqual(result['text'], SPECIALIST_REPLY)
        assert_specialist_turn(self, turn, SPECIALIST_DEFAULT, CLASSIFIER_DEFAULT)

    def test_specialist_override_keeps_classifier_default(self):
        """R1. Only the specialist reply follows SIMULACRUM_SPECIALIST_MAX_TOKENS."""
        env = base_env(**{SPECIALIST_VAR: str(SPECIALIST_OVERRIDE)})
        result, init_records, turn = self.run_turn(env, 'specialist')
        self.assertEqual(init_records, [])
        self.assertEqual(result['text'], SPECIALIST_REPLY)
        assert_specialist_turn(self, turn, SPECIALIST_OVERRIDE, CLASSIFIER_DEFAULT)

    def test_classifier_override_keeps_specialist_default(self):
        """R3. Only classifier calls follow SIMULACRUM_CLASSIFIER_MAX_TOKENS."""
        env = base_env(**{CLASSIFIER_VAR: str(CLASSIFIER_OVERRIDE)})
        result, init_records, turn = self.run_turn(env, 'specialist')
        self.assertEqual(init_records, [])
        self.assertEqual(result['text'], SPECIALIST_REPLY)
        assert_specialist_turn(self, turn, SPECIALIST_DEFAULT, CLASSIFIER_OVERRIDE)

    def test_valid_generalist_limit_is_idle_when_branch_disabled(self):
        """R2, R4. A positive generalist limit is accepted and unused while that branch is off."""
        env = base_env(**{
            SPECIALIST_VAR: str(SPECIALIST_OVERRIDE),
            GENERALIST_VAR: str(GENERALIST_OVERRIDE),
            CLASSIFIER_VAR: str(CLASSIFIER_OVERRIDE),
        })
        result, init_records, turn = self.run_turn(env, 'specialist')
        self.assertEqual(init_records, [])
        self.assertEqual(result['text'], SPECIALIST_REPLY)
        assert_specialist_turn(self, turn, SPECIALIST_OVERRIDE, CLASSIFIER_OVERRIDE)

    def test_minimum_positive_integer_is_sent(self):
        """R1, R3. 1 is a positive integer. 0 is rejected by the invalid-value cases."""
        env = base_env(**{SPECIALIST_VAR: '1', CLASSIFIER_VAR: '1'})
        result, init_records, turn = self.run_turn(env, 'specialist')
        self.assertEqual(init_records, [])
        self.assertEqual(result['text'], SPECIALIST_REPLY)
        assert_specialist_turn(self, turn, 1, 1)

    def test_blank_values_are_unset_on_specialist_path(self):
        """R4. Empty or whitespace-only uses the defaults and still answers."""
        for variable in LIMIT_VARS:
            for blank in BLANK_VALUES:
                with self.subTest(variable=variable, blank=repr(blank)):
                    result, init_records, turn = self.run_turn(
                        base_env(**{variable: blank}),
                        'specialist',
                    )
                    self.assertEqual(init_records, [])
                    self.assertEqual(result['text'], SPECIALIST_REPLY)
                    assert_specialist_turn(
                        self, turn, SPECIALIST_DEFAULT, CLASSIFIER_DEFAULT,
                    )

    def test_generalist_path_uses_defaults(self):
        """R2, R3. The phase classifier sends 200 and the OpenAI reply sends 4096."""
        result, init_records, turn = self.run_turn(generalist_env(), 'generalist')
        self.assertEqual(init_records, [])
        self.assertEqual(result['text'], GENERALIST_REPLY)
        assert_generalist_turn(self, turn, GENERALIST_DEFAULT, CLASSIFIER_DEFAULT)

    def test_generalist_path_uses_overrides(self):
        """R2, R3. Overrides stay on their own calls."""
        env = generalist_env(**{
            SPECIALIST_VAR: str(SPECIALIST_OVERRIDE),
            GENERALIST_VAR: str(GENERALIST_OVERRIDE),
            CLASSIFIER_VAR: str(CLASSIFIER_OVERRIDE),
        })
        result, init_records, turn = self.run_turn(env, 'generalist')
        self.assertEqual(init_records, [])
        self.assertEqual(result['text'], GENERALIST_REPLY)
        assert_generalist_turn(self, turn, GENERALIST_OVERRIDE, CLASSIFIER_OVERRIDE)
        for record in turn:
            self.assertNotEqual(record['body'].get('max_tokens'), SPECIALIST_OVERRIDE)

    def test_blank_generalist_limit_uses_default(self):
        """R2, R4. Whitespace in the generalist variable is the 4096 default."""
        env = generalist_env(**{GENERALIST_VAR: ' \t'})
        result, init_records, turn = self.run_turn(env, 'generalist')
        self.assertEqual(init_records, [])
        self.assertEqual(result['text'], GENERALIST_REPLY)
        assert_generalist_turn(self, turn, GENERALIST_DEFAULT, CLASSIFIER_DEFAULT)

    def test_minimum_positive_generalist_limit_is_sent(self):
        """R2. 1 is a positive integer on the generalist reply."""
        env = generalist_env(**{GENERALIST_VAR: '1', CLASSIFIER_VAR: '1'})
        result, init_records, turn = self.run_turn(env, 'generalist')
        self.assertEqual(init_records, [])
        self.assertEqual(result['text'], GENERALIST_REPLY)
        assert_generalist_turn(self, turn, 1, 1)

    def test_enabled_branch_still_limits_specialist_route(self):
        """R1, R3. Both classifiers share the classifier limit; the specialist reply keeps its own."""
        env = generalist_env(**{
            SPECIALIST_VAR: str(SPECIALIST_OVERRIDE),
            GENERALIST_VAR: str(GENERALIST_OVERRIDE),
            CLASSIFIER_VAR: str(CLASSIFIER_OVERRIDE),
        })
        result, init_records, turn = self.run_turn(env, 'specialist')
        self.assertEqual(init_records, [])
        self.assertEqual(result['text'], SPECIALIST_REPLY)
        assert_both_classifiers(self, turn, SPECIALIST_OVERRIDE, CLASSIFIER_OVERRIDE)

    def test_invalid_values_rejected_before_provider_call(self):
        """R4. abc, 1.5, 0, and -5 name the variable and do not call a provider."""
        for variable in LIMIT_VARS:
            for value in INVALID_VALUES:
                with self.subTest(variable=variable, value=value):
                    self.assert_rejected(base_env(**{variable: value}), variable)

    def test_invalid_value_names_that_variable(self):
        """R4. A bad generalist value is named even when the other limits are valid and the branch is off."""
        env = base_env(**{
            SPECIALIST_VAR: '100',
            GENERALIST_VAR: 'abc',
            CLASSIFIER_VAR: '100',
        })
        self.assert_rejected(env, GENERALIST_VAR)

    def test_invalid_generalist_limit_rejected_when_branch_enabled(self):
        """R4. Enabling the generalist branch does not skip its limit check."""
        self.assert_rejected(generalist_env(**{GENERALIST_VAR: '0'}), GENERALIST_VAR)


class AppTokenLimitTest(unittest.TestCase):
    def test_import_rejects_invalid_limit(self):
        """R4. Importing app builds a Dispatcher, so a bad limit fails the import."""
        with captured_provider('specialist') as records:
            with patch.dict(os.environ, base_env(**{SPECIALIST_VAR: 'abc'}), clear=True):
                unload_product()
                try:
                    with self.assertRaises(RuntimeError) as caught:
                        importlib.import_module('app')
                    self.assertIn(SPECIALIST_VAR, str(caught.exception))
                    self.assertEqual(records, [])
                finally:
                    unload_product()

    def test_chat_sends_configured_limits(self):
        """R1, R3. POST /chat sends the limits read when the app built its Dispatcher."""
        env = base_env(**{
            SPECIALIST_VAR: str(SPECIALIST_OVERRIDE),
            CLASSIFIER_VAR: str(CLASSIFIER_OVERRIDE),
        })
        with captured_provider('specialist') as records:
            with patch.dict(os.environ, env, clear=True):
                unload_product()
                try:
                    app_module = importlib.import_module('app')
                    self.assertEqual(records, [])
                    client = TestClient(app_module.app, base_url='https://testserver')
                    try:
                        response = client.post('/chat', json={'dialog': [
                            {'role': 'Interlocutor', 'text': QUESTION},
                        ]})
                    finally:
                        client.close()
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(str(response.json()['response']).strip(), SPECIALIST_REPLY)
                    assert_specialist_turn(
                        self, records, SPECIALIST_OVERRIDE, CLASSIFIER_OVERRIDE,
                    )
                finally:
                    unload_product()


class CliTokenLimitTest(unittest.TestCase):
    def test_invalid_limit_exits_without_provider_request(self):
        """R4. run.py exits non-zero, names the variable on stderr, and does not call a provider."""
        for variable in LIMIT_VARS:
            with self.subTest(variable=variable):
                with recording_server('specialist') as (server, origin):
                    with tempfile.TemporaryDirectory() as home:
                        completed = run_cli(origin, home, **{variable: 'abc'})
                    records = list(server.records)
                self.assertNotEqual(completed.returncode, 0, completed.stderr)
                self.assertIn(variable, completed.stderr)
                self.assertEqual(records, [])

    def test_unset_cli_reply_uses_default_limits(self):
        """R1, R3, R5. Unset CLI prints the reply, exits 0, and sends the default limits."""
        with recording_server('specialist') as (server, origin):
            with tempfile.TemporaryDirectory() as home:
                completed = run_cli(origin, home)
            records = list(server.records)
        assert_reply_stdout(self, completed, SPECIALIST_REPLY)
        assert_specialist_turn(self, records, SPECIALIST_DEFAULT, CLASSIFIER_DEFAULT)

    def test_cli_sends_overrides(self):
        """R1, R3. The CLI process sends its own specialist and classifier overrides."""
        with recording_server('specialist') as (server, origin):
            with tempfile.TemporaryDirectory() as home:
                completed = run_cli(
                    origin,
                    home,
                    **{
                        SPECIALIST_VAR: str(SPECIALIST_OVERRIDE),
                        CLASSIFIER_VAR: str(CLASSIFIER_OVERRIDE),
                    },
                )
            records = list(server.records)
        assert_reply_stdout(self, completed, SPECIALIST_REPLY)
        assert_specialist_turn(self, records, SPECIALIST_OVERRIDE, CLASSIFIER_OVERRIDE)

    def test_blank_specialist_limit_matches_unset_cli(self):
        """R4, R5. A whitespace specialist limit is unset: exit 0, reply text, default limits."""
        with recording_server('specialist') as (server, origin):
            with tempfile.TemporaryDirectory() as home:
                completed = run_cli(origin, home, **{SPECIALIST_VAR: '   '})
            records = list(server.records)
        assert_reply_stdout(self, completed, SPECIALIST_REPLY)
        assert_specialist_turn(self, records, SPECIALIST_DEFAULT, CLASSIFIER_DEFAULT)


if __name__ == '__main__':
    unittest.main()
