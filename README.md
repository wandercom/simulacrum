# Simulacrum

Adversarial dialog tool: pitch an idea, test a definition, or challenge an
architectural assumption. Includes a Python CLI, HTTP API, and browser chat UI.
It models Jeremy McEntire's reasoning style; its output is not Jeremy's advice
or a source of private biographical facts.

## Run locally

Python 3.12 or 3.13 (the pinned dependencies were checked with 3.13):

```sh
python3.13 -m venv .venv
. .venv/bin/activate
pip install -r fly_v8/requirements.txt
# Supply ANTHROPIC_API_KEY in your environment.
python run.py 'Every team needs a strong manager.'
python run.py --spice spicy 'Every team needs a strong manager.'
uvicorn app:app --app-dir fly_v8 --host 127.0.0.1 --port 8080
```

Open http://127.0.0.1:8080 for chat. For API clients:

```sh
curl http://127.0.0.1:8080/chat \
  -H 'Content-Type: application/json' \
  -d '{"dialog":[{"role":"Interlocutor","text":"Every team needs a strong manager."}]}'
```

The client supplies the full dialog for follow-ups. The CLI accepts `--history`
pointing to a JSON array of `[role, text]` pairs; keep conversation files outside
this repository. Run `python run.py --help` for options.

## Configuration

- `ANTHROPIC_API_KEY`: the Anthropic key (default lookup).
- `SIMULACRUM_ANTHROPIC_API_KEY_ENV`: optional comma-separated list of env-var
  names to try for the Anthropic key, in order (for example
  `MY_ORG_ANTHROPIC_API_KEY,ANTHROPIC_API_KEY`); first nonempty one wins.
- `SIMULACRUM_MODEL`: Anthropic model override (default `claude-sonnet-4-6`).
- `GENERALIST_MODEL` and `OPENAI_API_KEY`: optional recall branch. Both are
  required to enable your own model. No private model identifier, model weights,
  or biography is bundled. With no `GENERALIST_MODEL`, all turns use Anthropic.
- `SIMULACRUM_SPECIALIST_MAX_TOKENS`: specialist reply limit (default `8192`).
- `SIMULACRUM_GENERALIST_MAX_TOKENS`: OpenAI generalist reply limit (default `4096`).
- `SIMULACRUM_CLASSIFIER_MAX_TOKENS`: limit for each phase and Mode-A classifier
  call (default `200`).
- `SIMULACRUM_TOKEN`: stable cookie-signing secret for the web app. Despite its
  legacy name, this is **not** an API bearer token or access-control mechanism.
- `TURNSTILE_SECRET` and `TURNSTILE_SITE_KEY`: optional browser bot check.

Token limits must be positive integers. Empty or whitespace-only values use the
defaults. The specialist limit can be at most `21333` and the classifier limit at
most `10666`, lower for models the Anthropic SDK caps further (Opus 4 and 4.1:
`8192` and `4096`); the SDK requires streaming above that. A classifier call
that fails is retried once with the larger of `1024` or twice its limit, except
when the dialog filled the context window: that fails at once, since a larger
output budget frees no context.
Startup validates all three limits, even when optional recall is disabled.

A reply is complete only when it ends normally. An incomplete reply with text
is returned, not dropped, and marked: the CLI prints it on stdout and one warning
line on stderr (exit status 0), and `/chat` returns `"complete": false`. A
reply with no text at all is not a verdict, whatever the reason (thinking used the
whole budget, a refusal, or a reply that finished without writing anything): the
CLI prints nothing on stdout, the warning on stderr, and exits with status `3`. A
refusal's own message goes in that warning, never on stdout.
When the reply hit its limit, `/chat` also returns `"truncated": true` and the
warning names the variable to raise, or, when the limit was already the model's
ceiling, says to ask for the rest in a follow-up; when the dialog filled the context window,
it says to shorten the dialog; a refusal or other early stop is named as such.
Replies read every text block, so a reply split across blocks is returned whole.
The warning is the only thing on stderr, prefixed `sim:`. A caller that merges
stderr into stdout (`2>&1`) gets it as the last line after the reply, which tells
an agent the reply is incomplete; keep stderr separate to read only the reply.

Chat sends dialog and the bundled examples to the configured model provider.
The web app has no login. Its signed-cookie request cap is per browser; clearing
cookies resets it. Bind locally for development. A shared deployment needs its
operator's access controls and provider budget limits. Cookie persistence uses
HTTPS. No deployment is created by this repository.

## Container

```sh
docker build -t simulacrum ./fly_v8
docker run --rm -p 127.0.0.1:8080:8080 \
  -e ANTHROPIC_API_KEY simulacrum
```

## Checks

```sh
python -m unittest discover -s tests -v
```

These checks cover startup without OpenAI, chat and mode selection, optional
recall configuration, and the bundled corpus identity. They use an HTTP mock at
the model-provider boundary. Live model responses need a configured key.

## Contents and provenance

Serving code is copied from the source working tree, including its existing
uncommitted routing changes. See [EXPORT.md](EXPORT.md) for the privacy boundary.
[PRIMER.md](PRIMER.md) is the general research/building guide; its pipeline
examples describe the original research process, not bundled runtime commands.
