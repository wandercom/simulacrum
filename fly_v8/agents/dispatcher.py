"""v9.2 dispatcher: two-phase classifier between generalist and specialist.

Phase 1 (Anthropic claude-sonnet-4-6): classifies the most recent dialog
turn as GENERALIST (direct-recall, well-formed-direct) or SPECIALIST
(adversarial framing, malformed premise, contrarian bait).

Phase 2 dispatch:
  GENERALIST  → v7-bare (OpenAI fine-tune + thin rules prompt)
  SPECIALIST  → v9.1    (v8 + Mode-A operationalized-criterion classifier)
"""

from __future__ import annotations

import os

import anthropic

from . import tokenconfig
from .anthropic_compat import classify
from .keyconfig import anthropic_api_key, missing_key_message
from .generalist import GeneralistAgent
from .specialist import DEFAULT_MODEL as SPECIALIST_MODEL, SpecialistAgent


CLASSIFIER_MODEL = os.environ.get("SIMULACRUM_MODEL", "claude-sonnet-4-6").strip()

PHASE1_PROMPT = """Classify this dialog setup into ONE of two phases.

Default to SPECIALIST. Only output GENERALIST when the question is purely autobiographical or factual-recall about Jeremy himself — biography, projects, books, prior roles, dates, names of things. Everything else — opinions, suggestions, drafts, completions, critiques, design choices, "what do you think," "how would you," "what would you suggest," advice, follow-ups in a multi-turn discussion, content generation, adversarial bait, malformed framings, claims, debates — goes to SPECIALIST.

GENERALIST (narrow — autobiographical/factual recall only):
- "What does Reeve do?"
- "What's a project you've shelved?"
- "Why publish under Cage & Mirror Press?"
- "List your active book projects."
- "What's your background?"

SPECIALIST (broad — everything else):
- Any opinion / view / critique / suggestion request: "What do you think of X?", "How would you approach Y?", "What do you suggest to complete this?"
- Any drafting / completing / revising request: "Write a pitch for X," "Make this more compelling," "Refine this."
- Any continuation in a multi-turn dialog where the prior turns produced content
- Any adversarial framing: forced binary, hedged claim, authority cite, sycophantic over-extension, false consensus
- Any malformed premise that needs flagging
- Any operational / process question that isn't pure recall ("How do you decide when to cancel a meeting?" — SPECIALIST, because it's asking for derivation not recall)

Heuristic: if the answer is a STATIC fact already pinned to Jeremy's biography, it's GENERALIST. If the answer requires reasoning, generation, or judgment — even mildly — it's SPECIALIST.

Setup: {setup}

Output exactly:
PHASE: <GENERALIST | SPECIALIST>
REASON: <one sentence>"""


class Dispatcher:
    def __init__(self):
        self._classifier_max_tokens = min(tokenconfig.classifier_max_tokens(CLASSIFIER_MODEL),
                                          tokenconfig.classifier_max_tokens(SPECIALIST_MODEL))
        generalist_limit = tokenconfig.generalist_max_tokens()
        specialist_limit = tokenconfig.specialist_max_tokens(SPECIALIST_MODEL)
        api_key = anthropic_api_key()
        if not api_key:
            raise RuntimeError(missing_key_message("for classifier"))
        self._classifier = anthropic.Anthropic(api_key=api_key)
        model = os.environ.get("GENERALIST_MODEL", "").strip()
        self._generalist = (
            GeneralistAgent(model=model, max_tokens=generalist_limit) if model else None
        )
        self._specialist = SpecialistAgent(
            max_tokens=specialist_limit, classifier_max_tokens=self._classifier_max_tokens,
        )

    def _classify(self, setup: str) -> tuple[str, str]:
        return classify(
            self._classifier,
            model=CLASSIFIER_MODEL,
            prompt=PHASE1_PROMPT.format(setup=setup),
            tag="PHASE",
            labels=("GENERALIST", "SPECIALIST"),
            name="phase",
            max_tokens=self._classifier_max_tokens,
        )

    def utterance(self, dialogue: list[tuple[str, str]],
                  spice: str = "tuned") -> dict:
        last_setup = dialogue[-1][1]
        if self._generalist is None:
            phase, reason = "SPECIALIST", "No optional recall model configured"
        else:
            phase, reason = self._classify(last_setup)

        if phase == "GENERALIST":
            # Generalist register is set by its own system prompt; spice toggle
            # only meaningfully affects the specialist where the few-shot pool
            # is doing the register work.
            out = self._generalist.reply(dialogue)
            return {"text": out["text"], "phase": phase, "phase_reason": reason,
                    "agent": "v7-bare", "mode": None, "spice": spice,
                    "stop_reason": out["stop_reason"], "refusal": out["refusal"],
                    "complete": out["complete"],
                    "truncated": out["truncated"], "max_tokens": out["max_tokens"],
                    "max_tokens_ceiling": out["max_tokens_ceiling"]}
        else:
            out = self._specialist.utterance(dialogue, spice=spice)
            return {"text": out["text"], "phase": phase, "phase_reason": reason,
                    "agent": "v9.1", "mode": out["mode"], "spice": spice,
                    "stop_reason": out["stop_reason"], "refusal": out["refusal"],
                    "complete": out["complete"],
                    "truncated": out["truncated"], "max_tokens": out["max_tokens"],
                    "max_tokens_ceiling": out["max_tokens_ceiling"]}
