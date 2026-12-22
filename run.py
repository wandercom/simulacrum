#!/usr/bin/env python3
"""Run the bundled Simulacrum dispatcher from a shell or agent tool."""
import argparse
import json
import sys
from pathlib import Path

# Exit status when there is no answer text at all, for any reason: thinking used
# the whole budget, a refusal, or a reply that finished without writing anything.
# A blank answer is never a verdict, so callers checking the exit status or stdout
# must not see success.
EXIT_NO_USABLE_REPLY = 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('question', nargs='?', help='Prompt; reads stdin if omitted')
    parser.add_argument('--history', type=Path, help='JSON array of [role, text] pairs')
    parser.add_argument('--spice', choices=['tuned', 'spicy'], default='tuned')
    args = parser.parse_args()
    question = args.question if args.question is not None else sys.stdin.read()
    if not question.strip():
        parser.error('question must not be empty')
    history = json.loads(args.history.read_text()) if args.history else []
    if not isinstance(history, list) or any(
        not isinstance(turn, list) or len(turn) != 2
        or not all(isinstance(value, str) for value in turn) for turn in history
    ):
        parser.error('history must be a JSON array of [role, text] pairs')
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'fly_v8'))
    from agents.dispatcher import Dispatcher
    dialogue = [(role, text) for role, text in history]
    dialogue.append(('Interlocutor', question))
    out = Dispatcher().utterance(dialogue, spice=args.spice)
    if not out['text'].strip():
        # Nothing usable: no stdout at all, the diagnostic on stderr, nonzero exit.
        if out.get('complete'):
            reason = ('sim: the model finished without writing any text '
                      f"(stop_reason={out.get('stop_reason')}).")
        else:
            reason = incomplete_warning(out)
        print(reason.replace('sim: ', 'sim: no usable reply; ', 1), file=sys.stderr)
        sys.exit(EXIT_NO_USABLE_REPLY)
    # Flush first: under `2>&1` stdout is block-buffered and stderr is not, so the
    # warning would otherwise land before the reply.
    print(out['text'], flush=True)
    if not out.get('complete'):
        print(incomplete_warning(out), file=sys.stderr)


def incomplete_warning(out):
    """One stderr line saying why the reply above is incomplete and what to change."""
    stop_reason = out.get('stop_reason')
    if stop_reason == 'refusal':  # first, even if it was also cut off at the limit
        cut = ', and cut off at the output limit' if out.get('truncated') else ''
        # Collapse the message's line breaks so the warning stays one stderr line.
        said = f' The model said: {" ".join(out["refusal"].split())}' if out.get('refusal') else ''
        return (f'sim: reply was refused partway{cut} (stop_reason=refusal); '
                f'the text above is incomplete.{said}')
    if not out.get('truncated'):
        return (f'sim: reply ended before finishing (stop_reason={stop_reason}); '
                'the text above may be incomplete.')
    if stop_reason == 'model_context_window_exceeded':
        return ('sim: reply was cut off because the dialog filled the model context window; '
                'shorten the dialog or --history.')
    limit, ceiling = out.get('max_tokens'), out.get('max_tokens_ceiling')
    if ceiling is not None and limit is not None and limit >= ceiling:
        return (f'sim: reply was cut off at the {limit}-token output limit, the most sim can '
                'request without streaming; ask for the rest in a follow-up.')
    variable = ('SIMULACRUM_GENERALIST_MAX_TOKENS' if out.get('agent') == 'v7-bare'
                else 'SIMULACRUM_SPECIALIST_MAX_TOKENS')
    return (f"sim: reply was cut off at the {limit}-token output limit; "
            f'set {variable} higher for a complete reply.')


if __name__ == '__main__':
    main()
