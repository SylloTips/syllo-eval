"""Runs Strands Evals' evaluators for the Strands Evals baseline (``strands_baseline.py``), which starts it with the
Python of the Strands environment (``.venv-strands``, see ``scripts/setup-strands.sh``). Each judge call that an
evaluator makes goes back to the baseline, which sends it to the shared judge model.

An evaluator judges through Strands' own Gemini model, given a client of this file instead of Google's. The model
formats each judge call as it would for Gemini; the client sends that request to the baseline, and gives the model the
response that comes back, as Google's client would give it the response of a streamed call: one chunk.

Messages are JSON, one per line. The baseline sends a check, ``{op: 'check', id, evaluator, case, model}``, and the
reply to each judge call, ``{op: 'judged', id, call, response}`` or ``{op: 'judged', id, call, error}``. The worker
sends ``{op: 'ready', strands_evals, strands_agents, python}`` once Strands is loaded, ``{op: 'judge', id, call,
request}`` for each judge call, and then the evaluator's outputs, ``{op: 'result', id, outputs}``, or ``{op: 'failed',
id, error}`` when it raises. Each check runs in a thread of its own. The worker exits when its input ends.
"""

import asyncio
import json
import os
import platform
import sys
import threading
import traceback
from collections.abc import AsyncIterator
from concurrent.futures import Future
from importlib.metadata import version
from types import SimpleNamespace
from typing import Any

# Only the messages go to the real stdout. Anything else written there, by Python or by a library, goes to stderr, so
# it cannot break a message. Strands is loaded after this switch.
_messages = os.fdopen(os.dup(sys.stdout.fileno()), 'w', encoding='utf-8')
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
sys.stdout = sys.stderr

from google.genai import types  # noqa: E402
from openai.types.chat import ChatCompletion  # noqa: E402
from strands.models.gemini import GeminiModel  # noqa: E402
from strands.models.openai import OpenAIModel  # noqa: E402
from strands_evals.evaluators import CorrectnessEvaluator, GoalSuccessRateEvaluator  # noqa: E402
from strands_evals.types.evaluation import EvaluationData  # noqa: E402

EVALUATORS: dict[str, Any] = {'correctness': CorrectnessEvaluator, 'goal_success_rate': GoalSuccessRateEvaluator}

_send_lock = threading.Lock()
# The judge calls waiting for their reply, by (check id, call number).
_pending: dict[tuple[int, int], Future[dict[str, Any]]] = {}


def send(message: dict[str, Any]) -> None:
  line = json.dumps(message)
  with _send_lock:
    _messages.write(line + '\n')
    _messages.flush()


class JudgeCallError(Exception):
  """The baseline did not answer a judge call; Strands does not retry it, so the check fails."""


class _Models:
  """The ``models`` of Google's async client, with the one call that Strands' Gemini model makes to judge."""

  def __init__(self, check_id: int):
    self._check_id = check_id
    self._calls = 0

  async def generate_content_stream(self, **request: Any) -> AsyncIterator[types.GenerateContentResponse]:
    # Strands formats its request as JSON for Gemini's API: the model, the contents and the config.
    return _chunks(types.GenerateContentResponse.model_validate(await self._judged(request)))

  async def create(self, **request: Any) -> ChatCompletion:
    return ChatCompletion.model_validate(await self._judged(request))

  async def _judged(self, request: dict[str, Any]) -> dict[str, Any]:
    self._calls += 1
    key = (self._check_id, self._calls)
    future: Future[dict[str, Any]] = Future()
    _pending[key] = future
    send({'op': 'judge', 'id': self._check_id, 'call': self._calls, 'request': request})
    reply = await asyncio.wrap_future(future)
    if 'error' in reply:
      raise JudgeCallError(reply['error'])
    response: dict[str, Any] = reply['response']
    return response


async def _chunks(response: types.GenerateContentResponse) -> AsyncIterator[types.GenerateContentResponse]:
  yield response


def _client(check_id: int) -> Any:
  """Google's client as Strands' Gemini model uses it, on the Gemini API: judge calls go to the baseline."""
  return SimpleNamespace(vertexai=False, aio=SimpleNamespace(models=_Models(check_id)))


def run_check(message: dict[str, Any]) -> None:
  check_id = message['id']
  try:
    if message.get('openai'):
      client = SimpleNamespace(chat=SimpleNamespace(completions=_Models(check_id)))
      model: Any = OpenAIModel(client=client, **message['model'])
    else:
      model = GeminiModel(client=_client(check_id), **message['model'])
    evaluator = EVALUATORS[message['evaluator']](model=model)
    outputs = evaluator.evaluate(EvaluationData[str, str].model_validate(message['case']))
  except Exception as error:
    send({'op': 'failed', 'id': check_id, 'error': ''.join(traceback.format_exception_only(error)).strip()})
  else:
    send({'op': 'result', 'id': check_id, 'outputs': [output.model_dump(mode='json') for output in outputs]})


def answer_judge_call(message: dict[str, Any]) -> None:
  future = _pending.pop((message['id'], message['call']), None)
  if future is None:
    print(f'Strands worker: no pending judge call {message["id"]}:{message["call"]}', file=sys.stderr)
  else:
    future.set_result(message)


def main() -> None:
  send(
    {
      'op': 'ready',
      'strands_evals': version('strands-agents-evals'),
      'strands_agents': version('strands-agents'),
      'python': platform.python_version(),
    }
  )
  for line in sys.stdin:
    if not line.strip():
      continue
    message = json.loads(line)
    if message['op'] == 'check':
      threading.Thread(target=run_check, args=(message,), daemon=True).start()
    elif message['op'] == 'judged':
      answer_judge_call(message)
    else:
      print(f'Strands worker: unknown message {message["op"]}', file=sys.stderr)
  _messages.flush()
  # Checks still waiting for a reply never get one: exit without waiting for their threads.
  os._exit(0)


if __name__ == '__main__':
  main()
