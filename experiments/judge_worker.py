"""The worker process of a baseline framework whose dependencies cannot share the experiments' environment.

Promptfoo runs on Node.js (``promptfoo_worker/``), and Strands Evals in a Python environment of its own
(``strands_runtime/``). Each runs its framework's checks in a worker process, one per run, and sends each judge call of
a check back to Python, which answers it with the shared judge model.

Messages are JSON, one per line, on the worker's stdin and stdout; whatever the worker writes to stderr is logged.
Python sends a check, ``{op: 'check', id, ...}``, and the reply to each judge call, ``{op: 'judged', id, call, ...}``,
with an ``error`` instead when the judge failed. The worker sends ``{op: 'ready', ...}`` once its framework is loaded,
``{op: 'judge', id, call, ...}`` for each judge call, and then the check's result, ``{op: 'result', id, ...}``, or
``{op: 'failed', id, error}`` when the check raises. It exits when its input ends.
"""

import asyncio
import json
import logging
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from itertools import count
from pathlib import Path
from typing import Any, ClassVar

logger = logging.getLogger(__name__)

# A judge call can hold every document or step of a unit, so a message can be far longer than asyncio's default line
# limit.
_LINE_LIMIT = 256 * 1024 * 1024
_START_SECONDS = 120
_STOP_SECONDS = 10


class WorkerError(RuntimeError):
  """The worker stopped, or a check failed in its framework."""

  def __init__(self, message: str, *, usage: dict[str, int] | None = None):
    super().__init__(message)
    self.usage = usage


class JudgeWorker:
  """The worker of a run: it runs a framework's checks and passes each of their judge calls back to the caller.

  The checks of concurrent units share it, and each check answers its own judge calls in its own task. A subclass
  names its framework, the runtime that runs the worker and how to set them up, and checks the ``ready`` message.
  """

  framework: ClassVar[str]
  runtime: ClassVar[str]
  setup: ClassVar[str]
  error: ClassVar[type[WorkerError]] = WorkerError

  def __init__(self, process: asyncio.subprocess.Process):
    self._process = process
    self._ids = count(1)
    self._inboxes: dict[int, asyncio.Queue[dict[str, Any]]] = {}
    self._ready: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
    self._exited: WorkerError | None = None
    self._stderr: deque[str] = deque(maxlen=20)
    self._write_lock = asyncio.Lock()
    self._logs = asyncio.create_task(self._read_logs())
    self._messages = asyncio.create_task(self._read_messages())

  async def run_check(
    self, check: Mapping[str, Any], answer: Callable[[dict[str, Any]], Awaitable[Mapping[str, Any]]]
  ) -> dict[str, Any]:
    """Send ``check`` and answer each of its judge calls with ``answer``, which returns the fields of the reply to the
    call's message. Return the check's last message: its ``result``, or ``failed`` when the framework raised.

    An answer that raises fails the check with its error, once the framework is done with it; a later judge call of
    the same check gets an error reply, without an answer."""
    if self._exited is not None:
      raise self._exited
    check_id = next(self._ids)
    inbox: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    self._inboxes[check_id] = inbox
    error: Exception | None = None
    call: int | None = None
    try:
      await self._send({**check, 'op': 'check', 'id': check_id})
      while True:
        message = await inbox.get()
        if message['op'] == 'judge':
          call = message['call']
          reply: dict[str, Any] = {'op': 'judged', 'id': check_id, 'call': call}
          if error is None:
            try:
              reply.update(await answer(message))
            except Exception as exc:
              error = exc
          if error is not None:
            reply['error'] = f'{type(error).__name__}: {error}'
          await self._send(reply)
          call = None
        elif error is not None:
          raise error
        elif message['op'] in ('result', 'failed'):
          return message
        else:
          raise self.error(message['error'])
    finally:
      del self._inboxes[check_id]
      if call is not None and self._exited is None:
        # Cancelled while the judge answered: the framework still finishes the check, and its result is dropped.
        self._write({'op': 'judged', 'id': check_id, 'call': call, 'error': 'cancelled'})

  def check_ready(self, ready: dict[str, Any]) -> None:
    """Raise ``ValueError`` when the worker's ``ready`` message shows it cannot run the pinned release."""

  async def _started(self) -> None:
    """Wait until the framework is loaded, and check what the worker runs."""
    try:
      ready = await asyncio.wait_for(asyncio.shield(self._ready), _START_SECONDS)
    except (WorkerError, TimeoutError) as error:
      reason = str(error) or f'{self.framework} did not load within {_START_SECONDS} seconds'
      raise ValueError(f'The {self.framework} worker did not start: {reason}. {self.setup}') from error
    self.check_ready(ready)

  async def _send(self, message: dict[str, Any]) -> None:
    async with self._write_lock:
      self._write(message)
      stdin = self._process.stdin
      assert stdin is not None
      try:
        await stdin.drain()
      except ConnectionError as error:
        # The worker exited: its exit, with its last logs, says why.
        await asyncio.wait({self._messages}, timeout=_STOP_SECONDS)
        raise self._exited or self.error(f'the {self.framework} worker stopped reading its input') from error

  def _write(self, message: dict[str, Any]) -> None:
    stdin = self._process.stdin
    assert stdin is not None
    # Once the worker's input is closed, nothing more reaches it, and a waiting check fails when it exits.
    if not stdin.is_closing():
      stdin.write(json.dumps(message).encode() + b'\n')

  async def _read_messages(self) -> None:
    stdout = self._process.stdout
    assert stdout is not None
    try:
      while line := await stdout.readline():
        message = json.loads(line)
        if message['op'] == 'ready':
          self._ready.set_result(message)
        elif (inbox := self._inboxes.get(message['id'])) is not None:
          inbox.put_nowait(message)
        elif message['op'] == 'judge':
          # A check given up, as a cancelled unit's is: the framework still finishes it.
          self._write({'op': 'judged', 'id': message['id'], 'call': message['call'], 'error': 'cancelled'})
    except BaseException:
      # Without its messages no check can finish, so the worker stops, and every waiting check fails.
      self._kill()
      raise
    finally:
      returncode = await self._process.wait()
      await asyncio.gather(self._logs, return_exceptions=True)
      logs = ' | '.join(self._stderr) or 'no output on stderr'
      self._exited = self.error(f'the {self.framework} worker exited with code {returncode} ({logs})')
      if not self._ready.done():
        self._ready.set_exception(self._exited)
      for inbox in self._inboxes.values():
        inbox.put_nowait({'op': 'exited', 'error': str(self._exited)})

  async def _read_logs(self) -> None:
    stderr = self._process.stderr
    assert stderr is not None
    while line := await stderr.readline():
      if text := line.decode(errors='replace').rstrip():
        self._stderr.append(text)
        logger.warning('%s: %s', self.framework, text)

  async def _stop(self) -> None:
    """Stop the worker: it exits when its input ends, and is killed if it is still running after a few seconds."""
    stdin = self._process.stdin
    assert stdin is not None
    stdin.close()
    try:
      await asyncio.wait_for(asyncio.shield(self._process.wait()), _STOP_SECONDS)
    except TimeoutError:
      pass
    finally:
      self._kill()
      await asyncio.gather(self._messages, self._logs, return_exceptions=True)
      if self._ready.done() and not self._ready.cancelled():
        # Mark a start failure that nobody waited for as seen.
        self._ready.exception()

  def _kill(self) -> None:
    if self._process.returncode is None:
      with suppress(ProcessLookupError):
        self._process.kill()


@asynccontextmanager
async def open_worker[Worker: JudgeWorker](
  worker_class: type[Worker], command: Sequence[str], *, cwd: Path, env: Mapping[str, str]
) -> AsyncIterator[Worker]:
  """Start a worker with ``command``, wait until its framework is loaded, and stop it at the end, on failure too."""
  try:
    process = await asyncio.create_subprocess_exec(
      *command,
      stdin=asyncio.subprocess.PIPE,
      stdout=asyncio.subprocess.PIPE,
      stderr=asyncio.subprocess.PIPE,
      cwd=cwd,
      env=dict(env),
      limit=_LINE_LIMIT,
    )
  except OSError as error:
    raise ValueError(f'{worker_class.runtime} did not start ({command[0]}): {error}. {worker_class.setup}') from error
  worker = worker_class(process)
  try:
    await worker._started()
    yield worker
  finally:
    await worker._stop()
