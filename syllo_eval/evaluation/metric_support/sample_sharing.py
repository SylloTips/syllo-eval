"""One awaited result shared by the metric computations of a sample."""

import asyncio
from collections.abc import Callable, Coroutine, Hashable
from dataclasses import dataclass
from typing import Any

from syllo_eval.evaluation.metrics.contracts import sample_cache


@dataclass
class _SharedRun:
  task: asyncio.Task[Any]
  waiters: int = 0
  first_receiver: str | None = None


async def share_in_sample[Result](
  key: Hashable, run: Callable[[], Coroutine[Any, Any, Result]], *, receiver: str
) -> tuple[Result, str]:
  """Run ``run`` once for all the computations of a sample that ask for ``key``, and return its result.

  Also returns the name of the first computation that received the result. That computation reports the usage of the
  run, and the others report none, so that the usage is counted once. Without a sample cache, as when ``compute`` is
  called directly, ``run`` runs for this computation alone. A run that failed or was cancelled is not reused, and a run
  is cancelled once no computation waits for it any more.
  """
  cache = sample_cache.get(None)
  if cache is None:
    return await run(), receiver
  shared = cache.get(key)
  if not isinstance(shared, _SharedRun) or _abandoned(shared.task):
    shared = cache[key] = _SharedRun(asyncio.create_task(run()))
  shared.waiters += 1
  try:
    result = await asyncio.shield(shared.task)
  except asyncio.CancelledError:
    if shared.waiters == 1 and not shared.task.done():
      shared.task.cancel()
      await asyncio.gather(shared.task, return_exceptions=True)
    raise
  finally:
    shared.waiters -= 1
  if shared.first_receiver is None:
    shared.first_receiver = receiver
  return result, shared.first_receiver


def _abandoned(task: asyncio.Task[Any]) -> bool:
  if not task.done():
    return task.cancelling() > 0
  return task.cancelled() or task.exception() is not None
