import asyncio
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from syllo_eval.evaluation.metric_support.sample_sharing import share_in_sample
from syllo_eval.evaluation.metrics.contracts import sample_cache


@contextmanager
def _sample() -> Iterator[dict[Any, Any]]:
  cache: dict[Any, Any] = {}
  token = sample_cache.set(cache)
  try:
    yield cache
  finally:
    sample_cache.reset(token)


class _Run:
  """Counts its runs; each run waits for ``release`` and then returns its number or raises ``error``."""

  def __init__(self, error: Exception | None = None):
    self.runs = 0
    self.cancelled = 0
    self.error = error
    self.release = asyncio.Event()

  async def __call__(self) -> int:
    self.runs += 1
    number = self.runs
    try:
      await self.release.wait()
    except asyncio.CancelledError:
      self.cancelled += 1
      raise
    if self.error is not None:
      raise self.error
    return number


class ShareInSampleTest(unittest.IsolatedAsyncioTestCase):
  async def test_without_a_sample_every_call_runs_and_receives_its_own_result(self) -> None:
    run = _Run()
    run.release.set()

    self.assertEqual(await share_in_sample('key', run, receiver='a'), (1, 'a'))
    self.assertEqual(await share_in_sample('key', run, receiver='b'), (2, 'b'))

  async def test_calls_of_one_sample_with_one_key_share_a_run_and_name_its_first_receiver(self) -> None:
    run, other = _Run(), _Run()
    with _sample():
      first = asyncio.create_task(share_in_sample('key', run, receiver='a'))
      second = asyncio.create_task(share_in_sample('key', run, receiver='b'))
      different_key = asyncio.create_task(share_in_sample('other', other, receiver='c'))
      await asyncio.sleep(0)
      run.release.set()
      other.release.set()
      results = await asyncio.gather(first, second, different_key)
      later = await share_in_sample('key', run, receiver='d')

    self.assertEqual(results, [(1, 'a'), (1, 'a'), (1, 'c')])
    self.assertEqual(later, (1, 'a'))
    self.assertEqual((run.runs, other.runs), (1, 1))

  async def test_a_failed_run_fails_every_waiter_and_a_later_call_runs_again(self) -> None:
    run = _Run(RuntimeError('provider down'))
    with _sample():
      waiters = [asyncio.create_task(share_in_sample('key', run, receiver=name)) for name in ('a', 'b')]
      await asyncio.sleep(0)
      run.release.set()
      outcomes = await asyncio.gather(*waiters, return_exceptions=True)
      run.error = None
      retried = await share_in_sample('key', run, receiver='c')

    self.assertEqual([str(outcome) for outcome in outcomes], ['provider down', 'provider down'])
    self.assertEqual(retried, (2, 'c'))

  async def test_the_run_is_cancelled_only_with_its_last_waiter(self) -> None:
    run = _Run()
    with _sample():
      first = asyncio.create_task(share_in_sample('key', run, receiver='a'))
      second = asyncio.create_task(share_in_sample('key', run, receiver='b'))
      await asyncio.sleep(0)
      first.cancel()
      await asyncio.gather(first, return_exceptions=True)
      self.assertEqual(run.cancelled, 0)
      run.release.set()
      self.assertEqual(await second, (1, 'b'))

      run.release.clear()
      only = asyncio.create_task(share_in_sample('new-key', run, receiver='c'))
      await asyncio.sleep(0)
      only.cancel()
      await asyncio.gather(only, return_exceptions=True)
      self.assertEqual(run.cancelled, 1)
      run.release.set()
      retried = await share_in_sample('new-key', run, receiver='d')

    self.assertTrue(first.cancelled() and only.cancelled())
    self.assertEqual(retried, (3, 'd'))


if __name__ == '__main__':
  unittest.main()
