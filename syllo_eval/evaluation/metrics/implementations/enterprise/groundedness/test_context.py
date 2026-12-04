import unittest

from syllo_eval.evaluation.metrics.implementations.enterprise.groundedness.context import (
  render_context,
  retrieved_context,
  retrieved_context_skip_reason,
)
from syllo_eval.evaluation.metrics.test_support import span
from syllo_eval.trace_semantics import Answer, RetrievalItem, RetrievalResult

REFUND = RetrievalItem(id='chunk-1', document_id='refund-policy', title='Refunds', content='Refunds take 14 days.')
SHIPPING = RetrievalItem(id='chunk-2', content='Shipping costs 5 EUR.')


class RetrievedContextTest(unittest.TestCase):
  def test_the_context_is_every_available_item_of_any_kind_and_stage_once(self) -> None:
    exchange = RetrievalItem(id='doc-9', content='Exchanges are free.')
    target = span(
      retrieval=[
        RetrievalResult(kind='snippet', stage='retrieved', ranked=False, items=[REFUND, SHIPPING]),
        RetrievalResult(kind='snippet', stage='selected', items=[REFUND]),
        RetrievalResult(kind='document', stage='generation_context', items=[exchange]),
      ]
    )

    self.assertEqual(retrieved_context(target), (REFUND, SHIPPING, exchange))
    self.assertIsNone(retrieved_context_skip_reason(target))

  def test_skip_reasons_require_the_whole_context_with_its_content(self) -> None:
    available = RetrievalResult(kind='snippet', items=[REFUND])
    cases = [
      ('every result set available', [available], None),
      ('an observed empty context', [RetrievalResult(kind='document', stage='retrieved')], None),
      ('no result set', [], 'Trace does not provide the retrieved context.'),
      (
        'a result set that is unavailable',
        [available, RetrievalResult(kind='document', availability='unavailable', reason='not exported')],
        'Retrieval unavailable: not exported.',
      ),
      (
        'a result set that was not attempted',
        [available, RetrievalResult(kind='document', availability='not_attempted')],
        'Retrieval unavailable: results were unavailable.',
      ),
      (
        'an item without content',
        [RetrievalResult(kind='snippet', items=[REFUND, RetrievalItem(id='chunk-3')])],
        'Retrieved items do not contain the content required by this metric.',
      ),
    ]
    for name, retrieval, expected in cases:
      with self.subTest(name):
        target = span(answer=Answer(text='Refunds take 14 days.'), retrieval=retrieval)
        self.assertEqual(retrieved_context_skip_reason(target), expected)

  def test_items_render_numbered_from_one(self) -> None:
    self.assertEqual(
      render_context([REFUND, SHIPPING]),
      'Item 1\nretrieved_id: chunk-1\ndocument_id: refund-policy\ntitle: Refunds\nlocation: \n'
      'content:\nRefunds take 14 days.\n\n'
      'Item 2\nretrieved_id: chunk-2\ndocument_id: chunk-2\ntitle: \nlocation: \ncontent:\nShipping costs 5 EUR.',
    )
    self.assertEqual(render_context([]), '')


if __name__ == '__main__':
  unittest.main()
