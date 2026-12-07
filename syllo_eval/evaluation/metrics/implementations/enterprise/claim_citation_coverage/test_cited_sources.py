import unittest

from syllo_eval.evaluation.metrics.implementations.enterprise.claim_citation_coverage.cited_sources import (
  cited_sources,
  cited_sources_skip_reason,
)
from syllo_eval.evaluation.metrics.test_support import span
from syllo_eval.trace_semantics import Answer, RetrievalItem, RetrievalResult

CONTENT_REASON = 'Retrieved items the answer cites do not contain the content required by this metric.'
MISSING_REASON = 'Trace does not provide the retrieved items the answer cites.'


def _answer(*citations: str) -> Answer:
  return Answer(text='Refunds take 14 days [1].', citations=list(citations))


class CitedSourcesTest(unittest.TestCase):
  def test_a_citation_names_items_by_id_before_document_id_across_every_available_result_set(self) -> None:
    chunk_one = RetrievalItem(id='chunk-1', document_id='refund-policy', content='Refunds take 14 days.')
    chunk_two = RetrievalItem(id='chunk-2', document_id='refund-policy', content='Refunds go to the card.')
    named_like_a_document = RetrievalItem(id='refund-policy', document_id='handbook', content='Refund policy.')
    target = span(
      answer=_answer('chunk-1', 'refund-policy', 'handbook', 'faq', ' '),
      retrieval=[
        RetrievalResult(kind='snippet', stage='retrieved', items=[chunk_one, chunk_two]),
        # The same item in a later stage is one item; an item of another kind can be cited too.
        RetrievalResult(kind='snippet', stage='selected', items=[chunk_one]),
        RetrievalResult(kind='document', stage='generation_context', items=[named_like_a_document]),
        RetrievalResult(kind='snippet', stage='reranked', availability='unavailable', reason='not exported'),
      ],
    )

    sources = cited_sources(target)

    self.assertEqual([source.number for source in sources], [1, 2, 3, 4, 5])
    self.assertEqual([source.citation for source in sources], ['chunk-1', 'refund-policy', 'handbook', 'faq', ' '])
    self.assertEqual(sources[0].items, (chunk_one,))
    self.assertEqual(sources[1].items, (named_like_a_document,))
    self.assertEqual(sources[2].items, (named_like_a_document,))
    self.assertEqual([source.found for source in sources], [True, True, True, False, False])

  def test_a_document_citation_finds_the_copy_of_an_item_that_records_its_document_id(self) -> None:
    untagged = RetrievalItem(id='chunk-1', content='Refunds take 14 days.')
    tagged = untagged.model_copy(update={'document_id': 'refund-policy'})
    target = span(
      answer=_answer('refund-policy'),
      retrieval=[
        RetrievalResult(kind='snippet', stage='retrieved', items=[untagged]),
        RetrievalResult(kind='snippet', stage='selected', items=[tagged]),
      ],
    )

    self.assertEqual(cited_sources(target)[0].items, (tagged,))

  def test_a_citation_keeps_the_title_that_any_copy_of_its_item_records(self) -> None:
    untitled = RetrievalItem(id='chunk-1', content='Refunds take 14 days.')
    titled = untitled.model_copy(update={'title': 'Refunds'})
    for first, later in ((titled, untitled), (untitled, titled)):
      with self.subTest(first_title=first.title):
        target = span(
          answer=_answer('chunk-1'),
          retrieval=[
            RetrievalResult(kind='snippet', stage='retrieved', items=[first]),
            RetrievalResult(kind='snippet', stage='selected', items=[later]),
          ],
        )

        self.assertEqual(cited_sources(target)[0].items, (titled,))

  def test_a_source_renders_as_one_source_whatever_its_number_of_items(self) -> None:
    items = [
      RetrievalItem(id='chunk-1', document_id='policy', title='Refunds', location='p. 2', content='14 days.'),
      RetrievalItem(id='chunk-2', document_id='policy', title='Refunds', content='Card only.'),
      RetrievalItem(id='faq-1', title='FAQ', content='Ask us.'),
    ]
    target = span(answer=_answer('policy', 'faq-1', 'faq'), retrieval=[RetrievalResult(kind='snippet', items=items)])

    several, single, unknown = cited_sources(target)

    self.assertEqual(
      several.render_for_prompt(),
      'Source 1 (citation "policy"), made of 2 retrieved items:\n'
      'Item 1 of 2 in source 1:\n'
      'retrieved_id: chunk-1\ndocument_id: policy\ntitle: Refunds\nlocation: p. 2\ncontent:\n14 days.\n'
      'Item 2 of 2 in source 1:\n'
      'retrieved_id: chunk-2\ndocument_id: policy\ntitle: Refunds\nlocation: \ncontent:\nCard only.',
    )
    self.assertEqual(
      single.render_for_prompt(),
      'Source 2 (citation "faq-1")\nretrieved_id: faq-1\ndocument_id: faq-1\ntitle: FAQ\nlocation: \ncontent:\nAsk us.',
    )
    self.assertEqual(
      [source.render_summary() for source in (several, single, unknown)],
      [
        'Source 1: citation "policy", titled "Refunds"',
        'Source 2: citation "faq-1", titled "FAQ"',
        'Source 3: citation "faq", not found among the retrieved items',
      ],
    )

  def test_skip_reasons_require_the_content_of_cited_items_and_retrieval_observed_in_full(self) -> None:
    with_content = RetrievalItem(id='a', content='A.')
    without_content = RetrievalItem(id='b')
    available = RetrievalResult(kind='snippet', items=[with_content, without_content])
    unavailable = RetrievalResult(kind='document', availability='not_attempted')
    cases = [
      ('cited items have content', _answer('a'), [available], None),
      ('a cited item lacks content', _answer('a', 'b'), [available], CONTENT_REASON),
      ('an item lacking content is not cited', _answer('a'), [available, unavailable], None),
      ('a source missing from full retrieval cites nothing', _answer('a', 'faq'), [available], None),
      ('a source may be in retrieval the trace lacks', _answer('a', 'faq'), [available, unavailable], MISSING_REASON),
      ('no retrieval at all', _answer('faq'), [], MISSING_REASON),
      ('no citations need no retrieval', _answer(), [], None),
    ]
    for name, answer, retrieval, expected in cases:
      with self.subTest(name):
        self.assertEqual(cited_sources_skip_reason(span(answer=answer, retrieval=retrieval)), expected)

    self.assertEqual(cited_sources(span(retrieval=[available])), [])


if __name__ == '__main__':
  unittest.main()
