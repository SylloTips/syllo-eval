"""The sources an answer cites, found among the retrieved items that hold their content."""

from dataclasses import dataclass

from syllo_eval.evaluation.metric_support.retrieved_context import RetrievedItem
from syllo_eval.model import Span
from syllo_eval.trace_semantics import RetrievalItem


@dataclass(frozen=True, slots=True)
class CitedSource:
  """One entry of the answer's citation list, numbered from 1 in list order, with the retrieved items it names."""

  number: int
  citation: str
  items: tuple[RetrievalItem, ...]

  @property
  def found(self) -> bool:
    return bool(self.items)

  def render_summary(self) -> str:
    """One line naming the source, without its content: enough to tell which inline citations name it."""
    line = f'Source {self.number}: citation "{self.citation}"'
    if not self.items:
      return f'{line}, not found among the retrieved items'
    titles = dict.fromkeys(item.title for item in self.items if item.title)
    return line + ''.join(f', titled "{title}"' for title in titles)

  def render_for_prompt(self) -> str:
    """The source with the content of its items; call it only for a found source."""
    header = f'Source {self.number} (citation "{self.citation}")'
    if len(self.items) == 1:
      return f'{header}\n{RetrievedItem(self.items[0]).render_for_prompt()}'
    # Labelled items, so that a source made of several items reads as one source.
    count = len(self.items)
    return f'{header}, made of {count} retrieved items:\n' + '\n'.join(
      f'Item {index} of {count} in source {self.number}:\n{RetrievedItem(item).render_for_prompt()}'
      for index, item in enumerate(self.items, start=1)
    )


def cited_sources(span: Span) -> list[CitedSource]:
  """Find each citation of the span's answer among the span's retrieved items.

  A citation names the items whose ``id`` equals it or, when no item has that id, the items whose ``document_id``
  equals it. Every available result set of the span is searched, whatever its kind and stage, since an answer can cite
  any item the agent read.
  """
  answer = span.semantics.answer
  if answer is None:
    return []
  items = _available_items(span)
  return [
    CitedSource(number=number, citation=citation, items=_named_items(citation, items))
    for number, citation in enumerate(answer.citations, start=1)
  ]


def cited_sources_skip_reason(span: Span) -> str | None:
  """Why the trace does not show what the cited sources contain, or None when it does.

  A citation that no retrieved item matches is a source the agent did not retrieve, and so supports no claim. That
  holds only when the span records its retrieval in full: with no result set, or with one that is unavailable or was
  not attempted, the source may be among the items the trace does not show.
  """
  sources = cited_sources(span)
  if any(item.content is None for source in sources for item in source.items):
    return 'Retrieved items the answer cites do not contain the content required by this metric.'
  if any(not source.found for source in sources) and not _retrieval_fully_observed(span):
    return 'Trace does not provide the retrieved items the answer cites.'
  return None


def _available_items(span: Span) -> list[RetrievalItem]:
  """The items of every available result set, each once, even when several stages list it."""
  seen: set[tuple[str, str | None]] = set()
  items: list[RetrievalItem] = []
  for result in span.semantics.retrieval:
    if result.availability != 'available':
      continue
    for item in result.items:
      key = (item.id, item.content)
      if key not in seen:
        seen.add(key)
        items.append(item)
  return items


def _named_items(citation: str, items: list[RetrievalItem]) -> tuple[RetrievalItem, ...]:
  if not citation.strip():
    return ()
  by_id = tuple(item for item in items if item.id == citation)
  return by_id or tuple(item for item in items if item.document_id == citation)


def _retrieval_fully_observed(span: Span) -> bool:
  results = span.semantics.retrieval
  return bool(results) and all(result.availability == 'available' for result in results)
