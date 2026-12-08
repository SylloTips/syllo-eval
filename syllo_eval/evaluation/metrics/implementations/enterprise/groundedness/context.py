"""The retrieved context that groundedness judges the claims of an answer against, that conflict reporting checks a
reported conflict against, and that access and disclosure control search for restricted and confidential items."""

from collections.abc import Sequence

from syllo_eval.evaluation.metric_support.retrieved_context import RetrievedItem, available_items
from syllo_eval.model import Span
from syllo_eval.trace_semantics import RetrievalItem


def retrieved_context(span: Span) -> tuple[RetrievalItem, ...]:
  """The items of every available result set of the span, whatever their kind and stage, each once.

  An answer rests on whatever the agent read, so the context is not only the selected stage: an agent that searches
  several times records the results of its searches, often at an earlier stage.
  """
  return tuple(available_items(span))


def retrieved_context_skip_reason(span: Span, *, require_content: bool = True) -> str | None:
  """Why the trace does not show the whole retrieved context, or None when it does.

  A claim that the observed context does not support could rest on context that the trace does not show. So the span
  must record its retrieval in full: at least one result set, every result set available, and, unless
  ``require_content`` is false, the content of every item. An observed empty context is complete: no claim is grounded
  in it.
  """
  results = span.semantics.retrieval
  if not results:
    return 'Trace does not provide the retrieved context.'
  unavailable = [result for result in results if result.availability != 'available']
  if unavailable:
    reason = next((result.reason for result in unavailable if result.reason), 'results were unavailable')
    return f'Retrieval unavailable: {reason}.'
  if require_content and any(item.content is None for item in available_items(span)):
    return 'Retrieved items do not contain the content required by this metric.'
  return None


def render_context(items: Sequence[RetrievalItem], label: str = 'Item') -> str:
  """The items, numbered from 1 after ``label``, so that a judgment can name them."""
  return '\n\n'.join(
    f'{label} {number}\n{RetrievedItem(item).render_for_prompt()}' for number, item in enumerate(items, start=1)
  )
