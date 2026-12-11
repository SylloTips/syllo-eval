"""Exact label quotas: a dataset's plan holds exactly the counts that its weights give, not a random draw of them.

A plan is a list of rows, one per run, each a dict of factor values. ``rows_for`` starts it from the main label, and
``assign`` adds one factor at a time, to every row or to the rows that a condition selects, optionally balanced within
groups of rows: the counts are exact within each group. ``finish`` shuffles the plan and numbers the runs, so that
neither the order nor the ids of the runs give their labels away. When shares change after runs were generated,
``assign`` can give new rows what the quotas leave around the runs that are kept.
"""

import random
from collections import Counter
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import Any, TypeVar

Row = dict[str, Any]
K = TypeVar('K', bound=Hashable)


def exact_counts(total: int, weights: Mapping[K, float]) -> dict[K, int]:
  """Split ``total`` in proportion to ``weights`` by largest remainder; ties go to the earlier key."""
  if total < 0:
    raise ValueError(f'The total must not be negative, got {total}')
  if not weights or any(weight < 0 for weight in weights.values()) or sum(weights.values()) <= 0:
    raise ValueError(f'Weights must be non-negative with a positive sum, got {dict(weights)}')
  scale = sum(weights.values())
  shares = {key: total * weight / scale for key, weight in weights.items()}
  counts = {key: int(share) for key, share in shares.items()}
  order = sorted(weights, key=lambda key: (-(shares[key] - counts[key]), list(weights).index(key)))
  for key in order[: total - sum(counts.values())]:
    counts[key] += 1
  return counts


def rows_for(field: str, total: int, weights: Mapping[Any, float]) -> list[Row]:
  return [{field: value} for value, count in exact_counts(total, weights).items() for _ in range(count)]


def assign(
  rows: Sequence[Row],
  field: str,
  weights: Mapping[Any, float] | Callable[[Row], Mapping[Any, float]],
  rng: random.Random,
  *,
  where: Callable[[Row], bool] | None = None,
  within: Callable[[Row], Hashable] | None = None,
  fixed: Sequence[Row] = (),
) -> None:
  """Set ``field`` on the rows that ``where`` selects, with exact counts within each group that ``within`` forms.

  ``weights`` can depend on the group, as a function of its first row: conditional factors, such as the kind of an
  unsupported claim, which only a label that has one needs.

  ``fixed`` rows, such as runs already generated from an earlier plan, keep their values but count toward the quotas
  of their groups: the rows take the values that the quotas leave. Fixed rows that hold more of a value than its quota
  raise a ``ValueError``.
  """
  groups: dict[Hashable, list[Row]] = {}
  held: dict[Hashable, Counter[Any]] = {}
  for row in rows:
    if where is None or where(row):
      groups.setdefault(within(row) if within else None, []).append(row)
  for row in fixed:
    if where is None or where(row):
      held.setdefault(within(row) if within else None, Counter())[row[field]] += 1
  for key, group in groups.items():
    group_weights = weights(group[0]) if callable(weights) else weights
    taken = held.get(key, Counter())
    total = len(group) + taken.total()
    # Equal remainders go to the earlier values: a shuffled order spreads them over the groups. Fixed rows put first
    # the values that they leave the least room in.
    order = list(group_weights)
    rng.shuffle(order)
    if taken:
      scale = sum(group_weights.values())
      order.sort(key=lambda value: total * group_weights[value] / scale - taken[value])
    counts = exact_counts(total, {value: group_weights[value] for value in order})
    if any(count > counts.get(value, 0) for value, count in taken.items()):
      raise ValueError(f'The fixed rows of group {key!r} hold more {field} values than its quotas: {dict(taken)}')
    values = [value for value, count in counts.items() for _ in range(count - taken[value])]
    rng.shuffle(values)
    for row, value in zip(group, values):
      row[field] = value


def finish(rows: list[Row], prefix: str, rng: random.Random) -> list[Row]:
  """Shuffle the rows, then number them ``prefix-001`` on and give each a seed for its own random choices."""
  rows = list(rows)
  rng.shuffle(rows)
  width = max(3, len(str(len(rows))))
  return [
    {'run_id': f'{prefix}-{index:0{width}d}', 'seed': rng.randrange(2**32), **row} for index, row in enumerate(rows, 1)
  ]


def tally(rows: Sequence[Row], *fields: str) -> dict[tuple[Any, ...], int]:
  """How many rows have each combination of the fields' values, for the plan's report."""
  counts: dict[tuple[Any, ...], int] = {}
  for row in rows:
    key = tuple(row.get(field) for field in fields)
    counts[key] = counts.get(key, 0) + 1
  return dict(sorted(counts.items(), key=lambda item: tuple(str(value) for value in item[0])))
