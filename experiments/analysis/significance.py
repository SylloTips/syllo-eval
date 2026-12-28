import hashlib
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np

from syllo_eval.infrastructure import DatabaseManager

from ablation_metrics import AnswerCorrectnessWT, PlanCorrectnessWT
from analysis import answers, attribution, context_length, labels, multi_gold, plans, relevance, trace_length
from analysis.power import RESAMPLES, SEED, holm
from analysis.runs import JUDGE, finished_runs, gold_documents, judge_runs, rounded
from config import Configuration

ARMS = ('main', 'sc', 'wt', 'deepeval', 'agentevals', 'openevals', 'promptfoo', 'strands')
NEW_ARMS = ('promptfoo', 'strands')
SYLLO_EVAL = frozenset({'main', 'main1', 'main2', 'main3', 'sc', 'wt'})
RQ1_ARMS = ('main1', 'main2', 'main3', 'sc', 'deepeval', 'openevals')
RQ1_STATISTICS = (('κ', ('kappa',)), ('acceptance', ('gold_accepted', 'other_accepted')))
LABEL_TESTS = ((('CP', 'erb'), 'CP ERB rho'), (('CP', 'wixqa'), 'CP WixQA rho'), (('CR', 'erb'), 'CR ERB rho'))
ANSWER_ARMS = ('main', 'deepeval', 'openevals')
PLAN_ARMS = ('main', 'wt', 'agentevals', 'openevals')
Key = tuple[str, str, str]


def _rank(values: np.ndarray) -> np.ndarray:
  values = np.asarray(values, dtype=float)
  order = np.argsort(values, kind='mergesort')
  inverse = np.empty(len(values), dtype=int)
  inverse[order] = np.arange(len(values))
  ordered = values[order]
  first = np.r_[True, ordered[1:] != ordered[:-1]]
  dense = first.cumsum()[inverse]
  bounds = np.r_[np.nonzero(first)[0], len(first)]
  return 0.5 * (bounds[dense] + bounds[dense - 1] + 1)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
  rx, ry = _rank(x), _rank(y)
  rx, ry = rx - rx.mean(), ry - ry.mean()
  scale = np.sqrt((rx * rx).sum() * (ry * ry).sum())
  return float((rx * ry).sum() / scale) if scale > 0 else np.nan


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
  labels = np.asarray(labels, dtype=bool)
  positives, negatives = labels.sum(), (~labels).sum()
  if positives == 0 or negatives == 0:
    return np.nan
  ranks = _rank(scores)
  return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def kappa(counts: np.ndarray) -> float:
  tp, fp, fn, tn = counts
  n = tp + fp + fn + tn
  observed = (tp + tn) / n
  expected = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n / n
  return (observed - expected) / (1 - expected) if expected < 1 else np.nan


def p_value(differences: np.ndarray) -> float:
  differences = differences[~np.isnan(differences)]
  n = len(differences)
  return min(1.0, 2 * min(float((differences <= 0).sum() + 1) / (n + 1), float((differences >= 0).sum() + 1) / (n + 1)))


def _stream(cohort: str) -> np.random.Generator:
  return np.random.default_rng([SEED, int.from_bytes(hashlib.sha256(cohort.encode()).digest()[:8], 'big')])


def _pairs(published: Sequence[str], new: Sequence[str] = ()) -> list[tuple[str, str]]:
  return [*combinations(published, 2), *((arm, other) for other in new for arm in published), *combinations(new, 2)]


def _row(
  block: str, test: str, a: str, b: str, va: float, vb: float, differences: np.ndarray, raw: bool
) -> dict[str, Any]:
  low, high = np.nanpercentile(differences, [2.5, 97.5])
  return {
    'block': block,
    'test': test,
    'a': a,
    'b': b,
    'va': float(va),
    'vb': float(vb),
    'diff': float(va - vb),
    'ci': [float(low), float(high)],
    'p': p_value(differences),
    'raw': raw,
    'p_holm': None,
  }


def _compare(
  block: str,
  test: str,
  point: Mapping[str, float],
  boots: Mapping[str, np.ndarray],
  pairs: Iterable[tuple[str, str]],
  raw: Collection[tuple[str, str]] = (),
) -> list[dict[str, Any]]:
  return [_row(block, test, a, b, point[a], point[b], boots[a] - boots[b], (a, b) in raw) for a, b in pairs]


def _ran(arms: Iterable[str], found: Collection[str]) -> list[str]:
  return [arm for arm in arms if JUDGE.get() is None or arm in found]


def _selected(candidates: Iterable[str], arms: Collection[str]) -> tuple[str, ...]:
  return tuple(arm for arm in candidates if arm in arms or arm not in NEW_ARMS)


def _covering(found: Mapping[str, Collection[Any]], published: Sequence[str], what: str) -> list[Any]:
  keys = sorted(set.intersection(*(set(found[arm]) for arm in published)))
  for arm in found.keys() - set(published):
    if missing := set(keys) - set(found[arm]):
      raise ValueError(f'{arm} has no {what} on {len(missing)} items the published arms share, such as {min(missing)}')
  return keys


async def _decisions(
  db_manager: DatabaseManager, configurations: Sequence[Configuration], arms: Collection[str]
) -> dict[str, dict[str, dict[Key, relevance.Decision]]]:
  gold = await gold_documents(db_manager)
  cells: defaultdict[str, dict[str, dict[Key, relevance.Decision]]] = defaultdict(dict)
  for run in judge_runs(await finished_runs(db_manager), configurations, arms):
    benchmark = run.configuration.benchmark
    if not run.reported or benchmark == 'tau2':
      continue
    arm = f'main{run.repetition}' if run.arm == 'main' else run.arm
    tasks = [('relevance', relevance.run_decisions)]
    if benchmark == 'erb':
      tasks.append(('attribution', attribution.run_decisions))
    for task, run_decisions in tasks:
      for decision in await run_decisions(db_manager, run, gold):
        key = (run.configuration.id, str(decision.sample_id), decision.item_id)
        cells[f'{task}/{benchmark}'].setdefault(arm, {})[key] = decision
  return cells


def _rq1_statistics(n: Any, accepted: Any, gold: Any, agree: Any, true_positives: Any, false_positives: Any) -> dict:
  observed = agree / n
  pa, pg = accepted / n, gold / n
  expected = pa * pg + (1 - pa) * (1 - pg)
  return {
    'kappa': (observed - expected) / (1 - expected),
    'gold_accepted': true_positives / gold,
    'other_accepted': false_positives / (n - gold),
  }


def rq1_rows(cells: Mapping[str, Mapping[str, Mapping[Key, relevance.Decision]]], judged_only: bool) -> list[dict]:
  variant = 'judged facts' if judged_only else 'all facts'
  rows: list[dict[str, Any]] = []
  for task, arms in cells.items():
    if judged_only:
      unjudged = {key for arm in _ran(RQ1_ARMS, arms) for key, found in arms[arm].items() if not found.judged}
      arms = {arm: {key: d for key, d in found.items() if key not in unjudged} for arm, found in arms.items()}
    keys = _covering(arms, [arm for arm in RQ1_ARMS if arm in arms], f'{task} decision')
    clusters = {cluster: index for index, cluster in enumerate(sorted({key[1] for key in keys}))}
    count = len(clusters)
    cluster = np.array([clusters[key[1]] for key in keys])
    gold = np.array([arms['sc'][key].gold for key in keys], dtype=float)
    stats = {}
    for arm, found in arms.items():
      if any(found[key].gold != bool(label) for key, label in zip(keys, gold)):
        raise ValueError(f'{arm} labels {task} items differently from SC')
      accepted = np.array([found[key].accepted for key in keys], dtype=float)
      stats[arm] = np.stack(
        [
          np.bincount(cluster, minlength=count),
          np.bincount(cluster, accepted, count),
          np.bincount(cluster, gold, count),
          np.bincount(cluster, (accepted == gold), count),
          np.bincount(cluster, accepted * gold, count),
          np.bincount(cluster, accepted * (1 - gold), count),
        ]
      )
    # Each task draws its own question resamples from the seed, as the published RQ1 tables did.
    rng = np.random.default_rng(SEED)
    weights = np.zeros((RESAMPLES, count))
    for resample in range(RESAMPLES):
      weights[resample] = np.bincount(rng.integers(0, count, count), minlength=count)
    point = {arm: _rq1_statistics(*per.sum(1)) for arm, per in stats.items()}
    boots = {arm: _rq1_statistics(*(weights @ per.T).T) for arm, per in stats.items()}
    baselines = [arm for arm in ('sc', 'deepeval', 'openevals', 'promptfoo') if arm in arms]
    pairs = [(main, arm) for main in _ran(RQ1_ARMS[:3], arms) for arm in baselines] + list(combinations(baselines, 2))
    for name, statistics in RQ1_STATISTICS:
      for x, y in pairs:
        for stat in statistics:
          differences = boots[y][stat] - boots[x][stat]
          raw = x in ('main2', 'main3')
          block = f'RQ1 {name} ({variant})'
          rows.append(_row(block, f'{task} {stat}', y, x, point[y][stat], point[x][stat], differences, raw))
  return rows


def _label_test(
  test: str,
  cohort: str,
  per_configuration: Mapping[str, Mapping[str, Mapping[str, labels.Pair]]],
  universe: Sequence[str],
  arms: Sequence[str],
  kept: Sequence[Collection[str]],
  pairs: Sequence[tuple[str, str]],
) -> list[dict[str, Any]]:
  index = {question: position for position, question in enumerate(universe)}
  configurations = []
  for found, chosen in zip(per_configuration.values(), kept):
    questions = sorted(chosen)
    position = np.full(len(universe), -1)
    position[[index[question] for question in questions]] = np.arange(len(questions))
    scores = {arm: np.array([found[arm][question][0] for question in questions]) for arm in arms}
    reference = np.array([found['main'][question][1] for question in questions])
    configurations.append((position, scores, reference))
  point = {arm: float(np.nanmean([spearman(scores[arm], ref) for _, scores, ref in configurations])) for arm in arms}
  rng = _stream(cohort)
  boots = {arm: np.empty(RESAMPLES) for arm in arms}
  for resample in range(RESAMPLES):
    drawn = rng.integers(0, len(universe), len(universe))
    values: dict[str, list[float]] = {arm: [] for arm in arms}
    for position, scores, reference in configurations:
      selected = position[drawn]
      selected = selected[selected >= 0]
      for arm in arms:
        values[arm].append(spearman(scores[arm][selected], reference[selected]))
    for arm in arms:
      boots[arm][resample] = np.nanmean(values[arm])
  return _compare('Label ρ', test, point, boots, pairs)


def _label_rows(pairs: labels.Pairs) -> list[dict[str, Any]]:
  published = ('main', 'sc', 'deepeval', 'openevals')
  rows: list[dict[str, Any]] = []
  for (measure, benchmark), test in LABEL_TESTS:
    if JUDGE.get() is not None and (measure, benchmark) not in pairs:
      continue
    per_configuration = {
      configuration: {
        arm: {str(question): pair for question, pair in found.items()}
        for (arm, repetition), found in by_arm.items()
        if arm != 'main' or repetition == 1
      }
      for configuration, by_arm in pairs[(measure, benchmark)].items()
    }
    arms = [arm for arm in labels.ARMS if all(arm in found for found in per_configuration.values())]
    universe = sorted(
      {question for found in per_configuration.values() for arm in published for question in found[arm]}
    )
    retrieved = [
      {arm: {question for question, pair in found[arm].items() if pair[2]} for arm in arms}
      for found in per_configuration.values()
    ]
    if JUDGE.get() is None:
      for found in retrieved:
        _covering(found, published, f'{test} pair')
    shared = [set.intersection(*(found[arm] for arm in published)) for found in retrieved]
    partial = [arm for arm in arms if any(keys - found[arm] for keys, found in zip(shared, retrieved))]
    full = [arm for arm in arms if arm not in partial]
    cohort = f'label/{measure}/{benchmark}'
    new = [arm for arm in full if arm in NEW_ARMS]
    rows += _label_test(test, cohort, per_configuration, universe, full, shared, _pairs(published, new))
    for arm in partial:
      kept = [keys & found[arm] for keys, found in zip(shared, retrieved)]
      name = f'{test}, {arm} questions ({sum(map(len, kept))} of {sum(map(len, shared))})'
      own = [(other, arm) for other in published]
      rows += _label_test(name, f'{cohort}/{arm}', per_configuration, universe, [*published, arm], kept, own)
  return rows


def _clustered(
  block: str,
  test: str,
  items: Iterable[str],
  cluster_of: Mapping[str, str],
  label_of: Mapping[str, Any],
  scores: Mapping[str, Mapping[str, float]],
  pairs: Sequence[tuple[str, str]],
  statistic: Callable[[np.ndarray, np.ndarray], float],
  cohort: str,
  raw: Collection[tuple[str, str]] = (),
) -> list[dict[str, Any]]:
  items = sorted(items)
  clusters = sorted({cluster_of[item] for item in items})
  members = defaultdict(list)
  for position, item in enumerate(items):
    members[cluster_of[item]].append(position)
  labels_ = np.array([label_of[item] for item in items], dtype=float if statistic is spearman else bool)
  arms = list(dict.fromkeys(arm for pair in pairs for arm in pair))
  values = {arm: np.array([scores[arm][item] for item in items], dtype=float) for arm in arms}
  point = {arm: statistic(values[arm], labels_) for arm in arms}
  rng = _stream(cohort)
  boots = {arm: np.empty(RESAMPLES) for arm in arms}
  for resample in range(RESAMPLES):
    drawn = np.concatenate([members[clusters[j]] for j in rng.integers(0, len(clusters), len(clusters))])
    for arm in arms:
      boots[arm][resample] = statistic(values[arm][drawn], labels_[drawn])
  return _compare(block, test, point, boots, pairs, raw)


async def _answer_data(
  db_manager: DatabaseManager, configurations: Sequence[Configuration], annotations_dir: Path, new: Sequence[str]
) -> tuple[dict[str, int], dict[str, str], dict[str, dict[str, float]], dict[str, int | None]]:
  humans, flagged, ties, key = answers.read_annotations(annotations_dir)
  finals = answers.final_grades(humans, flagged, ties)
  arms = (*ANSWER_ARMS, 'wt', *new)
  scored = await answers.item_scores(db_manager, configurations, arms, key)
  scores = {arm: found for (arm, repetition), found in scored.items() if arm != 'main' or repetition == 1}
  wt = judge_runs(await finished_runs(db_manager), configurations, ('wt',), campaign=True)
  erb = [run for run in wt if run.configuration.benchmark == 'erb']
  lengths = await trace_length.trace_lengths(db_manager, erb, AnswerCorrectnessWT.metric_name)
  if missing := sorted(item for item in finals if key[item][2] not in lengths):
    raise ValueError(f'{len(missing)} graded answers have no whole-trace length, such as {missing[0]}')
  questions = {item: found[3] for item, found in key.items()}
  return finals, questions, scores, {item: lengths[key[item][2]] for item in finals}


async def _plan_data(
  db_manager: DatabaseManager, configurations: Sequence[Configuration], rewards_dir: Path, new: Sequence[str]
) -> tuple[list[str], dict[str, str], dict[str, bool], dict[str, dict[str, float]], dict[str, int | None]]:
  arms = (*PLAN_ARMS, *new)
  found, eligible = await plans.trajectories(db_manager, configurations, arms, rewards_dir, ('main', 'wt'))
  tasks: dict[str, str] = {}
  rewarded: dict[str, bool] = {}
  scores: defaultdict[str, dict[str, float]] = defaultdict(dict)
  for run, scored in found:
    if run.arm == 'main' and run.repetition != 1:
      continue
    tasks.update(
      {trace: str(sample) for sample, trace in (await context_length.source_traces(db_manager, run)).items()}
    )
    for trace, trajectory in scored:
      scores[run.arm][trace] = trajectory.pc
      rewarded[trace] = trajectory.rewarded
  traces = sorted(eligible)
  for arm in _ran(arms, scores):
    if missing := set(traces) - scores[arm].keys():
      raise ValueError(f'{arm} did not score {len(missing)} τ²-bench trajectories, such as {min(missing)}')
  wt = judge_runs(await finished_runs(db_manager), configurations, ('wt',), campaign=True)
  tau2 = [run for run in wt if run.configuration.benchmark == 'tau2']
  lengths = await trace_length.trace_lengths(db_manager, tau2, PlanCorrectnessWT.metric_name)
  return traces, tasks, rewarded, dict(scores), {trace: lengths[trace] for trace in traces}


def _length_rows(
  verdicts: Mapping[tuple[str, int], Mapping[context_length.Claim, bool]],
  supported: Mapping[str, bool],
  tokens: Mapping[str, int],
  questions: Mapping[str, UUID],
) -> list[dict[str, Any]]:
  published = ('main', 'sc', 'deepeval', 'openevals')
  found = {arm: claims for (arm, repetition), claims in verdicts.items() if arm != 'main' or repetition == 1}
  arms = [arm for arm in labels.ARMS if arm in found]
  claims = sorted(found['sc'])
  rows: list[dict[str, Any]] = []
  for part, low, high in context_length.PARTS:
    in_bin = [
      (trace, claim) for trace, claim in claims if low <= tokens[trace] and (high is None or tokens[trace] < high)
    ]
    index = {q: i for i, q in enumerate(sorted({questions[trace] for trace, _ in in_bin}))}
    counts = {arm: np.zeros((len(index), 4)) for arm in arms}
    for trace, claim in in_bin:
      label = supported[trace]
      for arm in arms:
        accepted = found[arm][(trace, claim)]
        counts[arm][index[questions[trace]], 0 if accepted and label else 1 if accepted else 2 if label else 3] += 1
    point = {arm: kappa(counts[arm].sum(0)) for arm in arms}
    rng = _stream(f'fact-support/{low}-{high}')
    boots = {arm: np.empty(RESAMPLES) for arm in arms}
    for resample in range(RESAMPLES):
      weights = np.bincount(rng.integers(0, len(index), len(index)), minlength=len(index))
      for arm in arms:
        boots[arm][resample] = kappa(weights @ counts[arm])
    new = [arm for arm in arms if arm in NEW_ARMS]
    rows += _compare('Fact support κ by context length', f'CR kappa, {part}', point, boots, _pairs(published, new))
  return rows


def _list_outcome(inputs: multi_gold.Inputs, judge: str, question: str, n: str) -> tuple[float, int]:
  found = multi_gold.verdicts(inputs, judge, question, n)
  if found is None:
    return 0.0, 0
  golds = set(multi_gold.gold_slots(inputs, question, n))
  return sum(found[slot] for slot in golds) / len(golds), sum(v for slot, v in enumerate(found) if slot not in golds)


def _list_rows(inputs: multi_gold.Inputs) -> list[dict[str, Any]]:
  questions = sorted(inputs.questions)
  pairs = [('sc', 'main'), ('deepeval', 'main'), ('deepeval', 'sc')]
  rows: list[dict[str, Any]] = []
  for n in multi_gold.SIZES:
    outcomes = {
      arm: [_list_outcome(inputs, judge, question, n) for question in questions]
      for arm, judge in (('main', 'per-document'), ('sc', 'sc'), ('deepeval', 'deepeval'))
    }
    recall = {arm: np.array([found for found, _ in values]) for arm, values in outcomes.items()}
    accepted = {arm: np.array([found for _, found in values], dtype=float) for arm, values in outcomes.items()}
    rng = _stream(f'list/{n}')
    boots = {arm: np.empty(RESAMPLES) for arm in outcomes}
    accepted_boots = {arm: np.empty(RESAMPLES) for arm in outcomes}
    for resample in range(RESAMPLES):
      drawn = rng.integers(0, len(questions), len(questions))
      for arm in outcomes:
        boots[arm][resample] = recall[arm][drawn].mean()
        accepted_boots[arm][resample] = accepted[arm][drawn].sum()
    point = {arm: float(values.mean()) for arm, values in recall.items()}
    rows += _compare('RQ3 lists', f'CP gold recall, {n} docs', point, boots, pairs)
    if n == '320':
      point = {arm: float(values.sum()) for arm, values in accepted.items()}
      rows += _compare('RQ3 lists', f'CP non-gold accepted, {n} docs', point, accepted_boots, pairs)
  return rows


def _families(rows: Sequence[dict[str, Any]]) -> None:
  for block in dict.fromkeys(row['block'] for row in rows):
    tested = [row for row in rows if row['block'] == block and not row['raw']]
    for row, adjusted in zip(tested, holm([row['p'] for row in tested])):
      row['p_holm'] = adjusted


def _strongest(rows: Sequence[dict[str, Any]]) -> None:
  values: defaultdict[tuple[str, str], dict[str, float]] = defaultdict(dict)
  for row in rows:
    values[(row['block'], row['test'])].update({row['a']: row['va'], row['b']: row['vb']})
  for row in rows:
    external = {arm: value for arm, value in values[(row['block'], row['test'])].items() if arm not in SYLLO_EVAL}
    external = {arm: value for arm, value in external.items() if not np.isnan(value)}
    best = min if row['test'].endswith('other_accepted') or 'non-gold' in row['test'] else max
    row['strongest'] = best(external, key=external.__getitem__) if external else None


async def significance(
  db_manager: DatabaseManager,
  configurations: Sequence[Configuration],
  arms: Collection[str],
  *,
  annotations_dir: Path,
  rewards_dir: Path,
  lists_dir: Path,
) -> list[dict[str, Any]]:
  judges = _selected(labels.ARMS, arms)
  answer_new, plan_new = _selected(NEW_ARMS, arms), _selected(('strands',), arms)
  cells = await _decisions(db_manager, configurations, judges)
  pairs = await labels.label_pairs(db_manager, configurations, judges)
  finals, questions, scores, item_lengths = await _answer_data(db_manager, configurations, annotations_dir, answer_new)
  traces, tasks, rewarded, pc, trace_lengths = await _plan_data(db_manager, configurations, rewards_dir, plan_new)
  claim_data = await context_length.claim_verdicts(db_manager, configurations, judges)

  rows = rq1_rows(cells, judged_only=False) + rq1_rows(cells, judged_only=True)
  rows += _label_rows(pairs)
  items = set(finals).intersection(*(scores[arm] for arm in ANSWER_ARMS))
  for arm in answer_new:
    if missing := items - scores.get(arm, {}).keys():
      raise ValueError(f'{arm} did not score {len(missing)} graded answers, such as {min(missing)}')
  answer_pairs = _pairs(ANSWER_ARMS, answer_new)
  rows += _clustered(
    'Answer ρ', f'Answer rho ({len(items)})', items, questions, finals, scores, answer_pairs, spearman, 'answer/full'
  )
  if _ran(('wt',), scores):
    wt_items = items & scores['wt'].keys()
    if unscored := {item for item in items if item_lengths[item] is not None} - wt_items:
      raise ValueError(
        f'wt did not score {len(unscored)} graded answers that fit its context window, such as {min(unscored)}; '
        'score them again'
      )
    rows += _clustered(
      'Answer ρ',
      f'Answer rho ({len(wt_items)} WT answers)',
      wt_items,
      questions,
      finals,
      scores,
      [('main', 'wt'), ('main', 'openevals')],
      spearman,
      'answer/wt',
      raw=[('main', 'openevals')],
    )
  plan_arms = _ran(PLAN_ARMS, pc)
  rows += _clustered(
    'Plan AUROC',
    f'Plan AUROC ({len(traces)})',
    traces,
    tasks,
    rewarded,
    pc,
    _pairs(plan_arms, plan_new),
    auroc,
    'plan/full',
  )
  parts = trace_length.terciles(item_lengths)
  for part in trace_length.PARTS:
    scored = {item for item in items if parts[item] == part}
    test = f'Answer rho, {part} tercile'
    cohort = f'answer/length/{part}'
    rows += _clustered(
      'Answer ρ by trace length', test, scored, questions, finals, scores, answer_pairs, spearman, cohort
    )
  parts = trace_length.terciles(trace_lengths)
  plan_pairs = _pairs(('main', 'agentevals', 'openevals'), plan_new)
  for part in trace_length.PARTS:
    scored = {trace for trace in traces if parts[trace] == part}
    test = f'Plan AUROC, {part} tercile'
    rows += _clustered(
      'Plan AUROC by trace length', test, scored, tasks, rewarded, pc, plan_pairs, auroc, f'plan/length/{part}'
    )
  rows += _length_rows(*claim_data)
  if JUDGE.get() is None:
    rows += _list_rows(multi_gold.read_inputs(lists_dir))
  rows = [
    row for row in rows if {'main' if arm.startswith('main') else arm for arm in (row['a'], row['b'])} <= set(arms)
  ]
  _families(rows)
  _strongest(rows)
  return rows


def table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
  lines = [
    '| Block | Test | A | B | A value | B value | Δ | 95% CI | p | p Holm | Strongest external |',
    '|---|---|---|---|--:|--:|--:|---|--:|--:|---|',
  ]
  for row in rows:
    low, high = row['ci']
    adjusted = 'raw' if row['p_holm'] is None else f'{row["p_holm"]:.4f}'
    lines.append(
      f'| {row["block"]} | {row["test"]} | {row["a"]} | {row["b"]} | {rounded(row["va"])} | {rounded(row["vb"])} | '
      f'{row["diff"]:+.3f} | [{low:+.3f}, {high:+.3f}] | {row["p"]:.4f} | {adjusted} | '
      f'{row["strongest"] or "–"} |'
    )
  return lines
