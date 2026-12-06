import asyncio
import json
import random
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
from pydantic import Field
from pydantic_settings import SettingsConfigDict

from syllo_eval.evaluation.metric_support.retrieved_context import normalize_relevant_ids
from syllo_eval.evaluation.metrics.contracts import MetricComputationResult
from syllo_eval.evaluation.metrics.implementations.rag.contextual_precision_judge import (
  ContextualPrecisionDocumentJudgeMetric,
)
from syllo_eval.infrastructure import DatabaseManager
from syllo_eval.infrastructure.unit_of_work import UnitOfWork
from syllo_eval.model import GroundTruth, GroundTruthKey, Span
from syllo_eval.settings import EnvSettings, GeminiJudgeSettings
from syllo_eval.trace_semantics import RetrievalItem, RetrievalResult

from ablation_metrics import ContextualPrecisionSC
from benchmarks import steps as benchmark_steps
from config import BenchmarkSource, InputGrowthConfig, JudgeConfig
from deepeval_baseline import deepeval_metrics, open_deepeval_judge
from indexing.embedding import MAX_TEXTS_PER_REQUEST, QUERY_INPUT_TYPE, Embedder
from indexing.pipeline import point_id
from indexing.vector_store import QdrantSearchIndex, StoredPoint
from judge import JUDGE_OUTCOMES, open_judge_client

FRAMEWORKS = ('syllo-eval', 'syllo-eval-sc', 'deepeval')
GOLD_INDEX = {'first': lambda n: 0, 'middle': lambda n: n // 2, 'last': lambda n: n - 1}
JEV_MODEL = 'jev-1.14.0'
JEV_THRESHOLD = 0.3
SCREEN_BATCH = 80
JEV_RETRY_DELAYS = (1, 2, 4, 8, 16)
JEV_RETRYABLE = frozenset({429, 500, 502, 503, 504})
JEV_QUESTIONS = {
  'supports': {
    'type': 'noul',
    'instructions': 'Does `document` contain information that supports or verifies any part of `expected_answer`?',
    'criteria': {
      'true': 'The document states at least one fact, condition or step that the expected answer gives',
      'false': (
        'The document covers a related feature or task, but states none of the facts, conditions or steps of the '
        'expected answer'
      ),
    },
  },
  'applies': {
    'type': 'noul',
    'instructions': (
      "Does `document` give a substantive fact, prerequisite or step that applies to the customer's `question`?"
    ),
    'criteria': {
      'true': (
        'The document states a fact, requirement, limit or step that a support agent would use to answer this customer'
      ),
      'false': 'The document only gives generic navigation, or steps for a neighbouring feature or another situation',
    },
  },
  'answers': {
    'type': 'noul',
    'instructions': "Does `document` help answer the customer's `question`?",
    'criteria': {
      'true': 'The document tells the customer how to do what they ask, or what they want to know, in full or in part',
      'false': 'The document is about another feature, task or situation than the one the customer asks about',
    },
  },
}
TEMPLATE_SQL = """
SELECT DISTINCT ON (ers.sample_id) ers.sample_id::text, json_build_object(
  'external_id', s.external_id, 'trace_id', s.trace_id, 'parent_span_id', s.parent_span_id, 'span_type', s.span_type,
  'name', s.name, 'start_time', s.start_time, 'end_time', s.end_time, 'input_data', s.input_data,
  'output_data', s.output_data, 'status', s.status, 'metadata', s.metadata, 'semantics', s.semantics)
FROM evaluation_run_sample ers JOIN span s ON s.trace_id = ers.trace_id
WHERE ers.sample_id = ANY(%s) AND s.span_type = 'retrieval' AND s.semantics->>'request' IS NOT NULL
  AND jsonb_array_length(s.semantics->'retrieval') > 0 AND s.semantics->'retrieval'->0->>'availability' = 'available'
ORDER BY ers.sample_id, ers.created_at, s.start_time
"""


class TypeSafeSettings(EnvSettings):
  model_config = SettingsConfigDict(env_prefix='TYPESAFE_')

  base_url: str = Field(default='https://api.typesafe.ai', min_length=1)
  api_key: str | None = None
  timeout_seconds: float = Field(default=300.0, gt=0)
  max_concurrent_requests: int = Field(default=8, ge=1)


def open_jev_client(settings: TypeSafeSettings) -> httpx.AsyncClient:
  return httpx.AsyncClient(
    base_url=settings.base_url,
    headers={'Authorization': f'Bearer {settings.api_key}'},
    timeout=httpx.Timeout(settings.timeout_seconds, pool=None),
    limits=httpx.Limits(max_connections=settings.max_concurrent_requests),
  )


async def load_questions(
  db_manager: DatabaseManager, name: str, source: BenchmarkSource, config: InputGrowthConfig, data_dir: Path
) -> list[dict[str, Any]]:
  keys = [(cohort, key) for cohort, cohort_keys in config.questions.items() for key in cohort_keys]
  prompts = benchmark_steps.sample_prompts(name, source, data_dir, [key for _, key in keys])
  async with UnitOfWork(db_manager) as uow:
    dataset = await uow.datasets.get_by_name(source.dataset_name)
    if dataset is None:
      raise ValueError(f'the database has no dataset {source.dataset_name}')
    samples = {sample.input_prompt: sample.id for sample in await uow.samples.list_by_dataset(dataset.id)}
    expected = {
      truth.sample_id: truth.ground_truth_value['expected_output']
      for truth in await uow.ground_truths.list_by_key(GroundTruthKey.EXPECTED_OUTPUT.value)
    }
    relevant = {
      truth.sample_id: sorted(normalize_relevant_ids(truth.ground_truth_value.get('relevant_ids') or []))
      for truth in await uow.ground_truths.list_by_key(GroundTruthKey.RELEVANT_DOCUMENT_IDS.value)
    }
  ids = [samples[prompt] for prompt in prompts]
  async with db_manager.get_async_connection() as conn:
    cursor = await conn.execute(TEMPLATE_SQL, (ids,))
    templates = dict(await cursor.fetchall())
  questions = []
  for (cohort, key), prompt, sample_id in zip(keys, prompts, ids):
    golds = relevant.get(sample_id, [])
    if len(golds) != 1 or str(sample_id) not in templates:
      raise ValueError(f'{key} needs one gold document and a stored search span; it has {len(golds)} gold documents')
    template = Span.model_validate(templates[str(sample_id)]).model_dump(mode='json')
    questions.append(
      {
        'sample_id': str(sample_id),
        'sample_key': key,
        'cohort': cohort,
        'question': prompt,
        'expected': expected[sample_id],
        'gold_id': golds[0],
        'template': template,
      }
    )
  return questions


async def build(
  questions: list[dict[str, Any]],
  config: InputGrowthConfig,
  dataset_name: str,
  index: QdrantSearchIndex,
  embedder: Embedder,
  jev: httpx.AsyncClient,
) -> list[dict[str, Any]]:
  texts = [question['question'] for question in questions]
  vectors = [
    vector
    for start in range(0, len(texts), MAX_TEXTS_PER_REQUEST)
    for vector in (await embedder.embed(texts[start : start + MAX_TEXTS_PER_REQUEST], QUERY_INPUT_TYPE)).vectors
  ]
  pool_size = max(config.sizes)
  short = []
  for question, vector in zip(questions, vectors):
    gold_id = question.pop('gold_id')
    points = await index.search(vector, question['question'], config.candidates, depth=config.search_depth)
    ranks = {point.payload['document_id']: rank for rank, point in enumerate(points, 1)}
    [gold] = await index.retrieve([str(point_id(dataset_name, gold_id))])
    candidates = [_document(point, rank) for rank, point in enumerate(points, 1) if point.id != gold.id]
    question['gold'] = _document(gold, ranks.get(gold_id)) | await ask_jev(jev, question, _document(gold, None))
    screened = await screen(jev, question, candidates, pool_size)
    pool = [document for document in screened if is_negative(document)][:pool_size]
    if len(pool) < pool_size:
      short.append(f'{question["sample_key"]} ({len(pool)} of {len(candidates)})')
    random.Random(question['sample_id']).shuffle(pool)
    question |= {'screened': len(screened), 'pool': pool}
  if short:
    raise ValueError(f'fewer than {pool_size} hard negatives for {", ".join(short)}; replace them in the config')
  return questions


def _document(point: StoredPoint, rank: int | None) -> dict[str, Any]:
  return {
    'id': point.payload['document_id'],
    'title': point.payload['title'],
    'text': point.payload['text'],
    'rank': rank,
  }


async def screen(
  jev: httpx.AsyncClient, question: Mapping[str, Any], candidates: Sequence[dict[str, Any]], negatives: int
) -> list[dict[str, Any]]:
  screened: list[dict[str, Any]] = []
  while len(screened) < len(candidates) and sum(map(is_negative, screened)) < negatives:
    batch = candidates[len(screened) : len(screened) + SCREEN_BATCH]
    answers = await asyncio.gather(*(ask_jev(jev, question, document) for document in batch))
    screened += [document | answer for document, answer in zip(batch, answers)]
  return screened


def is_negative(document: Mapping[str, Any]) -> bool:
  return max(document[name] for name in JEV_QUESTIONS) < JEV_THRESHOLD


async def ask_jev(jev: httpx.AsyncClient, question: Mapping[str, Any], document: Mapping[str, Any]) -> dict[str, float]:
  state = {
    'question': question['question'],
    'expected_answer': question['expected'],
    'document': {'title': document['title'], 'text': document['text']},
  }
  body = {'model': JEV_MODEL, 'state': state, 'questions': JEV_QUESTIONS}
  for delay in (*JEV_RETRY_DELAYS, None):
    try:
      response = await jev.post('/v1/systemone', json=body)
    except httpx.TransportError:
      if delay is None:
        raise
    else:
      if delay is None or response.status_code not in JEV_RETRYABLE:
        response.raise_for_status()
        return {name: answer['noul'] for name, answer in response.json()['answers'].items()}
    await asyncio.sleep(delay or 0)
  raise AssertionError('unreachable')


def lists(question: Mapping[str, Any], sizes: Sequence[int]) -> Iterator[tuple[int, list[dict[str, Any]]]]:
  cohort = question['cohort']
  for n in sizes:
    if cohort == 'absent':
      yield n, question['pool'][:n]
    else:
      documents = question['pool'][: n - 1]
      documents.insert(GOLD_INDEX[cohort](n), question['gold'])
      yield n, documents


def judged_documents(question: Mapping[str, Any]) -> list[dict[str, Any]]:
  return question['pool'] if question['cohort'] == 'absent' else [question['gold'], *question['pool']]


def record_key(record: Mapping[str, Any]) -> tuple[str, str, Any]:
  return record['framework'], record['sample_id'], record.get('doc_id', record.get('n'))


async def judge(
  questions: Sequence[Mapping[str, Any]],
  sizes: Sequence[int],
  frameworks: Sequence[str],
  results: Path,
  config: JudgeConfig,
  settings: GeminiJudgeSettings,
  verdict_store: Path,
) -> int:
  done = set()
  if results.exists():
    for line in results.read_text().splitlines():
      record = json.loads(line)
      if record['status'] == 'COMPLETED' or record['failure'] in JUDGE_OUTCOMES:
        done.add(record_key(record))
  tasks = []
  for question in questions:
    base = {'sample_id': question['sample_id'], 'cohort': question['cohort']}
    for framework in frameworks:
      if framework == 'syllo-eval':
        for document in judged_documents(question):
          record = base | {'framework': framework, 'doc_id': document['id'], 'gold': document is question['gold']}
          tasks.append((question, record, [document]))
      else:
        for n, documents in lists(question, sizes):
          record = base | {'framework': framework, 'n': n, 'doc_ids': [document['id'] for document in documents]}
          tasks.append((question, record, documents))
  pending = [task for task in tasks if record_key(task[1]) not in done]
  if not pending:
    return 0
  async with (
    open_judge_client(config, settings, verdict_store=verdict_store) as judge_client,
    open_deepeval_judge(config, settings) as deepeval_judge,
  ):
    metrics = {
      'syllo-eval': ContextualPrecisionDocumentJudgeMetric(judge_client=judge_client),
      'syllo-eval-sc': ContextualPrecisionSC(judge_client=judge_client, output_token_limit=config.output_token_limit),
      'deepeval': deepeval_metrics(deepeval_judge, output_token_limit=config.output_token_limit)['precision'],
    }
    with results.open('a') as out:

      async def score(question: Mapping[str, Any], record: dict[str, Any], documents: list[dict[str, Any]]) -> None:
        result = await metrics[record['framework']].compute(
          retrieval_span(question, documents), ground_truths(question)
        )
        out.write(json.dumps(record | outcome(result)) + '\n')
        out.flush()

      await asyncio.gather(*(score(*task) for task in pending))
  return len(pending)


def retrieval_span(question: Mapping[str, Any], documents: Sequence[Mapping[str, Any]]) -> Span:
  template = Span.model_validate(question['template'])
  result = RetrievalResult(
    kind='document',
    stage='selected',
    query=template.semantics.retrieval[0].query,
    items=[RetrievalItem(id=d['id'], title=d['title'], content=d['text']) for d in documents],
  )
  return template.model_copy(update={'semantics': template.semantics.model_copy(update={'retrieval': [result]})})


def ground_truths(question: Mapping[str, Any]) -> dict[str, GroundTruth]:
  key = GroundTruthKey.EXPECTED_OUTPUT.value
  value = {key: question['expected']}
  return {key: GroundTruth(id=uuid4(), sample_id=UUID(question['sample_id']), key=key, ground_truth_value=value)}


def outcome(result: MetricComputationResult) -> dict[str, Any]:
  metadata = result.metadata or {}
  judgments = (result.raw_output or {}).get('judgments')
  return {
    'status': result.status.value,
    'failure': metadata.get('failure'),
    'error': result.error_message,
    'verdicts': None if judgments is None else [judgment['relevant'] for judgment in judgments],
    'reasons': None if judgments is None else [judgment.get('reasoning') for judgment in judgments],
    'usage': metadata.get('judge_usage'),
    'latency': metadata.get('judge_latency_seconds'),
  }
