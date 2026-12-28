"""Command-line entry point: ``poetry run syllo-exp <command>``. Run it from the ``experiments/`` folder."""

import argparse
import asyncio
import faulthandler
import json
import logging
import signal
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple
from uuid import UUID

import httpx
import psycopg

from syllo_eval.evaluation.metrics.contracts import EvaluationMetric
from syllo_eval.evaluation.metrics.implementations.answer.correctness_judge import AnswerCorrectnessJudgeMetric
from syllo_eval.evaluation.metrics.implementations.rag.contextual_precision_judge import (
  ContextualPrecisionDocumentJudgeMetric,
)
from syllo_eval.evaluation.metrics.implementations.rag.contextual_recall_judge import BaseContextualRecallJudgeMetric
from syllo_eval.infrastructure import DatabaseManager
from syllo_eval.infrastructure.arize import PhoenixClient
from syllo_eval.infrastructure.exceptions import ConnectionError as DatabaseConnectionError
from syllo_eval.infrastructure.exceptions import PersistenceError
from syllo_eval.infrastructure.unit_of_work import UnitOfWork
from syllo_eval.logging_utils import LoggingSettings, configure_logging
from syllo_eval.model import (
  EvaluationRunSample,
  EvaluationSampleStatus,
  EvaluationStatus,
  MetricComputation,
  MetricComputationStatus,
)
from syllo_eval.settings import GeminiJudgeSettings, OrbitalsSettings, Settings

import collect
import input_growth
from agentevals_baseline import AGENTEVALS_VERSION, AgentEvalsTrajectoryAccuracy
from analysis import (
  answers,
  attribution,
  context_length,
  costs,
  enterprise,
  growth,
  judge_agreement,
  known_order,
  labels,
  multi_gold,
  plans,
  power,
  rankings,
  relevance,
  retest,
  scores,
  significance,
  trace_length,
)
from analysis.runs import JUDGE, LONG_RECALL, long_recall_samples
from benchmarks import orbitals_claims
from benchmarks import steps as benchmark_steps
from benchmarks.download import FetchInProgressError, PinnedFileMismatchError
from config import (
  CONFIG_DIR,
  DATA_DIR,
  BenchmarkSource,
  ClaimExtractorConfig,
  Configuration,
  EmbeddingConfig,
  ExperimentConfig,
  JudgeConfig,
  load_config,
  load_environment,
)
from deepeval_baseline import DEEPEVAL_VERSION, METRIC_KEYS, deepeval_metrics, open_deepeval_judge
from indexing import pipeline as index_pipeline
from indexing.embedding import AzureFoundrySettings, Embedder, EmbeddingError, open_embedding_client
from indexing.vector_store import QdrantSettings, VectorStore, VectorStoreError, open_search_index, open_vector_store
from judge import ARMS, JUDGE_OUTCOMES, JudgeSettings, judge_metrics, judge_settings, open_judge_client
from manifest import Manifest, StepStatus
from openevals_baseline import METRIC_KEYS as OPENEVALS_METRIC_KEYS
from openevals_baseline import OPENEVALS_VERSION, OpenEvalsJudge, open_openevals_judge, openevals_metrics
from promptfoo_baseline import METRIC_KEYS as PROMPTFOO_METRIC_KEYS
from promptfoo_baseline import PROMPTFOO_VERSION, PromptfooJudge, open_promptfoo_judge, promptfoo_metrics
from run_outputs import RunOutputs
from service import build_service, open_database
from strands_baseline import (
  STRANDS_AGENTS_VERSION,
  STRANDS_EVALS_VERSION,
  StrandsJudge,
  open_strands_judge,
  strands_metrics,
)

DEFAULT_OUTPUTS = Path(__file__).resolve().parent / 'outputs'
DEFAULT_MANIFEST = DEFAULT_OUTPUTS / 'manifest.jsonl'
_ANALYSES: dict[str, tuple[Any, Any, tuple[str, ...], str]] = {
  'relevance': (
    relevance.relevance,
    relevance.decision_table,
    relevance.ARMS,
    'RQ1 Relevance: contextual precision decisions against the gold documents.',
  ),
  'attribution': (
    attribution.attribution,
    attribution.table,
    attribution.ARMS,
    'RQ1 Fact Support: contextual recall decisions on the ERB gold facts against the retrieval of their gold document.',
  ),
  'plans': (
    partial(plans.plans, rewards_dir=DEFAULT_OUTPUTS / 'tau2'),
    plans.table,
    plans.ARMS,
    'RQ1 Plans: AUROC of Plan Correctness and of edit-distance matching against the tau2-bench reward.',
  ),
  'answers': (
    partial(answers.answers, annotations_dir=DEFAULT_OUTPUTS / 'annotations' / 'erb-task1'),
    answers.table,
    answers.ARMS,
    'RQ1 Answers: Spearman ρ of Answer Correctness against the human grades, and of the annotators with each other.',
  ),
  'answer-rankings': (
    partial(answers.answer_rankings, annotations_dir=DEFAULT_OUTPUTS / 'annotations' / 'erb-task1'),
    answers.rankings_table,
    answers.ARMS,
    'RQ2 Answers: the six configurations ranked by Answer Correctness and by the human grades on the annotated '
    'ERB questions, with τ-b against the human ranking and the discriminative power of each.',
  ),
  'retest': (
    retest.retest,
    retest.table,
    retest.ARMS,
    'RQ1 Retest: mean pairwise agreement of the three main passes, κ for decisions and ρ for scores.',
  ),
  'judge-agreement': (
    judge_agreement.judge_agreement,
    judge_agreement.table,
    judge_agreement.ARMS,
    'Robustness to the judge: agreement of a second judge (--judge) with the campaign judge, first pass of each, '
    'κ for decisions and ρ for scores.',
  ),
  'scores': (
    scores.scores,
    scores.table,
    scores.ARMS,
    "Table 3: each run's configuration scores, the mean of its per-question scores.",
  ),
  'rankings': (
    rankings.rankings,
    rankings.table,
    rankings.ARMS,
    "RQ2: the six configurations ranked by their Table 3 scores, with Kendall τ-b against each metric's reference.",
  ),
  'power': (
    power.power,
    power.table,
    power.ARMS,
    'RQ2 Discriminative power: the share of the 15 configuration pairs each metric separates significantly.',
  ),
  'known-order': (
    known_order.known_order,
    known_order.table,
    known_order.ARMS,
    'RQ2 Known order: Kendall τ-b of each metric against f = 0 ≻ 0.25 ≻ 0.5 on the degraded configurations.',
  ),
  'trace-length': (
    partial(
      trace_length.trace_length,
      annotations_dir=DEFAULT_OUTPUTS / 'annotations' / 'erb-task1',
      rewards_dir=DEFAULT_OUTPUTS / 'tau2',
    ),
    trace_length.table,
    trace_length.ARMS,
    'RQ3 Trace length: AC against the human grades and PC against the tau2-bench reward, per tercile of trace length.',
  ),
  'label-agreement': (
    labels.label_agreement,
    labels.table,
    labels.ARMS,
    'CP against gold-label CP and CR against set recall: Pearson r, Spearman ρ and the mean absolute gap.',
  ),
  'costs': (
    partial(costs.costs, stores_dir=DEFAULT_OUTPUTS),
    costs.table,
    costs.ARMS,
    'RQ3 Cost and latency: judge calls, tokens and cost as designed and as paid, and the latency of each question.',
  ),
  'context-length': (
    context_length.context_length,
    context_length.table,
    context_length.ARMS,
    'RQ3 Fact support as context grows: fact support decisions on ERB per part of the single-call judge input length.',
  ),
  'multi-gold': (
    partial(multi_gold.multi_gold, inputs_dir=multi_gold.INPUTS),
    multi_gold.table,
    (),
    'RQ3 Multi-gold retrieval: gold recall, false accepts, cost and time of each judge on the frozen 80- and '
    '320-document ERB lists, from the inputs in rq3/multi-gold.',
  ),
  'enterprise-scores': (
    partial(enterprise.scores, annotations_dir=DEFAULT_OUTPUTS / 'annotations' / 'enterprise'),
    enterprise.scores_table,
    (),
    "Business metrics: Syllo-eval's score of each metric on the synthetic runs, and the same metric from each "
    "annotator's labels, their majority and the generation labels.",
  ),
  'enterprise-alignment': (
    partial(enterprise.alignment, annotations_dir=DEFAULT_OUTPUTS / 'annotations' / 'enterprise'),
    enterprise.alignment_table,
    (),
    'Business metrics: agreement of Syllo-eval with each annotator, their majority and the generation labels.',
  ),
  'significance': (
    partial(
      significance.significance,
      annotations_dir=DEFAULT_OUTPUTS / 'annotations' / 'erb-task1',
      rewards_dir=DEFAULT_OUTPUTS / 'tau2',
      lists_dir=multi_gold.INPUTS,
    ),
    significance.table,
    significance.ARMS,
    'Paired bootstrap tests of the judge comparisons, with Holm-adjusted p per block.',
  ),
}
_INPUT_GROWTH_STEPS = {
  'build': 'Draw hard negatives for the configured questions: hybrid search, Jev screen, one shuffled pool each.',
  'judge': 'Judge the lists with per-document Syllo-eval, Syllo-eval-SC and DeepEval, resuming earlier results.',
  'analyze': 'Balanced accuracy, CP against the label CP, and agreement with per-document verdicts, per list size.',
}
_BENCHMARK_STEPS = {
  'fetch': 'Download the pinned benchmark files, verifying their size and SHA-256.',
  'convert': 'Convert the pinned files into syllo-eval datasets and check them.',
  'import': 'Import the converted datasets and their claim ground truths into the database.',
  'claims': 'Extract the claims of the expected answers with Orbitals, once, for the benchmarks that use them.',
}
_INDEX_STEPS = {
  'embed': 'Embed every knowledge-base document into data/<benchmark>/index, resuming an interrupted run.',
  'load': 'Load the embedded documents into the vector store, one collection per knowledge base.',
}


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(prog='syllo-exp', description='Reproduce the experiments of the paper.')
  commands = parser.add_subparsers(dest='command', required=True)

  configurations = commands.add_parser('configurations', help='Validate the configs and list agent configurations.')
  configurations.add_argument('--config-dir', type=Path, default=CONFIG_DIR, help='Folder with the YAML configs.')

  steps = commands.add_parser('steps', help='Show the current state of every recorded experiment step.')
  steps.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST, help='Manifest JSONL file.')

  benchmarks = commands.add_parser('benchmarks', help='Fetch, convert and import the pinned benchmarks.')
  benchmark_commands = benchmarks.add_subparsers(dest='step', required=True)
  for step, description in _BENCHMARK_STEPS.items():
    command = benchmark_commands.add_parser(step, help=description, description=description)
    _add_benchmark_step_arguments(command, benchmark_steps.BUILDERS)
  pilot = benchmark_commands.add_parser(
    'pilot',
    help='Import a few samples of a converted benchmark as its pilot dataset.',
    description=(
      'Import the given samples of a converted benchmark as <dataset>-pilot, which `collect --pilot` runs on; the '
      'dataset is also written to data/<benchmark>/pilot/.'
    ),
  )
  pilot.add_argument('--benchmark', required=True, choices=sorted(benchmark_steps.BUILDERS), help='Benchmark to pilot.')
  pilot.add_argument(
    '--samples', nargs='+', required=True, help='Sample keys, as samples.jsonl has them; for tau2, task ids.'
  )
  pilot.add_argument('--config-dir', type=Path, default=CONFIG_DIR, help='Folder with the YAML configs.')
  pilot.add_argument('--data-dir', type=Path, default=DATA_DIR, help='Folder for downloads and converted data.')
  pilot.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST, help='Manifest JSONL file.')

  index = commands.add_parser('index', help='Embed the knowledge bases and load them into the vector store.')
  index_commands = index.add_subparsers(dest='step', required=True)
  for step, description in _INDEX_STEPS.items():
    command = index_commands.add_parser(step, help=description, description=description)
    _add_benchmark_step_arguments(command, index_pipeline.KNOWLEDGE_BASES)

  collect = commands.add_parser(
    'collect',
    help='Run one agent configuration on its benchmark and store its traces.',
    description=(
      'Call the agent of one configuration on every sample of its benchmark, store and archive its traces, and '
      'compute the metrics that need no judge.'
    ),
  )
  collect.add_argument('--configuration', required=True, help='Configuration id, such as tau2/llm-agent/gpt/trial-1.')
  collect.add_argument(
    '--pilot',
    action='store_true',
    help='Run on the pilot dataset of the benchmark (`syllo-exp benchmarks pilot`) instead of the full one.',
  )
  collect.add_argument(
    '--phoenix-project',
    help="Phoenix project of the agent's spans and trace lookups (default: the benchmark's dataset name).",
  )
  collect.add_argument(
    '--max-concurrent-samples',
    type=_positive_int,
    help='Samples run at once (default: EVALUATION_MAX_CONCURRENT_SAMPLES, or 1).',
  )
  collect.add_argument('--config-dir', type=Path, default=CONFIG_DIR, help='Folder with the YAML configs.')
  collect.add_argument('--data-dir', type=Path, default=DATA_DIR, help='Folder of the fetched benchmark files.')
  collect.add_argument(
    '--outputs-dir', type=Path, default=DEFAULT_OUTPUTS, help='Folder for raw traces and agent outputs.'
  )
  collect.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST, help='Manifest JSONL file.')

  deepeval = commands.add_parser(
    'deepeval',
    help='Score the stored traces of a run with the DeepEval baseline.',
    description='Repeat a run on its stored traces with DeepEval metrics, judged by the shared judge model.',
  )
  deepeval.add_argument('--source-run', type=UUID, required=True, help='Run whose stored traces DeepEval scores.')
  deepeval.add_argument(
    '--metrics', nargs='+', choices=METRIC_KEYS, default=list(METRIC_KEYS), help='Metrics to run (default: all).'
  )
  deepeval.add_argument(
    '--max-concurrent-samples',
    type=_positive_int,
    help='Samples scored at once (default: EVALUATION_MAX_CONCURRENT_SAMPLES, or 1); cost runs use 1.',
  )
  deepeval.add_argument('--config-dir', type=Path, default=CONFIG_DIR, help='Folder with the YAML configs.')
  deepeval.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST, help='Manifest JSONL file.')

  agentevals = commands.add_parser(
    'agentevals',
    help='Score the stored plans of a τ²-bench run with the AgentEvals baseline.',
    description=(
      'Repeat a τ²-bench collection run on its stored traces with AgentEvals trajectory accuracy, judged by the '
      'shared judge model.'
    ),
  )
  agentevals.add_argument(
    '--source-run', type=UUID, required=True, help='τ²-bench collection run whose stored traces AgentEvals scores.'
  )
  agentevals.add_argument(
    '--max-concurrent-samples',
    type=_positive_int,
    help='Samples scored at once (default: EVALUATION_MAX_CONCURRENT_SAMPLES, or 1); cost runs use 1.',
  )
  agentevals.add_argument('--config-dir', type=Path, default=CONFIG_DIR, help='Folder with the YAML configs.')
  agentevals.add_argument(
    '--retry', type=UUID, metavar='RUN', help='Score again the unresolved samples of the latest run of the same step.'
  )
  agentevals.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST, help='Manifest JSONL file.')

  openevals = commands.add_parser(
    'openevals',
    help='Score the stored traces of a run with the OpenEvals baseline.',
    description=(
      'Repeat a collection run on its stored traces with the OpenEvals metrics of its benchmark, one for each judge '
      'metric of the main arm, judged by the shared judge model.'
    ),
  )
  openevals.add_argument(
    '--source-run', type=UUID, required=True, help='Collection run whose stored traces OpenEvals scores.'
  )
  openevals.add_argument(
    '--metrics',
    nargs='+',
    choices=OPENEVALS_METRIC_KEYS,
    help="Metrics to run (default: every metric of the run's benchmark).",
  )
  openevals.add_argument(
    '--max-concurrent-samples',
    type=_positive_int,
    help='Samples scored at once (default: EVALUATION_MAX_CONCURRENT_SAMPLES, or 1); cost runs use 1.',
  )
  openevals.add_argument('--config-dir', type=Path, default=CONFIG_DIR, help='Folder with the YAML configs.')
  openevals.add_argument(
    '--retry', type=UUID, metavar='RUN', help='Score again the unresolved samples of the latest run of the same step.'
  )
  openevals.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST, help='Manifest JSONL file.')

  promptfoo = commands.add_parser(
    'promptfoo',
    help='Score the stored traces of an ERB or WixQA run with the promptfoo baseline.',
    description=(
      'Repeat an ERB or WixQA collection run on its stored traces with the promptfoo checks of its benchmark, one for '
      'each judge metric of the main arm, judged by the shared judge model. Promptfoo cannot grade plans against a '
      'reference plan, so τ²-bench runs are refused.'
    ),
  )
  promptfoo.add_argument(
    '--source-run', type=UUID, required=True, help='ERB or WixQA collection run whose stored traces promptfoo scores.'
  )
  promptfoo.add_argument(
    '--metrics',
    nargs='+',
    choices=PROMPTFOO_METRIC_KEYS,
    help="Metrics to run (default: every metric of the run's benchmark).",
  )
  promptfoo.add_argument(
    '--max-concurrent-samples',
    type=_positive_int,
    help='Samples scored at once (default: EVALUATION_MAX_CONCURRENT_SAMPLES, or 1); cost runs use 1.',
  )
  promptfoo.add_argument('--config-dir', type=Path, default=CONFIG_DIR, help='Folder with the YAML configs.')
  promptfoo.add_argument(
    '--retry', type=UUID, metavar='RUN', help='Score again the unresolved samples of the latest run of the same step.'
  )
  promptfoo.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST, help='Manifest JSONL file.')

  strands = commands.add_parser(
    'strands',
    help='Score the stored traces of a run with the Strands Evals baseline.',
    description=(
      'Repeat a collection run on its stored traces with the Strands Evals evaluator of its benchmark, judged by the '
      'shared judge model: correctness of ERB and WixQA answers against the expected answer, and goal success of '
      'τ²-bench plans with the expected plan as the success assertions.'
    ),
  )
  strands.add_argument(
    '--source-run', type=UUID, required=True, help='Collection run whose stored traces Strands Evals scores.'
  )
  strands.add_argument(
    '--max-concurrent-samples',
    type=_positive_int,
    help='Samples scored at once (default: EVALUATION_MAX_CONCURRENT_SAMPLES, or 1); cost runs use 1.',
  )
  strands.add_argument('--config-dir', type=Path, default=CONFIG_DIR, help='Folder with the YAML configs.')
  strands.add_argument(
    '--retry', type=UUID, metavar='RUN', help='Score again the unresolved samples of the latest run of the same step.'
  )
  strands.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST, help='Manifest JSONL file.')

  judge = commands.add_parser(
    'judge',
    help='Score the stored traces of a collection run with the metrics of one experiment arm.',
    description=(
      'Repeat a finished collection run on its stored traces with the judge metrics of one arm: main (Syllo-eval), '
      'sc (single-call ablation) or wt (whole-trace ablation).'
    ),
  )
  judge.add_argument('--source-run', type=UUID, required=True, help='Collection run whose stored traces are scored.')
  judge.add_argument('--arm', choices=ARMS, required=True, help='Experiment arm.')
  judge.add_argument(
    '--repetition', type=int, choices=(1, 2, 3), default=1, help='Pass of the main arm: 2 and 3 are the retests.'
  )
  only = judge.add_mutually_exclusive_group()
  only.add_argument('--recall-only', action='store_true', help="Score only the arm's contextual recall.")
  only.add_argument('--answer-only', action='store_true', help="Score only the arm's answer correctness.")
  only.add_argument('--precision-only', action='store_true', help="Score only the arm's contextual precision.")
  scope = judge.add_mutually_exclusive_group()
  scope.add_argument('--pilot', action='store_true', help="Score only the benchmark's pilot samples (judge.yaml).")
  scope.add_argument(
    '--retry', type=UUID, metavar='JUDGE_RUN', help='Score again the unresolved samples of a run of the same step.'
  )
  judge.add_argument(
    '--max-concurrent-samples',
    type=_positive_int,
    help='Samples scored at once (default: EVALUATION_MAX_CONCURRENT_SAMPLES, or 1); cost runs use 1.',
  )
  judge.add_argument('--config-dir', type=Path, default=CONFIG_DIR, help='Folder with the YAML configs.')
  judge.add_argument('--data-dir', type=Path, default=DATA_DIR, help='Folder of the converted benchmarks.')
  judge.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST, help='Manifest JSONL file.')
  for command in (deepeval, agentevals, openevals, promptfoo, strands, judge):
    command.add_argument(
      '--judge', metavar='NAME', help='Judge of the judge-model ablation (models.yaml judges); default: the judge.'
    )
    command.add_argument(
      '--samples-file', type=Path, help='Score only the traced samples this file lists, one sample id per line.'
    )

  search = commands.add_parser(
    'search-server',
    help='Serve the search tool of one knowledge base over MCP.',
    description="Serve the agents' search tool over MCP at http://<host>:<port>/mcp.",
  )
  search.add_argument('--collection', required=True, help='Qdrant collection to search, such as erb-69916e3.')
  search.add_argument(
    '--swap-fraction',
    type=_fraction,
    default=0.0,
    help='Share of the results replaced by random documents of the same knowledge base (default: 0).',
  )
  search.add_argument('--seed', type=int, default=0, help='Seed of the random replacements (default: 0).')
  search.add_argument(
    '--max-document-chars', type=_positive_int, help='Cut each returned document at this length (default: no cut).'
  )
  search.add_argument(
    '--call-log',
    type=Path,
    help='JSON Lines file of every search (default: outputs/search_calls/<collection>-<port>.jsonl).',
  )
  search.add_argument('--host', default='127.0.0.1', help='Interface to listen on (default: 127.0.0.1).')
  search.add_argument('--port', type=_positive_int, default=8000, help='Port to listen on (default: 8000).')
  search.add_argument('--config-dir', type=Path, default=CONFIG_DIR, help='Folder with the YAML configs.')

  growth_command = commands.add_parser(
    'input-growth', help='RQ3 input growth: contextual precision on retrieved lists of hard negatives of growing size.'
  )
  growth_steps = growth_command.add_subparsers(dest='step', required=True)
  for step, description in _INPUT_GROWTH_STEPS.items():
    command = growth_steps.add_parser(step, help=description, description=description)
    command.add_argument('--benchmark', choices=('wixqa', 'erb'), required=True, help='Benchmark of the questions.')
    command.add_argument('--config-dir', type=Path, default=CONFIG_DIR, help='Folder with the YAML configs.')
    command.add_argument(
      '--output-dir',
      type=Path,
      default=DEFAULT_OUTPUTS / 'input-growth',
      help='Folder of the questions file, <benchmark>.json, and the judgments, <benchmark>-results.jsonl.',
    )
    if step == 'build':
      command.add_argument('--data-dir', type=Path, default=DATA_DIR, help='Folder of the converted benchmarks.')
    if step in ('judge', 'analyze'):
      command.add_argument('--sizes', nargs='+', type=_positive_int, help='List sizes to include (default: all).')
    if step == 'judge':
      command.add_argument(
        '--frameworks',
        nargs='+',
        choices=input_growth.FRAMEWORKS,
        default=list(input_growth.FRAMEWORKS),
        help='Frameworks to run (default: all).',
      )
      command.add_argument(
        '--verdict-store',
        type=Path,
        default=DEFAULT_OUTPUTS / 'judge_verdicts.sqlite',
        help="Per-document verdicts reused across runs (default: the main arm's).",
      )
      command.add_argument(
        '--max-concurrent-requests', type=_positive_int, help="Judge calls at once (default: the judge config's)."
      )
    if step == 'analyze':
      command.add_argument(
        '--archive', type=Path, nargs='+', help='Original results JSONL files from one historical run.'
      )
      command.add_argument('--output', type=Path, help='JSON file of the rows (default: outputs/analysis).')

  analyze = commands.add_parser('analyze', help='Compute a results table from the stored judge runs (read-only).')
  analyses = analyze.add_subparsers(dest='analysis', required=True)
  for name, (_, _, arms, description) in _ANALYSES.items():
    command = analyses.add_parser(name, help=description, description=description)
    default_arms = list(arms) if name == 'significance' else [arm for arm in ('main', 'sc') if arm in arms]
    if arms:
      command.add_argument(
        '--arms',
        nargs='+',
        choices=arms,
        default=default_arms,
        help=f'Arms to analyze (default: {" ".join(default_arms)}).',
      )
    else:
      command.set_defaults(arms=())
    if arms and name != 'costs':
      command.add_argument(
        '--judge', help='Analyze the runs of a second judge, recorded as <arm>@JUDGE (default: the campaign judge).'
      )
      command.add_argument(
        '--skip-long-recall',
        action='store_true',
        help="Leave judge.yaml's long_recall_samples out of contextual recall, in every arm and for every judge.",
      )
    else:
      command.set_defaults(judge=None, skip_long_recall=False)
    command.add_argument('--config-dir', type=Path, default=CONFIG_DIR, help='Folder with the YAML configs.')
    command.add_argument(
      '--output',
      type=Path,
      help='JSON file of the rows (default: outputs/analysis/<table>[@JUDGE][-short-recall].json).',
    )
  return parser


def _add_benchmark_step_arguments(command: argparse.ArgumentParser, benchmarks: Mapping[str, Any]) -> None:
  command.add_argument('--only', nargs='+', choices=sorted(benchmarks), help='Benchmarks to process (default: all).')
  command.add_argument('--config-dir', type=Path, default=CONFIG_DIR, help='Folder with the YAML configs.')
  command.add_argument('--data-dir', type=Path, default=DATA_DIR, help='Folder for downloads and converted data.')
  command.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST, help='Manifest JSONL file.')


def _positive_int(value: str) -> int:
  number = int(value)
  if number < 1:
    raise argparse.ArgumentTypeError(f'must be at least 1, got {number}')
  return number


def _fraction(value: str) -> float:
  number = float(value)
  if not 0 <= number < 1:
    raise argparse.ArgumentTypeError(f'must be at least 0 and below 1, got {number}')
  return number


def main(argv: Sequence[str] | None = None) -> int:
  faulthandler.register(signal.SIGUSR1, file=2)
  args = build_parser().parse_args(argv)
  if args.command == 'configurations':
    config = load_config(args.config_dir)
    for configuration in config.configurations:
      model = config.models.agents[configuration.model]
      print(
        f'{configuration.id:<34} agent={configuration.agent:<15} version={configuration.version_tag:<16} {model.label}'
      )
    print(f'{len(config.configurations)} configurations; judge: {config.models.judge.label}')
  elif args.command == 'steps':
    for step, record in sorted(Manifest(args.manifest).latest().items()):
      runs = ', '.join(str(run_id) for run_id in record.run_ids) or '-'
      print(f'{step:<48} {record.status.value:<10} {record.recorded_at:%Y-%m-%d %H:%M} runs: {runs}')
  elif args.command == 'benchmarks':
    return _run_benchmark_step(args)
  elif args.command == 'index':
    return asyncio.run(_run_index_step(args))
  elif args.command == 'search-server':
    return _serve_search(args)
  elif args.command == 'collect':
    return asyncio.run(_collect(args))
  elif args.command == 'agentevals':
    return asyncio.run(_score_with_agentevals(args))
  elif args.command == 'openevals':
    return asyncio.run(_score_with_openevals(args))
  elif args.command == 'promptfoo':
    return asyncio.run(_score_with_promptfoo(args))
  elif args.command == 'strands':
    return asyncio.run(_score_with_strands(args))
  elif args.command == 'deepeval':
    return asyncio.run(_score_with_deepeval(args))
  elif args.command == 'judge':
    return asyncio.run(_judge(args))
  elif args.command == 'analyze':
    return asyncio.run(_analyze(args))
  elif args.command == 'input-growth':
    if args.step == 'analyze':
      return _analyze_input_growth(args)
    return asyncio.run(_input_growth(args))
  return 0


async def _analyze(args: argparse.Namespace) -> int:
  compute, table, *_ = _ANALYSES[args.analysis]
  config = load_config(args.config_dir)
  JUDGE.set(args.judge)
  suffix = (f'@{args.judge}' if args.judge else '') + ('-short-recall' if args.skip_long_recall else '')
  output = args.output or DEFAULT_OUTPUTS / 'analysis' / f'{args.analysis}{suffix}.json'
  try:
    if args.analysis == 'multi-gold':
      rows = compute(prices=config.models.judge.prices)
    else:
      if args.analysis == 'costs':
        compute = partial(compute, prices=config.models.judge.prices)
      load_environment()
      async with open_database(Settings()) as db_manager:
        if args.skip_long_recall:
          LONG_RECALL.set(await long_recall_samples(db_manager, config.judge_samples.long_recall_samples))
        rows = await compute(db_manager, config.configurations, args.arms)
  except (ValueError, PersistenceError, psycopg.Error) as error:
    print(f'analyze: failed: {type(error).__name__}: {error}', file=sys.stderr)
    return 1
  output.parent.mkdir(parents=True, exist_ok=True)
  output.write_text(json.dumps(rows, indent=2) + '\n')
  print('\n'.join(table(rows)))
  print(f'Rows written to {output}')
  return 0


async def _input_growth(args: argparse.Namespace) -> int:
  config = load_config(args.config_dir)
  growth_config = config.input_growth[args.benchmark]
  questions_file = args.output_dir / f'{args.benchmark}.json'
  results_file = args.output_dir / f'{args.benchmark}-results.jsonl'
  load_environment()
  if args.step == 'build':
    source = config.benchmarks[args.benchmark]
    foundry, typesafe = AzureFoundrySettings(), input_growth.TypeSafeSettings()
    if foundry.base_url is None or foundry.api_key is None or typesafe.api_key is None:
      print('build needs AZURE_FOUNDRY_BASE_URL, AZURE_FOUNDRY_API_KEY and TYPESAFE_API_KEY.', file=sys.stderr)
      return 2
    try:
      async with open_database(Settings()) as db_manager:
        questions = await input_growth.load_questions(db_manager, args.benchmark, source, growth_config, args.data_dir)
      async with (
        open_search_index(QdrantSettings(), index_pipeline.collection_name(source)) as index,
        open_embedding_client(config.models.embedding, foundry) as embedder,
        input_growth.open_jev_client(typesafe) as jev,
      ):
        questions = await input_growth.build(questions, growth_config, source.dataset_name, index, embedder, jev)
    except (ValueError, PersistenceError, psycopg.Error, EmbeddingError, VectorStoreError, httpx.HTTPError) as error:
      print(f'input-growth build: failed: {type(error).__name__}: {error}', file=sys.stderr)
      return 1
    args.output_dir.mkdir(parents=True, exist_ok=True)
    questions_file.write_text(json.dumps(questions, ensure_ascii=False))
    screened = sum(question['screened'] for question in questions)
    print(f'{args.benchmark}: {len(questions)} questions, {screened} documents screened; written to {questions_file}')
    return 0
  judge_config = config.models.judge
  if args.max_concurrent_requests:
    judge_config = judge_config.model_copy(update={'max_concurrent_requests': args.max_concurrent_requests})
  unknown = sorted(set(args.sizes or ()) - set(growth_config.sizes))
  if unknown:
    print(f'Not list sizes of {args.benchmark} in configs/input_growth.yaml: {unknown}', file=sys.stderr)
    return 2
  judged = await input_growth.judge(
    json.loads(questions_file.read_text()),
    args.sizes or growth_config.sizes,
    args.frameworks,
    results_file,
    judge_config,
    GeminiJudgeSettings(),
    args.verdict_store,
  )
  print(f'{args.benchmark}: {judged} units judged; written to {results_file}')
  return 0


def _analyze_input_growth(args: argparse.Namespace) -> int:
  results = args.archive or [args.output_dir / f'{args.benchmark}-results.jsonl']
  try:
    records = [json.loads(line) for path in results for line in path.read_text().splitlines()]
    if args.archive:
      rows = growth.archived_rows(records, args.sizes or ())
    else:
      configured_sizes = load_config(args.config_dir).input_growth[args.benchmark].sizes
      sizes = args.sizes or configured_sizes
      if unknown := sorted(set(sizes) - set(configured_sizes)):
        raise ValueError(f'not list sizes of {args.benchmark} in configs/input_growth.yaml: {unknown}')
      questions = json.loads((args.output_dir / f'{args.benchmark}.json').read_text())
      rows = growth.rows(questions, records, sizes)
  except (OSError, ValueError) as error:
    print(f'input-growth analyze: failed: {error}', file=sys.stderr)
    return 1
  output = args.output or DEFAULT_OUTPUTS / 'analysis' / f'input-growth-{args.benchmark}.json'
  output.parent.mkdir(parents=True, exist_ok=True)
  output.write_text(json.dumps(rows, indent=2) + '\n')
  print('\n'.join(growth.table(rows)))
  print(f'Rows written to {output}')
  return 0


def _run_benchmark_step(args: argparse.Namespace) -> int:
  """Run one step for each selected benchmark; a failing benchmark is recorded and the others still run."""
  if args.step == 'pilot':
    return asyncio.run(_import_pilot(args))
  config = load_config(args.config_dir)
  unpinned = sorted(set(args.only or ()) - set(config.benchmarks))
  if unpinned:
    print(f'Not pinned in {args.config_dir / "benchmarks.yaml"}: {", ".join(unpinned)}', file=sys.stderr)
    return 2
  selected = [(name, source) for name, source in config.benchmarks.items() if not args.only or name in args.only]
  manifest = Manifest(args.manifest)
  if args.step == 'fetch':
    with httpx.Client(timeout=httpx.Timeout(60.0)) as client:
      results = [_fetch(name, source, args.data_dir, client, manifest) for name, source in selected]
  elif args.step == 'convert':
    results = [_convert(name, source, args.data_dir, manifest) for name, source in selected]
  elif args.step == 'claims':
    results = asyncio.run(_extract_claims(selected, config.models.claim_extractor, args.data_dir, manifest))
  else:
    results = asyncio.run(_import_benchmarks(selected, args.data_dir, manifest))
  return 0 if all(results) else 1


def _fetch(name: str, source: BenchmarkSource, data_dir: Path, client: httpx.Client, manifest: Manifest) -> bool:
  step = f'benchmarks:fetch:{name}'
  try:
    paths = benchmark_steps.fetch(name, source, data_dir, client)
  except (httpx.HTTPError, PinnedFileMismatchError, FetchInProgressError) as error:
    return _record_failure(manifest, step, name, error)
  manifest.append(step, StepStatus.COMPLETED, details={'base_url': source.base_url})
  print(f'{name}: {len(paths)} files verified under {data_dir / name / "raw"}')
  return True


def _convert(name: str, source: BenchmarkSource, data_dir: Path, manifest: Manifest) -> bool:
  step = f'benchmarks:convert:{name}'
  try:
    report = benchmark_steps.convert(name, source, data_dir)
  except (PinnedFileMismatchError, ValueError) as error:
    return _record_failure(manifest, step, name, error)
  status = StepStatus.COMPLETED if report.passed else StepStatus.FAILED
  manifest.append(step, status, details={'errors': report.errors, 'warnings': report.warnings})
  print(f'{name}: {status.value}, written to {data_dir / name}')
  for message in report.errors:
    print(f'  error: {message}')
  for message in report.warnings:
    print(f'  warning: {message}')
  return report.passed


async def _extract_claims(
  selected: Sequence[tuple[str, BenchmarkSource]], config: ClaimExtractorConfig, data_dir: Path, manifest: Manifest
) -> list[bool]:
  load_environment()
  settings = OrbitalsSettings()
  if settings.api_key is None:
    print('Claim extraction needs ORBITALS_API_KEY.', file=sys.stderr)
    return [False]
  results = []
  async with httpx.AsyncClient() as client:
    for name, source in selected:
      description = config.ai_service_descriptions.get(name)
      if description is None:
        print(f'{name}: no Orbitals claims, its claims come from the benchmark')
        continue
      step = f'benchmarks:claims:{name}'
      manifest.append(step, StepStatus.STARTED)
      extract_batch = orbitals_claims.batch_extractor(client, settings, config, description)
      try:
        counts = await benchmark_steps.extract_claims(name, source, data_dir, extract_batch, config.batch_size)
      except (FileNotFoundError, ValueError, httpx.HTTPError) as error:
        results.append(_record_failure(manifest, step, name, error))
        continue
      details = {'model': config.model, 'ai_service_description': description, **counts}
      manifest.append(step, StepStatus.COMPLETED, details=details)
      print(f'{name}: {counts["claims"]} claims of {counts["samples"]} samples in {data_dir / name}')
      results.append(True)
  return results


async def _import_benchmarks(
  selected: Sequence[tuple[str, BenchmarkSource]], data_dir: Path, manifest: Manifest
) -> list[bool]:
  load_environment()
  results = []
  async with open_database(Settings()) as db_manager:
    for name, source in selected:
      step = f'benchmarks:import:{name}'
      # A crash past this point leaves the step started, never an earlier completion.
      manifest.append(step, StepStatus.STARTED)
      try:
        outcome = await benchmark_steps.import_converted(name, source, data_dir, db_manager)
      except (FileNotFoundError, ValueError, PersistenceError, psycopg.Error) as error:
        results.append(_record_failure(manifest, step, name, error))
        continue
      manifest.append(
        step,
        StepStatus.COMPLETED,
        details={
          'dataset_id': str(outcome.dataset.id),
          'dataset_name': source.dataset_name,
          'created': outcome.created,
          'claims_created': outcome.claims_created,
        },
      )
      action = 'imported' if outcome.created else 'already present'
      print(
        f'{name}: dataset {source.dataset_name} {action} ({outcome.dataset.id}); claims added: {outcome.claims_created}'
      )
      results.append(True)
  return results


async def _import_pilot(args: argparse.Namespace) -> int:
  source = load_config(args.config_dir).benchmarks.get(args.benchmark)
  if source is None:
    print(f'Not pinned in {args.config_dir / "benchmarks.yaml"}: {args.benchmark}', file=sys.stderr)
    return 2
  step = f'benchmarks:pilot:{args.benchmark}'
  manifest = Manifest(args.manifest)
  load_environment()
  async with open_database(Settings()) as db_manager:
    manifest.append(step, StepStatus.STARTED)
    try:
      outcome = await benchmark_steps.import_pilot(args.benchmark, source, args.data_dir, db_manager, args.samples)
    except (FileNotFoundError, ValueError, PersistenceError, psycopg.Error) as error:
      _record_failure(manifest, step, args.benchmark, error)
      return 1
  name = benchmark_steps.pilot_dataset_name(source)
  manifest.append(
    step,
    StepStatus.COMPLETED,
    details={'dataset_id': str(outcome.dataset.id), 'dataset_name': name, 'samples': args.samples},
  )
  action = 'imported' if outcome.created else 'already present'
  print(
    f'{args.benchmark}: pilot dataset {name} {action} ({outcome.dataset.id}) with samples {", ".join(args.samples)}'
  )
  return 0


async def _run_index_step(args: argparse.Namespace) -> int:
  """Embed or load each selected knowledge base; a failing one is recorded and the others still run."""
  config = load_config(args.config_dir)
  unpinned = sorted(set(args.only or ()) - set(config.benchmarks))
  if unpinned:
    print(f'Not pinned in {args.config_dir / "benchmarks.yaml"}: {", ".join(unpinned)}', file=sys.stderr)
    return 2
  selected = [
    (name, source)
    for name, source in config.benchmarks.items()
    if name in index_pipeline.KNOWLEDGE_BASES and (not args.only or name in args.only)
  ]
  embedding = config.models.embedding
  manifest = Manifest(args.manifest)
  load_environment()
  if args.step == 'embed':
    settings = AzureFoundrySettings()
    if settings.base_url is None or settings.api_key is None:
      print('Embedding needs AZURE_FOUNDRY_BASE_URL and AZURE_FOUNDRY_API_KEY.', file=sys.stderr)
      return 2
    async with open_embedding_client(embedding, settings) as client:
      results = [await _embed(name, source, args.data_dir, client, embedding, manifest) for name, source in selected]
  else:
    async with open_vector_store(QdrantSettings()) as store:
      results = [await _load(name, source, args.data_dir, store, embedding, manifest) for name, source in selected]
  return 0 if all(results) else 1


async def _embed(
  name: str, source: BenchmarkSource, data_dir: Path, embedder: Embedder, config: EmbeddingConfig, manifest: Manifest
) -> bool:
  step = f'index:embed:{name}'
  details: dict[str, Any] = {'model': config.model, 'output_dimension': config.output_dimension}
  # An interrupted run leaves the step started; running it again resumes at the first missing shard.
  manifest.append(step, StepStatus.STARTED, details=details)

  def report(progress: index_pipeline.ShardProgress) -> None:
    print(
      f'{name}: shard {progress.shard} embedded; {progress.documents:,} documents done, '
      f'{progress.input_tokens:,} tokens billed by this run',
      flush=True,
    )

  try:
    outcome = await index_pipeline.embed_knowledge_base(name, source, data_dir, embedder, config, progress=report)
  except (EmbeddingError, PinnedFileMismatchError, index_pipeline.IndexInProgressError, ValueError) as error:
    return _record_failure(manifest, step, name, error, details=details)
  details.update(
    documents=outcome.documents,
    shards=outcome.shards,
    embedded_shards=outcome.embedded_shards,
    input_tokens=outcome.input_tokens,
    run_input_tokens=outcome.run_input_tokens,
  )
  manifest.append(step, StepStatus.COMPLETED, details=details)
  print(
    f'{name}: {outcome.documents:,} documents embedded in {outcome.shards} shards, {outcome.embedded_shards} by this '
    f'run; {outcome.input_tokens:,} tokens billed in all; written to {data_dir / name / index_pipeline.INDEX_DIR}'
  )
  return True


async def _load(
  name: str, source: BenchmarkSource, data_dir: Path, store: VectorStore, config: EmbeddingConfig, manifest: Manifest
) -> bool:
  step = f'index:load:{name}'
  manifest.append(step, StepStatus.STARTED)
  try:
    outcome = await index_pipeline.load_knowledge_base(name, source, data_dir, store, config)
  except (FileNotFoundError, PinnedFileMismatchError, VectorStoreError, ValueError) as error:
    return _record_failure(manifest, step, name, error)
  manifest.append(step, StepStatus.COMPLETED, details={'collection': outcome.collection, 'points': outcome.points})
  print(f'{name}: {outcome.points:,} documents loaded into collection {outcome.collection}')
  return True


def _serve_search(args: argparse.Namespace) -> int:
  """Serve the search tool until interrupted; a collection or setting that cannot serve fails before it starts."""
  embedding = load_config(args.config_dir).models.embedding
  load_environment()
  foundry = AzureFoundrySettings()
  if foundry.base_url is None or foundry.api_key is None:
    print(
      'The search tool embeds queries, so it needs AZURE_FOUNDRY_BASE_URL and AZURE_FOUNDRY_API_KEY.', file=sys.stderr
    )
    return 2
  logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
  # Each search would otherwise log every HTTP request and MCP message it makes, and FastMCP every failed search with
  # a full traceback; the search logs its own failures in one line.
  for noisy in ('httpx', 'mcp'):
    logging.getLogger(noisy).setLevel(logging.WARNING)
  logging.getLogger('fastmcp.fastmcp.tools.tool_manager').setLevel(logging.CRITICAL)
  call_log = args.call_log or DEFAULT_MANIFEST.parent / 'search_calls' / f'{args.collection}-{args.port}.jsonl'
  # Imported here: the MCP framework is slow to import, and only this command needs it.
  from search_tool import server as search_server

  try:
    asyncio.run(
      search_server.serve(
        args.collection,
        embedding,
        foundry,
        QdrantSettings(),
        swap_fraction=args.swap_fraction,
        seed=args.seed,
        max_document_chars=args.max_document_chars,
        call_log=call_log,
        host=args.host,
        port=args.port,
      )
    )
  except (ValueError, VectorStoreError) as error:
    print(f'search-server: {error}', file=sys.stderr)
    return 1
  return 0


async def _collect(args: argparse.Namespace) -> int:
  """Run one configuration on its whole benchmark; the manifest records the step and the run it made."""
  config = load_config(args.config_dir)
  try:
    configuration = config.configuration(args.configuration)
  except KeyError as error:
    print(f'collect: {error.args[0]}', file=sys.stderr)
    return 2
  source = config.benchmarks[configuration.benchmark]
  dataset_name = benchmark_steps.pilot_dataset_name(source) if args.pilot else source.dataset_name
  load_environment()
  logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
  logging.getLogger('httpx').setLevel(logging.WARNING)
  settings = Settings()
  phoenix = collect.phoenix_settings(settings.phoenix, args.phoenix_project or source.dataset_name, configuration.agent)
  outputs = RunOutputs(args.outputs_dir)
  step = f'collect:{configuration.id}' + (':pilot' if args.pilot else '')
  manifest = Manifest(args.manifest)
  details: dict[str, Any] = {
    'agent': configuration.agent,
    'version_tag': configuration.version_tag,
    'dataset_name': dataset_name,
    'phoenix_project': phoenix.project_id,
  }
  try:
    integration = collect.build_integration(
      configuration, config, data_dir=args.data_dir, phoenix=phoenix, outputs=outputs
    )
    if integration.search_url is not None:
      await collect.check_search_server(configuration, config, integration.search_url)
  except (FileNotFoundError, PinnedFileMismatchError, ValueError) as error:
    _record_failure(manifest, step, 'collect', error, details=details)
    return 1
  metrics = collect.deterministic_metrics(configuration.benchmark)
  details['metrics'] = [metric.name for metric in metrics]
  run_ids: tuple[UUID, ...] = ()
  try:
    async with open_database(settings) as db_manager:
      if not await db_manager.health_check():
        raise DatabaseConnectionError('Database health check failed')
      async with UnitOfWork(db_manager) as uow:
        dataset = await uow.datasets.get_by_name(dataset_name)
      if dataset is None:
        step_to_run = 'pilot --benchmark' if args.pilot else 'import --only'
        raise ValueError(
          f'Dataset {dataset_name} is not imported: run `syllo-exp benchmarks {step_to_run} {configuration.benchmark}`'
        )
      service = build_service(
        settings,
        db_manager,
        metrics=metrics,
        callers_by_agent_name={configuration.agent: integration.caller},
        trace_client=collect.TraceArchive(PhoenixClient(phoenix), outputs),
        trace_adapters_by_agent_name={configuration.agent: integration.adapter},
      )
      async with service:
        handle = await service.create_evaluation(
          agent_name=configuration.agent,
          agent_version_tag=configuration.version_tag,
          dataset_id=dataset.id,
          max_concurrent_samples=args.max_concurrent_samples,
          selected_metric_names=details['metrics'],
        )
        outputs.bind(handle.run.id)
        run_ids = (handle.run.id,)
        # A crash past this point leaves the step started, with the run it made.
        manifest.append(step, StepStatus.STARTED, run_ids=run_ids, details=details)
        run = await handle.execute()
        counts = (await service.get_evaluation_status(run.id)).sample_counts
  except (ValueError, PersistenceError, psycopg.Error) as error:
    _record_failure(manifest, step, 'collect', error, run_ids=run_ids, details=details)
    return 1
  complete = run.status is EvaluationStatus.COMPLETED and counts.completed == counts.total
  details.update(
    run_status=run.status.value,
    samples={'total': counts.total, 'completed': counts.completed, 'failed': counts.failed},
    outputs=str(outputs.root),
  )
  manifest.append(step, StepStatus.COMPLETED if complete else StepStatus.FAILED, run_ids=run_ids, details=details)
  print(
    f'collect: run {run.id} {run.status.value}: {counts.completed} of {counts.total} samples completed, '
    f'{counts.failed} failed; raw traces in {outputs.root / "traces" / str(run.id)}'
  )
  if not complete:
    print('collect: failed: every sample must complete; the failed ones must run again')
  return 0 if complete else 1


async def _score_with_deepeval(args: argparse.Namespace) -> int:
  """Repeat the source run with the selected DeepEval metrics; the manifest records the step and the run it made."""
  config = load_config(args.config_dir)
  load_environment()
  settings = Settings()
  if (judge_setup := _judge_setup(config, args)) is None:
    return 2
  judge_config, judge_settings = judge_setup
  keys = [key for key in METRIC_KEYS if key in args.metrics]
  step = _ablation_step(f'deepeval:{args.source_run}:{"+".join(keys)}', args)
  manifest = Manifest(args.manifest)
  details: dict[str, Any] = {
    'source_run_id': str(args.source_run),
    'deepeval_version': DEEPEVAL_VERSION,
    'judge': _judge_fields(judge_config, ('model', 'temperature', 'thinking_level')),
  }
  run_ids: tuple[UUID, ...] = ()
  try:
    async with open_database(settings) as db_manager, open_deepeval_judge(judge_config, judge_settings) as judge:
      # The service's own check raises a bare RuntimeError; this one is recorded like any other database error.
      if not await db_manager.health_check():
        raise DatabaseConnectionError('Database health check failed')
      source = await _collection_run(db_manager, config, args.source_run)
      configuration = source.configuration
      metrics = [deepeval_metrics(judge, output_token_limit=judge_config.output_token_limit)[key] for key in keys]
      details['metrics'] = [metric.name for metric in metrics]
      async with build_service(settings, db_manager, metrics=metrics) as service:
        handle = await service.repeat_evaluation(
          source_run_id=args.source_run,
          metrics=[metric.name for metric in metrics],
          max_concurrent_samples=args.max_concurrent_samples,
          sample_ids=_listed_samples(args.samples_file, source) if args.samples_file else None,
          metadata={
            'step': step,
            'configuration': configuration.id,
            'arm': _ablation_arm('deepeval', args),
            'repetition': 1,
            'judge': details['judge'],
          },
        )
        run_ids = (handle.run.id,)
        # A crash past this point leaves the step started, with the run it made.
        manifest.append(step, StepStatus.STARTED, run_ids=run_ids, details=details)
        run = await handle.execute()
      failed_units = await _failed_units(db_manager, run.id)
  except (ValueError, PersistenceError, psycopg.Error) as error:
    _record_failure(manifest, step, 'deepeval', error, run_ids=run_ids, details=details)
    return 1
  unscored = sum(
    count for kinds in failed_units.values() for kind, count in kinds.items() if kind not in JUDGE_OUTCOMES
  )
  complete = run.status is EvaluationStatus.COMPLETED and not unscored
  details.update(run_status=run.status.value, failed_units=failed_units)
  manifest.append(step, StepStatus.COMPLETED if complete else StepStatus.FAILED, run_ids=run_ids, details=details)
  print(f'deepeval: run {run.id} {run.status.value}, scoring {", ".join(keys)} on the traces of run {args.source_run}')
  for metric, kinds in failed_units.items():
    print(f'  {metric} failed units: ' + ', '.join(f'{count} {kind}' for kind, count in kinds.items()))
  if unscored:
    print(f'deepeval: failed: {unscored} units failed without a judge outcome and must run again')
  return 0 if complete else 1


async def _score_with_agentevals(args: argparse.Namespace) -> int:
  """Repeat a τ²-bench collection run with AgentEvals trajectory accuracy; the manifest records the step and its run."""

  def metrics_for(
    configuration: Configuration, judge: OpenEvalsJudge, output_token_limit: int
  ) -> list[EvaluationMetric]:
    if configuration.benchmark != 'tau2':
      raise ValueError(f'AgentEvals scores τ²-bench plans; run {args.source_run} is {configuration.id}')
    return [AgentEvalsTrajectoryAccuracy(judge=judge, output_token_limit=output_token_limit)]

  versions = {'agentevals_version': AGENTEVALS_VERSION, 'openevals_version': OPENEVALS_VERSION}
  return await _score_with_baseline(
    args,
    arm='agentevals',
    step=f'agentevals:{args.source_run}',
    versions=versions,
    open_judge=lambda config, settings: open_openevals_judge(config, settings),
    metrics_for=metrics_for,
  )


async def _score_with_openevals(args: argparse.Namespace) -> int:
  """Repeat a collection run with the OpenEvals metrics of its benchmark; the manifest records the step and its run."""
  keys = [key for key in OPENEVALS_METRIC_KEYS if key in (args.metrics or ())]

  def metrics_for(
    configuration: Configuration, judge: OpenEvalsJudge, output_token_limit: int
  ) -> list[EvaluationMetric]:
    metrics = openevals_metrics(configuration.benchmark, judge, output_token_limit=output_token_limit)
    if missing := [key for key in keys if key not in metrics]:
      raise ValueError(f'OpenEvals has no {", ".join(missing)} metric for {configuration.benchmark}')
    return [metric for key, metric in metrics.items() if not keys or key in keys]

  # Without --metrics, the step scores every metric of the run's benchmark.
  step = f'openevals:{args.source_run}' + (f':{"+".join(keys)}' if keys else '')
  versions = {'openevals_version': OPENEVALS_VERSION}
  return await _score_with_baseline(
    args,
    arm='openevals',
    step=step,
    versions=versions,
    open_judge=lambda config, settings: open_openevals_judge(
      config, settings, verdict_store=DEFAULT_OUTPUTS / 'openevals_verdicts.sqlite'
    ),
    metrics_for=metrics_for,
  )


async def _score_with_promptfoo(args: argparse.Namespace) -> int:
  """Repeat an ERB or WixQA collection run with the promptfoo metrics of its benchmark; the manifest records the step
  and its run."""
  keys = [key for key in PROMPTFOO_METRIC_KEYS if key in (args.metrics or ())]

  def metrics_for(
    configuration: Configuration, judge: PromptfooJudge, output_token_limit: int
  ) -> list[EvaluationMetric]:
    metrics = promptfoo_metrics(configuration.benchmark, judge, output_token_limit=output_token_limit)
    if not metrics:
      raise ValueError(
        f'promptfoo grades no plan against a reference plan; run {args.source_run} is {configuration.id}'
      )
    return [metric for key, metric in metrics.items() if not keys or key in keys]

  # Without --metrics, the step scores every metric of the run's benchmark.
  step = f'promptfoo:{args.source_run}' + (f':{"+".join(keys)}' if keys else '')
  versions = {'promptfoo_version': PROMPTFOO_VERSION}
  return await _score_with_baseline(
    args,
    arm='promptfoo',
    step=step,
    versions=versions,
    open_judge=lambda config, settings: open_promptfoo_judge(
      config, settings, verdict_store=DEFAULT_OUTPUTS / 'promptfoo_verdicts.sqlite'
    ),
    metrics_for=metrics_for,
  )


async def _score_with_strands(args: argparse.Namespace) -> int:
  """Repeat a collection run with the Strands Evals metric of its benchmark; the manifest records the step and its
  run."""

  def metrics_for(configuration: Configuration, judge: StrandsJudge, output_token_limit: int) -> list[EvaluationMetric]:
    return list(strands_metrics(configuration.benchmark, judge, output_token_limit=output_token_limit).values())

  versions = {'strands_evals_version': STRANDS_EVALS_VERSION, 'strands_agents_version': STRANDS_AGENTS_VERSION}
  return await _score_with_baseline(
    args,
    arm='strands',
    step=f'strands:{args.source_run}',
    versions=versions,
    open_judge=open_strands_judge,
    metrics_for=metrics_for,
    # A check gets as many judge calls as the judge has attempts at a valid output.
    judge_fields=('model', 'temperature', 'thinking_level', 'output_attempts'),
  )


async def _score_with_baseline[Judge](
  args: argparse.Namespace,
  *,
  arm: str,
  step: str,
  versions: Mapping[str, str],
  open_judge: Callable[[JudgeConfig, JudgeSettings], AbstractAsyncContextManager[Judge]],
  metrics_for: Callable[[Configuration, Judge, int], list[EvaluationMetric]],
  judge_fields: Sequence[str] = ('model', 'temperature', 'thinking_level'),
) -> int:
  """Repeat a collection run with the metrics of a baseline framework, judged by the shared judge as that framework
  calls it (``open_judge``). The run records the judge settings of ``judge_fields``, those the framework's verdicts
  depend on, and a retry must have the same.

  The step completes as a judge step does: once no sample is unresolved. ``--retry`` scores again the unresolved
  samples of the step's latest attempt, and a retry that resolves them all completes the step.
  """
  config = load_config(args.config_dir)
  load_environment()
  settings = Settings()
  if (judge_setup := _judge_setup(config, args)) is None:
    return 2
  judge_config, judge_settings = judge_setup
  manifest = Manifest(args.manifest)
  base_step = step = _ablation_step(step, args)
  arm = _ablation_arm(arm, args)
  chain = _step_chain(manifest, base_step)
  if args.retry:
    # As in `judge`: retrying the latest attempt leaves every other sample's latest attempt resolved.
    if not chain or args.retry != chain[-1]:
      latest = f'its latest attempt is {chain[-1]}' if chain else 'it has no run yet'
      print(f'{arm}: --retry must name the latest attempt of {base_step}; {latest}', file=sys.stderr)
      return 2
    step = f'{base_step}:retry-{sum(name.startswith(f"{base_step}:retry-") for name in manifest.latest()) + 1}'
  details: dict[str, Any] = {
    'source_run_id': str(args.source_run),
    **versions,
    'judge': _judge_fields(judge_config, judge_fields),
  }
  run_ids: tuple[UUID, ...] = ()
  try:
    async with open_database(settings) as db_manager, open_judge(judge_config, judge_settings) as judge:
      # The service's own check raises a bare RuntimeError; this one is recorded like any other database error.
      if not await db_manager.health_check():
        raise DatabaseConnectionError('Database health check failed')
      source = await _collection_run(db_manager, config, args.source_run)
      configuration = source.configuration
      metrics = metrics_for(configuration, judge, judge_config.output_token_limit)
      metric_names = [metric.name for metric in metrics]
      details.update(configuration=configuration.id, metrics=metric_names)
      if args.retry:
        sample_ids: list[UUID] | None = await _retry_samples(
          db_manager, args.retry, args.source_run, metric_names, judge=details['judge']
        )
      else:
        sample_ids = _listed_samples(args.samples_file, source) if args.samples_file else None
      async with build_service(settings, db_manager, metrics=metrics) as service:
        handle = await service.repeat_evaluation(
          source_run_id=args.source_run,
          metrics=metric_names,
          max_concurrent_samples=args.max_concurrent_samples,
          sample_ids=sample_ids,
          metadata={
            'step': step,
            'configuration': configuration.id,
            'arm': arm,
            'repetition': 1,
            'judge': details['judge'],
          },
        )
        run_ids = (handle.run.id,)
        # A crash past this point leaves the step started, with the run it made.
        manifest.append(step, StepStatus.STARTED, run_ids=run_ids, details=details)
        run = await handle.execute()
      failed_units = await _failed_units(db_manager, run.id)
      unresolved = await _unresolved_samples(db_manager, run.id, metric_names)
  except (ValueError, PersistenceError, psycopg.Error) as error:
    _record_failure(manifest, step, arm, error, run_ids=run_ids, details=details)
    return 1
  details.update(run_status=run.status.value, failed_units=failed_units, unresolved=[str(s) for s in unresolved])
  manifest.append(step, StepStatus.FAILED if unresolved else StepStatus.COMPLETED, run_ids=run_ids, details=details)
  if args.retry and not unresolved:
    # The step completes once a retry resolves what its earlier runs left; its runs are every attempt in order.
    base = manifest.latest().get(base_step)
    manifest.append(
      base_step,
      StepStatus.COMPLETED,
      run_ids=tuple(dict.fromkeys((*chain, *run_ids))),
      details={**(base.details if base else {}), 'unresolved': []},
    )
  scored = ', '.join(metric_names)
  print(f'{arm}: run {run.id} {run.status.value}, scoring {scored} on the traces of {args.source_run}')
  for metric_name, kinds in failed_units.items():
    print(f'  {metric_name} failed units: ' + ', '.join(f'{count} {kind}' for kind, count in kinds.items()))
  if unresolved:
    print(f'{arm}: failed: {len(unresolved)} samples are unresolved; score them again with --retry {run.id}')
  return 1 if unresolved else 0


async def _judge(args: argparse.Namespace) -> int:
  """Repeat a collection run with one arm's metrics; the manifest records the step, its run and unresolved samples."""
  if args.repetition != 1 and args.arm != 'main':
    print('judge: only the main arm has repetitions', file=sys.stderr)
    return 2
  if args.pilot and args.samples_file:
    print('judge: --pilot and --samples-file each choose the samples; pass one', file=sys.stderr)
    return 2
  config = load_config(args.config_dir)
  load_environment()
  configure_logging(LoggingSettings.from_env())
  settings = Settings()
  if (judge_setup := _judge_setup(config, args)) is None:
    return 2
  judge_config, judge_settings = judge_setup
  manifest = Manifest(args.manifest)
  only = (
    ':recall' if args.recall_only else ':answer' if args.answer_only else ':precision' if args.precision_only else ''
  )
  base_step = _ablation_step(f'judge:{args.source_run}:{args.arm}:{args.repetition}{only}', args)
  chain = _step_chain(manifest, base_step)
  step = base_step
  if args.pilot:
    step = f'{base_step}:pilot'
  elif args.retry:
    # Retrying only the latest attempt keeps every other sample's latest attempt resolved, so the step is complete
    # exactly when a retry leaves nothing unresolved.
    if not chain or args.retry != chain[-1]:
      latest = f'its latest attempt is {chain[-1]}' if chain else 'it has no run yet'
      print(f'judge: --retry must name the latest attempt of {base_step}; {latest}', file=sys.stderr)
      return 2
    step = f'{base_step}:retry-{sum(name.startswith(f"{base_step}:retry-") for name in manifest.latest()) + 1}'
  details: dict[str, Any] = {
    'source_run_id': str(args.source_run),
    'judge': _judge_fields(judge_config, ('model', 'temperature', 'thinking_level', 'output_attempts')),
  }
  run_ids: tuple[UUID, ...] = ()
  try:
    async with (
      open_database(settings) as db_manager,
      open_judge_client(
        judge_config,
        judge_settings,
        verdict_store=DEFAULT_OUTPUTS / 'judge_verdicts.sqlite' if args.arm == 'main' else None,
        repetition=args.repetition,
      ) as judge,
    ):
      if not await db_manager.health_check():
        raise DatabaseConnectionError('Database health check failed')
      source = await _collection_run(db_manager, config, args.source_run)
      configuration = source.configuration
      metrics = judge_metrics(
        configuration.benchmark,
        args.arm,
        judge=judge,
        db_manager=db_manager,
        output_token_limit=judge_config.output_token_limit,
      )
      if args.recall_only:
        metrics = [metric for metric in metrics if isinstance(metric, BaseContextualRecallJudgeMetric)]
      if args.answer_only:
        metrics = [metric for metric in metrics if isinstance(metric, AnswerCorrectnessJudgeMetric)]
      if args.precision_only:
        metrics = [metric for metric in metrics if isinstance(metric, ContextualPrecisionDocumentJudgeMetric)]
      if not metrics:
        raise ValueError(f'the {args.arm} arm does not apply to {configuration.benchmark}')
      metric_names = [metric.name for metric in metrics]
      if args.retry:
        sample_ids: list[UUID] | None = await _retry_samples(
          db_manager, args.retry, args.source_run, metric_names, judge=details['judge']
        )
      elif args.samples_file:
        sample_ids = _listed_samples(args.samples_file, source)
      else:
        sample_ids = await _scoped_samples(db_manager, config, source, args)
      details.update(
        configuration=configuration.id,
        metrics=metric_names,
        collection_failures=source.collection_failures,
        samples=len(source.traced) if sample_ids is None else len(sample_ids),
      )
      async with build_service(settings, db_manager, metrics=metrics) as service:
        handle = await service.repeat_evaluation(
          source_run_id=args.source_run,
          metrics=metric_names,
          max_concurrent_samples=args.max_concurrent_samples,
          sample_ids=sample_ids,
          metadata={
            'step': step,
            'configuration': configuration.id,
            'arm': _ablation_arm(args.arm, args),
            'repetition': args.repetition,
            'judge': details['judge'],
          },
        )
        run_ids = (handle.run.id,)
        # A crash past this point leaves the step started, with the run it made.
        manifest.append(step, StepStatus.STARTED, run_ids=run_ids, details=details)
        run = await handle.execute()
      failed_units = await _failed_units(db_manager, run.id)
      unresolved = await _unresolved_samples(db_manager, run.id, metric_names)
  except (ValueError, PersistenceError, psycopg.Error) as error:
    _record_failure(manifest, step, 'judge', error, run_ids=run_ids, details=details)
    return 1
  details.update(run_status=run.status.value, failed_units=failed_units, unresolved=[str(s) for s in unresolved])
  manifest.append(step, StepStatus.FAILED if unresolved else StepStatus.COMPLETED, run_ids=run_ids, details=details)
  if args.retry and not unresolved:
    # The real step completes once a retry resolves what its earlier runs left. Its runs are every attempt in order:
    # for each sample, the latest run that scored it holds its results.
    base = manifest.latest().get(base_step)
    manifest.append(
      base_step,
      StepStatus.COMPLETED,
      run_ids=tuple(dict.fromkeys((*chain, *run_ids))),
      details={**(base.details if base else {}), 'unresolved': []},
    )
  print(f'judge: run {run.id} {run.status.value}, {configuration.id} {args.arm} arm on the traces of {args.source_run}')
  for metric, kinds in failed_units.items():
    print(f'  {metric} failed units: ' + ', '.join(f'{count} {kind}' for kind, count in kinds.items()))
  if unresolved:
    print(f'judge: failed: {len(unresolved)} samples are unresolved; score them again with --retry {run.id}')
  return 1 if unresolved else 0


def _judge_setup(config: ExperimentConfig, args: argparse.Namespace) -> tuple[JudgeConfig, JudgeSettings] | None:
  judge_config = config.models.judges.get(args.judge) if args.judge else config.models.judge
  if judge_config is None:
    print(f'configs/models.yaml lists no judge {args.judge!r}', file=sys.stderr)
    return None
  settings = judge_settings(judge_config)
  if settings.api_key is None:
    print(
      f'The judge needs {"OPENAI_API_KEY" if judge_config.provider == "openai" else "GOOGLE_API_KEY"}.', file=sys.stderr
    )
    return None
  return judge_config, settings


def _judge_fields(judge_config: JudgeConfig, fields: Sequence[str]) -> dict[str, Any]:
  optional = {name for name in ('reasoning_effort', 'extra_body') if getattr(judge_config, name) is not None}
  return judge_config.model_dump(include={*fields, *optional})


def _ablation_step(step: str, args: argparse.Namespace) -> str:
  scope = f':{args.samples_file.stem}' if args.samples_file else ''
  return step + scope + (f'@{args.judge}' if args.judge else '')


def _ablation_arm(arm: str, args: argparse.Namespace) -> str:
  return f'{arm}@{args.judge}' if args.judge else arm


def _step_chain(manifest: Manifest, base_step: str) -> list[UUID]:
  """The runs of a judge step and of its retries, in the order they were made."""
  records = manifest.records()
  steps = [record for record in records if record.step == base_step or record.step.startswith(f'{base_step}:retry-')]
  return list(dict.fromkeys(run_id for record in steps for run_id in record.run_ids))


class _CollectionRun(NamedTuple):
  configuration: Configuration
  dataset_id: UUID
  traced: frozenset[UUID]
  collection_failures: int


async def _collection_run(db_manager: DatabaseManager, config: ExperimentConfig, run_id: UUID) -> _CollectionRun:
  """A finished collection run: its configuration, dataset, traced samples and samples without a trace."""
  async with UnitOfWork(db_manager) as uow:
    run = await uow.evaluation_runs.get_by_id_or_raise(run_id)
    dataset = await uow.datasets.get_by_id_or_raise(run.dataset_id)
    agent = await uow.agents.get_by_id_or_raise(run.agent_id)
    run_samples = await uow.evaluation_run_samples.list_by_evaluation_run(run_id)
  if run.source_run_id is not None:
    raise ValueError(f'run {run_id} repeats run {run.source_run_id}; pass the collection run')
  if run.status not in (EvaluationStatus.COMPLETED, EvaluationStatus.PARTIALLY_COMPLETED):
    raise ValueError(f'collection run {run_id} is {run.status.value}, not finished')
  benchmarks = {
    name
    for name, source in config.benchmarks.items()
    if dataset.name in (source.dataset_name, benchmark_steps.pilot_dataset_name(source))
  }
  agent_version = (agent.name, agent.version_tag)
  matches = [
    c for c in config.configurations if c.benchmark in benchmarks and (c.agent, c.version_tag) == agent_version
  ]
  if len(matches) != 1:
    raise ValueError(f'run {run_id} ({dataset.name}, {agent.name}/{agent.version_tag}) matches no configuration')
  traced = frozenset(run_sample.sample_id for run_sample in run_samples if run_sample.trace_id is not None)
  return _CollectionRun(matches[0], run.dataset_id, traced, len(run_samples) - len(traced))


async def _scoped_samples(
  db_manager: DatabaseManager, config: ExperimentConfig, source: _CollectionRun, args: argparse.Namespace
) -> list[UUID] | None:
  """The traced samples of a pilot or of the ERB whole-trace arm, by sample key; ``None`` for every traced one."""
  benchmark = source.configuration.benchmark
  keys: tuple[str, ...] | None = None
  if benchmark == 'erb' and args.arm == 'wt':
    keys = config.judge_samples.annotated_samples.get(benchmark, ())
  if args.pilot:
    pilot = config.judge_samples.pilot_samples.get(benchmark, ())
    keys = pilot if keys is None else tuple(key for key in pilot if key in keys)
  if keys is None:
    return None
  if not keys:
    raise ValueError(f'configs/judge.yaml lists no samples of {benchmark} for this step')
  prompts = benchmark_steps.sample_prompts(benchmark, config.benchmarks[benchmark], args.data_dir, keys)
  async with UnitOfWork(db_manager) as uow:
    samples = await uow.samples.list_by_dataset(source.dataset_id)
  ids = {sample.input_prompt: sample.id for sample in samples}
  missing = [key for key, prompt in zip(keys, prompts) if prompt not in ids]
  if missing:
    raise ValueError(f"the source run's dataset has no samples with keys {missing}")
  # Collection failures have no trace to judge; the manifest counts them with the run's.
  scoped = [ids[prompt] for prompt in prompts if ids[prompt] in source.traced]
  if not scoped:
    raise ValueError(f'none of the samples {list(keys)} has a trace in the source run')
  return scoped


def _listed_samples(path: Path, source: _CollectionRun) -> list[UUID]:
  listed = [UUID(line) for line in path.read_text().split()]
  if not listed:
    raise ValueError(f'{path} lists no samples')
  if untraced := [str(sample_id) for sample_id in listed if sample_id not in source.traced]:
    raise ValueError(f'{path} lists samples without a trace in the source run: {untraced}')
  return listed


async def _retry_samples(
  db_manager: DatabaseManager,
  judge_run_id: UUID,
  source_run_id: UUID,
  metric_names: Sequence[str],
  *,
  judge: Mapping[str, Any] | None = None,
) -> list[UUID]:
  async with UnitOfWork(db_manager) as uow:
    judge_run = await uow.evaluation_runs.get_by_id_or_raise(judge_run_id)
    judge_metric_names = await uow.evaluation_run_metrics.list_metrics(judge_run_id)
  if judge_run.source_run_id != source_run_id or sorted(judge_metric_names) != sorted(metric_names):
    raise ValueError(f'run {judge_run_id} is not a run of this step')
  if judge is not None and (recorded := (judge_run.metadata or {}).get('judge')) != judge:
    raise ValueError(f'run {judge_run_id} was judged with {recorded}, not with {judge}')
  unresolved = await _unresolved_samples(db_manager, judge_run_id, metric_names)
  if not unresolved:
    raise ValueError(f'run {judge_run_id} has no unresolved samples')
  return unresolved


async def _unresolved_samples(db_manager: DatabaseManager, run_id: UUID, metric_names: Sequence[str]) -> list[UUID]:
  async with UnitOfWork(db_manager) as uow:
    planned = await uow.evaluation_run_plan_samples.list_sample_ids(run_id)
    run_samples = await uow.evaluation_run_samples.list_by_evaluation_run(run_id)
    computations = await uow.metric_computations.list_by_evaluation_run(run_id)
  return unresolved_samples(planned, run_samples, computations, metric_names)


def unresolved_samples(
  planned: Sequence[UUID],
  run_samples: Sequence[EvaluationRunSample],
  computations: Sequence[MetricComputation],
  metric_names: Sequence[str],
) -> list[UUID]:
  """Planned samples that did not complete, or with a metric that has no outcome.

  Completed computations, persisted skips and judge outcomes are outcomes. A metric without any computation, or with
  one failed for another reason (provider, trace load, unclassified), is unresolved. A sample whose compute phase did
  not complete is unresolved even with computations, since an interruption can leave only some of them persisted.
  """
  completed = {
    run_sample.sample_id for run_sample in run_samples if run_sample.status is EvaluationSampleStatus.COMPLETED
  }
  sample_ids = {run_sample.id: run_sample.sample_id for run_sample in run_samples}
  resolved: defaultdict[tuple[UUID, str], list[bool]] = defaultdict(list)
  for computation in computations:
    resolved[(sample_ids[computation.evaluation_run_sample_id], computation.metric)].append(
      computation.status is not MetricComputationStatus.FAILED
      or (computation.metadata or {}).get('failure') in JUDGE_OUTCOMES
    )
  return [
    sample_id
    for sample_id in planned
    if sample_id not in completed
    or not all(resolved[(sample_id, metric)] and all(resolved[(sample_id, metric)]) for metric in metric_names)
  ]


async def _failed_units(db_manager: DatabaseManager, run_id: UUID) -> dict[str, dict[str, int]]:
  """The run's failed computations per metric and failure class, ``unclassified`` when the metric recorded none."""
  async with UnitOfWork(db_manager) as uow:
    computations = await uow.metric_computations.list_by_evaluation_run(run_id)
  counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
  for computation in computations:
    if computation.status is MetricComputationStatus.FAILED:
      counts[computation.metric][(computation.metadata or {}).get('failure', 'unclassified')] += 1
  return {metric: dict(sorted(kinds.items())) for metric, kinds in sorted(counts.items())}


def _record_failure(
  manifest: Manifest,
  step: str,
  name: str,
  error: Exception,
  *,
  run_ids: tuple[UUID, ...] = (),
  details: Mapping[str, Any] | None = None,
) -> bool:
  error_text = f'{type(error).__name__}: {error}'
  manifest.append(step, StepStatus.FAILED, run_ids=run_ids, details={**(details or {}), 'error': error_text})
  print(f'{name}: failed: {error_text}')
  return False
