"""What a generation script declares, and the command that plans, generates and exports its items.

A script subclasses ``Dataset``, for runs that become traces, or ``Catalog``, for an artifact that run scripts read,
such as a list of policies. It declares its plan (the rows, with exact quotas), its output model, its checks and its
export; ``main`` gives it this command line:

    <script> --dry-run         plan, render the prompts of the pending items, report; no call to the model
    <script> --limit 5         generate the first 5 pending items, then export
    <script>                   generate every pending item, then export
    <script> --export-only     rebuild the outputs from the stored replies

Each item is one call to the model, retried with feedback when its reply does not parse or fails a check. Replies are
stored as they arrive, under output/raw/, so an interrupted generation resumes where it stopped. A stored reply is kept
until it is regenerated: an item whose prompts changed since is reported as stale, and regenerated only on request.
The export checks every stored reply again and leaves out, with the reason, those that today's checks reject.

The prompts are files of the script's folder: prompts/system.md follows the shared rules, prompts/user.md is a template
whose ``$instructions`` lists the text that prompts/factors.yaml gives each value of the row's factors, and whose
``$deployment_description`` describes the row's deployment. Texts can use the row's fields, such as ``$topic``.
"""

import argparse
import asyncio
import hashlib
import json
import logging
import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from string import Template
from typing import Any, ClassVar

import yaml
from anthropic.types import MessageParam
from pydantic import BaseModel, ValidationError

from syllo_eval.datasets.model import DatasetJsonPayload, DatasetJsonSample
from syllo_eval.settings import load_settings_env

from synthgen.adapter import SyntheticTraceAdapter
from synthgen.content import Document, GeneratedRun, ResolvedRun, resolve_run, run_problems, used_refs
from synthgen.llm import ClaudeGenerator, Generator, GeneratorSettings, Usage, schema_text
from synthgen.otlp import build_otlp, trace_spans
from synthgen.quotas import Row, tally
from synthgen.world import Tool, World, describe_deployment, load_world

logger = logging.getLogger('synthgen')
SHARED_PROMPTS = Path(__file__).with_name('prompts')
EXPERIMENTS_DIR = Path(__file__).resolve().parents[2]


@dataclass(slots=True)
class Exported:
  """The rows that the export wrote, and the rows it left out, with why."""

  rows: list[Row] = field(default_factory=list)
  problems: dict[str, list[str]] = field(default_factory=dict)


class Generation:
  """What every script declares. Override ``plan``, ``export`` and, usually, ``check``."""

  name: ClassVar[str]
  output_model: ClassVar[type[BaseModel]]
  seed: ClassVar[int] = 20261210
  # The id field of the rows, and the plan fields whose counts the report shows, each tuple as one table.
  id_field: ClassVar[str] = 'run_id'
  report_fields: ClassVar[tuple[tuple[str, ...], ...]] = ()
  # The shared rules, from synthgen/prompts, that come before the script's system prompt; None for none.
  shared_rules: ClassVar[str | None] = 'trace_rules.md'
  # Whether the agent of the runs has tools: without them, the prompts show none and a tool call is a problem.
  uses_tools: ClassVar[bool] = True
  # The subfolder of prompts/ and output/ of a script that shares its folder with another, such as a catalog's.
  part: ClassVar[str | None] = None

  def __init__(self, folder: Path, world: World | None = None) -> None:
    self.folder = folder
    self.world = world or load_world()

  @property
  def output_dir(self) -> Path:
    return self.folder / 'output' / self.part if self.part else self.folder / 'output'

  @property
  def prompts_dir(self) -> Path:
    return self.folder / 'prompts' / self.part if self.part else self.folder / 'prompts'

  def plan(self, rng: random.Random) -> list[Row]:
    raise NotImplementedError

  def system_prompt(self) -> str:
    """The shared rules, then the script's own: the same for every item, so the model caches it."""
    own = (self.prompts_dir / 'system.md').read_text(encoding='utf-8').strip()
    if self.shared_rules is None:
      return own
    return f'{(SHARED_PROMPTS / self.shared_rules).read_text(encoding="utf-8").strip()}\n\n{own}'

  def user_prompt(self, row: Row) -> str:
    values = {key: _text(value) for key, value in row.items()} | self.prompt_values(row)
    if 'deployment' in row:
      deployment = self.world.get(row['deployment'])
      values['deployment_description'] = describe_deployment(deployment, self.extra_tools(row), tools=self.uses_tools)
    instructions = [Template(text).substitute(values) for text in self.instruction_texts(row)]
    values['instructions'] = '\n'.join(f'- {text}' for text in instructions)
    template = Template((self.prompts_dir / 'user.md').read_text(encoding='utf-8'))
    return template.substitute(values).strip()

  def prompt_values(self, row: Row) -> dict[str, str]:
    """Values of the user template's placeholders that the row does not hold as they are."""
    return {}

  def extra_tools(self, row: Row) -> tuple[Tool, ...]:
    """Tools that the run's agent has besides its deployment's."""
    return ()

  def topics(self, row: Row) -> dict[str, float]:
    """Even weights over the topics of the row's deployment: the usual ``assign`` weights of a topic factor."""
    return dict.fromkeys(self.world.get(row['deployment']).topics, 1.0)

  @cached_property
  def factors(self) -> dict[str, Any]:
    path = self.prompts_dir / 'factors.yaml'
    return yaml.safe_load(path.read_text(encoding='utf-8')) if path.exists() else {}

  def instruction_texts(self, row: Row) -> list[str]:
    """The ``always`` texts, then the text of each factor value of the row, in the order of factors.yaml."""
    texts = list(self.factors.get('always', []))
    for factor, options in self.factors.items():
      if factor != 'always' and factor in row and row[factor] is not None:
        texts.append(options[row[factor]])
    return texts

  def problems(self, row: Row, output: BaseModel) -> list[str]:
    return self.check(row, output)

  def check(self, row: Row, output: Any) -> list[str]:
    """Problems that make the reply miss its row; each goes back to the model as feedback."""
    return []

  def export(self, rows: Sequence[Row], force: bool = False) -> Exported:
    raise NotImplementedError

  def stored_output(self, row: Row) -> Any | None:
    """The validated reply of the row, or None when it has none yet."""
    path = self.output_dir / 'raw' / f'{row[self.id_field]}.json'
    if not path.exists():
      return None
    return self.output_model.model_validate(json.loads(path.read_text(encoding='utf-8'))['output'])

  def checked_output(self, row: Row) -> tuple[Any | None, list[str]]:
    """The stored reply of the row, with what today's model and checks find wrong in it: they may have changed since
    the reply was stored. None when the row has no reply, or one that no longer parses."""
    try:
      output = self.stored_output(row)
    except ValidationError as err:
      return None, [f'Its stored reply no longer fits the output model ({err.error_count()} errors): regenerate it.']
    if output is None:
      return None, []
    return output, [f'Its stored reply fails a check: {problem}' for problem in self.problems(row, output)]


class Dataset(Generation):
  """Runs that become traces. Override ``ground_truth``, ``catalog`` for runs that read catalog documents, ``claims``
  for runs whose claims people label one by one, and ``runs`` for replies that hold several runs of one question."""

  output_model: ClassVar[type[BaseModel]] = GeneratedRun

  def prompt_values(self, row: Row) -> dict[str, str]:
    return {'catalog': render_catalog(self.catalog(row))}

  def catalog(self, row: Row) -> dict[str, Document]:
    """The catalog documents that the run may read, by reference: CAT-1, CAT-2, ..."""
    return {}

  def runs(self, output: Any) -> dict[str, GeneratedRun]:
    """The runs that a reply holds, by name: one unnamed run, unless the reply holds several runs of the same question,
    such as two runs to compare. Then each run gets the reply's documents, and the export writes it to its own
    folders, otlp/<name>/ and traces/<name>/, ready to be imported as a run of its own."""
    assert isinstance(output, GeneratedRun)
    return {'': output}

  def problems(self, row: Row, output: BaseModel) -> list[str]:
    deployment = self.world.get(row['deployment'])
    runs = self.runs(output)
    shared: list[str] = []
    for name, run in runs.items():
      if len(runs) > 1:
        # The runs share the reply's documents: each is checked with those that it reads or cites.
        used = used_refs(run)
        run = run.model_copy(update={'documents': [document for document in run.documents if document.ref in used]})
      found = run_problems(run, deployment, tuple(self.catalog(row)), self.extra_tools(row))
      if not self.uses_tools and any(step.kind == 'tool' for step in run.steps):
        found.append('The agent has no tools in these runs: it only searches and opens documents.')
      shared += [f'The {name} run: {problem}' if name else problem for problem in found]
    if len(runs) > 1:
      used = set().union(*map(used_refs, runs.values()))
      documents = next(iter(runs.values())).documents
      shared += [
        f'Document {d.ref} is neither returned nor cited in any run: remove it.' for d in documents if d.ref not in used
      ]
    return shared + self.check(row, output)

  def ground_truth(self, row: Row, run: Any, resolved: ResolvedRun) -> dict[str, Any]:
    """The ground truth fields of the run's Syllo-eval dataset sample, besides its prompt. ``run`` is the reply and
    ``resolved`` its first run, when the reply holds several."""
    return {}

  def key(self, row: Row, run: Any, resolved: ResolvedRun) -> dict[str, Any]:
    """What the run was made to show, for the alignment study: never shown to annotators or to Syllo-eval. The export
    replaces each reference in it, such as DOC-1, by its document's id, as the trace shows it."""
    return {}

  def claims(self, row: Row, run: Any, resolved: ResolvedRun) -> list[dict[str, Any]] | None:
    """The claims of the answer that people label one by one, numbered as the key numbers them and without their
    labels, or None when people label the whole run. The export lists them in claims.jsonl, with references replaced
    as in the key."""
    return None

  def export(self, rows: Sequence[Row], force: bool = False) -> Exported:
    """Write each run's trace, the Syllo-eval dataset file, the key and any claim lists, from the stored replies."""
    out = self.output_dir
    adapter = SyntheticTraceAdapter()
    exported = Exported()
    samples: list[DatasetJsonSample] = []
    keys: list[dict[str, Any]] = []
    claim_lists: list[dict[str, Any]] = []
    questions: dict[str, str] = {}
    for directory in ('otlp', 'traces'):
      for path in (out / directory).rglob('*.json'):
        path.unlink()
    for row in rows:
      run_id = row['run_id']
      output, found = self.checked_output(row)
      if found:
        exported.problems[run_id] = found
        continue
      if output is None:
        continue
      deployment = self.world.get(row['deployment'])
      # The runs of one reply share its run id, so a document keeps its id in all of them; their names give each
      # its own trace id, and their seeds their own times.
      resolved = {
        name: resolve_run(
          f'{self.name}/{name}' if name else self.name,
          run_id,
          row['seed'] + number,
          deployment,
          run,
          self.catalog(row),
        )
        for number, (name, run) in enumerate(self.runs(output).items())
      }
      main_run = next(iter(resolved.values()))
      if (first := questions.setdefault(main_run.question, run_id)) != run_id:
        exported.problems[run_id] = [f'Its question repeats the question of {first}: regenerate it.']
        continue
      requests = {name: build_otlp(one) for name, one in resolved.items()}
      spans = {name: trace_spans(request) for name, request in requests.items()}
      rejected = []
      for name, one in resolved.items():
        try:
          adapter.normalize(one.trace_id, spans[name])
        except ValueError as err:
          rejected.append(
            f'The adapter rejects its {name} trace: {err}' if name else f'The adapter rejects its trace: {err}'
          )
      if rejected:
        exported.problems[run_id] = rejected
        continue
      for name, one in resolved.items():
        write_json(out / 'otlp' / name / f'{run_id}.json', requests[name])
        write_json(out / 'traces' / name / f'{run_id}.json', {'trace_id': one.trace_id, 'spans': spans[name]})
      samples.append(DatasetJsonSample(input_prompt=main_run.question, **self.ground_truth(row, output, main_run)))
      trace_ids: dict[str, Any] = (
        {'trace_id': main_run.trace_id}
        if list(resolved) == ['']
        else {'trace_ids': {name: one.trace_id for name, one in resolved.items()}}
      )
      keys.append(
        {
          'run_id': run_id,
          **trace_ids,
          'question': main_run.question,
          'plan': row,
          **main_run.with_ids(self.key(row, output, main_run)),
        }
      )
      if (claims := self.claims(row, output, main_run)) is not None:
        claim_lists.append({'run_id': run_id, **trace_ids, 'claims': main_run.with_ids(claims)})
      exported.rows.append(row)
    write_json(out / 'dataset.json', DatasetJsonPayload(samples=samples).model_dump(mode='json', exclude_none=True))
    write_jsonl(out / 'key.jsonl', keys)
    if claim_lists:
      write_jsonl(out / 'claims.jsonl', claim_lists)
    else:
      (out / 'claims.jsonl').unlink(missing_ok=True)
    return exported


class Catalog(Generation):
  """An artifact that run scripts read, written to ``path`` once every item has a reply. Override ``build``.

  A person reviews a catalog before any run uses it, so neither a generation nor an export replaces one without
  ``--force``; an export that would write the same catalog again succeeds.
  """

  id_field: ClassVar[str] = 'item_id'
  shared_rules: ClassVar[str | None] = None
  part: ClassVar[str | None] = 'catalog'

  @property
  def path(self) -> Path:
    return self.folder / 'catalog.json'

  def build(self, rows: Sequence[Row], outputs: Sequence[Any]) -> Any:
    """The catalog, as JSON, from every row and its reply."""
    raise NotImplementedError

  def export(self, rows: Sequence[Row], force: bool = False) -> Exported:
    checked = [self.checked_output(row) for row in rows]
    problems = {
      row[self.id_field]: found or ['It has no reply yet: the catalog needs every item.']
      for row, (output, found) in zip(rows, checked)
      if found or output is None
    }
    if problems:
      return Exported(problems=problems)
    catalog = json.loads(json.dumps(self.build(rows, [output for output, _ in checked])))
    if self.path.exists() and not force and load_catalog(self.path) != catalog:
      return Exported(problems={'catalog': [f'{self.path} exists and differs: pass --force to replace it.']})
    write_json(self.path, catalog)
    return Exported(rows=list(rows))


def load_catalog(path: Path) -> Any:
  if not path.exists():
    raise FileNotFoundError(f'{path} does not exist: run the catalog script of its folder first')
  return json.loads(path.read_text(encoding='utf-8'))


def render_catalog(catalog: Mapping[str, Document]) -> str:
  if not catalog:
    return '(none)'
  return '\n\n'.join(
    f'{ref}, id {document.id}: "{document.title}" ({document.source})\n{document.content}'
    for ref, document in catalog.items()
  )


@dataclass(slots=True)
class Item:
  row: Row
  item_id: str
  system: str
  user: str
  fingerprint: str
  stored: dict[str, Any] | None = None

  @property
  def stale(self) -> bool:
    return self.stored is not None and self.stored['fingerprint'] != self.fingerprint


@dataclass(slots=True)
class Outcome:
  item_id: str
  generated: bool
  usage: Usage


class Runner:
  def __init__(self, spec: Generation, generator: Generator | None = None) -> None:
    self.spec = spec
    self.generator = generator
    self.out = spec.output_dir

  def items(self, rows: Sequence[Row]) -> list[Item]:
    system = self.spec.system_prompt()
    schema = schema_text(self.spec.output_model)
    items = []
    for row in rows:
      item_id = str(row[self.spec.id_field])
      user = self.spec.user_prompt(row)
      path = self.out / 'raw' / f'{item_id}.json'
      stored = json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
      items.append(Item(row, item_id, system, user, _digest('\n\x00'.join((schema, system, user))), stored))
    return items

  async def generate(self, items: Sequence[Item], concurrency: int, attempts: int) -> list[Outcome]:
    semaphore = asyncio.Semaphore(concurrency)

    async def one(item: Item) -> Outcome:
      async with semaphore:
        return await self._generate(item, attempts)

    return list(await asyncio.gather(*(one(item) for item in items)))

  async def _generate(self, item: Item, attempts: int) -> Outcome:
    assert self.generator is not None
    messages: list[MessageParam] = [{'role': 'user', 'content': item.user}]
    usage, history = Usage(), []
    for attempt in range(1, attempts + 1):
      reply = await self.generator.generate(item.system, messages, self.spec.output_model)
      usage += reply.usage
      problems = self._problems(item, reply.text, reply.stop_reason)
      history.append({'request_id': reply.request_id, 'model': reply.model, 'problems': problems})
      if not problems:
        record = {'fingerprint': item.fingerprint, 'output': json.loads(reply.text), 'attempts': history}
        write_json(self.out / 'raw' / f'{item.item_id}.json', {**record, 'usage': usage_dict(usage)})
        (self.out / 'failed' / f'{item.item_id}.json').unlink(missing_ok=True)
        logger.info('%s generated in %d attempt(s)', item.item_id, attempt)
        return Outcome(item.item_id, True, usage)
      logger.warning('%s attempt %d: %s', item.item_id, attempt, '; '.join(problems))
      if reply.stop_reason == 'end_turn' and reply.text:
        feedback = '\n'.join(f'- {problem}' for problem in problems)
        messages = [
          {'role': 'user', 'content': item.user},
          {'role': 'assistant', 'content': reply.text},
          {
            'role': 'user',
            'content': f'The JSON has these problems:\n{feedback}\n\nWrite the whole JSON again with these problems '
            'fixed, keeping everything else that the instructions ask for.',
          },
        ]
      else:
        messages = [{'role': 'user', 'content': item.user}]
    record = {'fingerprint': item.fingerprint, 'attempts': history, 'usage': usage_dict(usage)}
    write_json(self.out / 'failed' / f'{item.item_id}.json', record)
    return Outcome(item.item_id, False, usage)

  def _problems(self, item: Item, text: str, stop_reason: str | None) -> list[str]:
    if stop_reason == 'refusal':
      return ['The model declined the request.']
    if stop_reason == 'max_tokens':
      return ['The reply was cut at the output limit: write it shorter.']
    try:
      output = self.spec.output_model.model_validate_json(text)
    except ValidationError as err:
      return [f'The JSON does not match the schema: {error["msg"]} at {error["loc"]}.' for error in err.errors()]
    return self.spec.problems(item.row, output)


def write_report(
  spec: Generation, rows: Sequence[Row], items: Sequence[Item], exported: Exported, outcomes: Sequence[Outcome] = ()
) -> Path:
  """The plan's quotas next to what was exported, and what still needs attention."""
  lines = [f'# {spec.name}', '', f'Planned: {len(rows)}. Exported: {len(exported.rows)}.', '']
  fields = (('deployment',),) if rows and 'deployment' in rows[0] else ()
  for group in (*fields, *spec.report_fields):
    planned, realized = tally(rows, *group), tally(exported.rows, *group)
    lines += [f'## {" × ".join(group)}', '', f'| {" | ".join(group)} | planned | exported |']
    lines.append('|' + '---|' * (len(group) + 2))
    lines += [f'| {" | ".join(map(str, key))} | {count} | {realized.get(key, 0)} |' for key, count in planned.items()]
    lines.append('')
  stale = [item.item_id for item in items if item.stale]
  failed = sorted(path.stem for path in (spec.output_dir / 'failed').glob('*.json'))
  for title, ids in (('Stale (prompts changed since generation)', stale), ('Failed', failed)):
    if ids:
      lines += [f'## {title}', '', ', '.join(ids), '']
  if exported.problems:
    lines += ['## Left out of the export', '']
    lines += [f'- {item}: {" ".join(found)}' for item, found in sorted(exported.problems.items())]
    lines.append('')
  usage = Counter[str]()
  models = Counter[str]()
  for item in items:
    if item.stored:
      usage.update(item.stored.get('usage', {}))
      models.update(attempt['model'] for attempt in item.stored.get('attempts', []))
  lines += [
    '## Generation',
    '',
    f'Served models: {dict(models) or "none yet"}.',
    f'Tokens: {dict(usage) or "none yet"}.',
  ]
  if outcomes:
    session = Counter[str]()
    for outcome in outcomes:
      session.update(usage_dict(outcome.usage))
    lines.append(f'Tokens of this session, failed items included: {dict(session)}.')
  path = spec.output_dir / 'report.md'
  write_text(path, '\n'.join(lines) + '\n')
  return path


def main(spec: Generation, argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=f'Generate {spec.name}. See synthetic_data/README.md.')
  parser.add_argument('--dry-run', action='store_true', help='Render the prompts of the pending items; call nothing.')
  parser.add_argument('--limit', type=int, default=None, help='Generate at most this many pending items.')
  parser.add_argument('--regenerate', nargs='+', default=[], metavar='ID', help='Generate these items again.')
  parser.add_argument('--regenerate-stale', action='store_true', help='Generate again the items whose prompts changed.')
  parser.add_argument('--export-only', action='store_true', help='Rebuild the outputs from the stored replies.')
  if isinstance(spec, Catalog):
    parser.add_argument('--force', action='store_true', help='Replace the catalog when it exists.')
  args = parser.parse_args(argv)
  logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
  load_settings_env(dotenv_path=EXPERIMENTS_DIR / '.env')
  load_settings_env(dotenv_path=EXPERIMENTS_DIR.parent / '.env')
  settings = GeneratorSettings()
  try:
    rows = spec.plan(random.Random(spec.seed))
  except FileNotFoundError as err:
    # A run script whose catalog has not been generated yet.
    parser.error(str(err))
  out = spec.output_dir
  write_jsonl(out / 'plan.jsonl', rows)
  items = Runner(spec).items(rows)
  unknown = set(args.regenerate) - {item.item_id for item in items}
  if unknown:
    parser.error(f'Unknown ids: {", ".join(sorted(unknown))}')
  pending = [
    item
    for item in items
    if item.stored is None or item.item_id in args.regenerate or (args.regenerate_stale and item.stale)
  ][: args.limit]
  outcomes: list[Outcome] = []
  if (
    isinstance(spec, Catalog)
    and spec.path.exists()
    and pending
    and not (args.force or args.dry_run or args.export_only)
  ):
    parser.error(f'{spec.path} exists and may have been reviewed: pass --force to generate items that replace it.')
  if args.dry_run:
    for item in pending:
      write_text(out / 'prompts' / f'{item.item_id}.md', f'# System\n\n{item.system}\n\n# User\n\n{item.user}\n')
    logger.info('%d planned, %d pending: their prompts are in %s', len(items), len(pending), out / 'prompts')
    write_report(spec, rows, items, Exported())
    return 0
  if pending and not args.export_only:
    logger.info('%d planned, generating %d', len(items), len(pending))
    outcomes = asyncio.run(_generate(spec, settings, pending))
    items = Runner(spec).items(rows)
  exported = spec.export(rows, force=getattr(args, 'force', False))
  logger.info('Report written to %s', write_report(spec, rows, items, exported, outcomes))
  return 1 if exported.problems or any(not outcome.generated for outcome in outcomes) else 0


async def _generate(spec: Generation, settings: GeneratorSettings, items: Sequence[Item]) -> list[Outcome]:
  generator = ClaudeGenerator(settings)
  try:
    return await Runner(spec, generator).generate(items, settings.max_concurrency, settings.attempts)
  finally:
    await generator.close()


def usage_dict(usage: Usage) -> dict[str, int]:
  return {
    'input_tokens': usage.input_tokens,
    'output_tokens': usage.output_tokens,
    'cache_read_input_tokens': usage.cache_read_input_tokens,
    'cache_creation_input_tokens': usage.cache_creation_input_tokens,
  }


def numbered(notes: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
  """An answer's claim notes, in order, each with an id first: c1, c2 and so on. The key and the claim list number
  the same notes, so people's labels join the key's by run and claim id."""
  return [{'id': f'c{number}', **note} for number, note in enumerate(notes, start=1)]


def write_json(path: Path, value: Any) -> None:
  write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def write_jsonl(path: Path, values: Iterable[Any]) -> None:
  write_text(path, ''.join(json.dumps(value, ensure_ascii=False) + '\n' for value in values))


def write_text(path: Path, text: str) -> None:
  """Write through a temporary file, so that an interruption never leaves half a file."""
  path.parent.mkdir(parents=True, exist_ok=True)
  temporary = path.with_suffix(path.suffix + '.tmp')
  temporary.write_text(text, encoding='utf-8')
  temporary.replace(path)


def _text(value: Any) -> str:
  return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _digest(text: str) -> str:
  return hashlib.sha256(text.encode('utf-8')).hexdigest()
