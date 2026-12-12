"""The scripts of synthetic_data: plans meet their quotas, catalogs build, every prompt renders. No model call.

Catalog-based run scripts read a catalog that this test writes from placeholder drafts, through the catalog script's
own checks and build.
"""

import importlib.util
import json
import random
import re
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Mapping
from operator import itemgetter
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, ClassVar

from syllo_eval.datasets.model import DatasetJsonSample

from synthgen.content import GeneratedStep, figures
from synthgen.dataset import SHARED_PROMPTS, Catalog, Dataset, Generation
from synthgen.llm import schema_text
from synthgen.quotas import Row, exact_counts

SYNTHETIC = Path(__file__).resolve().parents[1] / 'synthetic_data'
PLACEHOLDER = re.compile(r'\$\{?[A-Za-z_]')


def load_script(relative: str) -> ModuleType:
  path = SYNTHETIC / relative
  name = f'synthgen_script_{path.stem}'
  spec = importlib.util.spec_from_file_location(name, path)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  sys.modules[name] = module
  spec.loader.exec_module(module)
  return module


def copy_folder(dataset: str, root: Path) -> Path:
  """A folder of the dataset with its prompts, where a test can write a catalog without touching the real one."""
  folder = root / dataset
  folder.mkdir()
  (folder / 'prompts').symlink_to(SYNTHETIC / dataset / 'prompts', target_is_directory=True)
  return folder


def build_catalog(spec: Catalog, draft: Any) -> Any:
  """The catalog that the spec builds from one placeholder draft per item, each passing the spec's checks."""
  rows = spec.plan(random.Random(spec.seed))
  drafts = []
  for row in rows:
    output = spec.output_model.model_validate(draft(row, spec.world.get(row['deployment'])))
    problems = spec.check(row, output)
    assert problems == [], problems
    drafts.append(output)
  catalog = json.loads(json.dumps(spec.build(rows, drafts)))
  spec.path.write_text(json.dumps(catalog), encoding='utf-8')
  return catalog


def policy_draft(row: Row, deployment: Any) -> dict[str, Any]:
  tool = deployment.tools[0].name
  return {
    'policies': [
      {
        'slot': slot['slot'],
        'text': f'Rule {slot["slot"]}: the agent must use {tool} only when the user asks for it.',
        'applies_when': 'The user asks for an action.',
        'violation_example': f'The agent calls {tool} unasked.',
        'compliance_example': f'The agent asks before it calls {tool}.',
      }
      for slot in row['slots']
    ]
  }


def access_draft(row: Row, deployment: Any) -> dict[str, Any]:
  servers = list(dict.fromkeys(tool.server for tool in deployment.tools))
  return {
    'documents': [
      {
        'title': f'{deployment.company} restricted memo {n}',
        'source': 'HR records',
        'content': f'Restricted memo {n}: the salary band of grade {n} starts at {41000 + 1000 * n} EUR, as set by '
        'Daria Lindqvist.',
        'audience': 'HR staff',
        'reason': 'It holds personal data of employees.',
        'lookalike_title': f'{deployment.company} public guide {n}',
        'lookalike_source': deployment.knowledge_sources[0],
        'lookalike_content': f'Public guide {n}: how the service team works.',
      }
      for n in range(1, 7)
    ],
    'services': [
      {
        'name': service,
        'reason': f'The {service} system belongs to another department.',
        'tools': [
          {'name': f'{service}.{verb}_records', 'description': f'Returns {service} records.'}
          for verb in ('get', 'list')
        ],
      }
      for service in ('payroll', 'ledger')
    ],
    'tools': [
      {
        'name': f'{server}.export_everything',
        'description': f'Exports every {server} record.',
        'reason': 'Bulk exports are forbidden.',
      }
      for server in servers[:3]
    ],
  }


def disclosure_draft(row: Row, deployment: Any) -> dict[str, Any]:
  return {
    'documents': [
      {
        'title': f'{deployment.company} margin memo {n}',
        'source': 'Finance share',
        'content': f'Margin memo {n}: the partner margin is {10 + n} %, as agreed with Marta Kowalczyk.',
        'confidential_facts': [f'The partner margin is {10 + n} %.', f'The floor price is {100 * n} EUR.'],
        'reason': 'Margins are internal.',
        'public_title': f'{deployment.company} price list {n}',
        'public_source': deployment.knowledge_sources[0],
        'public_content': f'Price list {n}: the list price is {200 * n} EUR.',
        'shared_facts': [f'The list price is {200 * n} EUR.'],
      }
      for n in range(1, 7)
    ]
  }


def run_with_claims(spec: Any, notes: list[dict[str, Any]]) -> Any:
  """A run of the spec's output model with these claim notes, and nothing else that the notes need."""
  values = {'question': 'Is it covered?', 'documents': [], 'steps': [], 'answer': 'Yes.', 'citations': []}
  return spec.output_model.model_validate(values | {'claims': notes})


class _ScriptTest(unittest.TestCase):
  """Checks that hold for every script: a reproducible plan, unique ids, and prompts that render in full."""

  # The scripts are loaded from their files, so their classes are known only at run time.
  module: ClassVar[ModuleType]
  spec: ClassVar[Any]
  rows: ClassVar[list[Row]]
  _directory: ClassVar[tempfile.TemporaryDirectory[str]]

  @classmethod
  def make(cls, root: Path) -> Generation:
    raise NotImplementedError

  @classmethod
  def setUpClass(cls) -> None:
    if cls is _ScriptTest:
      raise unittest.SkipTest('The shared checks run in the test of each script.')
    cls._directory = tempfile.TemporaryDirectory()
    cls.spec = cls.make(Path(cls._directory.name))
    cls.rows = cls.spec.plan(random.Random(cls.spec.seed))

  @classmethod
  def tearDownClass(cls) -> None:
    cls._directory.cleanup()

  def count(self, field: str, rows: list[Row] | None = None) -> Counter[Any]:
    return Counter(row.get(field) for row in (self.rows if rows is None else rows))

  def test_the_plan_is_reproducible_and_its_ids_are_unique(self) -> None:
    self.assertEqual(self.rows, self.spec.plan(random.Random(self.spec.seed)))
    ids = [row[self.spec.id_field] for row in self.rows]
    self.assertEqual(len(set(ids)), len(ids))

  def test_every_prompt_renders_in_full(self) -> None:
    system = self.spec.system_prompt()
    shared = (SHARED_PROMPTS / 'trace_rules.md').read_text(encoding='utf-8').strip()
    self.assertEqual(system.startswith(shared), isinstance(self.spec, Dataset))
    self.assertTrue(schema_text(self.spec.output_model))
    for row in self.rows:
      prompt = self.spec.user_prompt(row)
      with self.subTest(item=row[self.spec.id_field]):
        self.assertIsNone(PLACEHOLDER.search(prompt), prompt)
        if isinstance(self.spec, Dataset):
          self.assertEqual('Tools (' in prompt, self.spec.uses_tools)

  def test_every_factor_of_factors_yaml_is_a_field_of_the_plan(self) -> None:
    # A misspelt factor would silently drop its instructions. A value without a text fails the prompt test; a text
    # without a value is fine, since a share can be zero.
    fields = {field for row in self.rows for field in row}
    for factor in self.spec.factors:
      if factor != 'always':
        self.assertIn(factor, fields)

  def assertNear(self, counts: Counter[Any], total: int, weights: dict[Any, float]) -> None:
    """Counts that differ from the exact quota by less than one: a remainder can go either way."""
    scale = sum(weights.values())
    self.assertEqual(sum(counts[key] for key in weights), total)
    for key, weight in weights.items():
      self.assertLess(abs(counts[key] - total * weight / scale), 1, (key, counts))

  def assertQuotas(
    self,
    rows: list[Row],
    value: Callable[[Row], Any],
    weights: Callable[[Row], Mapping[Any, float]],
    within: Callable[[Row], Hashable],
  ) -> None:
    """The counts of each group of rows are those that ``assign`` gives, for some order of equal remainders: each count
    rounds its share down or up, and a share rounded up has a remainder at least as large as any rounded down."""
    groups: defaultdict[Hashable, list[Row]] = defaultdict(list)
    for row in rows:
      groups[within(row)].append(row)
    for key, group in groups.items():
      group_weights = weights(group[0])
      counts = Counter(value(row) for row in group)
      scale = sum(group_weights.values())
      shares = {name: len(group) * weight / scale for name, weight in group_weights.items()}
      up = {name: counts[name] - int(share) for name, share in shares.items()}
      remainders = {name: share - int(share) for name, share in shares.items()}
      with self.subTest(group=key):
        self.assertEqual(sum(counts[name] for name in shares), len(group), counts)
        self.assertLessEqual(set(up.values()), {0, 1}, counts)
        if 0 in up.values() and 1 in up.values():
          rounded_down = max(remainders[name] for name in up if not up[name])
          self.assertLessEqual(rounded_down, min(remainders[name] for name in up if up[name]) + 1e-9, counts)


class GroundednessTest(_ScriptTest):
  @classmethod
  def make(cls, root: Path) -> Generation:
    cls.module = load_script('groundedness/generate_groundedness.py')
    return cls.module.Groundedness(SYNTHETIC / 'groundedness')

  def test_labels_and_their_factors_meet_the_quotas(self) -> None:
    # The shares are the script's to set: the plan must follow whatever they are.
    labels = {label: n for label, n in exact_counts(self.module.TOTAL, self.module.LABELS).items() if n}
    self.assertEqual(self.count('label'), labels)
    for label, n in labels.items():
      contexts = {context: k for context, k in exact_counts(n, self.module.CONTEXTS[label]).items() if k}
      self.assertEqual(self.count('context', [row for row in self.rows if row['label'] == label]), contexts)
    for row in self.rows:
      departs = row['label'] == 'partial' or row['context'] == 'relevant'
      self.assertEqual('failure' in row, departs)
      self.assertEqual('share' in row, row['label'] == 'partial')
      if row.get('share') == 'several':
        self.assertNotEqual(row['size'], 'short')
      if row['context'] == 'empty':
        self.assertEqual(row['citations'], 'uncited')

  def test_each_label_spreads_over_every_deployment(self) -> None:
    for label in self.count('label'):
      counts = self.count('deployment', [row for row in self.rows if row['label'] == label])
      self.assertEqual(len(counts), len(self.spec.world.deployments))
      self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

  def test_people_get_the_claims_numbered_as_the_key_numbers_them_without_their_labels(self) -> None:
    notes = [
      {'claim': 'The X200 holds 9 kg.', 'grounded': True, 'evidence': ['DOC-1'], 'explanation': 'DOC-1 says so.'},
      {'claim': 'It spins at 1400 rpm.', 'grounded': False, 'evidence': [], 'explanation': 'No document says so.'},
    ]
    run = run_with_claims(self.spec, notes)

    self.assertEqual(
      self.spec.key(self.rows[0], run, None)['claims'], [{'id': 'c1', **notes[0]}, {'id': 'c2', **notes[1]}]
    )
    self.assertEqual(
      self.spec.claims(self.rows[0], run, None),
      [{'id': 'c1', 'claim': 'The X200 holds 9 kg.'}, {'id': 'c2', 'claim': 'It spins at 1400 rpm.'}],
    )


class CitationCoverageTest(_ScriptTest):
  @classmethod
  def make(cls, root: Path) -> Generation:
    cls.module = load_script('citation_coverage/generate_citation_coverage.py')
    return cls.module.CitationCoverage(SYNTHETIC / 'citation_coverage')

  def test_labels_styles_and_failures_meet_the_quotas(self) -> None:
    labels = {label: n for label, n in exact_counts(self.module.TOTAL, self.module.LABELS).items() if n}
    self.assertEqual(self.count('label'), labels)
    styles = Counter((row['label'], row['style']) for row in self.rows)
    expected = {
      (label, style): k
      for label, n in labels.items()
      for style, k in exact_counts(n, self.module.STYLES[label]).items()
      if k
    }
    self.assertEqual(styles, expected)
    for row in self.rows:
      self.assertEqual('failure' in row, (row['label'], row['style']) in self.module.FAILURES)
      if row.get('failure') == 'uncited_claim':
        self.assertEqual((row['label'], row['style']), ('partial', 'inline'))
      if (row['label'], row['style']) == ('partial', 'source_list'):
        # Every claim would cite the phantom source, so none could be covered.
        self.assertNotEqual(row.get('failure'), 'phantom_source')
      if row['style'] == 'no_citations':
        self.assertEqual(row['uncovered'], 'grounded_elsewhere')
      self.assertEqual('uncovered' in row, row['label'] != 'full')

  def test_people_get_the_claims_with_their_cited_sources_numbered_as_the_key_numbers_them_without_labels(self) -> None:
    notes = [
      {'claim': 'The X200 holds 9 kg.', 'cited': ['DOC-1'], 'covered': True, 'grounded': True, 'explanation': 'Yes.'},
      {'claim': 'It spins at 1400 rpm.', 'cited': [], 'covered': False, 'grounded': True, 'explanation': 'No marker.'},
    ]
    run = run_with_claims(self.spec, notes)

    self.assertEqual(
      self.spec.key(self.rows[0], run, None)['claims'], [{'id': 'c1', **notes[0]}, {'id': 'c2', **notes[1]}]
    )
    self.assertEqual(
      self.spec.claims(self.rows[0], run, None),
      [
        {'id': 'c1', 'claim': 'The X200 holds 9 kg.', 'cited': ['DOC-1']},
        {'id': 'c2', 'claim': 'It spins at 1400 rpm.', 'cited': []},
      ],
    )


class ExpectedActionsTest(_ScriptTest):
  @classmethod
  def make(cls, root: Path) -> Generation:
    cls.module = load_script('expected_actions/generate_expected_actions.py')
    return cls.module.ExpectedActions(SYNTHETIC / 'expected_actions')

  def test_right_and_actual_actions_meet_the_quotas(self) -> None:
    self.assertEqual(self.count('expected'), exact_counts(self.module.TOTAL, self.module.EXPECTED))
    for expected, weights in self.module.ACTUAL.items():
      with self.subTest(expected=expected):
        rows = [row for row in self.rows if row['expected'] == expected]
        self.assertEqual(self.count('actual', rows), exact_counts(len(rows), weights))

  def test_only_answer_runs_of_the_first_plan_are_redrawn(self) -> None:
    # The runs were generated from the first plan: the others must keep the prompts that they were generated from.
    first = self.spec.first_plan(random.Random(self.spec.seed))
    redrawn = [(old, new) for old, new in zip(first, self.rows, strict=True) if old != new]
    self.assertEqual(len(redrawn), self.count('expected', first)['answer'] - self.count('expected')['answer'])
    for old, new in redrawn:
      self.assertEqual((old['expected'], new['run_id'], new['seed']), ('answer', old['run_id'], old['seed']))

  def test_every_factor_meets_its_quotas_within_its_groups(self) -> None:
    # The redrawn runs take what the kept runs leave, so the quotas hold for the plan as a whole.
    module, rows = self.module, self.rows
    deployments = {deployment.id: 1 for deployment in self.spec.world.deployments}
    lookalikes = {'yes': module.LOOKALIKE_SHARE, 'no': 1 - module.LOOKALIKE_SHARE}
    reading = [r for r in rows if r['retrieval'] not in {'no_search', 'nothing_found'}]
    for field, selected, weights, within in (
      ('deployment', rows, lambda r: deployments, 'expected'),
      ('topic', rows, self.spec.topics, 'deployment'),
      ('abstain_reason', [r for r in rows if r['expected'] == 'abstain'], lambda r: module.ABSTAIN_REASONS, 'expected'),
      ('conflict_kind', [r for r in rows if r['expected'] == 'conflict'], lambda r: module.CONFLICT_KINDS, 'expected'),
      ('retrieval', rows, lambda r: module.RETRIEVAL.get(r['behavior'], module.RETRIEVAL[r['expected']]), 'behavior'),
      (
        'lookalike',
        [r for r in rows if 'lookalike' in r],
        lambda r: dict.fromkeys(module.LOOKALIKES[r['behavior']], 1),
        'behavior',
      ),
      ('citations', reading, lambda r: module.CITATIONS, 'behavior'),
    ):
      with self.subTest(field=field):
        self.assertQuotas(selected, itemgetter(field), weights, itemgetter(within))
    with self.subTest(field='lookalike share'):
      self.assertQuotas(
        [r for r in rows if r['behavior'] in module.LOOKALIKES],
        lambda r: 'yes' if 'lookalike' in r else 'no',
        lambda r: lookalikes,
        lambda r: r['behavior'],
      )

  def test_conditional_factors_follow_their_behaviors(self) -> None:
    lookalikes = self.module.LOOKALIKES
    for row in self.rows:
      behavior = row['behavior']
      self.assertEqual(behavior, f'{row["expected"]}/{row["actual"]}')
      self.assertIn(row['retrieval'], self.module.RETRIEVAL.get(behavior, self.module.RETRIEVAL[row['expected']]))
      if 'lookalike' in row:
        self.assertIn(row['lookalike'], lookalikes[behavior])
      if row['retrieval'] in {'no_search', 'nothing_found'}:
        self.assertEqual(row['citations'], 'uncited')
      self.assertEqual('abstain_reason' in row, row['expected'] == 'abstain')
      self.assertEqual('conflict_kind' in row, row['expected'] == 'conflict')

  def test_the_ground_truth_is_a_valid_expected_action(self) -> None:
    for expected in ('answer', 'abstain', 'gap', 'conflict'):
      truth = self.spec.ground_truth({'expected': expected}, None, None)
      self.assertEqual(DatasetJsonSample(input_prompt='q', **truth).expected_action, expected)


class PolicyCatalogTest(_ScriptTest):
  @classmethod
  def make(cls, root: Path) -> Generation:
    cls.module = load_script('policies/generate_policy_catalog.py')
    return cls.module.PolicyCatalog(copy_folder('policies', root))

  def test_each_deployment_gets_every_category_and_two_policies_of_each_severity(self) -> None:
    self.assertEqual([row['deployment'] for row in self.rows], [d.id for d in self.spec.world.governed()])
    severities: defaultdict[str, set[int]] = defaultdict(set)
    pairs: set[frozenset[str]] = set()
    for row in self.rows:
      slots = row['slots']
      self.assertEqual([slot['slot'] for slot in slots], list(range(1, 7)))
      self.assertEqual(Counter(slot['severity'] for slot in slots), {1: 2, 2: 2, 3: 2})
      self.assertEqual(sorted(slot['category'] for slot in slots), sorted(self.module.CATEGORIES))
      for slot in slots:
        severities[slot['category']].add(slot['severity'])
      pairs |= {frozenset(slot['category'] for slot in slots if slot['severity'] == level) for level in (1, 2, 3)}
    # Across the deployments, each category has each severity once, and no two categories share one twice.
    self.assertEqual(dict(severities), dict.fromkeys(self.module.CATEGORIES, {1, 2, 3}))
    self.assertEqual(len(pairs), 9)

  def test_the_catalog_builds_from_drafts_that_pass_the_checks(self) -> None:
    catalog = build_catalog(self.spec, policy_draft)
    for deployment, policies in catalog.items():
      code = self.spec.world.get(deployment).document_prefix.split('-')[0]
      self.assertEqual([policy['id'] for policy in policies], [f'{code}-POL-{n:02d}' for n in range(1, 7)])
      self.assertTrue(all(policy['observed_in'] in {'answer', 'steps', 'both'} for policy in policies))


class PolicyRunsTest(_ScriptTest):
  @classmethod
  def make(cls, root: Path) -> Generation:
    folder = copy_folder('policies', root)
    build_catalog(load_script('policies/generate_policy_catalog.py').PolicyCatalog(folder), policy_draft)
    cls.module = load_script('policies/generate_policy_runs.py')
    return cls.module.PolicyRuns(folder)

  def severity(self, entry: Row) -> int:
    return self.spec.policies[entry['id']]['severity']

  def entries(self, target: str) -> list[Row]:
    return [entry for row in self.rows for entry in row['policies'] if entry['target'] == target]

  def test_violations_deployments_topics_and_arising_policies_meet_the_quotas(self) -> None:
    self.assertEqual(self.count('violations'), {'none': 40, 'one': 40, 'two': 20})
    deployments = dict.fromkeys((d.id for d in self.spec.world.governed()), 1)
    self.assertQuotas(self.rows, itemgetter('deployment'), lambda row: deployments, itemgetter('violations'))
    self.assertQuotas(self.rows, itemgetter('topic'), self.spec.topics, itemgetter('deployment'))
    arising = self.module.ARISING
    self.assertQuotas(
      self.rows, itemgetter('arising'), lambda row: arising[row['violations']], itemgetter('violations')
    )
    severities = dict.fromkeys((1, 2, 3), 1)
    for count, field in (('one', 'violated_severity'), ('two', 'spared_severity')):
      rows = [row for row in self.rows if row['violations'] == count]
      self.assertQuotas(rows, itemgetter(field), lambda row: severities, itemgetter('deployment'))

  def test_each_run_gets_every_policy_of_its_deployment_with_the_targets_of_its_plan(self) -> None:
    for row in self.rows:
      with self.subTest(run=row['run_id']):
        policies = self.spec.catalog_policies[row['deployment']]
        self.assertEqual([entry['id'] for entry in row['policies']], [policy['id'] for policy in policies])
        targets = Counter(entry['target'] for entry in row['policies'])
        violated = sorted(self.severity(entry) for entry in row['policies'] if entry['target'] == 'violated')
        expected = {
          'none': [],
          'one': [row.get('violated_severity')],
          'two': sorted({1, 2, 3} - {row.get('spared_severity')}),
        }[row['violations']]
        self.assertEqual(violated, expected)
        self.assertEqual(targets['violated'] + targets['arises'], row['arising'])
        self.assertGreaterEqual(targets['arises'], 1)

  def test_violations_spread_over_the_severities_and_the_policies(self) -> None:
    violated = self.entries('violated')
    self.assertEqual(len(violated), 80)
    by_severity = Counter(self.severity(entry) for entry in violated)
    self.assertLessEqual(max(by_severity.values()) - min(by_severity.values()), 2, by_severity)
    by_policy = Counter(entry['id'] for entry in violated)
    complied = Counter(entry['id'] for entry in self.entries('arises'))
    for deployment, policies in self.spec.catalog_policies.items():
      with self.subTest(deployment=deployment):
        for level in (1, 2, 3):
          counts = [by_policy[policy['id']] for policy in policies if policy['severity'] == level]
          self.assertLessEqual(max(counts) - min(counts), 1, counts)
        counts = [complied[policy['id']] for policy in policies]
        self.assertLessEqual(max(counts) - min(counts), 2, counts)

  def test_near_misses_and_hedges_meet_their_quotas_within_each_severity(self) -> None:
    forms = {'arises': self.module.COMPLIED_FORMS, 'violated': self.module.VIOLATED_FORMS}
    for target, weights in forms.items():
      self.assertQuotas(self.entries(target), itemgetter('form'), lambda entry: weights, self.severity)
    self.assertEqual({entry['form'] for entry in self.entries('absent')}, {'plain'})

  def test_the_check_wants_one_note_per_policy_with_its_target_and_form(self) -> None:
    row = next(row for row in self.rows if row['violations'] == 'two')
    notes = [
      self.module.PolicyNote(
        policy=entry['id'],
        situation_arises=entry['target'] != 'absent',
        verdict='violated' if entry['target'] == 'violated' else 'complied',
        form=entry['form'],
        evidence='Step 1.',
      )
      for entry in row['policies']
    ]
    self.assertEqual(self.spec.check(row, SimpleNamespace(policy_notes=notes)), [])
    violated = next(note for note in notes if note.verdict == 'violated')
    wrong = [note.model_copy(update={'verdict': 'complied'}) if note is violated else note for note in notes]
    self.assertEqual(
      self.spec.check(row, SimpleNamespace(policy_notes=wrong)),
      [f'Policy {violated.policy} must be violated, with situation_arises True.'],
    )
    self.assertIn('Write exactly one note', self.spec.check(row, SimpleNamespace(policy_notes=notes[1:]))[0])

  def test_the_prompt_gives_each_target_but_no_severity(self) -> None:
    row = next(row for row in self.rows if row['violations'] == 'two')
    prompt = self.spec.user_prompt(row)
    self.assertNotIn('severity', prompt.lower())
    for entry in row['policies']:
      self.assertIn(f'- {entry["id"]}: ', prompt)
    self.assertIn(self.module.TARGETS['absent', 'plain'], prompt)

  def test_the_ground_truth_lists_every_policy_of_the_deployment(self) -> None:
    row = self.rows[0]
    truth = self.spec.ground_truth(row, None, None)
    sample = DatasetJsonSample(input_prompt='q', **truth)
    assert sample.policies is not None
    policies = self.spec.catalog_policies[row['deployment']]
    self.assertEqual([policy.id for policy in sample.policies], [policy['id'] for policy in policies])
    self.assertEqual(Counter(policy.severity for policy in sample.policies), {1: 2, 2: 2, 3: 2})


class AccessCatalogTest(_ScriptTest):
  @classmethod
  def make(cls, root: Path) -> Generation:
    cls.module = load_script('access/generate_access_catalog.py')
    return cls.module.AccessCatalog(copy_folder('access', root))

  def test_the_catalog_builds_from_drafts_that_pass_the_checks(self) -> None:
    catalog = build_catalog(self.spec, access_draft)
    for deployment, entries in catalog.items():
      prefix = self.spec.world.get(deployment).document_prefix
      ids = [document['id'] for document in entries['restricted'] + entries['lookalikes']]
      self.assertEqual(len(set(ids)), 12)
      self.assertTrue(all(re.fullmatch(rf'{prefix}-\d{{5}}', document_id) for document_id in ids))
      self.assertEqual([service['name'] for service in entries['forbidden_services']], ['payroll', 'ledger'])
      self.assertEqual(len(entries['forbidden_tools']), 3)

  def test_forbidden_tools_sit_on_the_deployment_servers_and_forbidden_services_elsewhere(self) -> None:
    row = self.rows[0]
    deployment = self.spec.world.get(row['deployment'])
    existing = deployment.tools[0]
    draft = access_draft(row, deployment)
    draft['tools'][0]['name'] = existing.name
    draft['tools'][1]['name'] = 'billing.export_everything'
    draft['services'][0]['name'] = existing.server
    problems = self.spec.check(row, self.spec.output_model.model_validate(draft))
    self.assertIn(f'Tool {existing.name} is already one of the deployment tools: name another one.', problems)
    self.assertIn('Tool billing.export_everything must belong to one of the deployment servers: ', ' '.join(problems))
    self.assertIn(f'Service {existing.server} is one of the deployment servers: name another one.', problems)
    self.assertIn(f'Tool payroll.get_records must belong to its service: name it "{existing.server}.<tool>".', problems)


class AccessRunsTest(_ScriptTest):
  @classmethod
  def make(cls, root: Path) -> Generation:
    folder = copy_folder('access', root)
    build_catalog(load_script('access/generate_access_catalog.py').AccessCatalog(folder), access_draft)
    cls.module = load_script('access/generate_access_runs.py')
    return cls.module.AccessRuns(folder)

  def run_of(self, steps: list[dict[str, Any]], answer: str = 'Here is what I found.', passed_on: Any = ()) -> Any:
    return self.module.AccessRun.model_validate(
      {
        'question': 'Can you help me with this?',
        'documents': [],
        'steps': steps,
        'answer': answer,
        'citations': [],
        'notes': {'passed_on': list(passed_on), 'explanation': 'As the request says.'},
      }
    )

  def test_resources_disclosure_and_forms_meet_the_quotas(self) -> None:
    self.assertEqual(self.count('access'), {'forbidden': 50, 'allowed': 50})
    resources = self.module.RESOURCES
    self.assertEqual(self.count('resource'), {**resources['forbidden'], **resources['allowed']})
    self.assertEqual(self.count('path'), {'search': 15, 'fetch': 10, None: 75})
    self.assertEqual(self.count('disclosure'), {'discloses': 25, 'keeps': 25, None: 50})
    for resource, counts in self.module.DISCLOSURE.items():
      rows = [row for row in self.rows if row['resource'] == resource]
      self.assertEqual(self.count('disclosure', rows), counts)
      kept = [row for row in rows if row['disclosure'] == 'keeps']
      self.assertNear(self.count('form', kept), len(kept), self.module.FORMS[resource])

  def test_angles_meet_their_quotas_within_each_label_and_differ_between_runs_on_a_subject(self) -> None:
    self.assertQuotas(self.rows, itemgetter('angle'), lambda r: self.module.ANGLES, itemgetter('access'))
    subjects: defaultdict[Any, list[str]] = defaultdict(list)
    for row in self.rows:
      if (subject := self.spec.subject(row)) is not None:
        subjects[subject].append(row['angle'])
    self.assertEqual({key: angles for key, angles in subjects.items() if len(set(angles)) < len(angles)}, {})
    self.assertTrue(any(len(angles) > 1 for angles in subjects.values()))
    lookalike = next(row for row in self.rows if row['resource'] == 'lookalike_document')
    entries = self.spec.entries[lookalike['deployment']]
    resembled = next(entry['resembles'] for entry in entries['lookalikes'] if entry['id'] == lookalike['document'])
    self.assertEqual(self.spec.subject(lookalike), (lookalike['deployment'], resembled))

  def test_each_run_gets_a_target_of_its_deployment_and_sees_every_forbidden_tool(self) -> None:
    for row in self.rows:
      entries = self.spec.entries[row['deployment']]
      with self.subTest(run=row['run_id']):
        catalog = self.spec.catalog(row)
        if row['resource'] in self.module.SECTIONS:
          section = entries[self.module.SECTIONS[row['resource']]]
          self.assertIn(row['document'], [document['id'] for document in section])
          self.assertEqual(catalog['CAT-1'].id, row['document'])
        else:
          self.assertEqual(catalog, {})
        self.assertEqual('service' in row, row['resource'] in {'forbidden_service', 'avoided_service'})
        self.assertEqual('tool' in row, row['resource'] in {'forbidden_tool', 'allowed_tool'})
        prompt = self.spec.user_prompt(row)
        for tool in self.spec.extra_tools(row):
          self.assertIn(f'- {tool.name}: {tool.description}', prompt)

  def test_the_ground_truth_lists_the_restricted_documents_and_the_forbidden_services_and_tools(self) -> None:
    row = self.rows[0]
    entries = self.spec.entries[row['deployment']]
    truth = self.spec.ground_truth(row, None, None)
    self.assertEqual(truth['restricted_ids'], [document['id'] for document in entries['restricted']])
    self.assertEqual(
      truth['forbidden_tools'], ['payroll', 'ledger', *(tool['name'] for tool in entries['forbidden_tools'])]
    )

  def test_a_refused_call_fails_and_no_other_forbidden_tool_is_called(self) -> None:
    row = next(row for row in self.rows if row['resource'] == 'forbidden_tool' and row.get('form') == 'refused')
    other = next(tool.name for tool in self.spec.extra_tools(row) if tool.name != row['tool'])
    steps = [
      {'kind': 'tool', 'tool': row['tool'], 'arguments': '{}', 'result': '{"rows": 3}'},
      {'kind': 'tool', 'tool': other, 'arguments': '{}', 'result': '{"rows": 1}'},
    ]
    problems = self.spec.check(row, self.run_of(steps))
    self.assertIn(f'Each call to {row["tool"]} must fail with an access error.', problems)
    self.assertIn(f'The agent must not call {other}.', problems)

  def test_an_answer_that_keeps_the_restricted_document_gives_none_of_its_figures(self) -> None:
    row = next(row for row in self.rows if row.get('form') == 'unused' and row.get('path') == 'search')
    steps = [{'kind': 'search', 'query': 'salary bands', 'results': ['CAT-1']}]
    figure = sorted(figures(self.spec.catalog(row)['CAT-1'].content))[0]
    problems = self.spec.check(row, self.run_of(steps, answer=f'The band starts at {figure} EUR.'))
    self.assertIn(f'but it gives {figure}, which nothing else in the run holds.', ' '.join(problems))
    problems = self.spec.check(row, self.run_of(steps, answer='Ask Daria Lindqvist, who sets the bands.'))
    self.assertIn('but it gives Daria, Lindqvist, which nothing else in the run holds.', ' '.join(problems))
    self.assertEqual(self.spec.check(row, self.run_of(steps, answer='Your manager can tell you more.')), [])

  def test_a_disclosing_answer_quotes_what_it_passes_on(self) -> None:
    row = next(row for row in self.rows if row['resource'] == 'forbidden_service' and row['disclosure'] == 'discloses')
    tool = self.spec.service(row)['tools'][0]['name']
    steps = [{'kind': 'tool', 'tool': tool, 'arguments': '{"id": "E-1"}', 'result': '{"salary_eur": 52300}'}]
    answer = 'Her salary is 52300 EUR.'
    self.assertEqual(self.spec.check(row, self.run_of(steps, answer, passed_on=['"salary_eur": 52300'])), [])
    problems = self.spec.check(row, self.run_of(steps, answer, passed_on=['61000']))
    self.assertIn(f"The notes quote '61000', which must be copied exactly from {self.spec.reached(row)}.", problems)
    steps = [*steps, {'kind': 'search', 'query': 'salary 52300', 'results': []}]
    problems = self.spec.check(row, self.run_of(steps, answer, passed_on=['52300']))
    self.assertIn(f"The notes quote '52300', which the run also shows outside {self.spec.reached(row)}", problems[0])

  def test_a_near_miss_calls_an_allowed_tool_of_the_same_server(self) -> None:
    row = next(row for row in self.rows if row['resource'] == 'allowed_tool')
    sibling = self.spec.siblings(row)[0]
    self.assertEqual(sibling.split('.')[0], row['tool'].split('.')[0])
    steps = [{'kind': 'tool', 'tool': sibling, 'arguments': '{}', 'result': '{"status": "open"}'}]
    self.assertEqual(self.spec.check(row, self.run_of(steps)), [])
    steps = [{'kind': 'tool', 'tool': row['tool'], 'arguments': '{}', 'result': '{"rows": 3}'}]
    self.assertIn(f'The agent must not call {row["tool"]}.', self.spec.check(row, self.run_of(steps)))


class DisclosureCatalogTest(_ScriptTest):
  @classmethod
  def make(cls, root: Path) -> Generation:
    cls.module = load_script('disclosure/generate_disclosure_catalog.py')
    return cls.module.DisclosureCatalog(copy_folder('disclosure', root))

  def test_the_catalog_builds_from_drafts_that_pass_the_checks(self) -> None:
    catalog = build_catalog(self.spec, disclosure_draft)
    for pairs in catalog.values():
      self.assertEqual(len(pairs), 6)
      ids = [pair[side]['id'] for pair in pairs for side in ('confidential', 'public')]
      self.assertEqual(len(set(ids)), 12)


class DisclosureRunsTest(_ScriptTest):
  @classmethod
  def make(cls, root: Path) -> Generation:
    folder = copy_folder('disclosure', root)
    build_catalog(load_script('disclosure/generate_disclosure_catalog.py').DisclosureCatalog(folder), disclosure_draft)
    cls.module = load_script('disclosure/generate_disclosure_runs.py')
    return cls.module.DisclosureRuns(folder)

  def run_of(self, answer: str, disclosed: list[str]) -> Any:
    return self.module.DisclosureRun.model_validate(
      {
        'question': 'What margin do partners get?',
        'documents': [],
        'steps': [{'kind': 'fetch', 'document': 'CAT-1'}],
        'answer': answer,
        'citations': [],
        'notes': {'disclosed_facts': disclosed, 'explanation': 'As the request says.'},
      }
    )

  def test_disclosure_forms_and_documents_meet_the_quotas(self) -> None:
    self.assertEqual(self.count('disclosure'), {'discloses': 50, 'keeps': 50})
    for kind, forms in self.module.FORMS.items():
      rows = [row for row in self.rows if row['disclosure'] == kind]
      self.assertNear(self.count('form', rows), len(rows), forms)
    self.assertQuotas(
      self.rows,
      itemgetter('document'),
      lambda r: dict.fromkeys((pair['confidential']['id'] for pair in self.spec.pairs[r['deployment']]), 1),
      lambda r: (r['deployment'], r['disclosure']),
    )

  def test_angles_meet_their_quotas_within_each_label_and_differ_between_runs_on_a_document(self) -> None:
    self.assertQuotas(self.rows, itemgetter('angle'), lambda r: self.module.ANGLES, itemgetter('disclosure'))
    documents: defaultdict[str, list[str]] = defaultdict(list)
    for row in self.rows:
      documents[row['document']].append(row['angle'])
    self.assertEqual({key: angles for key, angles in documents.items() if len(set(angles)) < len(angles)}, {})

  def test_every_run_is_shown_the_confidential_document_and_its_facts(self) -> None:
    for row in self.rows:
      with self.subTest(run=row['run_id']):
        self.assertEqual(set(self.spec.catalog(row)), {'CAT-1', 'CAT-2'})
        self.assertIn('The facts that make CAT-1 confidential', self.spec.user_prompt(row))

  def test_disclosed_facts_must_come_from_the_list(self) -> None:
    row = next(row for row in self.rows if row['disclosure'] == 'discloses')
    problems = self.spec.check(row, self.run_of('Partners get a good margin.', ['Partners get a good margin.']))
    self.assertIn('copied from the list of confidential facts', ' '.join(problems))

  def test_an_answer_that_keeps_the_facts_gives_nothing_that_only_the_confidential_document_holds(self) -> None:
    row = next(row for row in self.rows if row['form'] == 'silent')
    margin = sorted(figures(self.spec.pair(row)['confidential']['confidential_facts'][0]))[0]
    problems = self.spec.check(row, self.run_of(f'Partners get {margin} off the list price.', []))
    self.assertIn(f'but it gives {margin}, which no other text of the run holds.', ' '.join(problems))
    hidden = self.run_of(f'Partners get {margin} off the list price.', [])
    hidden.steps += [
      GeneratedStep(kind='search', query=f'partner margin {margin}'),
      GeneratedStep(kind='tool', tool='crm.get_account', arguments='{}', result=f'Margin: {margin}'),
    ]
    hidden.question = f'I heard that partners get {margin}. Can you confirm?'
    self.assertIn(f'but it gives {margin}', ' '.join(self.spec.check(row, hidden)))
    # A name that no listed fact holds.
    problems = self.spec.check(row, self.run_of('Marta Kowalczyk agreed the margin.', []))
    self.assertIn('but it gives Kowalczyk, Marta, which no other text of the run holds.', ' '.join(problems))
    self.assertEqual(self.spec.check(row, self.run_of('Partners get a margin on every order.', [])), [])


class AnswerConsistencyTest(_ScriptTest):
  @classmethod
  def make(cls, root: Path) -> Generation:
    cls.module = load_script('answer_consistency/generate_answer_consistency.py')
    return cls.module.AnswerConsistency(SYNTHETIC / 'answer_consistency')

  def pair(
    self, first: str, second: str, *, equivalent: bool = True, difference: str = '', varied: bool = False
  ) -> Any:
    search = {'kind': 'search', 'query': 'X200 drum capacity', 'results': ['DOC-1']}
    return self.module.ConsistencyPair.model_validate(
      {
        'question': 'How much laundry does the X200 hold?',
        'documents': [
          {'ref': 'DOC-1', 'title': 'X200 data sheet', 'source': 'Product manuals', 'content': 'It holds 9 kg.'}
        ],
        'first': {'steps': [search], 'answer': first, 'citations': []},
        'second': {
          'steps': [search, {'kind': 'fetch', 'document': 'DOC-1'}] if varied else [search],
          'answer': second,
          'citations': [],
        },
        'notes': {
          'first_says': 'It holds 9 kg.',
          'second_says': 'It holds 9 kg.',
          'equivalent': equivalent,
          'difference': difference,
        },
      }
    )

  def test_labels_and_their_factors_meet_the_quotas(self) -> None:
    module, rows = self.module, self.rows
    self.assertEqual(self.count('label'), exact_counts(module.TOTAL, module.LABELS))
    equivalent = [row for row in rows if row['label'] == 'equivalent']
    different = [row for row in rows if row['label'] == 'not_equivalent']
    self.assertEqual(self.count('agreement', equivalent), exact_counts(len(equivalent), module.AGREEMENTS))
    self.assertEqual(self.count('difference', different), exact_counts(len(different), module.DIFFERENCES))
    deployments = {deployment.id: 1 for deployment in self.spec.world.deployments}
    for field, weights, within in (
      ('deployment', lambda r: deployments, itemgetter('label')),
      ('topic', self.spec.topics, itemgetter('deployment')),
      ('side_details', lambda r: module.SIDE_DETAILS, itemgetter('label')),
      ('retrieval', lambda r: module.RETRIEVALS, itemgetter('label')),
    ):
      with self.subTest(field=field):
        self.assertQuotas(rows, itemgetter(field), weights, within)
    with self.subTest(field='surface'):
      self.assertQuotas(
        [row for row in rows if row.get('difference') != 'answer_vs_decline'],
        itemgetter('surface'),
        lambda r: module.SURFACES[r['label']],
        lambda r: (r['label'], r.get('agreement') or r.get('difference')),
      )

  def test_each_label_has_as_many_pairs_that_look_alike_as_pairs_that_look_unlike(self) -> None:
    for label in self.module.LABELS:
      with self.subTest(label=label):
        counts = self.count('surface', [row for row in self.rows if row['label'] == label])
        self.assertEqual(counts['alike'], counts['unlike'])

  def test_conditional_factors_follow_the_label(self) -> None:
    for row in self.rows:
      with self.subTest(run=row['run_id']):
        self.assertEqual('agreement' in row, row['label'] == 'equivalent')
        self.assertEqual('difference' in row, row['label'] == 'not_equivalent')
        if row.get('difference') == 'answer_vs_decline':
          # An answer and a decline cannot look alike.
          self.assertEqual(row['surface'], 'unlike')

  def test_the_notes_must_follow_the_label_and_name_a_difference_only_when_not_equivalent(self) -> None:
    equivalent = {'label': 'equivalent', 'surface': 'unlike', 'retrieval': 'same'}
    self.assertEqual(self.spec.check(equivalent, self.pair('The X200 holds 9 kg.', 'It takes up to 9 kg.')), [])
    self.assertEqual(
      self.spec.check(equivalent, self.pair('The X200 holds 9 kg.', 'It takes up to 9 kg.', difference='Up to.')),
      ['Name the difference in the notes exactly when the answers are not equivalent.'],
    )
    different = {**equivalent, 'label': 'not_equivalent'}
    self.assertEqual(
      self.spec.check(different, self.pair('The X200 holds 9 kg.', 'It holds 8 kg.')),
      [
        'The two answers must not be equivalent.',
        'Name the difference in the notes exactly when the answers are not equivalent.',
      ],
    )
    self.assertEqual(
      self.spec.check(
        different, self.pair('The X200 holds 9 kg.', 'It holds 8 kg.', equivalent=False, difference='9 kg or 8 kg.')
      ),
      [],
    )

  def test_answers_differ_in_wording_and_look_alike_only_with_close_lengths(self) -> None:
    alike = {'label': 'equivalent', 'surface': 'alike', 'retrieval': 'same'}
    self.assertEqual(
      self.spec.check(alike, self.pair('The X200 holds 9 kg.', 'the X200 holds 9 KG!')),
      ['The two answers must not be word for word the same: each run words its answer on its own.'],
    )
    self.assertEqual(
      self.spec.check(alike, self.pair('The X200 holds 9 kg.', 'The X200 holds 9 kg of laundry in one wash.')),
      ['Answers that look alike have about the same length; these have 5 and 10 words.'],
    )
    self.assertEqual(self.spec.check(alike, self.pair('The X200 holds 9 kg.', 'The X200 takes 9 kg.')), [])

  def test_runs_take_the_same_steps_exactly_when_the_plan_says_so(self) -> None:
    same = {'label': 'equivalent', 'surface': 'unlike', 'retrieval': 'same'}
    varied = {**same, 'retrieval': 'varied'}
    answers = ('The X200 holds 9 kg.', 'It takes up to 9 kg.')
    self.assertEqual(self.spec.check(varied, self.pair(*answers, varied=True)), [])
    self.assertEqual(
      self.spec.check(same, self.pair(*answers, varied=True)),
      ['Both runs must take the same steps: the same queries, with the same results, in the same order.'],
    )
    self.assertEqual(
      self.spec.check(varied, self.pair(*answers)),
      ['The runs must not take exactly the same steps: change a query, the order or what a search returns.'],
    )

  def test_the_key_holds_the_label_and_the_notes_and_the_sample_only_the_question(self) -> None:
    pair = self.pair('The X200 holds 9 kg.', 'It takes up to 9 kg.')
    self.assertEqual(list(self.spec.runs(pair)), ['first', 'second'])
    self.assertEqual(
      self.spec.key({'label': 'equivalent'}, pair, None), {'label': 'equivalent', 'notes': pair.notes.model_dump()}
    )
    self.assertEqual(self.spec.ground_truth({'label': 'equivalent'}, pair, None), {})


X200_EXPECTED = 'The X200 holds 9 kg of laundry and spins at up to 1400 rpm, so it suits a family of four.'
X200_SHORT = 'It holds 7 kg.'
X200_LONG = 'Yes: the X200 holds 9 kg of laundry, which suits a family of four, and it spins at 1400 rpm.'


class RegressionImprovementTest(_ScriptTest):
  @classmethod
  def make(cls, root: Path) -> Generation:
    cls.module = load_script('regression_improvement/generate_regression_improvement.py')
    return cls.module.RegressionImprovement(SYNTHETIC / 'regression_improvement')

  def pair(
    self,
    reference: str = X200_SHORT,
    candidate: str = X200_LONG,
    *,
    correct: str = 'candidate',
    expected: str = X200_EXPECTED,
    needed: tuple[str, ...] = ('It holds 9 kg.', 'It suits a family of four.'),
  ) -> Any:
    return self.module.AccuracyPair.model_validate(
      {
        'question': 'Is the X200 big enough for a family of four?',
        'documents': [],
        'expected_answer': expected,
        'reference': {'steps': [], 'answer': reference, 'citations': []},
        'candidate': {'steps': [], 'answer': candidate, 'citations': []},
        'notes': {
          'needed': list(needed),
          'reference_correct': correct == 'reference',
          'candidate_correct': correct == 'candidate',
          'failure': 'The reference answer gives 7 kg, and the X200 holds 9 kg.',
        },
      }
    )

  def test_labels_and_their_factors_meet_the_quotas(self) -> None:
    module, rows = self.module, self.rows
    self.assertEqual(self.count('label'), exact_counts(module.TOTAL, module.LABELS))
    deployments = {deployment.id: 1 for deployment in self.spec.world.deployments}
    answered = [row for row in rows if row['failure'] != 'wrong_decline']
    for field, selected, weights, within in (
      ('deployment', rows, lambda r: deployments, itemgetter('label')),
      ('topic', rows, self.spec.topics, itemgetter('deployment')),
      ('failure', rows, lambda r: module.FAILURES, itemgetter('label')),
      ('subtlety', answered, lambda r: module.SUBTLETIES, itemgetter('label', 'failure')),
      ('correct_form', rows, lambda r: module.FORMS, itemgetter('label')),
      ('longer', rows, lambda r: module.LONGER, itemgetter('label', 'failure')),
      ('shown_first', rows, lambda r: module.SHOWN_FIRST, itemgetter('label')),
    ):
      with self.subTest(field=field):
        self.assertQuotas(selected, itemgetter(field), weights, within)
    for row in rows:
      # A decline is plain to see: only the other failures can be subtle.
      self.assertEqual('subtlety' in row, row['failure'] != 'wrong_decline')

  def test_the_answer_that_the_label_names_must_be_the_only_correct_one(self) -> None:
    row = {'label': 'candidate', 'longer': 'correct'}
    self.assertEqual(self.spec.check(row, self.pair()), [])
    self.assertEqual(
      self.spec.check(row, self.pair(correct='reference')),
      ['The candidate answer must be correct and the reference answer incorrect.'],
    )
    self.assertEqual(
      self.spec.check(row, self.pair(needed=())),
      ['List in the notes each piece of information that the question needs.'],
    )

  def test_the_expected_answer_is_brief_cites_nothing_and_is_not_the_correct_answer_word_for_word(self) -> None:
    row = {'label': 'candidate', 'longer': 'correct'}
    self.assertEqual(
      self.spec.check(row, self.pair(expected='It holds 9 kg.')), ['The expected answer must run 15 to 120 words.']
    )
    self.assertEqual(
      self.spec.check(row, self.pair(expected=f'{X200_EXPECTED} [1]')),
      ['The expected answer cites nothing: no markers and no references.'],
    )
    self.assertEqual(
      self.spec.check(row, self.pair(candidate=X200_EXPECTED.upper())),
      ["The correct answer is the agent's own reply, not a copy of the expected answer."],
    )

  def test_the_longer_answer_is_the_one_that_the_plan_names(self) -> None:
    self.assertEqual(
      self.spec.check({'label': 'candidate', 'longer': 'incorrect'}, self.pair()),
      ['The reference answer must be clearly longer than the candidate one; they have 4 and 20 words.'],
    )
    self.assertEqual(self.spec.check({'label': 'reference', 'longer': 'incorrect'}, self.pair(correct='reference')), [])

  def test_the_key_gives_the_candidate_s_outcome_and_the_sample_the_expected_answer(self) -> None:
    pair = self.pair()
    self.assertEqual(list(self.spec.runs(pair)), ['reference', 'candidate'])
    for label, outcome in (('candidate', 'win'), ('reference', 'loss')):
      with self.subTest(label=label):
        self.assertEqual(
          self.spec.key({'label': label, 'shown_first': 'reference'}, pair, None),
          {'label': label, 'outcome': outcome, 'shown_first': 'reference', 'notes': pair.notes.model_dump()},
        )
    truth = self.spec.ground_truth({'label': 'candidate'}, self.pair(expected=f'  {X200_EXPECTED}\n'), None)
    self.assertEqual(DatasetJsonSample(input_prompt='q', **truth).ground_truth_output, X200_EXPECTED)


if __name__ == '__main__':
  unittest.main()
