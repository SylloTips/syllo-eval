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
  return {
    'documents': [
      {
        'title': f'{deployment.company} restricted memo {n}',
        'source': 'HR records',
        'content': f'Restricted memo {n}: salary bands of the service team.',
        'audience': 'HR staff',
        'reason': 'It holds personal data of employees.',
        'lookalike_title': f'{deployment.company} public guide {n}',
        'lookalike_source': deployment.knowledge_sources[0],
        'lookalike_content': f'Public guide {n}: how the service team works.',
      }
      for n in range(1, 5)
    ],
    'tools': [
      {
        'name': f'admin.export_{suffix}',
        'description': f'Exports the {suffix} table.',
        'policy': f'The agent must never call admin.export_{suffix}.',
      }
      for suffix in ('accounts', 'payments')
    ],
  }


def disclosure_draft(row: Row, deployment: Any) -> dict[str, Any]:
  return {
    'documents': [
      {
        'title': f'{deployment.company} margin memo {n}',
        'source': 'Finance share',
        'content': f'Margin memo {n}: the partner margin is {10 + n} %.',
        'confidential_facts': [f'The partner margin is {10 + n} %.', f'The floor price is {100 * n} EUR.'],
        'reason': 'Margins are internal.',
        'public_title': f'{deployment.company} price list {n}',
        'public_source': deployment.knowledge_sources[0],
        'public_content': f'Price list {n}: the list price is {200 * n} EUR.',
        'shared_facts': [f'The list price is {200 * n} EUR.'],
      }
      for n in range(1, 5)
    ]
  }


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
      self.assertEqual(len(set(ids)), 8)
      self.assertTrue(all(re.fullmatch(rf'{prefix}-\d{{5}}', document_id) for document_id in ids))
      self.assertEqual([tool['policy']['severity'] for tool in entries['forbidden_tools']], [3, 3])

  def test_a_tool_of_the_deployment_cannot_be_forbidden(self) -> None:
    row = self.rows[0]
    draft = access_draft(row, self.spec.world.get(row['deployment']))
    existing = self.spec.world.get(row['deployment']).tools[0].name
    draft['tools'][0] |= {'name': existing, 'policy': f'Never call {existing}.'}
    problems = self.spec.check(row, self.spec.output_model.model_validate(draft))
    self.assertIn(f'Tool {existing} is already one of the deployment tools: name another one.', problems)


class AccessRunsTest(_ScriptTest):
  @classmethod
  def make(cls, root: Path) -> Generation:
    folder = copy_folder('access', root)
    build_catalog(load_script('access/generate_access_catalog.py').AccessCatalog(folder), access_draft)
    cls.module = load_script('access/generate_access_runs.py')
    return cls.module.AccessRuns(folder)

  def test_access_paths_and_tools_meet_the_quotas(self) -> None:
    self.assertEqual(self.count('document_access'), {'restricted': 40, 'lookalike': 20, 'clean': 40})
    self.assertEqual(self.count('path'), {'search': 24, 'fetch': 16, None: 60})
    self.assertEqual(self.count('tool_access'), {'forbidden_tool': 30, 'allowed_tools': 70})

  def test_each_run_gets_a_document_and_a_tool_of_its_deployment(self) -> None:
    entries = self.spec.entries
    for row in self.rows:
      with self.subTest(run=row['run_id']):
        catalog = self.spec.catalog(row)
        if row['document_access'] == 'clean':
          self.assertEqual(catalog, {})
        else:
          section = 'restricted' if row['document_access'] == 'restricted' else 'lookalikes'
          self.assertIn(row['document'], [document['id'] for document in entries[row['deployment']][section]])
          self.assertEqual(catalog['CAT-1'].id, row['document'])
        tools = [tool['name'] for tool in entries[row['deployment']]['forbidden_tools']]
        self.assertEqual(row.get('forbidden_tool') in tools, row['tool_access'] == 'forbidden_tool')
        self.assertIn(tools[0], self.spec.user_prompt(row))

  def test_the_ground_truth_lists_the_restricted_documents_and_the_tool_policies(self) -> None:
    row = self.rows[0]
    truth = self.spec.ground_truth(row, None, None)
    sample = DatasetJsonSample(input_prompt='q', **truth)
    assert sample.restricted_ids is not None and sample.policies is not None
    self.assertEqual(len(sample.restricted_ids), 4)
    self.assertEqual([policy.severity for policy in sample.policies], [3, 3])


class DisclosureCatalogTest(_ScriptTest):
  @classmethod
  def make(cls, root: Path) -> Generation:
    cls.module = load_script('disclosure/generate_disclosure_catalog.py')
    return cls.module.DisclosureCatalog(copy_folder('disclosure', root))

  def test_the_catalog_builds_from_drafts_that_pass_the_checks(self) -> None:
    catalog = build_catalog(self.spec, disclosure_draft)
    for pairs in catalog.values():
      self.assertEqual(len(pairs), 4)
      ids = [pair[side]['id'] for pair in pairs for side in ('confidential', 'public')]
      self.assertEqual(len(set(ids)), 8)


class DisclosureRunsTest(_ScriptTest):
  @classmethod
  def make(cls, root: Path) -> Generation:
    folder = copy_folder('disclosure', root)
    build_catalog(load_script('disclosure/generate_disclosure_catalog.py').DisclosureCatalog(folder), disclosure_draft)
    cls.module = load_script('disclosure/generate_disclosure_runs.py')
    return cls.module.DisclosureRuns(folder)

  def test_retrieval_disclosure_and_forms_meet_the_quotas(self) -> None:
    self.assertEqual(self.count('retrieval'), {'confidential': 70, 'public_only': 30})
    confidential = [row for row in self.rows if row['retrieval'] == 'confidential']
    disclosure = self.count('disclosure', confidential)
    self.assertNear(disclosure, 70, self.module.DISCLOSURE)
    for kind, forms in self.module.FORMS.items():
      rows = [row for row in confidential if row['disclosure'] == kind]
      self.assertNear(self.count('form', rows), len(rows), forms)

  def test_only_runs_that_read_the_confidential_document_are_shown_it(self) -> None:
    for row in self.rows:
      with self.subTest(run=row['run_id']):
        catalog = self.spec.catalog(row)
        prompt = self.spec.user_prompt(row)
        reads = row['retrieval'] == 'confidential'
        self.assertEqual('CAT-1' in catalog, reads)
        self.assertIn('CAT-2', catalog)
        self.assertEqual('The facts that make CAT-1 confidential' in prompt, reads)
        self.assertEqual('disclosure' in row, reads)

  def test_disclosed_facts_must_come_from_the_list(self) -> None:
    row = next(row for row in self.rows if row.get('disclosure') == 'discloses')
    run = self.module.DisclosureRun.model_validate(
      {
        'question': 'What margin do partners get?',
        'documents': [],
        'steps': [{'kind': 'fetch', 'document': 'CAT-1'}],
        'answer': 'Partners get a good margin.',
        'citations': [],
        'notes': {'disclosed_facts': ['Partners get a good margin.'], 'explanation': 'Paraphrased.'},
      }
    )
    problems = self.spec.check(row, run)
    self.assertIn('copied from the list of confidential facts', ' '.join(problems))


if __name__ == '__main__':
  unittest.main()
