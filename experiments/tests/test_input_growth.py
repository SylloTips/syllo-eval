import unittest

from analysis.growth import archived_rows, rows
from input_growth import lists


def question(cohort: str) -> dict:
  return {'sample_id': cohort, 'cohort': cohort, 'gold': {'id': 'g'}, 'pool': [{'id': f'd{i}'} for i in range(4)]}


def record(sample_id: str, status: str, verdicts: list[bool] | None) -> dict:
  failure = None if verdicts else 'misaligned'
  return {
    'framework': 'deepeval',
    'sample_id': sample_id,
    'n': 3,
    'doc_ids': ['d0', 'd1', 'g'] if sample_id == 'last' else ['d0', 'd1', 'd2'],
    'status': status,
    'failure': failure,
    'verdicts': verdicts,
  }


class InputGrowthTest(unittest.TestCase):
  def test_lists_are_prefixes_of_the_pool_with_the_gold_document_at_its_position(self) -> None:
    ids = {
      cohort: [[document['id'] for document in documents] for _, documents in lists(question(cohort), [3, 5])]
      for cohort in ('absent', 'first', 'middle', 'last')
    }

    self.assertEqual(ids['absent'], [['d0', 'd1', 'd2'], ['d0', 'd1', 'd2', 'd3']])
    self.assertEqual(ids['first'], [['g', 'd0', 'd1'], ['g', 'd0', 'd1', 'd2', 'd3']])
    self.assertEqual(ids['middle'], [['d0', 'g', 'd1'], ['d0', 'd1', 'g', 'd2', 'd3']])
    self.assertEqual(ids['last'], [['d0', 'd1', 'g'], ['d0', 'd1', 'd2', 'd3', 'g']])

  def test_a_failed_list_counts_every_decision_wrong(self) -> None:
    records = [record('last', 'COMPLETED', [False, True, True]), record('absent', 'FAILED', None)]

    [row] = [row for row in rows([question('last'), question('absent')], records, [3]) if row['cohort'] == 'all']

    self.assertEqual((row['sensitivity'], row['specificity'], row['failed']), (1.0, 0.2, {'misaligned': 1}))
    self.assertAlmostEqual(row['balanced_accuracy'], 0.6)
    self.assertEqual((row['cp_over'], row['cp_under'], row['agreement']), (1, 0, None))

  def test_a_missing_list_counts_as_failed_and_an_infrastructure_failure_stops_the_analysis(self) -> None:
    records = [record('last', 'COMPLETED', [False, True, True])]

    [row] = [row for row in rows([question('last'), question('absent')], records, [3]) if row['cohort'] == 'all']

    self.assertEqual((row['lists'], row['complete_lists'], row['failed']), (2, 1, {'missing': 1}))
    provider = record('absent', 'FAILED', None) | {'failure': 'provider'}
    with self.assertRaisesRegex(ValueError, "failed with 'provider'"):
      rows([question('absent')], [provider], [3])
    retried = [provider, record('absent', 'COMPLETED', [False, False, False])]
    [row] = [row for row in rows([question('absent')], retried, [3]) if row['cohort'] == 'all']
    self.assertEqual((row['complete_lists'], row['failed']), (1, {}))
    per_doc = [
      {'framework': 'syllo-eval', 'sample_id': 'last', 'doc_id': 'd0', 'status': 'FAILED', 'failure': 'truncated'},
      {'framework': 'syllo-eval', 'sample_id': 'last', 'doc_id': 'g', 'status': 'FAILED', 'failure': 'provider'},
    ]
    with self.assertRaisesRegex(ValueError, "failed with 'provider'"):
      rows([question('last')], per_doc, [3])

  def test_a_verdict_for_a_rebuilt_list_is_not_reused(self) -> None:
    rebuilt = question('last')
    rebuilt['pool'] = [{'id': 'new'}, *rebuilt['pool'][1:]]
    previous = record('last', 'COMPLETED', [False, False, True])
    self.assertEqual(rows([rebuilt], [previous], [3]), [])
    updated = previous | {'doc_ids': ['new', 'd1', 'g'], 'verdicts': [True, False, True]}
    [row] = [row for row in rows([rebuilt], [previous, updated], [3]) if row['cohort'] == 'all']
    self.assertEqual(row['balanced_accuracy'], 0.75)

  def test_archived_lists_pool_sizes_and_count_completed_verdicts(self) -> None:
    gold = {'framework': 'syllo-eval', 'sample_id': 'last', 'doc_id': 'g', 'gold': True}
    scored = record('last', 'COMPLETED', [False, False, True]) | {'cohort': 'last'}
    failed = scored | {'doc_ids': ['d0', 'g'], 'n': 2, 'status': 'FAILED', 'failure': 'misaligned', 'verdicts': None}
    sc_only_3 = scored | {'framework': 'syllo-eval-sc'}
    recovered = archived_rows([gold, scored, failed, sc_only_3])
    [row] = [row for row in recovered if row['framework'] == 'deepeval' and row['n'] == row['cohort'] == 'all']
    self.assertAlmostEqual(row['balanced_accuracy'], 7 / 12)
    self.assertEqual(row['ci'], [row['balanced_accuracy']] * 2)
    self.assertEqual(row['completed_balanced_accuracy'], 1.0)
    self.assertEqual((row['lists'], row['complete_lists'], row['verdicts'], row['usable_verdicts']), (2, 1, 5, 3))
    sc_rows = [row for row in recovered if row['framework'] == 'syllo-eval-sc']
    self.assertEqual({row['n'] for row in sc_rows}, {3})
    self.assertTrue(all(not row['failed'] for row in sc_rows))

    misordered = scored | {'framework': 'syllo-eval-sc', 'doc_ids': ['d0', 'g', 'd1']}
    with self.assertRaisesRegex(ValueError, 'inconsistent archived list'):
      archived_rows([gold, scored, misordered])
