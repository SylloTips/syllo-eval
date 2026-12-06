import unittest

from analysis.growth import rows
from input_growth import lists


def question(cohort: str) -> dict:
  return {'sample_id': cohort, 'cohort': cohort, 'gold': {'id': 'g'}, 'pool': [{'id': f'd{i}'} for i in range(4)]}


def record(sample_id: str, status: str, verdicts: list[bool] | None) -> dict:
  failure = None if verdicts else 'misaligned'
  return {
    'framework': 'deepeval',
    'sample_id': sample_id,
    'n': 3,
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
