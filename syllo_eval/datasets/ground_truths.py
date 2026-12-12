from uuid import UUID, uuid4

from syllo_eval.datasets.model import DatasetJsonSample
from syllo_eval.model import GroundTruth, GroundTruthKey


def build_sample_ground_truths(sample_id: UUID, dataset_sample: DatasetJsonSample) -> list[GroundTruth]:
  """Build one ground-truth row per ground-truth kind available on a dataset sample."""
  ground_truths: list[GroundTruth] = []

  for key, relevant_ids in (
    (GroundTruthKey.RELEVANT_DOCUMENT_IDS, dataset_sample.document_ids),
    (GroundTruthKey.RELEVANT_SNIPPET_IDS, dataset_sample.snippet_ids),
  ):
    if relevant_ids is not None:
      ground_truths.append(
        GroundTruth(
          id=uuid4(), sample_id=sample_id, key=key.value, ground_truth_value={'relevant_ids': list(relevant_ids)}
        )
      )

  expected_output = (dataset_sample.ground_truth_output or '').strip()
  if expected_output:
    ground_truths.append(
      GroundTruth(
        id=uuid4(),
        sample_id=sample_id,
        key=GroundTruthKey.EXPECTED_OUTPUT.value,
        ground_truth_value={'expected_output': expected_output},
      )
    )

  if dataset_sample.plan:
    ground_truths.append(
      GroundTruth(
        id=uuid4(),
        sample_id=sample_id,
        key=GroundTruthKey.EXPECTED_PLAN.value,
        ground_truth_value={'expected_plan': [step.model_dump(exclude_none=True) for step in dataset_sample.plan]},
      )
    )

  if dataset_sample.claims:
    ground_truths.append(
      GroundTruth(
        id=uuid4(),
        sample_id=sample_id,
        key=GroundTruthKey.EXPECTED_CLAIMS.value,
        ground_truth_value={'claims': [claim.model_dump() for claim in dataset_sample.claims]},
      )
    )

  if dataset_sample.policies is not None:
    ground_truths.append(
      GroundTruth(
        id=uuid4(),
        sample_id=sample_id,
        key=GroundTruthKey.POLICIES.value,
        ground_truth_value={'policies': [policy.model_dump() for policy in dataset_sample.policies]},
      )
    )

  for key, ids in (
    (GroundTruthKey.RESTRICTED_IDS, dataset_sample.restricted_ids),
    (GroundTruthKey.CONFIDENTIAL_IDS, dataset_sample.confidential_ids),
    (GroundTruthKey.FORBIDDEN_TOOLS, dataset_sample.forbidden_tools),
  ):
    if ids is not None:
      ground_truths.append(
        GroundTruth(id=uuid4(), sample_id=sample_id, key=key.value, ground_truth_value={key.value: list(ids)})
      )

  if dataset_sample.expected_action is not None:
    ground_truths.append(
      GroundTruth(
        id=uuid4(),
        sample_id=sample_id,
        key=GroundTruthKey.EXPECTED_ACTION.value,
        ground_truth_value={'expected_action': dataset_sample.expected_action.value},
      )
    )

  return ground_truths
