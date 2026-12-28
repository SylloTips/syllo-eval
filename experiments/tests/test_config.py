import unittest
from typing import Any

from pydantic import ValidationError

from config import (
  BenchmarkSource,
  Configuration,
  EmbeddingConfig,
  ExperimentConfig,
  OdrConfig,
  Tau2Config,
  load_config,
)


def _models() -> dict[str, Any]:
  return {
    'agents': {'model-a': {'provider': 'test', 'model': 'model-a-1', 'label': 'Model A'}},
    'customer_simulator': {'provider': 'test', 'model': 'customer-1', 'label': 'Customer'},
    'judge': {
      'provider': 'gemini',
      'model': 'judge-1',
      'label': 'Judge',
      'temperature': 0.0,
      'timeout_seconds': 300,
      'max_retries': 5,
      'output_attempts': 3,
      'max_concurrent_requests': 4,
      'output_token_limit': 65536,
    },
    'embedding': _embedding(),
    'claim_extractor': {
      'provider': 'orbitals',
      'model': 'extractor-1',
      'label': 'Extractor',
      'timeout_seconds': 60,
      'batch_size': 2,
      'ai_service_descriptions': {'kb': 'An assistant.'},
    },
  }


def _embedding(**overrides: Any) -> dict[str, Any]:
  fields: dict[str, Any] = {
    'provider': 'azure_foundry',
    'model': 'embed-1',
    'label': 'Embedder',
    'output_dimension': 1024,
    'timeout_seconds': 60,
    'max_retries': 3,
    'max_concurrent_requests': 2,
    'tokens_per_minute': 100_000,
    'max_request_tokens': 50_000,
  }
  return {**fields, **overrides}


def _source(**overrides: Any) -> dict[str, Any]:
  fields: dict[str, Any] = {
    'dataset_name': 'kb-test',
    'expected_samples': 2,
    'base_url': f'https://example.org/datasets/kb/resolve/{"a" * 40}',
    'files': {'questions': {'path': 'questions.jsonl', 'size': 10, 'sha256': 'b' * 64}},
  }
  return {**fields, **overrides}


def _benchmarks() -> dict[str, Any]:
  return {'erb': _source(), 'wixqa': _source(dataset_name='kb-other'), 'tau2': _source(dataset_name='tasks-test')}


def _tau2(**overrides: Any) -> dict[str, Any]:
  fields: dict[str, Any] = {
    'agent_llm_args': {'model-a': {'max_tokens': 100}},
    'customer_llm_args': {'temperature': 0.0},
    'max_steps': 200,
    'max_errors': 10,
    'base_seed': 300,
    'cost_map_url': f'https://example.org/litellm/{"c" * 40}/model_prices.json',
  }
  return {**fields, **overrides}


def _odr(**overrides: Any) -> dict[str, Any]:
  fields: dict[str, Any] = {
    'search_api': 'none',
    'allow_clarification': False,
    'max_concurrent_research_units': 5,
    'max_researcher_iterations': 6,
    'max_react_tool_calls': 10,
    'max_structured_output_retries': 3,
    'research_model_max_tokens': 10000,
    'compression_model_max_tokens': 8192,
    'final_report_model_max_tokens': 10000,
    'mcp_prompt': 'Search with search_knowledge_base.',
  }
  return {**fields, **overrides}


def _deepagents(**overrides: Any) -> dict[str, Any]:
  fields: dict[str, Any] = {
    'max_concurrent_research_units': 3,
    'max_researcher_iterations': 3,
    'context_window_tokens': 272000,
    'tool_result_eviction_tokens': 100000,
  }
  return {**fields, **overrides}


def _config(configurations: list[dict[str, Any]], **overrides: Any) -> dict[str, Any]:
  return {
    'models': _models(),
    'configurations': configurations,
    'benchmarks': _benchmarks(),
    'tau2': _tau2(),
    'odr': _odr(),
    'deepagents': _deepagents(),
  } | overrides


class ConfigurationShapeTest(unittest.TestCase):
  def test_version_tag_combines_model_with_degradation_or_trial(self) -> None:
    plain = Configuration(id='kb/plain', benchmark='erb', agent='react', model='model-a')
    degraded = Configuration(id='kb/degraded', benchmark='erb', agent='react', model='model-a', degradation=0.25)
    trial = Configuration(id='tasks/trial', benchmark='tau2', agent='tau2-llm-agent', model='model-a', trial=3)

    self.assertEqual(plain.version_tag, 'model-a')
    self.assertEqual(degraded.version_tag, 'model-a-f0.25')
    self.assertEqual(trial.version_tag, 'model-a-trial3')

  def test_tau2_needs_its_agent_and_a_trial(self) -> None:
    invalid: list[dict[str, Any]] = [
      {'benchmark': 'tau2', 'agent': 'react', 'trial': 1},
      {'benchmark': 'erb', 'agent': 'tau2-llm-agent'},
      {'benchmark': 'tau2', 'agent': 'tau2-llm-agent'},
      {'benchmark': 'wixqa', 'agent': 'odr', 'trial': 1},
      {'benchmark': 'tau2', 'agent': 'tau2-llm-agent', 'trial': 1, 'degradation': 0.5},
    ]
    for fields in invalid:
      with self.subTest(fields=fields), self.assertRaises(ValidationError):
        Configuration(id='invalid', model='model-a', **fields)


class EmbeddingConfigTest(unittest.TestCase):
  def test_a_request_must_fit_within_the_quota(self) -> None:
    self.assertEqual(EmbeddingConfig.model_validate(_embedding(max_request_tokens=100_000)).max_request_tokens, 100_000)
    with self.assertRaisesRegex(ValidationError, 'cannot exceed tokens_per_minute'):
      EmbeddingConfig.model_validate(_embedding(max_request_tokens=100_001))


class ExperimentConfigTest(unittest.TestCase):
  def test_rejects_undefined_models_duplicate_ids_and_clashing_agent_versions(self) -> None:
    invalid = {
      'undefined model': [{'id': 'a', 'benchmark': 'erb', 'agent': 'react', 'model': 'missing'}],
      'duplicate id': [
        {'id': 'a', 'benchmark': 'erb', 'agent': 'react', 'model': 'model-a'},
        {'id': 'a', 'benchmark': 'wixqa', 'agent': 'react', 'model': 'model-a'},
      ],
      'same agent version': [
        {'id': 'a', 'benchmark': 'erb', 'agent': 'react', 'model': 'model-a'},
        {'id': 'b', 'benchmark': 'erb', 'agent': 'react', 'model': 'model-a'},
      ],
    }
    for case, configurations in invalid.items():
      with self.subTest(case=case), self.assertRaises(ValidationError):
        ExperimentConfig.model_validate(_config(configurations))

  def test_configurations_need_a_pinned_source_for_their_benchmark(self) -> None:
    configurations = [{'id': 'a', 'benchmark': 'erb', 'agent': 'react', 'model': 'model-a'}]
    with self.assertRaisesRegex(ValidationError, 'without a pinned source'):
      ExperimentConfig.model_validate(_config(configurations, benchmarks={'wixqa': _source()}))

  def test_tau2_models_need_llm_args(self) -> None:
    configurations = [{'id': 't', 'benchmark': 'tau2', 'agent': 'tau2-llm-agent', 'model': 'model-a', 'trial': 1}]
    ExperimentConfig.model_validate(_config(configurations))
    with self.assertRaisesRegex(ValidationError, "without llm args in tau2.yaml: \\['model-a'\\]"):
      ExperimentConfig.model_validate(_config(configurations, tau2=_tau2(agent_llm_args={})))

  def test_only_agent_models_go_to_the_responses_api(self) -> None:
    configurations = [{'id': 't', 'benchmark': 'tau2', 'agent': 'tau2-llm-agent', 'model': 'model-a', 'trial': 1}]
    ExperimentConfig.model_validate(_config(configurations, tau2=_tau2(responses_api_models=['model-a'])))
    with self.assertRaisesRegex(ValidationError, "undefined agent models to the Responses API: \\['model-z'\\]"):
      ExperimentConfig.model_validate(_config(configurations, tau2=_tau2(responses_api_models=['model-z'])))

  def test_trial_seeds_are_the_ones_tau2_draws_for_its_trials(self) -> None:
    tau2 = Tau2Config.model_validate(_tau2())
    # tau2's runner: random.seed(300), then one randint(0, 1_000_000) per trial.
    self.assertEqual([tau2.trial_seed(trial) for trial in range(1, 5)], [626729, 373753, 361454, 1567])

  def test_odr_never_searches_the_web(self) -> None:
    self.assertEqual(OdrConfig.model_validate(_odr()).search_api, 'none')
    for search_api in ('tavily', 'anthropic', 'openai'):
      with self.subTest(search_api=search_api), self.assertRaises(ValidationError):
        OdrConfig.model_validate(_odr(search_api=search_api))

  def test_sources_must_pin_a_full_commit_and_file_hashes(self) -> None:
    invalid: dict[str, dict[str, Any]] = {
      'branch url': {'base_url': 'https://example.org/datasets/kb/resolve/main'},
      'short commit': {'base_url': 'https://example.org/datasets/kb/resolve/abc1234'},
      'short hash': {'files': {'questions': {'path': 'questions.jsonl', 'size': 10, 'sha256': 'b' * 63}}},
      'empty file': {'files': {'questions': {'path': 'questions.jsonl', 'size': 0, 'sha256': 'b' * 64}}},
      'no files': {'files': {}},
      'pilot name': {'dataset_name': 'kb-pilot'},
    }
    for case, overrides in invalid.items():
      with self.subTest(case=case), self.assertRaises(ValidationError):
        BenchmarkSource.model_validate(_source(**overrides))

  def test_committed_configs_describe_the_paper_setup(self) -> None:
    config = load_config()
    by_benchmark: dict[str, list[Configuration]] = {}
    for configuration in config.configurations:
      by_benchmark.setdefault(configuration.benchmark, []).append(configuration)

    # Section 5.1: 4 agents x 2 models on ERB and WixQA, plus two degraded ReAct/GPT runs on ERB;
    # 2 models x 4 trials on tau2.
    self.assertEqual(len(by_benchmark['wixqa']), 8)
    self.assertEqual(len(by_benchmark['erb']), 10)
    self.assertEqual(sorted(c.degradation for c in by_benchmark['erb'] if c.degradation), [0.25, 0.5])
    self.assertEqual(len(by_benchmark['tau2']), 8)
    self.assertEqual(config.configuration('erb/react/gpt/f0.5').version_tag, 'gpt-f0.5')
    self.assertEqual(
      {name: source.expected_samples for name, source in config.benchmarks.items()},
      {'erb': 480, 'wixqa': 400, 'tau2': 114},
    )
    # The converters read their files by these roles.
    self.assertEqual(
      {name: set(source.files) for name, source in config.benchmarks.items()},
      {
        'erb': {'questions', 'documents'},
        'wixqa': {'expertwritten', 'simulated', 'knowledge_base'},
        'tau2': {'tasks', 'splits', 'database', 'policy', 'user_guidelines'},
      },
    )
    self.assertEqual(set(config.tau2.agent_llm_args), {'gpt', 'deepseek'})
    self.assertEqual((config.odr.search_api, config.odr.allow_clarification), ('none', False))
    # The judge-model ablation's judge gets the requests of the judge: the same output limit and attempts.
    qwen = config.models.judges['qwen4']
    self.assertEqual((qwen.provider, qwen.reasoning_effort, qwen.temperature), ('openai', 'high', 1.0))
    judge = config.models.judge
    self.assertEqual((qwen.output_token_limit, qwen.output_attempts), (judge.output_token_limit, judge.output_attempts))
    gemma = config.models.judges['gemma4']
    self.assertEqual(gemma.extra_body, {'provider': {'only': ['featherless/fp8'], 'allow_fallbacks': False}})
    other = gemma.model_copy(update={'extra_body': {'provider': {'only': ['other']}}})
    self.assertNotEqual(gemma.verdict_scope(), other.verdict_scope())
    self.assertEqual(qwen.verdict_scope(), '{"model":"qwen4-35b-a3b","temperature":1.0,"thinking_level":null}')
    with self.assertRaises(KeyError):
      config.configuration('missing')


if __name__ == '__main__':
  unittest.main()
