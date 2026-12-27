import json
import os
import unittest
from unittest.mock import patch

import httpx

from syllo_eval.evaluation.claim_extractor import ClaimExtractorMessage
from syllo_eval.infrastructure.exceptions import ConfigurationError, DataMappingError, ExternalServiceError
from syllo_eval.infrastructure.orbitals import OrbitalsClaimExtractorClient
from syllo_eval.settings import OrbitalsSettings


class OrbitalsClaimExtractorClientTest(unittest.IsolatedAsyncioTestCase):
  async def test_extract_posts_expected_conversation_and_maps_claims(self) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
      requests.append(request)
      return httpx.Response(
        200,
        json={
          'extractions': {
            'claims': [
              {
                'subtype': 'Factoid',
                'content': 'Jane Doe signed for Example Corp.',
                'evidences': [],
              }
            ]
          },
          'model': 'principled-intelligence/claim-extractor-pro-2605',
          'usage': {'prompt_tokens': 10, 'completion_tokens': 5, 'total_tokens': 15},
          'time_taken': 0.25,
        },
      )

    config = OrbitalsSettings(
      base_url='https://orbitals.test',
      api_key='orbitals-key',
      claim_extractor_model='claim-extractor-pro-2605',
      ai_service_description='A contract assistant.',
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
      client = OrbitalsClaimExtractorClient(config, client=http_client)
      result = await client.extract(
        [
          ClaimExtractorMessage(role='user', content='Who signed the addendum?'),
          ClaimExtractorMessage(role='assistant', content='Jane Doe signed for Example Corp.'),
        ]
      )

    self.assertEqual(result.claims[0].content, 'Jane Doe signed for Example Corp.')
    self.assertEqual(result.model, 'principled-intelligence/claim-extractor-pro-2605')
    self.assertEqual(requests[0].url, 'https://orbitals.test/orbitals/claim-extractor/extract')
    self.assertEqual(requests[0].headers['X-API-Key'], 'orbitals-key')
    self.assertEqual(
      json.loads(requests[0].content),
      {
        'conversation': [
          {'role': 'user', 'content': 'Who signed the addendum?'},
          {'role': 'assistant', 'content': 'Jane Doe signed for Example Corp.'},
        ],
        'model': 'claim-extractor-pro-2605',
        'ai_service_description': 'A contract assistant.',
      },
    )

  async def test_a_self_hosted_server_is_called_without_a_key(self) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
      requests.append(request)
      return httpx.Response(200, json={'extractions': {'intents': [], 'claims': []}, 'model': 'claim-extractor-2B-q'})

    config = OrbitalsSettings(
      base_url='http://localhost:8010/', api_key=None, claim_extractor_model='claim-extractor-2B-q'
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
      client = OrbitalsClaimExtractorClient(config, client=http_client)
      await client.extract([ClaimExtractorMessage(role='assistant', content='The office opens at 9.')])

    self.assertEqual(requests[0].url, 'http://localhost:8010/orbitals/claim-extractor/extract')
    self.assertNotIn('X-API-Key', requests[0].headers)
    self.assertEqual(json.loads(requests[0].content)['model'], 'claim-extractor-2B-q')

  def test_rejects_a_missing_key_or_the_missing_model_of_a_self_hosted_server(self) -> None:
    with patch.dict(os.environ, {}, clear=True):
      for config, field in (
        (OrbitalsSettings(), 'api_key'),
        (OrbitalsSettings(base_url='http://localhost:8010'), 'claim_extractor_model'),
      ):
        with self.subTest(field=field), self.assertRaises(ConfigurationError) as raised:
          OrbitalsClaimExtractorClient(config)
        self.assertEqual(raised.exception.field, field)

  async def test_a_timeout_is_named_in_the_error(self) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
      raise httpx.ReadTimeout('', request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
      client = OrbitalsClaimExtractorClient(OrbitalsSettings(api_key='orbitals-key'), client=http_client)
      with self.assertRaisesRegex(ExternalServiceError, 'claim_extractor.extract: ReadTimeout'):
        await client.extract([ClaimExtractorMessage(role='assistant', content='Expected answer.')])

  async def test_extract_rejects_invalid_response(self) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
      del request
      return httpx.Response(200, json={'extractions': {'claims': []}})

    config = OrbitalsSettings(api_key='orbitals-key')
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
      client = OrbitalsClaimExtractorClient(config, client=http_client)
      with self.assertRaises(DataMappingError):
        await client.extract([ClaimExtractorMessage(role='assistant', content='Expected answer.')])
