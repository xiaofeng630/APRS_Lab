"""Check EXP009's token archive contract without running a model."""

import unittest

from evaluation.aprs_rl_rollout import token_trace


def response():
    return {
        "prompt_token_ids": [1, 2, 3],
        "choices": [{"token_ids": [4, 7], "logprobs": {"content": [
            {"token": "token_id:4", "logprob": -0.24},
            {"token": "token_id:7", "logprob": -1.36},
        ]}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2},
    }


class RolloutTokenTests(unittest.TestCase):
    def test_returns_backend_ids_and_aligned_logprobs(self):
        choice, prompt, generated, logprobs = token_trace(response())
        self.assertEqual((prompt, generated, logprobs), ([1, 2, 3], [4, 7], [-0.24, -1.36]))
        self.assertEqual(choice["token_ids"], generated)

    def test_rejects_misaligned_or_unavailable_raw_logprobs(self):
        for token, logprob in (("token_id:7", -0.24), ("token_id:4", -9999.0), ("token_id:4", 0.24)):
            with self.subTest(token=token, logprob=logprob), self.assertRaises(ValueError):
                payload = response()
                payload["choices"][0]["logprobs"]["content"][0] = {"token": token, "logprob": logprob}
                token_trace(payload)

    def test_recompute_mode_uses_token_ids_without_backend_probabilities(self):
        payload = response()
        del payload["choices"][0]["logprobs"]
        _, _, generated, logprobs = token_trace(payload, require_raw_logprobs=False)
        self.assertEqual(generated, [4, 7])
        self.assertIsNone(logprobs)
        payload["usage"]["completion_tokens"] = 1
        with self.assertRaises(ValueError):
            token_trace(payload, require_raw_logprobs=False)
