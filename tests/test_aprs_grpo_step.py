"""CPU-only tests for EXP009 GRPO terms, accumulation, and PEFT isolation."""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from training.runtime import setup_local_runtime

setup_local_runtime()

import torch
from peft import LoraConfig, get_peft_model

from training.aprs_grpo_loss import decision_loss, grpo_terms
from training.aprs_grpo_step import (
    chosen_logprobs,
    decision_batch,
    parameter_groups,
    restore_adapter,
    select_adapter,
)


class GrpoLossTests(unittest.TestCase):
    def test_decision_batch_keeps_multimodal_input_unpacked_and_scores_eos(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "decision.pt"
            ids = torch.tensor([[11, 12, 13, 21]])
            torch.save({"input_ids": ids, "generated": torch.tensor([21, 151645]), "prompt_length": 3}, path)
            inputs, labels = decision_batch(path, device="cpu")
        torch.testing.assert_close(inputs["attention_mask"], torch.ones_like(ids))
        torch.testing.assert_close(inputs["logits_to_keep"], torch.tensor([2, 3]))
        torch.testing.assert_close(labels, torch.tensor([21, 151645]))

    def test_logprobs_are_temperature_scaled_before_full_vocab_normalization(self):
        logits = torch.tensor([[1.0, 2.0, 3.0], [2.0, 1.0, 3.0]])
        labels = torch.tensor([0, 2])
        expected = (logits / 0.8).log_softmax(dim=-1)[torch.arange(2), labels]
        torch.testing.assert_close(chosen_logprobs(logits, labels, 0.8), expected)

    def test_signed_clipping_uses_pessimistic_branch(self):
        current = torch.tensor([1.4, 0.6, 1.4, 0.6], dtype=torch.float64).log()
        old = torch.zeros_like(current)
        advantage = torch.tensor([2, 2, -2, -2], dtype=torch.float64)
        terms = grpo_terms(current, old, current, advantage, 0.2)
        torch.testing.assert_close(terms.policy, torch.tensor([-2.4, -1.2, 2.8, 1.6], dtype=torch.float64))
        torch.testing.assert_close(terms.kl, torch.zeros_like(current))

    def test_kl_estimator_and_frozen_probability_gradients(self):
        current = torch.tensor([-0.2], dtype=torch.float64, requires_grad=True)
        old = torch.tensor([-0.2], dtype=torch.float64, requires_grad=True)
        reference = torch.tensor([-0.5], dtype=torch.float64, requires_grad=True)
        terms = grpo_terms(current, old, reference, 0.0, 0.2)
        self.assertAlmostEqual(terms.kl.item(), math.exp(-0.3) + 0.3 - 1)
        terms.loss(0.01).sum().backward()
        self.assertAlmostEqual(current.grad.item(), 0.01 * (1 - math.exp(-0.3)))
        self.assertIsNone(old.grad)
        self.assertIsNone(reference.grad)

    def test_zero_loss_at_equal_policy_can_have_nonzero_gradient(self):
        current = torch.tensor([-0.3, -0.3], requires_grad=True)
        frozen = current.detach().clone()
        terms = grpo_terms(current, frozen, frozen, torch.tensor([1., -1.]), 0.2)
        loss = terms.loss(0.01).mean()
        self.assertEqual(loss.item(), 0)
        loss.backward()
        torch.testing.assert_close(current.grad, torch.tensor([-0.5, 0.5]))

    def test_per_decision_accumulation_matches_equal_trajectory_group_loss(self):
        current = torch.tensor([-0.3, -0.2, -0.9, -0.5, -0.7], dtype=torch.float64, requires_grad=True)
        frozen = torch.tensor([-0.4, -0.4, -1.0, -0.4, -0.4], dtype=torch.float64)
        full_loss = sum(grpo_terms(current[section], frozen[section], frozen[section], advantage, 0.2)
                        .loss(0.01).mean() for section, advantage in ((slice(0, 2), 0.8), (slice(2, 5), -1.1))) / 2
        expected_grad, = torch.autograd.grad(full_loss, current)
        accumulated = 0.0
        for section, advantage, track_tokens in ((slice(0, 1), 0.8, 2), (slice(1, 2), 0.8, 2),
                                                 (slice(2, 5), -1.1, 3)):
            terms = grpo_terms(current[section], frozen[section], frozen[section], advantage, 0.2)
            loss = decision_loss(terms, 0.01, track_tokens, 2)
            accumulated += loss.item()
            loss.backward()
        self.assertAlmostEqual(accumulated, full_loss.item())
        torch.testing.assert_close(current.grad, expected_grad)

    def test_peft_switches_leave_only_current_trainable(self):
        base = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False))
        config = LoraConfig(r=2, lora_alpha=2, target_modules=["0"])
        model = get_peft_model(base, config, adapter_name="current")
        for name in ("old", "reference"):
            model.add_adapter(name, config)
        groups = parameter_groups(model)
        model.requires_grad_(False)
        expected = {id(param) for param in groups["current"].values()}
        for name in ("old", "reference", "current"):
            select_adapter(model, groups, name)
            self.assertEqual({id(param) for param in model.parameters() if param.requires_grad}, expected)
        optimizer = torch.optim.AdamW(groups["current"].values(), lr=1e-6)
        model(torch.ones(1, 4)).sum().backward()
        self.assertEqual({id(param) for group in optimizer.param_groups for param in group["params"]}, expected)
        self.assertTrue(all(param.grad is None for name in ("base", "old", "reference")
                            for param in groups[name].values()))
        self.assertTrue(any(torch.count_nonzero(param.grad) for param in groups["current"].values()))

    def test_adapter_restore_preserves_fp32_weights_on_bf16_base(self):
        base = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16))
        config = LoraConfig(r=2, lora_alpha=2, target_modules=["0"])
        model = get_peft_model(base, config, adapter_name="current")
        model.add_adapter("old", config)
        params = parameter_groups(model)["old"]
        for param in params.values():
            param.data = param.data.bfloat16()
        weights = {name: torch.full(param.shape, 0.1234567, dtype=torch.float32) for name, param in params.items()}
        restore_adapter(model, params, "old", weights)
        for name, param in params.items():
            self.assertEqual(param.dtype, torch.float32)
            self.assertTrue(torch.equal(param.detach(), weights[name]))
