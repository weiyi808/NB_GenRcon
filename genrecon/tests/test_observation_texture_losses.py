import unittest

import torch

from genrecon.models.observation_texture import ObservationTextureOutput
from genrecon.observation_texture.losses import (
    compute_observation_texture_losses,
)


class ObservationTextureLossTests(unittest.TestCase):
    def output(
        self,
        final_rgb: torch.Tensor,
        gate: torch.Tensor,
        support: torch.Tensor | None = None,
    ) -> ObservationTextureOutput:
        count = final_rgb.shape[0]
        if support is None:
            support = torch.ones(count, dtype=torch.bool)
        return ObservationTextureOutput(
            final_rgb=final_rgb,
            observed_rgb=final_rgb,
            delta_rgb=torch.zeros_like(final_rgb),
            replacement_gate=gate,
            confidence=gate,
            view_weights=support[:, None].to(final_rgb.dtype),
            observation_mask=support[:, None],
        )

    def test_zero_when_prediction_and_edges_match_target(self) -> None:
        rgb = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        terms = compute_observation_texture_losses(
            self.output(rgb, torch.ones(2, 1)),
            rgb,
            torch.ones(2, dtype=torch.bool),
            torch.tensor([[0, 1]], dtype=torch.int64),
            rgb,
            rgb_weight=1.0,
            gradient_weight=1.0,
            gate_weight=0.0,
            preserve_weight=1.0,
        )
        self.assertEqual(float(terms["loss"]), 0.0)

    def test_unobserved_change_is_penalized(self) -> None:
        generated = torch.zeros(2, 3)
        final = generated.clone()
        final[1] = 1.0
        terms = compute_observation_texture_losses(
            self.output(
                final,
                torch.ones(2, 1),
                torch.tensor([1, 0], dtype=torch.bool),
            ),
            torch.zeros(2, 3),
            torch.tensor([1, 0], dtype=torch.bool),
            torch.empty(0, 2, dtype=torch.int64),
            generated,
            rgb_weight=0.0,
            gradient_weight=0.0,
            gate_weight=0.0,
            preserve_weight=1.0,
        )
        self.assertGreater(float(terms["preserve"]), 0.0)

    def test_empty_target_mask_returns_differentiable_zero(self) -> None:
        generated = torch.rand(3, 3, requires_grad=True)
        terms = compute_observation_texture_losses(
            self.output(generated, torch.zeros(3, 1)),
            torch.zeros(3, 3),
            torch.zeros(3, dtype=torch.bool),
            torch.empty(0, 2, dtype=torch.int64),
            generated.detach(),
            rgb_weight=1.0,
            gradient_weight=1.0,
            gate_weight=0.0,
            preserve_weight=0.0,
        )
        terms["loss"].backward()
        self.assertIsNotNone(generated.grad)
        self.assertTrue(torch.isfinite(generated.grad).all())


if __name__ == "__main__":
    unittest.main()
