import unittest

import torch

from genrecon.models.observation_texture import ObservationTextureRefiner


class ObservationTextureRefinerTests(unittest.TestCase):
    def test_initialization_is_exact_identity(self) -> None:
        model = ObservationTextureRefiner(
            hidden_channels=32, reliability_channels=4
        )
        generated = torch.rand(5, 3)
        observed = torch.rand(5, 2, 3)
        reliability = torch.rand(5, 2, 4)
        mask = torch.ones(5, 2, dtype=torch.bool)
        result = model(generated, observed, reliability, mask)
        torch.testing.assert_close(result.final_rgb, generated, atol=0, rtol=0)
        self.assertTrue(torch.all(result.replacement_gate < 0.02))
        torch.testing.assert_close(result.delta_rgb, torch.zeros_like(generated))

    def test_unobserved_points_are_always_identity(self) -> None:
        model = ObservationTextureRefiner(
            hidden_channels=32, reliability_channels=4
        )
        with torch.no_grad():
            model.gate_head.bias.fill_(10.0)
            model.delta_head.bias.fill_(1.0)
        generated = torch.rand(4, 3)
        result = model(
            generated,
            torch.rand(4, 2, 3),
            torch.rand(4, 2, 4),
            torch.zeros(4, 2, dtype=torch.bool),
        )
        torch.testing.assert_close(result.final_rgb, generated, atol=0, rtol=0)
        torch.testing.assert_close(
            result.replacement_gate, torch.zeros(4, 1), atol=0, rtol=0
        )
        torch.testing.assert_close(
            result.confidence, torch.zeros(4, 1), atol=0, rtol=0
        )

    def test_view_weights_ignore_invalid_views_and_sum_to_one(self) -> None:
        model = ObservationTextureRefiner(
            hidden_channels=32, reliability_channels=4
        )
        mask = torch.tensor([[1, 0, 1], [0, 1, 0]], dtype=torch.bool)
        result = model(
            torch.rand(2, 3),
            torch.rand(2, 3, 3),
            torch.rand(2, 3, 4),
            mask,
        )
        self.assertTrue(
            torch.equal(
                result.view_weights[~result.observation_mask], torch.zeros(3)
            )
        )
        torch.testing.assert_close(result.view_weights.sum(dim=1), torch.ones(2))

    def test_rejects_mismatched_view_shape(self) -> None:
        model = ObservationTextureRefiner(
            hidden_channels=32, reliability_channels=4
        )
        with self.assertRaisesRegex(ValueError, "reliability"):
            model(
                torch.rand(2, 3),
                torch.rand(2, 3, 3),
                torch.rand(2, 2, 4),
                torch.ones(2, 3, dtype=torch.bool),
            )


if __name__ == "__main__":
    unittest.main()
