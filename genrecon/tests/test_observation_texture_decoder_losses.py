import unittest

import torch

from genrecon.observation_texture.decoder_losses import (
    compute_decoder_observation_losses,
)


WEIGHTS = {
    "rgb_weight": 1.0,
    "gradient_weight": 0.5,
    "outside_support_weight": 2.0,
    "residual_weight": 0.001,
    "gate_weight": 0.01,
    "pbr_weight": 10.0,
}


class DecoderObservationLossTests(unittest.TestCase):
    def setUp(self):
        self.original = torch.tensor(
            [
                [0.2, 0.3, 0.4, 0.1, 0.2, 0.3],
                [0.4, 0.5, 0.6, 0.1, 0.2, 0.3],
                [0.6, 0.7, 0.8, 0.1, 0.2, 0.3],
            ]
        )
        self.target = torch.tensor(
            [[0.3, 0.4, 0.5], [0.5, 0.6, 0.7], [0.7, 0.8, 0.9]]
        )
        self.owned = torch.tensor([True, True, False])
        self.target_mask = torch.tensor([True, False, True])
        self.support = torch.tensor([True, False, True])
        self.edges = torch.tensor([[0, 1], [1, 2]], dtype=torch.int64)

    def terms(self, prediction=None, **kwargs):
        residuals = kwargs.pop("residuals", {"64": torch.zeros(3, 64)})
        gates = kwargs.pop("gates", {"64": torch.zeros(3, 1)})
        return compute_decoder_observation_losses(
            prediction=self.original.clone() if prediction is None else prediction,
            original=self.original,
            target_rgb=self.target,
            target_mask=self.target_mask,
            observation_support=self.support,
            owned_output_mask=self.owned,
            edges=self.edges,
            residuals=residuals,
            gates=gates,
            weights=WEIGHTS,
            **kwargs,
        )

    def test_returns_all_named_terms_and_weighted_total(self):
        terms = self.terms()
        self.assertEqual(
            set(terms),
            {"loss", "rgb", "gradient", "outside_support", "residual", "gate", "pbr"},
        )
        expected = sum(
            terms[name] * WEIGHTS[f"{name}_weight"]
            for name in ("rgb", "gradient", "outside_support", "residual", "gate", "pbr")
        )
        torch.testing.assert_close(terms["loss"], expected)

    def test_pbr_loss_detects_non_base_channel_change(self):
        prediction = self.original.clone()
        prediction[0, 4] += 0.25
        self.assertGreater(float(self.terms(prediction)["pbr"]), 0.0)

    def test_unowned_changes_do_not_enter_rgb_or_pbr_metrics(self):
        prediction = self.original.clone()
        prediction[0, :3] = self.target[0]
        prediction[2, :3] = 1.0
        prediction[2, 3:6] = 0.0
        terms = self.terms(prediction)
        self.assertAlmostEqual(float(terms["rgb"]), 1e-3, places=6)
        self.assertEqual(float(terms["pbr"]), 0.0)

    def test_rgb_and_gradient_use_owned_held_out_rows_only(self):
        prediction = self.original.clone()
        prediction[0, :3] = self.target[0]
        prediction[1, :3] = 1.0
        prediction[2, :3] = 0.0
        terms = self.terms(prediction)
        self.assertGreater(float(terms["rgb"]), 0.0)
        self.assertEqual(float(terms["gradient"]), 0.0)

    def test_empty_owned_target_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "owned.*target"):
            compute_decoder_observation_losses(
                prediction=self.original,
                original=self.original,
                target_rgb=self.target,
                target_mask=torch.zeros(3, dtype=torch.bool),
                observation_support=self.support,
                owned_output_mask=self.owned,
                edges=self.edges,
                residuals={"64": torch.zeros(3, 64)},
                gates={"64": torch.zeros(3, 1)},
                weights=WEIGHTS,
            )

    def test_gate_uses_stage_support_not_all_rows(self):
        gates = {"64": torch.tensor([[0.9], [0.8], [0.7]])}
        terms = compute_decoder_observation_losses(
            prediction=self.original,
            original=self.original,
            target_rgb=self.target,
            target_mask=self.target_mask,
            observation_support=torch.tensor([True, False, False]),
            owned_output_mask=self.owned,
            edges=self.edges,
            residuals={"64": torch.zeros(3, 64)},
            gates=gates,
            stage_supports={"64": torch.tensor([True, False, False])},
            weights=WEIGHTS,
        )
        self.assertAlmostEqual(float(terms["gate"]), 0.9, places=6)

    def test_nonfinite_and_shape_errors_are_rejected(self):
        bad = self.original.clone()
        bad[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            self.terms(bad)
        with self.assertRaisesRegex(ValueError, "shape"):
            compute_decoder_observation_losses(
                prediction=self.original[:, :3],
                original=self.original,
                target_rgb=self.target,
                target_mask=self.target_mask,
                observation_support=self.support,
                owned_output_mask=self.owned,
                edges=self.edges,
                residuals={"64": torch.zeros(3, 64)},
                gates={"64": torch.zeros(3, 1)},
                weights=WEIGHTS,
            )

    def test_large_fp16_and_partially_empty_stages_are_fp32_finite_and_differentiable(self):
        count = 150003
        prediction = torch.full((count, 6), 0.5, dtype=torch.float16, requires_grad=True)
        original = prediction.detach().clone()
        target = torch.full((count, 3), 0.5, dtype=torch.float16)
        owned = torch.ones(count, dtype=torch.bool)
        target_mask = torch.zeros(count, dtype=torch.bool)
        target_mask[0] = True
        support = torch.zeros(count, dtype=torch.bool)
        support[0] = True
        stage_supports = {
            "256": torch.tensor([True, False]),
            "128": torch.tensor([False, False]),
            "64": torch.tensor([True, False, False]),
        }
        residuals = {
            "256": torch.zeros((2, 256), dtype=torch.float16, requires_grad=True),
            "128": torch.zeros((2, 128), dtype=torch.float16, requires_grad=True),
            "64": torch.zeros((3, 64), dtype=torch.float16, requires_grad=True),
        }
        gates = {
            stage: torch.full((value.shape[0], 1), 0.5, dtype=torch.float16, requires_grad=True)
            for stage, value in stage_supports.items()
        }
        terms = compute_decoder_observation_losses(
            prediction=prediction,
            original=original,
            target_rgb=target,
            target_mask=target_mask,
            observation_support=support,
            owned_output_mask=owned,
            edges=torch.empty((0, 2), dtype=torch.int64),
            residuals=residuals,
            gates=gates,
            stage_supports=stage_supports,
            weights=WEIGHTS,
        )
        self.assertTrue(all(value.dtype == torch.float32 for value in terms.values()))
        self.assertTrue(all(bool(torch.isfinite(value).all()) for value in terms.values()))
        terms["loss"].backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertTrue(all(torch.isfinite(value.grad).all() for value in residuals.values()))
        self.assertTrue(
            all(
                value.grad is None or bool(torch.isfinite(value.grad).all())
                for value in gates.values()
            )
        )

    def test_stage_keys_rows_devices_and_gate_channels_are_strict(self):
        with self.assertRaisesRegex(ValueError, "identical stage keys"):
            self.terms(gates={"128": torch.zeros(3, 1)})
        with self.assertRaisesRegex(ValueError, "shape"):
            self.terms(gates={"64": torch.zeros(3, 2)})
        with self.assertRaisesRegex(ValueError, "stage_supports"):
            self.terms(
                gates={"64": torch.zeros(3, 1)},
                stage_supports={"64": torch.ones(2, dtype=torch.bool)},
            )
        with self.assertRaisesRegex(ValueError, "row"):
            self.terms(
                residuals={"64": torch.zeros(2, 64)},
                gates={"64": torch.zeros(3, 1)},
                stage_supports={"64": torch.ones(3, dtype=torch.bool)},
            )
        with self.assertRaisesRegex(ValueError, "channels"):
            self.terms(
                residuals={"64": torch.zeros(3, 3)},
                gates={"64": torch.zeros(3, 1)},
                stage_supports={"64": torch.ones(3, dtype=torch.bool)},
            )


if __name__ == "__main__":
    unittest.main()
