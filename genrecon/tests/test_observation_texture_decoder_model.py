import copy
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn

from genrecon.models import ObservationInjectedTextureDecoder
from genrecon.models.observation_texture_decoder import (
    DecoderInjectionOutput,
    ObservationStageAdapter,
)
from genrecon.modules import sparse as sp
from genrecon.observation_texture.decoder_cache import (
    DecoderObservationRecord,
    ObservationPyramidCache,
)
from genrecon.observation_texture.pyramid import build_parent_indices


class FakeTextureDecoder(nn.Module):
    def __init__(self, fail: bool = False, propagate: float = 0.0) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.fail = fail
        self.propagate = propagate
        self.bad_output = False
        self.training_calls = []
        self.raw_base = torch.tensor([0.0, 0.2, -0.2])
        self.raw_pbr = torch.tensor([0.4, -0.4, 0.1])

    def train(self, mode: bool = True):
        self.training_calls.append(mode)
        return super().train(mode)

    def forward(self, latent, guide_subs=None, feature_injector=None):
        if self.fail:
            raise RuntimeError("decoder failed")
        if feature_injector is None:
            hidden = None
        else:
            hidden = sp.SparseTensor(
                torch.zeros((2, 256), dtype=latent.feats.dtype),
                torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0]], dtype=torch.int32),
            )
            hidden = feature_injector.inject("256", hidden)
            hidden = sp.SparseTensor(
                torch.zeros((2, 128), dtype=latent.feats.dtype),
                torch.tensor([[0, 0, 0, 0], [0, 2, 0, 0]], dtype=torch.int32),
            )
            hidden = feature_injector.inject("128", hidden)
            hidden = sp.SparseTensor(
                torch.zeros((2, 64), dtype=latent.feats.dtype),
                torch.tensor([[0, 0, 0, 0], [0, 4, 0, 0]], dtype=torch.int32),
            )
            hidden = feature_injector.inject("64", hidden)

        rows = latent.coords.shape[0]
        rgb = self.raw_base.to(latent.feats).expand(rows, -1)
        if hidden is not None:
            rgb = rgb + hidden.feats[:, :3] * self.scale
        rgb = rgb + self.propagate
        pbr = self.raw_pbr.to(latent.feats).expand(rows, -1)
        if self.bad_output:
            return latent.replace(torch.cat((rgb, pbr[:, :2]), dim=1))
        return latent.replace(torch.cat((rgb, pbr), dim=1))


def make_sparse(features: torch.Tensor, coords: torch.Tensor) -> sp.SparseTensor:
    return sp.SparseTensor(features, coords)


def make_pyramid(no_view_row: bool = True) -> ObservationPyramidCache:
    coords64 = torch.tensor([[0, 0, 0, 0], [0, 4, 0, 0]], dtype=torch.int32)
    coords128 = torch.tensor([[0, 0, 0, 0], [0, 2, 0, 0]], dtype=torch.int32)
    coords256 = torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0]], dtype=torch.int32)
    mask = torch.tensor([[True, True], [False, False] if no_view_row else [True, False]])
    final = DecoderObservationRecord(
        coords=coords64,
        generated_rgb=torch.full((2, 3), 0.25),
        observed_rgb=torch.tensor(
            [
                [[0.75, 0.50, 0.25], [0.50, 0.25, 0.75]],
                [[0.10, 0.20, 0.30], [0.20, 0.30, 0.40]],
            ]
        ),
        reliability=torch.tensor(
            [
                [[1.0, 0.5, 0.25, 0.75], [0.5, 1.0, 0.75, 0.25]],
                [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
            ]
        ),
        observation_mask=mask,
        target_rgb=torch.full((2, 3), 0.5),
        target_mask=torch.ones(2, dtype=torch.bool),
        edges=torch.tensor([[0, 1]], dtype=torch.int64),
        camera_ids=torch.tensor([0, 1], dtype=torch.int32),
    )
    return ObservationPyramidCache(
        final=final,
        stage_coords={"256": coords256, "128": coords128, "64": coords64},
        parent_indices={
            "64_to_128": build_parent_indices(coords64, coords128),
            "128_to_256": build_parent_indices(coords128, coords256),
        },
    )


class ObservationTextureDecoderModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.original_backend = sp.config.CONV
        sp.config.set_conv_backend("none")

    @classmethod
    def tearDownClass(cls) -> None:
        sp.config.set_conv_backend(cls.original_backend)

    def make_inputs(self, decoder=None):
        decoder = decoder or FakeTextureDecoder()
        latent = make_sparse(
            torch.ones((2, 2)),
            torch.tensor([[0, 0, 0, 0], [0, 4, 0, 0]], dtype=torch.int32),
        )
        guides = [latent.replace(torch.ones_like(latent.feats)) for _ in range(4)]
        baseline = decoder(latent, guide_subs=guides)
        original = baseline.replace(baseline.feats * 0.5 + 0.5)
        return decoder, latent, guides, make_pyramid(), original

    def _stage_mismatch_inputs(self, stage: str, reordered: bool):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        cached = pyramid.stage_coords[stage].clone()
        if reordered:
            cached = cached.flip(0).contiguous()
        else:
            cached[0, 1] += 8
        pyramid.stage_coords[stage] = cached
        if stage == "64":
            pyramid.final.coords = cached
            original = original.replace(original.feats, cached)
        return decoder, latent, guides, pyramid, original

    @staticmethod
    def _seed_bindings(model):
        model.injector._runtime = object()
        model.injector._residuals["seed"] = torch.ones(1)
        model.injector._gates["seed"] = torch.ones(1)
        model.injector._support["seed"] = torch.ones(1, dtype=torch.bool)

    @staticmethod
    def _assert_bindings_cleared(model):
        self = model.injector
        assert self._runtime is None
        assert self._residuals == {}
        assert self._gates == {}
        assert self._support == {}
        assert all(adapter.last_residual is None for adapter in self.adapters.values())
        assert all(adapter.last_gate is None for adapter in self.adapters.values())

    def test_enabled_stages_accept_only_canonical_supported_configurations(self):
        decoder = FakeTextureDecoder()
        for stages in ([64], [128, 64], [256, 128, 64]):
            model = ObservationInjectedTextureDecoder.from_decoder(decoder, stages)
            self.assertEqual(model.injector.enabled_stages, tuple(str(s) for s in stages))
        for stages in ([], [64, 128], [256, 64], [128], [64, 64], ["64"]):
            with self.subTest(stages=stages), self.assertRaises(ValueError):
                ObservationInjectedTextureDecoder.from_decoder(FakeTextureDecoder(), stages)

    def test_zero_initialized_wrapper_is_exact_identity(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        model = ObservationInjectedTextureDecoder.from_decoder(decoder, [256, 128, 64])
        baseline = decoder(latent, guide_subs=guides)
        result = model(latent, guides, pyramid, original)
        torch.testing.assert_close(result.output.feats, baseline.feats * 0.5 + 0.5, rtol=0, atol=0)
        self.assertIsInstance(result, DecoderInjectionOutput)

    def test_no_observation_rows_are_exact_original_and_finite(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        model = ObservationInjectedTextureDecoder.from_decoder(decoder, [64])
        result = model(latent, guides, pyramid, original)
        torch.testing.assert_close(result.output.feats[1], original.feats[1], rtol=0, atol=0)
        self.assertFalse(result.support["64"][1].item())
        self.assertTrue(torch.isfinite(result.output.feats).all())

    def test_all_no_observation_rows_are_exact_original_and_finite(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        pyramid.final.observation_mask.zero_()
        pyramid.final.reliability.zero_()
        model = ObservationInjectedTextureDecoder.from_decoder(decoder, [64])
        result = model(latent, guides, pyramid, original)
        torch.testing.assert_close(result.output.feats, original.feats, rtol=0, atol=0)
        self.assertFalse(result.support["64"].any())
        self.assertTrue(torch.isfinite(result.output.feats).all())

    def test_unsupported_rgb_and_pbr_are_original_when_decoder_changes_all_rows(self):
        decoder, latent, guides, pyramid, original = self.make_inputs(FakeTextureDecoder(propagate=0.75))
        model = ObservationInjectedTextureDecoder.from_decoder(decoder, [64])
        with torch.no_grad():
            model.injector.adapters["64"].projection.bias.fill_(0.25)
        result = model(latent, guides, pyramid, original)
        torch.testing.assert_close(result.output.feats[1], original.feats[1], rtol=0, atol=0)
        torch.testing.assert_close(result.output.feats[:, 3:6], original.feats[:, 3:6], rtol=0, atol=0)

    def test_pbr_preservation_keeps_cached_dtype_and_values(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        latent = latent.half()
        guides = [guide.half() for guide in guides]
        original = original.float()
        model = ObservationInjectedTextureDecoder.from_decoder(decoder, [64])
        result = model(latent, guides, pyramid, original)
        self.assertEqual(result.output.feats.dtype, original.feats.dtype)
        torch.testing.assert_close(result.output.feats[:, 3:6], original.feats[:, 3:6], rtol=0, atol=0)

    def test_adapter_preserves_sparse_metadata_and_support_mask(self):
        hidden = make_sparse(
            torch.zeros((2, 64)),
            torch.tensor([[0, 0, 0, 0], [0, 2, 0, 0]], dtype=torch.int32),
        )
        hidden._scale = (2, 3, 4)
        marker = object()
        hidden._spatial_cache = {str(hidden._scale): {"marker": marker}}
        adapter = ObservationStageAdapter(128, 64, 16)
        observation = torch.ones((2, 128))
        support = torch.tensor([True, False])
        actual = adapter(hidden, observation, support)
        self.assertIs(actual._spatial_cache, hidden._spatial_cache)
        self.assertIs(actual._scale, hidden._scale)
        self.assertTrue(torch.equal(actual.coords, hidden.coords))
        self.assertTrue(torch.equal(adapter.last_gate[1], torch.zeros(1)))
        self.assertEqual(adapter.last_residual.shape, (2, 64))

    def test_only_injector_is_trainable_and_decoder_stays_eval(self):
        model = ObservationInjectedTextureDecoder.from_decoder(FakeTextureDecoder(), [64])
        self.assertTrue(all(not parameter.requires_grad for parameter in model.decoder.parameters()))
        self.assertTrue(all(parameter.requires_grad for parameter in model.injector.parameters()))
        model.train()
        self.assertTrue(model.training)
        self.assertTrue(model.injector.training)
        self.assertFalse(model.decoder.training)

    def test_nonzero_adapter_reaches_view_encoder_but_not_decoder(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        model = ObservationInjectedTextureDecoder.from_decoder(decoder, [64])
        with torch.no_grad():
            model.injector.adapters["64"].projection.bias.fill_(0.1)
        result = model(latent, guides, pyramid, original)
        result.output.feats[:, :3].sum().backward()
        self.assertTrue(any(parameter.grad is not None for parameter in model.injector.view_encoder.parameters()))
        self.assertTrue(any(parameter.grad is not None for parameter in model.injector.adapters["64"].parameters()))
        self.assertTrue(all(parameter.grad is None for parameter in model.decoder.parameters()))

    def test_reduction_plans_are_built_once_per_enabled_reduction(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        model = ObservationInjectedTextureDecoder.from_decoder(decoder, [256, 128, 64])
        with patch("genrecon.models.observation_texture_decoder.build_supported_reduction_plan", wraps=__import__(
            "genrecon.observation_texture.pyramid", fromlist=["build_supported_reduction_plan"]
        ).build_supported_reduction_plan) as builder:
            model(latent, guides, pyramid, original)
            model(latent, guides, pyramid, original)
            self.assertEqual(builder.call_count, 2)

    def test_repeated_fixed_topology_skips_exact_coordinate_comparisons(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        model = ObservationInjectedTextureDecoder.from_decoder(decoder, [256, 128, 64])
        with patch(
            "genrecon.models.observation_texture_decoder.torch.equal",
            wraps=torch.equal,
        ) as equal:
            model(latent, guides, pyramid, original)
            first_count = equal.call_count
            equal.reset_mock()
            model(latent, guides, pyramid, original)
            self.assertGreater(first_count, 0)
            self.assertEqual(equal.call_count, 0)

    def test_changed_parent_mapping_version_rebuilds_plans_and_revalidates(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        model = ObservationInjectedTextureDecoder.from_decoder(decoder, [256, 128, 64])
        with patch(
            "genrecon.models.observation_texture_decoder.build_supported_reduction_plan",
            wraps=__import__(
                "genrecon.observation_texture.pyramid",
                fromlist=["build_supported_reduction_plan"],
            ).build_supported_reduction_plan,
        ) as builder, patch(
            "genrecon.models.observation_texture_decoder.torch.equal",
            wraps=torch.equal,
        ) as equal:
            model(latent, guides, pyramid, original)
            equal.reset_mock()
            pyramid.parent_indices["64_to_128"].zero_()
            model(latent, guides, pyramid, original)
            self.assertEqual(builder.call_count, 4)
            self.assertGreater(equal.call_count, 0)

    def test_trusted_token_reuses_plans_across_fresh_wrappers_and_clones(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        clone_latent = latent.replace(latent.feats.clone(), latent.coords.clone())
        clone_guides = [guide.replace(guide.feats.clone(), guide.coords.clone()) for guide in guides]
        clone_pyramid = copy.deepcopy(pyramid)
        clone_original = original.replace(original.feats.clone(), original.coords.clone())
        first = ObservationInjectedTextureDecoder.from_decoder(
            decoder, [256, 128, 64]
        )
        second = ObservationInjectedTextureDecoder.from_decoder(
            FakeTextureDecoder(), [256, 128, 64]
        )
        token = "verified-pyramid-token"
        with patch(
            "genrecon.models.observation_texture_decoder.build_supported_reduction_plan",
            wraps=__import__(
                "genrecon.observation_texture.pyramid",
                fromlist=["build_supported_reduction_plan"],
            ).build_supported_reduction_plan,
        ) as builder, patch(
            "genrecon.models.observation_texture_decoder.torch.equal",
            wraps=torch.equal,
        ) as equal:
            first(latent, guides, pyramid, original, topology_token=token)
            builder.reset_mock()
            equal.reset_mock()
            second(
                clone_latent,
                clone_guides,
                clone_pyramid,
                clone_original,
                topology_token=token,
            )
            self.assertEqual(builder.call_count, 0)
            self.assertEqual(equal.call_count, 0)

    def test_different_trusted_token_rebuilds_plans(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        first = ObservationInjectedTextureDecoder.from_decoder(
            decoder, [256, 128, 64]
        )
        second = ObservationInjectedTextureDecoder.from_decoder(
            FakeTextureDecoder(), [256, 128, 64]
        )
        with patch(
            "genrecon.models.observation_texture_decoder.build_supported_reduction_plan",
            wraps=__import__(
                "genrecon.observation_texture.pyramid",
                fromlist=["build_supported_reduction_plan"],
            ).build_supported_reduction_plan,
        ) as builder:
            first(latent, guides, pyramid, original, topology_token="token-a")
            second(latent, guides, pyramid, original, topology_token="token-b")
            self.assertEqual(builder.call_count, 4)

    def test_same_token_rejects_incompatible_structure(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        first = ObservationInjectedTextureDecoder.from_decoder(
            decoder, [256, 128, 64]
        )
        first(latent, guides, pyramid, original, topology_token="fixed-token")
        incompatible = copy.deepcopy(pyramid)
        incompatible.stage_coords["128"] = incompatible.stage_coords["128"][:1]
        with self.assertRaisesRegex(ValueError, "topology|stage_coords|parent_indices"):
            ObservationInjectedTextureDecoder.from_decoder(
                FakeTextureDecoder(), [256, 128, 64]
            )(latent, guides, incompatible, original, topology_token="fixed-token")

    def test_final_coordinate_version_invalidates_no_token_cache(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        model = ObservationInjectedTextureDecoder.from_decoder(decoder, [64])
        model(latent, guides, pyramid, original)
        pyramid.final.coords.copy_(pyramid.final.coords.flip(0))
        with self.assertRaisesRegex(ValueError, "coords|coordinates"):
            model(latent, guides, pyramid, original)

    def test_replacing_final_coords_storage_rejects_fallback_topology(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        model = ObservationInjectedTextureDecoder.from_decoder(decoder, [64])
        model(latent, guides, pyramid, original)
        replacement = pyramid.final.coords.clone()
        pyramid.final.coords = replacement
        self.assertTrue(torch.equal(pyramid.final.coords, pyramid.stage_coords["64"]))
        with self.assertRaisesRegex(ValueError, "final|topology|coordinates"):
            model(latent, guides, pyramid, original)

    def test_unchanged_final_coords_reuses_fallback_validation(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        model = ObservationInjectedTextureDecoder.from_decoder(decoder, [64])
        with patch(
            "genrecon.models.observation_texture_decoder.torch.equal",
            wraps=torch.equal,
        ) as equal:
            model(latent, guides, pyramid, original)
            equal.reset_mock()
            model(latent, guides, pyramid, original)
            self.assertEqual(equal.call_count, 0)

    def test_half_precision_view_runtime_is_finite_and_preserves_output_dtype(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        model = ObservationInjectedTextureDecoder.from_decoder(decoder, [64]).half()
        latent = latent.half()
        guides = [guide.half() for guide in guides]
        original = original.half()
        result = model(latent, guides, pyramid, original)
        self.assertEqual(result.output.feats.dtype, torch.float16)
        self.assertTrue(torch.isfinite(result.output.feats).all())

    def test_zero_init_backward_trains_adapter_but_not_decoder(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        model = ObservationInjectedTextureDecoder.from_decoder(decoder, [64])
        result = model(latent, guides, pyramid, original)
        result.output.feats[:, :3].sum().backward()
        projection = model.injector.adapters["64"].projection
        self.assertIsNotNone(projection.weight.grad)
        self.assertTrue(torch.isfinite(projection.weight.grad).all())
        self.assertTrue(all(parameter.grad is None for parameter in model.decoder.parameters()))

    def test_all_masked_view_encoder_returns_exact_zero_runtime_stage(self):
        _, _, _, pyramid, _ = self.make_inputs()
        pyramid.final.observation_mask.zero_()
        pyramid.final.reliability.zero_()
        injector = ObservationInjectedTextureDecoder.from_decoder(
            FakeTextureDecoder(), [64]
        ).injector
        runtime = injector._build_runtime(pyramid, torch.device("cpu"))
        stage = runtime.stages["64"]
        self.assertTrue(torch.equal(stage.features, torch.zeros_like(stage.features)))
        self.assertFalse(stage.support.any())
        self.assertTrue(torch.isfinite(stage.features).all())

    def test_diagnostics_remain_live_for_regularization_after_runtime_clear(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        model = ObservationInjectedTextureDecoder.from_decoder(decoder, [64])
        result = model(latent, guides, pyramid, original)
        self.assertIsNotNone(result.residuals["64"].grad_fn)
        self.assertIsNotNone(result.gates["64"].grad_fn)
        self.assertFalse(result.support["64"].requires_grad)
        self.assertIsNone(model.injector._runtime)
        self.assertEqual(model.injector._residuals, {})

    def test_decoder_exception_clears_runtime_bindings(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        decoder.fail = True
        model = ObservationInjectedTextureDecoder.from_decoder(decoder, [64])
        with self.assertRaisesRegex(RuntimeError, "decoder failed"):
            model(latent, guides, pyramid, original)
        self.assertIsNone(model.injector._runtime)

    def test_runtime_pyramid_tensors_do_not_enter_state_dict(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        model = ObservationInjectedTextureDecoder.from_decoder(decoder, [256, 128, 64])
        model(latent, guides, pyramid, original)
        self.assertFalse(any("runtime" in key or "residual" in key for key in model.state_dict()))

    def test_production_checkpoint_rejects_missing_and_unexpected_keys(self):
        decoder = FakeTextureDecoder()
        state_path = Path(tempfile.mkdtemp()) / "decoder.pt"
        bad_state = dict(decoder.state_dict())
        bad_state.pop("scale")
        bad_state["unexpected"] = torch.tensor(1.0)
        torch.save(bad_state, state_path)
        digest = hashlib.sha256(state_path.read_bytes()).hexdigest()
        with patch("genrecon.models.observation_texture_decoder.SparseUnetVaeDecoder", return_value=FakeTextureDecoder()):
            with self.assertRaisesRegex(ValueError, "keys"):
                ObservationInjectedTextureDecoder({}, str(state_path), digest, [64])

    def test_coordinate_mismatch_is_rejected(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        bad = original.replace(original.feats, original.coords.flip(0))
        model = ObservationInjectedTextureDecoder.from_decoder(decoder, [64])
        with self.assertRaisesRegex(ValueError, "coordinates"):
            model(latent, guides, pyramid, bad)

    def test_changed_stage_coordinate_is_rejected_row_for_row(self):
        for stage, enabled in (("64", [64]), ("128", [128, 64]), ("256", [256, 128, 64])):
            with self.subTest(stage=stage):
                decoder, latent, guides, pyramid, original = self._stage_mismatch_inputs(
                    stage, reordered=False
                )
                model = ObservationInjectedTextureDecoder.from_decoder(decoder, enabled)
                with self.assertRaisesRegex(ValueError, "stage coordinates"):
                    model(latent, guides, pyramid, original)

    def test_reordered_stage_coordinate_is_rejected_row_for_row(self):
        for stage, enabled in (("64", [64]), ("128", [128, 64]), ("256", [256, 128, 64])):
            with self.subTest(stage=stage):
                decoder, latent, guides, pyramid, original = self._stage_mismatch_inputs(
                    stage, reordered=True
                )
                model = ObservationInjectedTextureDecoder.from_decoder(decoder, enabled)
                with self.assertRaisesRegex(ValueError, "stage coordinates"):
                    model(latent, guides, pyramid, original)

    def test_validation_exception_clears_seeded_bindings(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        model = ObservationInjectedTextureDecoder.from_decoder(decoder, [64])
        self._seed_bindings(model)
        bad_original = original.replace(original.feats, original.coords.flip(0))
        with self.assertRaisesRegex(ValueError, "coordinates"):
            model(latent, guides, pyramid, bad_original)
        self._assert_bindings_cleared(model)

    def test_partial_bind_exception_clears_bindings(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        model = ObservationInjectedTextureDecoder.from_decoder(decoder, [64])
        self._seed_bindings(model)

        def fail_after_partial_bind(*args, **kwargs):
            model.injector._runtime = object()
            raise RuntimeError("bind failed")

        with patch.object(model.injector, "_build_runtime", side_effect=fail_after_partial_bind):
            with self.assertRaisesRegex(RuntimeError, "bind failed"):
                model(latent, guides, pyramid, original)
        self._assert_bindings_cleared(model)

    def test_pyramid_reduction_exception_clears_bindings(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        model = ObservationInjectedTextureDecoder.from_decoder(decoder, [128, 64])
        self._seed_bindings(model)

        def fail_during_reduction(*args, **kwargs):
            model.injector._runtime = object()
            raise RuntimeError("reduction failed")

        with patch(
            "genrecon.models.observation_texture_decoder.reduce_supported_features",
            side_effect=fail_during_reduction,
        ):
            with self.assertRaisesRegex(RuntimeError, "reduction failed"):
                model(latent, guides, pyramid, original)
        self._assert_bindings_cleared(model)

    def test_stage_contract_rejects_dtype_and_shape_mismatch(self):
        model = ObservationInjectedTextureDecoder.from_decoder(FakeTextureDecoder(), [64])
        hidden = torch.tensor([[0, 0, 0, 0]], dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "stage coordinates"):
            model.injector._alignment("64", hidden, hidden.to(torch.int64))
        with self.assertRaisesRegex(ValueError, "stage coordinates"):
            model.injector._alignment("64", hidden, hidden.reshape(1, 1, 4))

    def test_decoder_and_output_exceptions_clear_bindings(self):
        for failure in ("decoder", "output"):
            with self.subTest(failure=failure):
                decoder, latent, guides, pyramid, original = self.make_inputs()
                decoder.fail = failure == "decoder"
                decoder.bad_output = failure == "output"
                model = ObservationInjectedTextureDecoder.from_decoder(decoder, [64])
                self._seed_bindings(model)
                with self.assertRaises((RuntimeError, ValueError)):
                    model(latent, guides, pyramid, original)
                self._assert_bindings_cleared(model)

    def test_production_checkpoint_digest_and_exact_keys(self):
        decoder = FakeTextureDecoder()
        state_path = Path(tempfile.mkdtemp()) / "decoder.pt"
        torch.save(decoder.state_dict(), state_path)
        digest = hashlib.sha256(state_path.read_bytes()).hexdigest()
        with patch("genrecon.models.observation_texture_decoder.SparseUnetVaeDecoder", return_value=FakeTextureDecoder()):
            model = ObservationInjectedTextureDecoder(
                decoder_args={},
                decoder_checkpoint=str(state_path),
                decoder_checkpoint_sha256=digest,
                enabled_stages=[64],
            )
        self.assertTrue(all(not parameter.requires_grad for parameter in model.decoder.parameters()))
        with self.assertRaisesRegex(ValueError, "digest"):
            with patch("genrecon.models.observation_texture_decoder.SparseUnetVaeDecoder", return_value=FakeTextureDecoder()):
                ObservationInjectedTextureDecoder({}, str(state_path), "0" * 64, [64])

    def test_production_checkpoint_rejects_symlinks(self):
        if not hasattr(Path, "symlink_to"):
            self.skipTest("symlinks are unavailable")
        decoder = FakeTextureDecoder()
        root = Path(tempfile.mkdtemp())
        target = root / "target.pt"
        link = root / "link.pt"
        torch.save(decoder.state_dict(), target)
        link.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "symlink"):
            ObservationInjectedTextureDecoder({}, str(link), "0" * 64, [64])

    def test_checkpoint_hash_and_deserialize_use_one_unchanged_byte_payload(self):
        decoder = FakeTextureDecoder()
        root = Path(tempfile.mkdtemp())
        path = root / "decoder.pt"
        original_state = decoder.state_dict()
        mutated_state = {name: value.clone() for name, value in original_state.items()}
        mutated_state["scale"].fill_(99.0)
        torch.save(original_state, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()

        original_payload = path.read_bytes()
        mutated_payload = path.with_name("mutated.pt")
        torch.save(mutated_state, mutated_payload)

        def read_once(_path):
            path.write_bytes(mutated_payload.read_bytes())
            return original_payload

        with patch(
            "genrecon.models.observation_texture_decoder._read_checkpoint_bytes",
            side_effect=read_once,
        ) as read_checkpoint:
            with patch(
                "genrecon.models.observation_texture_decoder.SparseUnetVaeDecoder",
                return_value=FakeTextureDecoder(),
            ):
                model = ObservationInjectedTextureDecoder({}, str(path), digest, [64])
        self.assertEqual(read_checkpoint.call_count, 1)
        self.assertEqual(float(model.decoder.scale), 1.0)

    def test_production_safetensors_loads_exact_state(self):
        try:
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("safetensors is unavailable")
        decoder = FakeTextureDecoder()
        state_path = Path(tempfile.mkdtemp()) / "decoder.safetensors"
        save_file(decoder.state_dict(), str(state_path))
        digest = hashlib.sha256(state_path.read_bytes()).hexdigest()
        with patch(
            "genrecon.models.observation_texture_decoder.SparseUnetVaeDecoder",
            return_value=FakeTextureDecoder(),
        ):
            model = ObservationInjectedTextureDecoder({}, str(state_path), digest, [64])
        for name, value in decoder.state_dict().items():
            torch.testing.assert_close(model.decoder.state_dict()[name], value, rtol=0, atol=0)

    def test_pt_and_safetensors_reject_missing_and_unexpected_keys(self):
        try:
            from safetensors.torch import save_file
        except ImportError:
            save_file = None
        for suffix in (".pt", ".safetensors"):
            if suffix == ".safetensors" and save_file is None:
                continue
            with self.subTest(suffix=suffix):
                state = FakeTextureDecoder().state_dict()
                root = Path(tempfile.mkdtemp())
                missing_path = root / f"missing{suffix}"
                missing = dict(state)
                missing.pop("scale")
                if suffix == ".pt":
                    torch.save(missing, missing_path)
                else:
                    save_file(missing, str(missing_path))
                missing_digest = hashlib.sha256(missing_path.read_bytes()).hexdigest()
                with patch(
                    "genrecon.models.observation_texture_decoder.SparseUnetVaeDecoder",
                    return_value=FakeTextureDecoder(),
                ):
                    with self.assertRaisesRegex(ValueError, "keys"):
                        ObservationInjectedTextureDecoder(
                            {}, str(missing_path), missing_digest, [64]
                        )

                unexpected_path = root / f"unexpected{suffix}"
                unexpected = dict(state)
                unexpected["unexpected"] = torch.tensor(1.0)
                if suffix == ".pt":
                    torch.save(unexpected, unexpected_path)
                else:
                    save_file(unexpected, str(unexpected_path))
                unexpected_digest = hashlib.sha256(unexpected_path.read_bytes()).hexdigest()
                with patch(
                    "genrecon.models.observation_texture_decoder.SparseUnetVaeDecoder",
                    return_value=FakeTextureDecoder(),
                ):
                    with self.assertRaisesRegex(ValueError, "keys"):
                        ObservationInjectedTextureDecoder(
                            {}, str(unexpected_path), unexpected_digest, [64]
                        )

    def test_registry_exposes_wrapper(self):
        self.assertIs(ObservationInjectedTextureDecoder, __import__(
            "genrecon.models", fromlist=["ObservationInjectedTextureDecoder"]
        ).ObservationInjectedTextureDecoder)

    def test_forward_accepts_dataset_like_tensor_mapping(self):
        decoder, latent, guides, pyramid, original = self.make_inputs()
        final = pyramid.final
        final_payload = {
            name: getattr(final, name)
            for name in (
                "coords",
                "generated_rgb",
                "observed_rgb",
                "reliability",
                "observation_mask",
                "target_rgb",
                "target_mask",
                "edges",
                "camera_ids",
            )
        }
        payload = {
            "final": final_payload,
            "stage_coords": pyramid.stage_coords,
            "parent_indices": pyramid.parent_indices,
        }
        model = ObservationInjectedTextureDecoder.from_decoder(decoder, [64])
        result = model(latent, guides, payload, original)
        self.assertEqual(result.output.feats.shape, original.feats.shape)


if __name__ == "__main__":
    unittest.main()
