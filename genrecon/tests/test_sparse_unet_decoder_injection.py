import importlib
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn

from genrecon.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
from genrecon.modules import sparse as sp
from genrecon.modules.sparse import config as sparse_config


def _cuda_sparse_backend() -> tuple[str | None, str]:
    if not torch.cuda.is_available():
        return None, "requires CUDA availability"
    for backend, module_name in (("torchsparse", "torchsparse"), ("spconv", "spconv.pytorch")):
        try:
            importlib.import_module(module_name)
        except Exception:
            continue
        return backend, ""
    return None, "requires an installed torchsparse or spconv backend"


CUDA_SPARSE_BACKEND, CUDA_SPARSE_SKIP_REASON = _cuda_sparse_backend()


def _change_features(h: sp.SparseTensor) -> sp.SparseTensor:
    delta = torch.zeros_like(h.feats)
    delta[:, 0] = 1.0
    return h.replace(h.feats + delta)


class _SparseAffine(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(2, 2)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(2))
            self.linear.bias.zero_()

    def forward(self, x: sp.SparseTensor, **kwargs) -> sp.SparseTensor:
        return x.replace(self.linear(x.feats))


class _FakeDecoderBlock(nn.Module):
    def __init__(self, offset: int, upsample: bool, pred_subdiv: bool) -> None:
        super().__init__()
        self.offset = offset
        self.upsample = upsample
        self.pred_subdiv = pred_subdiv
        self.seen_subdiv = []
        self.linear = nn.Linear(2, 2)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(2))
            self.linear.bias.zero_()

    def forward(self, x: sp.SparseTensor, subdiv=None):
        self.seen_subdiv.append(subdiv)
        feats = self.linear(x.feats)
        if not self.upsample:
            return x.replace(feats)

        coords = x.coords.clone()
        coords[:, 1] += self.offset
        h = x.replace(feats, coords)
        if self.pred_subdiv:
            sub = h.replace(torch.ones((coords.shape[0], 8), dtype=torch.bool))
            return h, sub
        return h


class _RecordingInjector(nn.Module):
    def __init__(self, return_fn=None) -> None:
        super().__init__()
        self.marker = nn.Linear(2, 2)
        self.stages = []
        self.coords = []
        self.return_fn = return_fn

    def inject(self, stage: str, h: sp.SparseTensor):
        self.stages.append(stage)
        self.coords.append(h.coords.clone())
        if self.return_fn is not None:
            return self.return_fn(h)
        return h


class SparseUnetVaeDecoderInjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.original_backend = sparse_config.CONV
        sparse_config.set_conv_backend("none")

    @classmethod
    def tearDownClass(cls) -> None:
        sparse_config.set_conv_backend(cls.original_backend)

    def make_input(self, with_metadata: bool = False) -> sp.SparseTensor:
        x = sp.SparseTensor(
            feats=torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            coords=torch.tensor([[0, 0, 0, 0], [0, 1, 0, 0]], dtype=torch.int32),
        )
        if with_metadata:
            x._scale = (2, 3, 4)
            x._spatial_cache = {
                str(x._scale): {
                    "marker": object(),
                    "subdivision": object(),
                }
            }
        return x

    def make_decoder(
        self,
        model_channels=None,
        pred_subdiv: bool = True,
    ) -> SparseUnetVaeDecoder:
        model_channels = model_channels or [1024, 512, 256, 128, 64]
        decoder = object.__new__(SparseUnetVaeDecoder)
        nn.Module.__init__(decoder)
        decoder.out_channels = 2
        decoder.model_channels = model_channels
        decoder.num_blocks = [1] * len(model_channels)
        decoder.use_fp16 = False
        decoder.pred_subdiv = pred_subdiv
        decoder.dtype = torch.float32
        decoder.low_vram = False
        decoder.from_latent = _SparseAffine()
        decoder.output_layer = _SparseAffine()
        decoder.blocks = nn.ModuleList(
            nn.ModuleList(
                [
                    _FakeDecoderBlock(
                        offset=0,
                        upsample=False,
                        pred_subdiv=pred_subdiv,
                    ),
                    *(
                        [
                            _FakeDecoderBlock(
                                offset=i + 1,
                                upsample=True,
                                pred_subdiv=pred_subdiv,
                            )
                        ]
                        if i < len(model_channels) - 1
                        else []
                    ),
                ]
            )
            for i in range(len(model_channels))
        )
        decoder.eval()
        return decoder

    def test_injects_supported_channel_stages_after_upsample(self) -> None:
        decoder = self.make_decoder()
        injector = _RecordingInjector(
            return_fn=_change_features
        )

        decoder(self.make_input(), feature_injector=injector)

        self.assertEqual(injector.stages, ["256", "128", "64"])
        expected_offsets = [3, 6, 10]
        for coords, offset in zip(injector.coords, expected_offsets):
            expected = self.make_input().coords.clone()
            expected[:, 1] += offset
            self.assertTrue(torch.equal(coords, expected))

    def test_omitting_hook_preserves_output_values_and_shape(self) -> None:
        decoder = self.make_decoder()
        expected = decoder(self.make_input())
        actual = decoder(self.make_input(), feature_injector=None)
        positional = decoder(self.make_input(), None, False)

        self.assertIsInstance(expected, sp.SparseTensor)
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(torch.equal(actual.coords, expected.coords))
        self.assertTrue(torch.equal(actual.feats, expected.feats))
        self.assertTrue(torch.equal(positional.coords, expected.coords))
        self.assertTrue(torch.equal(positional.feats, expected.feats))

    def test_unsupported_channel_levels_are_not_called(self) -> None:
        decoder = self.make_decoder(model_channels=[1024, 512, 300, 64, 7])
        injector = _RecordingInjector()

        decoder(self.make_input(), feature_injector=injector)

        self.assertEqual(injector.stages, ["64"])

    def test_rejects_wrong_return_type_with_stage(self) -> None:
        decoder = self.make_decoder()
        injector = _RecordingInjector(return_fn=lambda h: h.feats)

        with self.assertRaisesRegex(TypeError, "stage '256'.*SparseTensor"):
            decoder(self.make_input(), feature_injector=injector)

    def test_rejects_equal_coordinates_with_new_storage(self) -> None:
        decoder = self.make_decoder()
        injector = _RecordingInjector(
            return_fn=lambda h: h.replace(h.feats, h.coords.clone())
        )

        with self.assertRaisesRegex(ValueError, "stage '256'.*storage"):
            decoder(self.make_input(), feature_injector=injector)

    def test_accepts_pass_through_and_feature_replacement(self) -> None:
        for injector in (
            _RecordingInjector(),
            _RecordingInjector(return_fn=_change_features),
        ):
            decoder = self.make_decoder()
            result = decoder(self.make_input(), feature_injector=injector)

            self.assertIsInstance(result, sp.SparseTensor)
            self.assertEqual(injector.stages, ["256", "128", "64"])

    def test_injection_preserves_decoder_metadata_identity(self) -> None:
        decoder = self.make_decoder()
        source = self.make_input(with_metadata=True)
        source_cache = source._spatial_cache
        source_marker = source_cache[str(source._scale)]["marker"]

        def replace_with_foreign_metadata(h: sp.SparseTensor) -> sp.SparseTensor:
            injected = h.replace(h.feats + 1.0)
            injected._scale = (9, 9, 9)
            injected._spatial_cache = {"foreign": object()}
            return injected

        result = decoder(
            source,
            feature_injector=_RecordingInjector(return_fn=replace_with_foreign_metadata),
        )

        self.assertEqual(result._scale, source._scale)
        self.assertIs(result._spatial_cache, source_cache)
        self.assertIs(result._spatial_cache[str(source._scale)]["marker"], source_marker)

    def test_valid_injection_does_not_compare_coordinates(self) -> None:
        decoder = self.make_decoder()
        injector = _RecordingInjector(return_fn=_change_features)

        with patch("torch.equal", side_effect=AssertionError("coordinate comparison")):
            result = decoder(self.make_input(), feature_injector=injector)

        self.assertIsInstance(result, sp.SparseTensor)

    def test_rejects_in_place_coordinate_mutation(self) -> None:
        decoder = self.make_decoder()

        def mutate_coordinates(h: sp.SparseTensor) -> sp.SparseTensor:
            h.coords[0, 1] += 1
            return h

        with self.assertRaisesRegex(ValueError, "stage '256'.*mutat"):
            decoder(
                self.make_input(),
                feature_injector=_RecordingInjector(return_fn=mutate_coordinates),
            )

    def test_meta_coordinate_storage_identity_rejects_clone_and_accepts_view(self) -> None:
        decoder = self.make_decoder().to(device="meta")
        source = sp.SparseTensor(
            feats=torch.empty((2, 2), device="meta"),
            coords=torch.empty((2, 4), dtype=torch.int32, device="meta"),
        )

        with self.assertRaisesRegex(ValueError, "stage '256'.*storage"):
            decoder(
                source,
                feature_injector=_RecordingInjector(
                    return_fn=lambda h: h.replace(h.feats, h.coords.clone())
                ),
            )

        result = decoder(
            source,
            feature_injector=_RecordingInjector(
                return_fn=lambda h: h.replace(h.feats, h.coords.view_as(h.coords))
            ),
        )
        self.assertIsInstance(result, sp.SparseTensor)

    def test_empty_coordinate_alias_check_accepts_pass_through(self) -> None:
        decoder = self.make_decoder()
        source = sp.SparseTensor(
            feats=torch.empty((0, 2)),
            coords=torch.empty((0, 4), dtype=torch.int32),
        )

        result = decoder(
            source,
            feature_injector=_RecordingInjector(return_fn=lambda h: h.replace(h.feats)),
        )

        self.assertIsInstance(result, sp.SparseTensor)

    def test_rejects_changed_coordinate_values_and_row_order(self) -> None:
        for transform in (
            lambda h: h.replace(h.feats, h.coords + 1),
            lambda h: h.replace(h.feats, h.coords.flip(0)),
        ):
            decoder = self.make_decoder()
            injector = _RecordingInjector(return_fn=transform)
            with self.assertRaisesRegex(ValueError, "stage '256'.*coords"):
                decoder(self.make_input(), feature_injector=injector)

    def test_rejects_changed_feature_shape_dtype_and_device(self) -> None:
        transforms = (
            lambda h: h.replace(torch.cat([h.feats, h.feats[:, :1]], dim=1)),
            lambda h: h.replace(h.feats.to(torch.float64)),
            lambda h: h.replace(h.feats.to(device="meta")),
        )
        for transform in transforms:
            decoder = self.make_decoder()
            injector = _RecordingInjector(return_fn=transform)
            with self.assertRaisesRegex(ValueError, "stage '256'.*features"):
                decoder(self.make_input(), feature_injector=injector)

    def test_rejects_changed_coordinate_dtype_and_device(self) -> None:
        transforms = (
            lambda h: h.replace(h.feats, h.coords.to(torch.int64)),
            lambda h: h.replace(h.feats, h.coords.to(device="meta")),
        )
        for transform in transforms:
            decoder = self.make_decoder()
            injector = _RecordingInjector(return_fn=transform)
            with self.assertRaisesRegex(ValueError, "stage '256'.*coords"):
                decoder(self.make_input(), feature_injector=injector)

    def test_return_subs_and_guide_subs_behavior_is_preserved(self) -> None:
        pred_decoder = self.make_decoder(pred_subdiv=True)
        expected, expected_subs = pred_decoder(self.make_input(), return_subs=True)
        actual, actual_subs = pred_decoder(
            self.make_input(),
            return_subs=True,
            feature_injector=_RecordingInjector(),
        )
        self.assertTrue(torch.equal(expected.coords, actual.coords))
        self.assertTrue(torch.equal(expected.feats, actual.feats))
        self.assertEqual(len(expected_subs), len(actual_subs))
        for expected_sub, actual_sub in zip(expected_subs, actual_subs):
            self.assertTrue(torch.equal(expected_sub.coords, actual_sub.coords))
            self.assertTrue(torch.equal(expected_sub.feats, actual_sub.feats))

        guide_decoder = self.make_decoder(pred_subdiv=False)
        guide_subs = [self.make_input() for _ in range(4)]
        expected = guide_decoder(self.make_input(), guide_subs=guide_subs)
        actual = guide_decoder(
            self.make_input(),
            guide_subs=guide_subs,
            feature_injector=_RecordingInjector(return_fn=_change_features),
        )
        self.assertTrue(torch.equal(expected.coords, actual.coords))
        self.assertFalse(torch.equal(expected.feats, actual.feats))
        for index in range(4):
            self.assertIs(guide_decoder.blocks[index][-1].seen_subdiv[-1], guide_subs[index])

    def test_training_pred_subdiv_returns_all_outputs_with_injection(self) -> None:
        decoder = self.make_decoder(pred_subdiv=True)
        decoder.train()
        source = self.make_input(with_metadata=True)
        subdivision_marker = source.get_spatial_cache("subdivision")
        injector = _RecordingInjector(return_fn=_change_features)
        result = decoder(
            source,
            feature_injector=injector,
        )

        output, subs_gt, subs = result
        self.assertIsInstance(output, sp.SparseTensor)
        self.assertEqual(len(subs_gt), 4)
        self.assertEqual(len(subs), 4)
        self.assertEqual(injector.stages, ["256", "128", "64"])
        self.assertTrue(all(sub_gt is subdivision_marker for sub_gt in subs_gt))

    def test_external_injector_does_not_change_decoder_state_dict(self) -> None:
        decoder = self.make_decoder()
        before = tuple(decoder.state_dict().keys())

        decoder(self.make_input(), feature_injector=_RecordingInjector())

        self.assertEqual(tuple(decoder.state_dict().keys()), before)
        self.assertNotIn("feature_injector", decoder._modules)

    @unittest.skipUnless(CUDA_SPARSE_BACKEND, CUDA_SPARSE_SKIP_REASON)
    def test_cuda_backend_feature_injection_metadata_smoke(self) -> None:
        original_backend = sparse_config.CONV
        original_data = sp.SparseTensor.SparseTensorData
        sparse_config.set_conv_backend(CUDA_SPARSE_BACKEND)
        try:
            decoder = self.make_decoder().cuda()
            source = self.make_input(with_metadata=True).cuda()
            source._scale = (2, 3, 4)
            marker = object()
            source._spatial_cache = {str(source._scale): {"marker": marker}}

            result = decoder(
                source,
                feature_injector=_RecordingInjector(return_fn=_change_features),
            )

            self.assertEqual(result._scale, source._scale)
            self.assertIs(result._spatial_cache, source._spatial_cache)
            self.assertIs(result._spatial_cache[str(source._scale)]["marker"], marker)
        finally:
            sparse_config.set_conv_backend(original_backend)
            sp.SparseTensor.SparseTensorData = original_data


if __name__ == "__main__":
    unittest.main()
