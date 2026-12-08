import argparse
import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

# Keep collection independent of optional CUDA-only mesh extensions.
if not torch.cuda.is_available():
    flex_gemm = types.ModuleType("flex_gemm")
    flex_gemm_ops = types.ModuleType("flex_gemm.ops")
    flex_gemm_grid_sample = types.ModuleType("flex_gemm.ops.grid_sample")
    flex_gemm_grid_sample.grid_sample_3d = lambda *args, **kwargs: None
    flex_gemm_ops.grid_sample = flex_gemm_grid_sample
    flex_gemm.ops = flex_gemm_ops
    sys.modules.setdefault("flex_gemm", flex_gemm)
    sys.modules.setdefault("flex_gemm.ops", flex_gemm_ops)
    sys.modules.setdefault("flex_gemm.ops.grid_sample", flex_gemm_grid_sample)
    sys.modules.setdefault("cumesh", types.ModuleType("cumesh"))
    o_voxel = types.ModuleType("o_voxel")
    o_voxel_convert = types.ModuleType("o_voxel.convert")
    o_voxel_convert.flexible_dual_grid_to_mesh = lambda *args, **kwargs: (
        torch.zeros((1, 3)), torch.zeros((1, 3), dtype=torch.int32)
    )
    o_voxel.convert = o_voxel_convert
    sys.modules.setdefault("o_voxel", o_voxel)
    sys.modules.setdefault("o_voxel.convert", o_voxel_convert)

from genrecon.modules import sparse as sp
from genrecon.modules.sparse import config as sparse_config
from genrecon.pipelines import joint_decode as jd


class _FakeTextureDecoder:
    def __init__(self, missing_stages=()):
        self.calls = []
        self.missing_stages = set(missing_stages)
        self.stage_sources = []

    def __call__(self, latent, *, guide_subs=None, feature_injector=None):
        self.calls.append((latent, guide_subs, feature_injector))
        coords = latent.coords.clone()
        coords[:, 1:] *= 2
        raw = torch.linspace(-1.0, 1.0, coords.shape[0] * 6).reshape(-1, 6)
        hidden = sp.SparseTensor(feats=raw, coords=coords)
        if feature_injector is not None:
            for stage in ("256", "128", "64"):
                if stage not in self.missing_stages:
                    self.stage_sources.append(hidden.coords)
                    feature_injector.inject(stage, hidden)
        return hidden


class _ArchitectureBlockA:
    def __init__(self, *, use_checkpoint=True, pred_subdiv=False, factor=2, mlp_ratio=4.0):
        self.use_checkpoint = use_checkpoint
        self.pred_subdiv = pred_subdiv
        self.factor = factor
        self.mlp_ratio = mlp_ratio


class _ArchitectureBlockB(_ArchitectureBlockA):
    pass


class _ArchitectureLayerA(torch.nn.Module):
    def __init__(self, dtype=torch.float32):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones((2, 2), dtype=dtype))
        self.register_buffer("running", torch.zeros(2, dtype=dtype))


class _ArchitectureLayerB(_ArchitectureLayerA):
    pass


def _architecture_decoder(
    *, pred_subdiv=False, use_fp16=False, block_type=_ArchitectureBlockA, factor=2,
    layer_type=_ArchitectureLayerA, layer_dtype=torch.float32,
):
    block = block_type(factor=factor, pred_subdiv=pred_subdiv)
    return SimpleNamespace(
        out_channels=6,
        model_channels=(8, 4),
        num_blocks=(1, 0),
        use_fp16=use_fp16,
        dtype=torch.float16 if use_fp16 else torch.float32,
        pred_subdiv=pred_subdiv,
        from_latent=layer_type(layer_dtype),
        output_layer=layer_type(layer_dtype),
        blocks=[[block], []],
    )


def _slat(x, feature_value):
    return sp.SparseTensor(
        feats=torch.full((1, 2), feature_value),
        coords=torch.tensor([[0, 0, 0, 0]], dtype=torch.int32),
    )


def _ctx(groups, *, single_pass=False, owned=None):
    guides = []
    for group in groups:
        guides.append(
            [
                sp.SparseTensor(
                    feats=torch.full((1, 1), float(index + 1)),
                    coords=torch.tensor([[0, 0, 0, 0]], dtype=torch.int32),
                )
                for index in range(4)
            ]
        )
    if single_pass:
        return jd.JointDecodeContext(
            inflated_aabbs=None,
            owned_aabbs=None,
            subs_inflated=guides,
            groups=groups,
            R_in=2,
            upscale=2,
        )
    return jd.JointDecodeContext(
        inflated_aabbs=[
            torch.tensor([[0, 0, 0], [4, 2, 2]], dtype=torch.int32)
            for _ in groups
        ],
        owned_aabbs=[
            torch.tensor([[0, 0, 0], [4, 2, 2]], dtype=torch.int32)
            for _ in groups
        ] if owned is None else owned,
        subs_inflated=guides,
        groups=groups,
        R_in=2,
        upscale=2,
    )


class TextureDecodeCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_backend = sparse_config.CONV
        sparse_config.set_conv_backend("none")

    @classmethod
    def tearDownClass(cls):
        sparse_config.set_conv_backend(cls.original_backend)

    def test_joint_decode_context_records_single_and_chunked_groups(self):
        single = _ctx([[0, 1]], single_pass=True)
        self.assertEqual(single.groups, [[0, 1]])
        chunked = _ctx([[0], [1]])
        self.assertEqual(chunked.groups, [[0], [1]])

    def test_single_pass_context_requires_one_full_scene_group(self):
        decoder = _FakeTextureDecoder()
        with self.assertRaisesRegex(ValueError, "single-pass"):
            jd.joint_decode_tex(
                decoder,
                [_slat(0, 1), _slat(1, 2)],
                _ctx([[0], [1]], single_pass=True),
                [torch.zeros(3), torch.ones(3)],
                capture_request=jd.TextureDecodeCaptureRequest(1, lambda _: None),
            )
        self.assertEqual(decoder.calls, [])

        captures = []
        jd.joint_decode_tex(
            _FakeTextureDecoder(),
            [_slat(0, 1), _slat(1, 2)],
            _ctx([[0, 1]], single_pass=True),
            [torch.zeros(3), torch.ones(3)],
            capture_request=jd.TextureDecodeCaptureRequest(1, captures.append),
        )
        self.assertEqual(captures[0].group_chunk_positions, (0, 1))

    def test_capture_selects_one_group_and_calls_back_once(self):
        decoder = _FakeTextureDecoder()
        captures = []
        request = jd.TextureDecodeCaptureRequest(1, captures.append)
        output = jd.joint_decode_tex(
            decoder,
            [_slat(0, 1), _slat(1, 2), _slat(2, 3)],
            _ctx([[0, 1], [2]]),
            [torch.tensor([0, 0, 0]), torch.tensor([1, 0, 0]), torch.tensor([3, 0, 0])],
            capture_request=request,
        )
        self.assertEqual(len(captures), 1)
        self.assertEqual(captures[0].target_chunk_position, 1)
        self.assertEqual(captures[0].group_chunk_positions, (0, 1))
        self.assertEqual(len(decoder.calls), 2)
        self.assertIsNone(decoder.calls[1][2])
        self.assertEqual(output.coords.shape[0], 4)

    def test_capture_contains_exact_normalized_records_and_target_mask(self):
        decoder = _FakeTextureDecoder()
        captures = []
        jd.joint_decode_tex(
            decoder,
            [_slat(0, 1), _slat(1, 2)],
            _ctx([[0, 1]]),
            [torch.tensor([0, 0, 0]), torch.tensor([1, 0, 0])],
            capture_request=jd.TextureDecodeCaptureRequest(1, captures.append),
        )
        capture = captures[0]
        self.assertEqual(capture.latent.feats.tolist(), [[1.0, 1.0], [2.0, 2.0]])
        self.assertEqual(len(capture.guide_subs), 4)
        self.assertEqual(set(capture.stage_coords), {"256", "128", "64"})
        self.assertTrue(torch.equal(capture.original_output.coords, capture.stage_coords["64"]))
        self.assertTrue(torch.all((capture.original_output.feats >= 0) & (capture.original_output.feats <= 1)))
        self.assertEqual(capture.owned_output_mask.tolist(), [False, True])

    def test_capture_supports_single_pass_without_changing_normal_output(self):
        slats = [_slat(0, 1), _slat(1, 2)]
        relative = [torch.tensor([0, 0, 0]), torch.tensor([1, 0, 0])]
        decoder_a = _FakeTextureDecoder()
        expected = jd.joint_decode_tex(decoder_a, slats, _ctx([[0, 1]], single_pass=True), relative)
        decoder_b = _FakeTextureDecoder()
        captures = []
        actual = jd.joint_decode_tex(
            decoder_b,
            slats,
            _ctx([[0, 1]], single_pass=True),
            relative,
            capture_request=jd.TextureDecodeCaptureRequest(0, captures.append),
        )
        torch.testing.assert_close(actual.feats, expected.feats, rtol=0, atol=0)
        self.assertEqual(captures[0].group_chunk_positions, (0, 1))

    def test_capture_records_fresh_cpu_sparse_tensors(self):
        decoder = _FakeTextureDecoder()
        captures = []
        jd.joint_decode_tex(
            decoder,
            [_slat(0, 1), _slat(1, 2)],
            _ctx([[0, 1]]),
            [torch.tensor([0, 0, 0]), torch.tensor([1, 0, 0])],
            capture_request=jd.TextureDecodeCaptureRequest(0, captures.append),
        )
        capture = captures[0]
        records = [capture.latent, *capture.guide_subs, capture.original_output]
        for record in records:
            self.assertEqual(record.feats.device.type, "cpu")
            self.assertEqual(record.coords.device.type, "cpu")
            self.assertEqual(record._spatial_cache, {})
        for coords in capture.stage_coords.values():
            self.assertEqual(coords.device.type, "cpu")

    def test_capture_rejects_invalid_membership_stages_and_empty_ownership(self):
        relative = [torch.tensor([0, 0, 0]), torch.tensor([1, 0, 0])]
        with self.assertRaisesRegex(ValueError, "out of range"):
            jd.joint_decode_tex(
                _FakeTextureDecoder(), [_slat(0, 1), _slat(1, 2)], _ctx([[0, 1]]), relative,
                capture_request=jd.TextureDecodeCaptureRequest(2, lambda _: None),
            )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            jd.joint_decode_tex(
                _FakeTextureDecoder(), [_slat(0, 1), _slat(1, 2)], _ctx([[0, 1], [1]]), relative,
                capture_request=jd.TextureDecodeCaptureRequest(0, lambda _: None),
            )
        with self.assertRaisesRegex(ValueError, "missing stage"):
            jd.joint_decode_tex(
                _FakeTextureDecoder(missing_stages=("128",)), [_slat(0, 1), _slat(1, 2)], _ctx([[0, 1]]), relative,
                capture_request=jd.TextureDecodeCaptureRequest(1, lambda _: None),
            )

    def test_capture_requires_exact_partition_and_accepts_shuffled_partition(self):
        relative = [torch.tensor([0, 0, 0]), torch.tensor([1, 0, 0]), torch.tensor([3, 0, 0])]
        slats = [_slat(0, 1), _slat(1, 2), _slat(2, 3)]
        invalid_groups = ([[0, 1]], [[0], [1]], [[0, 1], [1, 2]], [[0, 3], [1, 2]])
        for groups in invalid_groups:
            with self.subTest(groups=groups), self.assertRaisesRegex(ValueError, "partition"):
                jd.joint_decode_tex(
                    _FakeTextureDecoder(), slats, _ctx(groups), relative,
                    capture_request=jd.TextureDecodeCaptureRequest(1, lambda _: None),
                )

        captures = []
        jd.joint_decode_tex(
            _FakeTextureDecoder(), slats, _ctx([[2], [0, 1]]), relative,
            capture_request=jd.TextureDecodeCaptureRequest(1, captures.append),
        )
        self.assertEqual(captures[0].group_chunk_positions, (0, 1))

    def test_decoder_architecture_signature_rejects_behavior_mismatches(self):
        import reconstruct_scene

        mismatches = (
            ("pred_subdiv", _architecture_decoder(pred_subdiv=True)),
            ("use_fp16", _architecture_decoder(use_fp16=True)),
            ("class", _architecture_decoder(block_type=_ArchitectureBlockB)),
            ("factor", _architecture_decoder(factor=4)),
        )
        configured = _architecture_decoder()
        for label, actual in mismatches:
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, label):
                reconstruct_scene._validate_decoder_architecture(actual, configured)

    def test_decoder_architecture_rejects_same_shape_different_layer_class(self):
        import reconstruct_scene

        with self.assertRaisesRegex(ValueError, "from_latent"):
            reconstruct_scene._validate_decoder_architecture(
                _architecture_decoder(layer_type=_ArchitectureLayerB),
                _architecture_decoder(layer_type=_ArchitectureLayerA),
            )

    def test_capture_records_are_independent_from_runtime_storage(self):
        decoder = _FakeTextureDecoder()
        captures = []
        jd.joint_decode_tex(
            decoder,
            [_slat(0, 1), _slat(1, 2)],
            _ctx([[0, 1]]),
            [torch.tensor([0, 0, 0]), torch.tensor([1, 0, 0])],
            capture_request=jd.TextureDecodeCaptureRequest(0, captures.append),
        )
        capture = captures[0]
        self.assertNotEqual(capture.latent.feats.data_ptr(), decoder.calls[0][0].feats.data_ptr())
        self.assertNotEqual(capture.stage_coords["64"].data_ptr(), decoder.stage_sources[-1].data_ptr())
        latent_before = capture.latent.feats.clone()
        stage_before = capture.stage_coords["64"].clone()
        decoder.calls[0][0].feats.add_(100)
        decoder.stage_sources[-1].add_(100)
        torch.testing.assert_close(capture.latent.feats, latent_before)
        torch.testing.assert_close(capture.stage_coords["64"], stage_before)

    def test_capture_transfers_precreated_snapshots_without_second_copy(self):
        original_clean = jd._sparse_cpu_clean
        clean_snapshots = []
        recorders = []

        def spy_clean(source):
            snapshot = original_clean(source)
            clean_snapshots.append(snapshot)
            return snapshot

        class SpyRecorder(jd._TextureDecodeStageRecorder):
            def __init__(self):
                super().__init__()
                recorders.append(self)

        captures = []
        with patch.object(jd, "_sparse_cpu_clean", side_effect=spy_clean), patch.object(
            jd, "_TextureDecodeStageRecorder", SpyRecorder
        ):
            jd.joint_decode_tex(
                _FakeTextureDecoder(),
                [_slat(0, 1), _slat(1, 2)],
                _ctx([[0, 1]], single_pass=True),
                [torch.zeros(3), torch.ones(3)],
                capture_request=jd.TextureDecodeCaptureRequest(0, captures.append),
            )

        capture = captures[0]
        self.assertIs(capture.latent, clean_snapshots[0])
        for index, guide in enumerate(capture.guide_subs, start=1):
            self.assertIs(guide, clean_snapshots[index])
        self.assertIs(capture.original_output, clean_snapshots[-1])
        self.assertIs(capture.stage_coords["64"], recorders[0].stage_coords["64"])

    def test_capture_paths_resolve_and_reject_collision_or_symlink_before_write(self):
        import reconstruct_scene

        class FakeStateDecoder(torch.nn.Module):
            def __init__(self, **kwargs):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(2, 2))

        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            config_path = root / "decoder.json"
            config_path.write_text(
                json.dumps({"models": {"decoder": {"name": "SparseUnetVaeDecoder", "args": {}}}}),
                encoding="utf-8",
            )
            pipeline = type("Pipeline", (), {"models": {"tex_slat_decoder": FakeStateDecoder()}})()
            with patch.object(reconstruct_scene, "SparseUnetVaeDecoder", FakeStateDecoder):
                resolved_cache, resolved_weights, resolved_config = reconstruct_scene._resolve_capture_paths(
                    root / "cache.pt", root / "weights.pt", config_path, 7
                )
                self.assertTrue(resolved_cache.is_absolute())
                self.assertTrue(resolved_weights.is_absolute())
                self.assertTrue(resolved_config.is_absolute())
                same = root / "same.pt"
                with self.assertRaisesRegex(ValueError, "different"):
                    reconstruct_scene._prepare_texture_decoder_capture(
                        pipeline, 7, 0, same, same, config_path
                    )
                self.assertFalse(same.exists())

                target = root / "target.pt"
                target.write_bytes(b"preserve")
                symlink = root / "weights.pt"
                symlink.symlink_to(target)
                with self.assertRaisesRegex(ValueError, "symlink"):
                    reconstruct_scene._prepare_texture_decoder_capture(
                        pipeline, 7, 0, root / "cache.pt", symlink, config_path
                    )
                self.assertEqual(target.read_bytes(), b"preserve")

    def test_capture_paths_reject_config_symlinks_collisions_and_uri_inputs(self):
        import reconstruct_scene

        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            config = root / "decoder.json"
            config.write_text("{}", encoding="utf-8")
            config_link = root / "decoder-link.json"
            config_link.symlink_to(config)

            with self.assertRaisesRegex(ValueError, "symlink"):
                reconstruct_scene._resolve_capture_paths(
                    root / "cache.pt", root / "weights.pt", config_link, 7
                )
            with self.assertRaisesRegex(ValueError, "different"):
                reconstruct_scene._resolve_capture_paths(
                    config, root / "weights.pt", config, 7
                )
            with self.assertRaisesRegex(ValueError, "different"):
                reconstruct_scene._resolve_capture_paths(
                    root / "cache.pt", config, config, 7
                )

            for uri in ("http://example.test/decoder.json", "https://example.test/decoder.json", "ftp://example.test/decoder.json", "file:///tmp/decoder.json"):
                with self.subTest(uri=uri), self.assertRaisesRegex(ValueError, "URI"):
                    reconstruct_scene._resolve_capture_paths(
                        root / "cache.pt", root / "weights.pt", uri, 7
                    )
                with self.subTest(uri=f"weights:{uri}"), self.assertRaisesRegex(ValueError, "URI"):
                    reconstruct_scene._resolve_capture_paths(
                        root / "cache.pt", uri, config, 7
                    )
                with self.subTest(uri=f"cache:{uri}"), self.assertRaisesRegex(ValueError, "URI"):
                    reconstruct_scene._resolve_capture_paths(
                        uri, root / "weights.pt", config, 7
                    )
        empty_owned = [torch.tensor([[20, 0, 0], [22, 2, 2]], dtype=torch.int32)]
        with self.assertRaisesRegex(ValueError, "owned"):
            jd.joint_decode_tex(
                _FakeTextureDecoder(), [_slat(0, 1), _slat(1, 2)], _ctx([[0, 1]], owned=empty_owned),
                [torch.tensor([0, 0, 0]), torch.tensor([3, 0, 0])],
                capture_request=jd.TextureDecodeCaptureRequest(1, lambda _: None),
            )

    def test_no_capture_does_not_pass_injector(self):
        decoder = _FakeTextureDecoder()
        jd.joint_decode_tex(
            decoder, [_slat(0, 1), _slat(1, 2)], _ctx([[0, 1]]),
            [torch.tensor([0, 0, 0]), torch.tensor([1, 0, 0])],
        )
        self.assertIsNone(decoder.calls[0][2])

    def test_pipeline_threads_capture_request(self):
        from genrecon.pipelines.full_scene_images_to_3d import FullSceneImagesTo3DPipeline

        pipeline = object.__new__(FullSceneImagesTo3DPipeline)
        pipeline.models = {"tex_slat_decoder": _FakeTextureDecoder()}
        pipeline.low_vram = False
        pipeline._device = torch.device("cpu")
        request = jd.TextureDecodeCaptureRequest(0, lambda _: None)
        with patch("genrecon.pipelines.full_scene_images_to_3d.joint_decode_tex") as decode:
            decode.return_value = sp.SparseTensor(
                feats=torch.ones((1, 6)), coords=torch.tensor([[0, 0, 0, 0]], dtype=torch.int32)
            )
            pipeline.joint_decode_tex_slats([], _ctx([[0]], single_pass=True), [], capture_request=request)
            self.assertIs(decode.call_args.kwargs["capture_request"], request)

    def test_pipeline_decode_limits_keep_defaults_and_accept_overrides(self):
        from genrecon.pipelines.full_scene_images_to_3d import FullSceneImagesTo3DPipeline

        self.assertEqual(
            FullSceneImagesTo3DPipeline._decode_group_limits("1024", None, None),
            (10, 100_000),
        )
        self.assertEqual(
            FullSceneImagesTo3DPipeline._decode_group_limits("512", None, None),
            (None, None),
        )
        self.assertEqual(
            FullSceneImagesTo3DPipeline._decode_group_limits("512", 3, 77),
            (3, 77),
        )

    def test_pipeline_run_flows_default_and_override_limits_into_both_decodes(self):
        from genrecon.pipelines.full_scene_images_to_3d import FullSceneImagesTo3DPipeline

        class _FlowModel:
            dtype = torch.float32
            resolution = 2
            in_channels = 2

        class _SceneMesh:
            vertices = torch.zeros((1, 3))
            faces = torch.zeros((1, 3), dtype=torch.int32)
            voxel_shape = torch.Size([1, 6, 2, 2, 2])
            attrs = torch.zeros((1, 6))
            coords = torch.tensor([[0, 0, 0]], dtype=torch.int32)
            voxel_size = 0.5
            origin = torch.zeros(3)

            def fill_holes(self):
                pass

        pipeline = object.__new__(FullSceneImagesTo3DPipeline)
        pipeline._device = torch.device("cpu")
        pipeline.low_vram = False
        pipeline.default_pipeline_type = "512"
        pipeline.models = {
            "sparse_structure_flow_model": _FlowModel(),
            "shape_slat_flow_model_512": _FlowModel(),
            "tex_slat_flow_model_512": _FlowModel(),
            "shape_slat_flow_model_1024": _FlowModel(),
            "tex_slat_flow_model_1024": _FlowModel(),
            "shape_slat_decoder": object(),
            "tex_slat_decoder": object(),
        }
        pipeline.shape_slat_normalization = {"mean": [0.0, 0.0], "std": [1.0, 1.0]}
        pipeline.tex_slat_normalization = {"mean": [0.0, 0.0], "std": [1.0, 1.0]}
        pipeline.pbr_attr_layout = ("base_color",)
        pipeline._require_run_components = lambda pipeline_type: None
        pipeline._encode_scene = lambda images, resolution: torch.zeros((1, 1, 1, 1))
        pipeline._prep_extrinsics_intrinsics = lambda ext, intr, dtype: (ext.unsqueeze(0), intr.unsqueeze(0))
        pipeline._build_global_dense_cond = lambda *args, **kwargs: [
            {"cond": {}, "neg_cond": {}}
        ]
        pipeline.joint_decode_sparse_structure = lambda *args: [torch.zeros((1, 1, 2, 2, 2))]
        pipeline.extract_coords_from_occ_logits = lambda *args, **kwargs: [
            torch.tensor([[0, 0, 0, 0]], dtype=torch.int32)
        ]
        shape_calls = []
        tex_calls = []
        context = _ctx([[0]], single_pass=True)
        pipeline.joint_decode_shape_slats = lambda *args, **kwargs: (
            shape_calls.append(kwargs) or (_SceneMesh(), torch.zeros((2, 3)), torch.tensor([2, 2, 2]), context, {})
        )
        pipeline.joint_decode_tex_slats = lambda *args, **kwargs: (
            tex_calls.append({"args": args, **kwargs})
            or sp.SparseTensor(torch.zeros((1, 6)), torch.tensor([[0, 0, 0, 0]], dtype=torch.int32))
        )
        pipeline.sparse_structure_sampler = object()
        pipeline.shape_slat_sampler = object()
        pipeline.tex_slat_sampler = object()
        pipeline.sparse_structure_sampler_params = {}
        pipeline.shape_slat_sampler_params = {}
        pipeline.tex_slat_sampler_params = {}

        class _Selected:
            chunk_indices = [0]
            scene_images_512 = torch.zeros((1, 3, 2, 2))
            cond2d_images_512 = [torch.zeros((3, 2, 2))]
            scene_images_1024 = scene_images_512
            cond2d_images_1024 = cond2d_images_512
            scene_extrinsics_c0 = torch.eye(4).unsqueeze(0)
            scene_intrinsics = torch.eye(3).unsqueeze(0)

        capture = jd.TextureDecodeCaptureRequest(0, lambda _: None)
        with patch("genrecon.pipelines.full_scene_images_to_3d.MeshWithVoxel", return_value=object()), patch(
            "genrecon.pipelines.full_scene_images_to_3d.MultiDiffusionOrchestrator"
        ) as orchestrator:
            orchestrator.return_value.sample.side_effect = [
                [torch.zeros((1, 1, 2, 2, 2))],
                [_slat(0, 1)],
                [_slat(0, 1)],
            ]
            pipeline.run(_Selected(), [torch.zeros(3)], pipeline_type="512", capture_request=capture)
        self.assertEqual(shape_calls[0]["max_chunks_per_group"], None)
        self.assertEqual(shape_calls[0]["max_inflated_voxels"], None)
        self.assertIs(tex_calls[0]["args"][1], context)
        self.assertIs(tex_calls[0]["capture_request"], capture)

        shape_calls.clear()
        tex_calls.clear()
        with patch("genrecon.pipelines.full_scene_images_to_3d.MeshWithVoxel", return_value=object()), patch(
            "genrecon.pipelines.full_scene_images_to_3d.MultiDiffusionOrchestrator"
        ) as orchestrator:
            orchestrator.return_value.sample.side_effect = [
                [torch.zeros((1, 1, 2, 2, 2))],
                [_slat(0, 1)],
                [_slat(0, 1)],
            ]
            pipeline.run(_Selected(), [torch.zeros(3)], pipeline_type="1024", capture_request=capture)
        self.assertEqual(shape_calls[0]["max_chunks_per_group"], 10)
        self.assertEqual(shape_calls[0]["max_inflated_voxels"], 100_000)
        self.assertIs(tex_calls[0]["args"][1], context)
        self.assertIs(tex_calls[0]["capture_request"], capture)

        shape_calls.clear()
        tex_calls.clear()
        with patch("genrecon.pipelines.full_scene_images_to_3d.MeshWithVoxel", return_value=object()), patch(
            "genrecon.pipelines.full_scene_images_to_3d.MultiDiffusionOrchestrator"
        ) as orchestrator:
            orchestrator.return_value.sample.side_effect = [
                [torch.zeros((1, 1, 2, 2, 2))],
                [_slat(0, 1)],
                [_slat(0, 1)],
            ]
            pipeline.run(
                _Selected(), [torch.zeros(3)], pipeline_type="512", capture_request=capture,
                max_decode_chunks_per_group=3, max_decode_inflated_voxels=77,
            )
        self.assertEqual(shape_calls[0]["max_chunks_per_group"], 3)
        self.assertEqual(shape_calls[0]["max_inflated_voxels"], 77)
        self.assertIs(tex_calls[0]["args"][1], context)
        self.assertIs(tex_calls[0]["capture_request"], capture)

    def test_parser_pairs_capture_arguments_and_positive_limits(self):
        import reconstruct_scene

        parser = reconstruct_scene.build_parser()
        base = ["--mode", "Sage_gt", "--path", "x", "--output_path", "y"]
        args = parser.parse_args(base + ["--capture_texture_decoder_chunk", "7", "--texture_decoder_cache_path", "c"])
        self.assertEqual(args.capture_texture_decoder_chunk, 7)
        self.assertEqual(args.max_decode_chunks_per_group, None)
        with self.assertRaises(SystemExit):
            parser.parse_args(base + ["--max_decode_chunks_per_group", "0"])
        with self.assertRaisesRegex(ValueError, "together"):
            reconstruct_scene._validate_texture_capture_args(
                argparse.Namespace(capture_texture_decoder_chunk=7, texture_decoder_cache_path=None)
            )
        self.assertEqual(reconstruct_scene._capture_target_position([4, 7, 9], 7), 1)
        with self.assertRaisesRegex(ValueError, "not present"):
            reconstruct_scene._capture_target_position([4, 9], 7)

    def test_atomic_weights_and_canonical_config_fingerprint(self):
        import reconstruct_scene

        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            target = root / "chunk_007.decoder.pt"
            state = {"weight": torch.tensor([1.0])}
            digest = reconstruct_scene._save_decoder_weights_atomic(target, state)
            self.assertEqual(digest, hashlib.sha256(target.read_bytes()).hexdigest())
            self.assertEqual(torch.load(target, weights_only=True)["weight"].tolist(), [1.0])
            config = {"models": {"decoder": {"args": {"x": 1}}}, "b": 2}
            expected = hashlib.sha256(
                json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
            ).hexdigest()
            self.assertEqual(reconstruct_scene._canonical_config_sha256(config), expected)

    def test_capture_callback_atomically_writes_cache_with_fingerprints(self):
        import reconstruct_scene
        from genrecon.observation_texture.decoder_cache import load_decoder_input

        class FakeStateDecoder(torch.nn.Module):
            def __init__(self, **kwargs):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(2, 2))

        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            config_path = root / "decoder.json"
            config = {"models": {"decoder": {"name": "SparseUnetVaeDecoder", "args": {}}}}
            config_path.write_text(json.dumps(config), encoding="utf-8")
            cache_path = root / "capture.pt"
            pipeline = type("Pipeline", (), {"models": {"tex_slat_decoder": FakeStateDecoder()}})()
            with patch.object(reconstruct_scene, "SparseUnetVaeDecoder", FakeStateDecoder):
                request, _, weights_path, config_sha, checkpoint_sha, fired = (
                    reconstruct_scene._prepare_texture_decoder_capture(
                        pipeline, 7, 0, cache_path, None, config_path
                    )
                )
                coords = torch.tensor([[0, 0, 0, 0]], dtype=torch.int32)
                capture = jd.TextureDecodeCapture(
                    target_chunk_position=0,
                    group_chunk_positions=(0,),
                    latent=sp.SparseTensor(torch.ones(1, 2), coords),
                    guide_subs=tuple(sp.SparseTensor(torch.ones(1, 1), coords) for _ in range(4)),
                    stage_coords={stage: coords.clone() for stage in ("256", "128", "64")},
                    original_output=sp.SparseTensor(torch.zeros(1, 6), coords),
                    owned_output_mask=torch.tensor([True]),
                )
                request.callback(capture)
                fired.publish()
                loaded = load_decoder_input(cache_path)
                self.assertEqual(len(fired), 1)
                self.assertTrue(weights_path.name == "chunk_007.decoder.pt")
                self.assertEqual(loaded.decoder_config_sha256, config_sha)
                self.assertEqual(loaded.decoder_checkpoint_sha256, checkpoint_sha)
                self.assertEqual(loaded.original_output.coords.tolist(), [[0, 0, 0, 0]])

    def test_failed_capture_aborts_temporary_pair_without_publishing(self):
        import reconstruct_scene

        class FakeStateDecoder(torch.nn.Module):
            def __init__(self, **kwargs):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(2, 2))

        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            config_path = root / "decoder.json"
            config_path.write_text(
                json.dumps({"models": {"decoder": {"name": "SparseUnetVaeDecoder", "args": {}}}}),
                encoding="utf-8",
            )
            cache_path = root / "capture.pt"
            pipeline = type("Pipeline", (), {"models": {"tex_slat_decoder": FakeStateDecoder()}})()
            with patch.object(reconstruct_scene, "SparseUnetVaeDecoder", FakeStateDecoder):
                request, _, weights_path, _, _, fired = reconstruct_scene._prepare_texture_decoder_capture(
                    pipeline, 7, 0, cache_path, None, config_path
                )
                self.assertFalse(weights_path.exists())
                fired.abort()
                self.assertFalse(cache_path.exists())
                self.assertFalse(weights_path.exists())
                self.assertIsNotNone(request)

    def test_joint_decode_rejects_length_and_parallel_context_mismatches(self):
        slats = [_slat(0, 1), _slat(1, 2)]
        relative = [torch.zeros(3)]
        with self.assertRaisesRegex(ValueError, "same length"):
            jd.joint_decode_tex(_FakeTextureDecoder(), slats, _ctx([[0, 1]]), relative)
        with self.assertRaisesRegex(ValueError, "same length"):
            jd.joint_decode_shape(
                object(), slats, relative,
            )

        bad_ctx = _ctx([[0], [1]])
        bad_ctx.subs_inflated.pop()
        with self.assertRaisesRegex(ValueError, "parallel"):
            jd.joint_decode_tex(
                _FakeTextureDecoder(), slats, bad_ctx, [torch.zeros(3), torch.ones(3)]
            )
        bad_ctx = _ctx([[0], [1]])
        bad_ctx.owned_aabbs.pop()
        with self.assertRaisesRegex(ValueError, "parallel"):
            jd.joint_decode_tex(
                _FakeTextureDecoder(), slats, bad_ctx, [torch.zeros(3), torch.ones(3)]
            )


if __name__ == "__main__":
    unittest.main()
