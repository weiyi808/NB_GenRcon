import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from genrecon.observation_texture.cache import ObservationTextureSample, save_observation_texture_sample
from genrecon.observation_texture.decoder_cache import (
    DecoderInputCache,
    SparseRecord,
    load_decoder_observation_bundle,
    save_decoder_input,
)


class ObservationTextureDecoderCacheCliTests(unittest.TestCase):
    def setUp(self) -> None:
        from nb_code import build_observation_texture_decoder_cache as builder

        self.builder = builder

    @staticmethod
    def _input() -> DecoderInputCache:
        output_coords = torch.tensor(
            [[0, 4, 0, 0], [0, 0, 0, 0], [0, 2, 0, 0]], dtype=torch.int32
        )
        stage_coords = {
            "64": output_coords.clone(),
            "128": torch.tensor(
                [[0, 2, 0, 0], [0, 0, 0, 0], [0, 1, 0, 0]], dtype=torch.int32
            ),
            "256": torch.tensor(
                [[0, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.int32
            ),
        }
        record = SparseRecord(
            coords=output_coords,
            feats=torch.tensor(
                [[0.4, 0.5, 0.6, 0.1, 0.2, 0.3], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [0.7, 0.8, 0.9, 0.2, 0.3, 0.4]],
                dtype=torch.float32,
            ),
        )
        return DecoderInputCache(
            latent=SparseRecord(output_coords[:1].clone(), torch.ones((1, 2))),
            guide_subs=tuple(
                SparseRecord(output_coords[:1].clone(), torch.ones((1, 1)))
                for _ in range(4)
            ),
            stage_coords=stage_coords,
            original_output=record,
            owned_output_mask=torch.tensor([True, False, True]),
            decoder_config_sha256="a" * 64,
            decoder_checkpoint_sha256="b" * 64,
        )

    @staticmethod
    def _sample(coords: torch.Tensor | None = None) -> ObservationTextureSample:
        coords = coords if coords is not None else torch.tensor(
            [[0, 0, 0], [4, 0, 0]], dtype=torch.int32
        )
        return ObservationTextureSample(
            coords=coords,
            generated_rgb=torch.full((coords.shape[0], 3), 0.9),
            observed_rgb=torch.tensor(
                [[[0.1, 0.2, 0.3]], [[0.4, 0.5, 0.6]]], dtype=torch.float32
            )[: coords.shape[0]],
            reliability=torch.ones((coords.shape[0], 1, 4)),
            observation_mask=torch.ones((coords.shape[0], 1), dtype=torch.bool),
            target_rgb=torch.tensor(
                [[0.2, 0.3, 0.4], [0.5, 0.6, 0.7]], dtype=torch.float32
            )[: coords.shape[0]],
            target_mask=torch.ones(coords.shape[0], dtype=torch.bool),
            edges=torch.tensor([[0, 1]], dtype=torch.int64),
            camera_ids=torch.tensor([26], dtype=torch.int32),
        )

    def _disk_args(self, root: Path, output_dir: Path | None = None) -> argparse.Namespace:
        decoder_path = root / "decoder.pt"
        observation_path = root / "observation.pt"
        scene_dir = root / "scene"
        scene_dir.mkdir(exist_ok=True)
        tex_path = root / "tex.pt"
        config_path = root / "decoder.json"
        save_decoder_input(decoder_path, self._input())
        save_observation_texture_sample(observation_path, self._sample())
        tex_path.write_bytes(b"tex")
        config_path.write_text("{}", encoding="utf-8")
        return argparse.Namespace(
            decoder_input=str(decoder_path), observation_cache=str(observation_path),
            output_dir=str(output_dir or (root / "out")), part_name="chunk_007",
            scene_dir=str(scene_dir), tex_checkpoint=str(tex_path), decoder_config=str(config_path),
        )

    def test_parser_requires_six_inputs_and_exposes_decoder_config(self) -> None:
        parser = self.builder.build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args([])
        parsed = parser.parse_args(
            [
                "--decoder-input", "decoder.pt",
                "--observation-cache", "observation.pt",
                "--output-dir", "out",
                "--part-name", "chunk_007",
                "--scene-dir", "scene",
                "--tex-checkpoint", "tex.pt",
            ]
        )
        self.assertEqual(parsed.part_name, "chunk_007")
        self.assertIn("decoder-config", self.builder.build_parser().format_help())

    def test_builder_reorders_observations_and_zero_fills_context(self) -> None:
        result = self.builder.build_bundle(self._input(), self._sample())
        self.assertTrue(
            torch.equal(result.final.coords[:, 1:], self._input().original_output.coords[:, 1:])
        )
        self.assertTrue(torch.equal(result.final.generated_rgb, self._input().original_output.feats[:, :3]))
        torch.testing.assert_close(
            result.final.observed_rgb[:, 0],
            torch.tensor([[0.4, 0.5, 0.6], [0.1, 0.2, 0.3], [0.0, 0.0, 0.0]]),
        )
        self.assertEqual(result.final.observation_mask[:, 0].tolist(), [True, True, False])
        self.assertEqual(result.final.target_mask.tolist(), [True, True, False])
        self.assertEqual(result.final.edges.tolist(), [[0, 1]])

    def test_builder_rejects_duplicate_and_extra_coordinates(self) -> None:
        duplicate = self._sample(torch.tensor([[0, 0, 0], [0, 0, 0]], dtype=torch.int32))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.builder.build_bundle(self._input(), duplicate)
        extra = self._sample(torch.tensor([[0, 0, 0], [4, 0, 0], [99, 0, 0]], dtype=torch.int32))
        extra.observed_rgb = torch.cat((extra.observed_rgb, torch.zeros((1, 1, 3))), dim=0)
        extra.reliability = torch.cat((extra.reliability, torch.zeros((1, 1, 4))), dim=0)
        extra.observation_mask = torch.cat((extra.observation_mask, torch.zeros((1, 1), dtype=torch.bool)), dim=0)
        extra.target_rgb = torch.cat((extra.target_rgb, torch.zeros((1, 3))), dim=0)
        extra.target_mask = torch.cat((extra.target_mask, torch.zeros(1, dtype=torch.bool)))
        with self.assertRaisesRegex(ValueError, "decoder output"):
            self.builder.build_bundle(self._input(), extra)

    def test_parent_indices_are_deterministic(self) -> None:
        first = self.builder.build_bundle(self._input(), self._sample())
        second = self.builder.build_bundle(self._input(), self._sample())
        for key in ("64_to_128", "128_to_256"):
            self.assertTrue(torch.equal(first.parent_indices[key], second.parent_indices[key]))

    def test_target_directory_is_rejected_before_old_bundle_changes(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            output_dir = root_path / "out"
            output_dir.mkdir()
            target_dir = output_dir / "chunk_007.observation_pyramid.pt"
            target_dir.mkdir()
            metadata = output_dir / "chunk_007.metadata.json"
            old_metadata = b"old metadata"
            metadata.write_bytes(old_metadata)
            args = self._disk_args(root_path, output_dir)
            with self.assertRaisesRegex(ValueError, "regular file"):
                self.builder.build_cache(args)
            self.assertTrue(target_dir.is_dir())
            self.assertEqual(metadata.read_bytes(), old_metadata)

    def test_output_dir_and_existing_ancestor_symlinks_are_rejected_before_resolve(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            args = self._disk_args(root_path)
            real = root_path / "real"
            real.mkdir()
            direct_link = root_path / "direct-link"
            direct_link.symlink_to(real, target_is_directory=True)
            args.output_dir = str(direct_link)
            with self.assertRaisesRegex(ValueError, "symlink"):
                self.builder.build_cache(args)

            ancestor = root_path / "ancestor"
            ancestor.mkdir()
            ancestor_link = root_path / "ancestor-link"
            ancestor_link.symlink_to(ancestor, target_is_directory=True)
            args.output_dir = str(ancestor_link / "out")
            with self.assertRaisesRegex(ValueError, "symlink"):
                self.builder.build_cache(args)

    def test_scene_snapshot_detects_new_file_and_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            args = self._disk_args(root_path)
            scene_dir = Path(args.scene_dir)
            snapshot = self.builder._snapshot_sources(args)
            (scene_dir / "new.bin").write_bytes(b"new")
            with self.assertRaisesRegex(RuntimeError, "changed"):
                self.builder._verify_sources(args, snapshot)

            snapshot = self.builder._snapshot_sources(args)
            link = scene_dir / "new-link"
            link.symlink_to(scene_dir / "new.bin")
            with self.assertRaisesRegex(RuntimeError, "changed"):
                self.builder._verify_sources(args, snapshot)

    def test_decoder_copy_failure_cleans_staging_and_preserves_old_targets(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            output_dir = root_path / "out"
            output_dir.mkdir()
            pyramid_path = output_dir / "chunk_007.observation_pyramid.pt"
            metadata_path = output_dir / "chunk_007.metadata.json"
            old_pyramid = b"old pyramid"
            old_metadata = b"old metadata"
            pyramid_path.write_bytes(old_pyramid)
            metadata_path.write_bytes(old_metadata)
            args = self._disk_args(root_path, output_dir)
            with patch.object(self.builder.shutil, "copyfile", side_effect=OSError("copy failed")):
                with self.assertRaisesRegex(OSError, "copy failed"):
                    self.builder.build_cache(args)
            self.assertEqual(pyramid_path.read_bytes(), old_pyramid)
            self.assertEqual(metadata_path.read_bytes(), old_metadata)
            self.assertEqual(
                sorted(output_dir.iterdir()), sorted((pyramid_path, metadata_path))
            )

    def test_source_row_map_is_tensor_only_and_handles_negative_large_coordinates(self) -> None:
        values = torch.arange(-5000, 5000, dtype=torch.int32)
        decoder = torch.zeros((values.numel(), 4), dtype=torch.int32)
        decoder[:, 1] = values
        observation = decoder[torch.arange(values.numel() - 1, -1, -1), 1:].contiguous()
        expected = torch.arange(values.numel() - 1, -1, -1, dtype=torch.int64)
        with patch.object(torch.Tensor, "tolist", side_effect=AssertionError("tolist is forbidden")):
            first = self.builder._source_row_map(decoder, observation)
            second = self.builder._source_row_map(decoder, observation)
        self.assertTrue(torch.equal(first, expected))
        self.assertTrue(torch.equal(first, second))

    def test_source_mutation_aborts_before_metadata_publication(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            decoder_path = root_path / "decoder.pt"
            observation_path = root_path / "observation.pt"
            scene_dir = root_path / "scene"
            scene_dir.mkdir()
            tex_path = root_path / "tex.pt"
            config_path = root_path / "decoder.json"
            save_decoder_input(decoder_path, self._input())
            save_observation_texture_sample(observation_path, self._sample())
            tex_path.write_bytes(b"tex")
            config_path.write_text("{}", encoding="utf-8")
            scene_file = scene_dir / "source.bin"
            scene_file.write_bytes(b"before")
            args = argparse.Namespace(
                decoder_input=str(decoder_path), observation_cache=str(observation_path),
                output_dir=str(root_path / "out"), part_name="chunk_007", scene_dir=str(scene_dir),
                tex_checkpoint=str(tex_path), decoder_config=str(config_path),
            )
            snapshot = self.builder._snapshot_sources(args)
            scene_file.write_bytes(b"after")
            with self.assertRaisesRegex(RuntimeError, "changed"):
                self.builder._verify_sources(args, snapshot)
            self.assertFalse((root_path / "out" / "chunk_007.metadata.json").exists())

    def test_atomic_publication_does_not_leave_trusted_pair_on_failure(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            decoder_path = root_path / "decoder.pt"
            observation_path = root_path / "observation.pt"
            scene_dir = root_path / "scene"
            scene_dir.mkdir()
            tex_path = root_path / "tex.pt"
            config_path = root_path / "decoder.json"
            save_decoder_input(decoder_path, self._input())
            save_observation_texture_sample(observation_path, self._sample())
            tex_path.write_bytes(b"tex")
            config_path.write_text("{}", encoding="utf-8")
            args = argparse.Namespace(
                decoder_input=str(decoder_path), observation_cache=str(observation_path),
                output_dir=str(root_path / "out"), part_name="chunk_007", scene_dir=str(scene_dir),
                tex_checkpoint=str(tex_path), decoder_config=str(config_path),
            )
            real_replace = self.builder.os.replace
            calls = []

            def fail_on_metadata(source, destination):
                calls.append(Path(destination).name)
                if str(destination).endswith("metadata.json"):
                    raise OSError("injected publish failure")
                return real_replace(source, destination)

            with patch.object(self.builder.os, "replace", side_effect=fail_on_metadata):
                with self.assertRaises(OSError):
                    self.builder.build_cache(args)
            self.assertFalse((root_path / "out" / "chunk_007.metadata.json").exists())
            self.assertFalse((root_path / "out" / "chunk_007.observation_pyramid.pt").exists())
            self.assertTrue(calls)

    def test_successful_publication_contains_verified_bundle_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            decoder_path = root_path / "decoder.pt"
            observation_path = root_path / "observation.pt"
            scene_dir = root_path / "scene"
            scene_dir.mkdir()
            tex_path = root_path / "tex.pt"
            config_path = root_path / "decoder.json"
            save_decoder_input(decoder_path, self._input())
            save_observation_texture_sample(observation_path, self._sample())
            tex_path.write_bytes(b"tex")
            config_path.write_text("{}", encoding="utf-8")
            output_dir = root_path / "out"
            args = argparse.Namespace(
                decoder_input=str(decoder_path), observation_cache=str(observation_path),
                output_dir=str(output_dir), part_name="chunk_007", scene_dir=str(scene_dir),
                tex_checkpoint=str(tex_path), decoder_config=str(config_path),
            )
            result_path = self.builder.build_cache(args)
            self.assertEqual(result_path, output_dir / "chunk_007.observation_pyramid.pt")
            decoder_bundle, pyramid, metadata = load_decoder_observation_bundle(output_dir, "chunk_007")
            self.assertTrue((output_dir / "chunk_007.decoder_input.pt").is_file())
            self.assertEqual(metadata["camera_ids"], [26])
            self.assertEqual(metadata["stage_counts"], {"256": 2, "128": 3, "64": 3})
            self.assertEqual(metadata["ownership_counts"]["owned_output"], 2)
            self.assertEqual(metadata["decoder_input_sha256"], self.builder.sha256_file(output_dir / "chunk_007.decoder_input.pt"))
            self.assertTrue(decoder_path.is_file())
            self.assertEqual(decoder_bundle.original_output.coords.tolist(), self._input().original_output.coords.tolist())
            self.assertEqual(pyramid.final.coords.tolist(), self._input().original_output.coords.tolist())

    def test_cli_help_is_available(self) -> None:
        parser = self.builder.build_parser()
        help_text = parser.format_help()
        for option in (
            "--decoder-input", "--observation-cache", "--output-dir", "--part-name",
            "--scene-dir", "--tex-checkpoint", "--decoder-config",
        ):
            self.assertIn(option, help_text)


if __name__ == "__main__":
    unittest.main()
