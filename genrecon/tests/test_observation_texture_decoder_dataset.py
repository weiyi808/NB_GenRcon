import json
import os
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from genrecon.datasets.observation_texture_decoder_cache import (
    ObservationTextureDecoderCacheDataset,
)
from genrecon.modules import sparse as sp
from genrecon.observation_texture.decoder_cache import (
    DecoderInputCache,
    DecoderObservationRecord,
    ObservationPyramidCache,
    SparseRecord,
    save_decoder_input,
    save_observation_pyramid,
    write_bundle_metadata,
)
from genrecon.observation_texture.cache import sha256_file
import genrecon.datasets.observation_texture_decoder_cache as dataset_module


class _MaliciousPartName(str):
    def __str__(self) -> str:
        raise AssertionError("part name __str__ must not be called")

    def __format__(self, format_spec: str) -> str:
        raise AssertionError("part name __format__ must not be called")


class ObservationTextureDecoderDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.original_backend = sp.config.CONV
        sp.config.set_conv_backend("none")

    @classmethod
    def tearDownClass(cls) -> None:
        sp.config.set_conv_backend(cls.original_backend)

    @staticmethod
    def _coords(values: list[list[int]]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int32)

    def _decoder_input(self) -> DecoderInputCache:
        coords64 = self._coords([[0, 0, 0, 0], [0, 1, 0, 0]])
        return DecoderInputCache(
            latent=SparseRecord(
                coords=self._coords([[0, 0, 0, 0], [0, 1, 0, 0]]),
                feats=torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            ),
            guide_subs=tuple(
                SparseRecord(
                    coords=self._coords([[0, index, 0, 0]]),
                    feats=torch.tensor([[float(index + 1)]]),
                )
                for index in range(4)
            ),
            stage_coords={
                "256": self._coords([[0, 0, 0, 0]]),
                "128": self._coords([[0, 0, 0, 0]]),
                "64": coords64,
            },
            original_output=SparseRecord(
                coords=coords64,
                feats=torch.tensor(
                    [
                        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                        [0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
                    ]
                ),
            ),
            owned_output_mask=torch.tensor([True, False]),
            decoder_config_sha256="c" * 64,
            decoder_checkpoint_sha256="d" * 64,
        )

    def _pyramid(self) -> ObservationPyramidCache:
        coords = self._coords([[0, 0, 0, 0], [0, 1, 0, 0]])
        return ObservationPyramidCache(
            final=DecoderObservationRecord(
                coords=coords,
                generated_rgb=torch.tensor([[0.1, 0.2, 0.3], [0.3, 0.2, 0.1]]),
                observed_rgb=torch.tensor(
                    [
                        [[0.8, 0.7, 0.6], [0.0, 0.0, 0.0]],
                        [[0.4, 0.5, 0.6], [0.0, 0.0, 0.0]],
                    ]
                ),
                reliability=torch.tensor(
                    [
                        [[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]],
                        [[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]],
                    ]
                ),
                observation_mask=torch.tensor([[True, False], [True, False]]),
                target_rgb=torch.tensor([[0.9, 0.8, 0.7], [0.7, 0.8, 0.9]]),
                target_mask=torch.tensor([True, True]),
                edges=torch.tensor([[0, 1]], dtype=torch.int64),
                camera_ids=torch.tensor([26, 31], dtype=torch.int32),
            ),
            stage_coords={
                "256": self._coords([[0, 0, 0, 0]]),
                "128": self._coords([[0, 0, 0, 0]]),
                "64": coords,
            },
            parent_indices={
                "64_to_128": torch.tensor([0, 0], dtype=torch.int64),
                "128_to_256": torch.tensor([0], dtype=torch.int64),
            },
        )

    def _write_bundle(self, root: Path, name: str = "chunk_007") -> Path:
        root.mkdir(parents=True, exist_ok=True)
        checkpoint_path = root / "texture_decoder.pt"
        config_path = root / "texture_decoder.json"
        checkpoint_path.write_bytes(b"verified decoder checkpoint")
        config_path.write_bytes(b'{"model": "verified"}\n')
        decoder_input = self._decoder_input()
        decoder_input.decoder_checkpoint_sha256 = sha256_file(checkpoint_path)
        decoder_input.decoder_config_sha256 = sha256_file(config_path)
        save_decoder_input(root / f"{name}.decoder_input.pt", decoder_input)
        save_observation_pyramid(
            root / f"{name}.observation_pyramid.pt", self._pyramid()
        )
        write_bundle_metadata(
            root,
            name,
            source_digests={"scene": "a" * 64},
            extra={
                "decoder_checkpoint_path": str(checkpoint_path.resolve()),
                "decoder_checkpoint_sha256": sha256_file(checkpoint_path),
                "decoder_config_path": str(config_path.resolve()),
                "decoder_config_sha256": sha256_file(config_path),
            },
        )
        return root / f"{name}.metadata.json"

    def test_empty_directory_and_metadata_discovery_are_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "metadata"):
                ObservationTextureDecoderCacheDataset(root)
            self._write_bundle(root, "chunk_008")
            self._write_bundle(root, "chunk_002")
            dataset = ObservationTextureDecoderCacheDataset(root)
            self.assertEqual(len(dataset), 2)
            self.assertEqual([path.name for path in dataset.metadata_paths], [
                "chunk_002.metadata.json",
                "chunk_008.metadata.json",
            ])
            self.assertEqual(dataset._part_names, ("chunk_002", "chunk_008"))

    def test_part_names_selects_one_bundle_and_preserves_caller_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_bundle(root, "chunk_008")
            self._write_bundle(root, "chunk_002")
            self._write_bundle(root, "chunk_007")

            selected = ObservationTextureDecoderCacheDataset(
                root, part_names=["chunk_008"]
            )
            self.assertEqual(len(selected), 1)
            self.assertEqual(selected._part_names, ("chunk_008",))
            self.assertEqual(
                [path.name for path in selected.metadata_paths],
                ["chunk_008.metadata.json"],
            )
            self.assertEqual(selected[0]["sample_id"], "chunk_008")

            ordered = ObservationTextureDecoderCacheDataset(
                root, part_names=["chunk_008", "chunk_007"]
            )
            self.assertEqual(ordered._part_names, ("chunk_008", "chunk_007"))
            self.assertEqual(
                [ordered[index]["sample_id"] for index in range(len(ordered))],
                ["chunk_008", "chunk_007"],
            )

    def test_part_names_must_be_nonempty_unique_canonical_string_sequence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = (
                ("chunk_007", TypeError, "sequence"),
                (b"chunk_007", TypeError, "sequence"),
                ([], ValueError, "non-empty"),
                (["chunk_7"], ValueError, "canonical"),
                (["chunk_007", 7], TypeError, "strings"),
                (["chunk_007", "chunk_007"], ValueError, "unique"),
            )
            for value, error_type, message in cases:
                with self.subTest(value=value):
                    with self.assertRaisesRegex(error_type, message):
                        ObservationTextureDecoderCacheDataset(
                            root, part_names=value
                        )

    def test_part_names_reject_string_subclasses_before_path_access(self) -> None:
        malicious_name = _MaliciousPartName("chunk_007")
        with tempfile.TemporaryDirectory() as directory:
            missing_root = Path(directory) / "does-not-exist"
            with self.assertRaisesRegex(TypeError, "strings"):
                ObservationTextureDecoderCacheDataset(
                    missing_root, part_names=[malicious_name]
                )

    def test_part_names_reports_all_missing_requested_parts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_bundle(root, "chunk_007")
            with self.assertRaisesRegex(ValueError, "chunk_008.*chunk_999"):
                ObservationTextureDecoderCacheDataset(
                    root, part_names=["chunk_007", "chunk_008", "chunk_999"]
                )

    def test_unselected_malformed_metadata_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_bundle(root, "chunk_007")
            (root / "chunk_008.metadata.json").write_text("{", encoding="utf-8")

            dataset = ObservationTextureDecoderCacheDataset(
                root, part_names=["chunk_007"]
            )
            self.assertEqual(dataset._part_names, ("chunk_007",))

    def test_selected_malformed_metadata_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_bundle(root, "chunk_007")
            (root / "chunk_007.metadata.json").write_text("{", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "JSON"):
                ObservationTextureDecoderCacheDataset(
                    root, part_names=["chunk_007"]
                )

    def test_selected_metadata_filename_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_bundle(root, "chunk_007")
            metadata_path = root / "chunk_007.metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["part_name"] = "chunk_008"
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "part_name mismatch"):
                ObservationTextureDecoderCacheDataset(
                    root, part_names=["chunk_007"]
                )

    def test_item_reconstructs_complete_sparse_bundle_and_plain_topology_tensors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_bundle(root)
            item = ObservationTextureDecoderCacheDataset(root)[0]
            self.assertEqual(item["sample_id"], "chunk_007")
            self.assertIsInstance(item["latent"], sp.SparseTensor)
            self.assertEqual(item["latent"].coords.shape[1], 4)
            self.assertEqual(len(item["guide_subs"]), 4)
            self.assertIsInstance(item["original_output"], sp.SparseTensor)
            self.assertEqual(set(item["stage_coords"]), {"256", "128", "64"})
            self.assertEqual(set(item["parent_indices"]), {"64_to_128", "128_to_256"})
            self.assertIsInstance(item["owned_output_mask"], torch.Tensor)
            self.assertIsInstance(item["edges"], torch.Tensor)
            self.assertTrue(torch.equal(item["stage_coords"]["64"], item["original_output"].coords))
            self.assertEqual(
                item["decoder_checkpoint_path"], str((root / "texture_decoder.pt").resolve())
            )
            self.assertEqual(
                item["decoder_checkpoint_sha256"], sha256_file(root / "texture_decoder.pt")
            )

    def test_each_item_has_independent_tensor_storage_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_bundle(root)
            dataset = ObservationTextureDecoderCacheDataset(root)
            first = dataset[0]
            first["latent"].feats[0, 0] = 999.0
            first["target_rgb"][0, 0] = 999.0
            first["metadata"]["source_digests"]["scene"] = "e" * 64
            second = dataset[0]
            self.assertNotEqual(float(second["latent"].feats[0, 0]), 999.0)
            self.assertNotEqual(float(second["target_rgb"][0, 0]), 999.0)
            self.assertEqual(second["metadata"]["source_digests"]["scene"], "a" * 64)
            self.assertNotEqual(
                first["latent"].feats.untyped_storage()._cdata,
                second["latent"].feats.untyped_storage()._cdata,
            )

    def test_digest_mutation_is_rejected_on_item_load(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_bundle(root)
            dataset = ObservationTextureDecoderCacheDataset(root)
            with (root / "chunk_007.observation_pyramid.pt").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "digest"):
                _ = dataset[0]

    def test_internal_decoder_fingerprint_must_match_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_bundle(root)
            decoder_path = root / "chunk_007.decoder_input.pt"
            decoder_input = self._decoder_input()
            decoder_input.decoder_checkpoint_sha256 = sha256_file(root / "texture_decoder.pt")
            decoder_input.decoder_config_sha256 = "0" * 64
            save_decoder_input(decoder_path, decoder_input)
            metadata_path = root / "chunk_007.metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["decoder_input_sha256"] = sha256_file(decoder_path)
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "fingerprint|config"):
                ObservationTextureDecoderCacheDataset(root)[0]

    def test_external_checkpoint_manifest_rejects_init_and_runtime_changes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_bundle(root)
            checkpoint_path = root / "texture_decoder.pt"
            checkpoint_path.write_bytes(b"changed before init")
            with self.assertRaisesRegex(ValueError, "checkpoint|digest"):
                ObservationTextureDecoderCacheDataset(root)

            self._write_bundle(root)
            dataset = ObservationTextureDecoderCacheDataset(root)
            checkpoint_path.write_bytes(b"changed after init")
            with self.assertRaisesRegex(ValueError, "checkpoint|digest|changed"):
                _ = dataset[0]

            self._write_bundle(root)
            dataset = ObservationTextureDecoderCacheDataset(root)
            config_path = root / "texture_decoder.json"
            config_path.write_bytes(b'{"model": "changed"}\n')
            with self.assertRaisesRegex(ValueError, "config|digest|changed"):
                _ = dataset[0]

    def test_external_checkpoint_path_replacement_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_bundle(root)
            dataset = ObservationTextureDecoderCacheDataset(root)
            replacement = root / "replacement.pt"
            replacement.write_bytes(b"replacement")
            checkpoint_path = root / "texture_decoder.pt"
            checkpoint_path.unlink()
            checkpoint_path.symlink_to(replacement)
            with self.assertRaisesRegex(ValueError, "symlink|checkpoint"):
                _ = dataset[0]

    def test_metadata_manifest_rejects_changed_metadata_after_init(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_bundle(root)
            dataset = ObservationTextureDecoderCacheDataset(root)
            metadata_path = root / "chunk_007.metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["source_digests"]["scene"] = "b" * 64
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "metadata|changed"):
                _ = dataset[0]

    def test_loader_metadata_must_equal_the_complete_manifest_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_bundle(root)
            dataset = ObservationTextureDecoderCacheDataset(root)
            original_loader = dataset_module.load_decoder_observation_bundle

            def transient_metadata(root_path, part_name):
                decoder_input, pyramid, metadata = original_loader(root_path, part_name)
                metadata = json.loads(json.dumps(metadata))
                metadata["source_digests"]["scene"] = "b" * 64
                return decoder_input, pyramid, metadata

            with patch.object(
                dataset_module,
                "load_decoder_observation_bundle",
                side_effect=transient_metadata,
            ):
                with self.assertRaisesRegex(ValueError, "metadata|manifest"):
                    _ = dataset[0]

    def test_getitem_does_not_rehash_external_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_bundle(root)
            with patch.object(
                dataset_module,
                "sha256_file",
                wraps=dataset_module.sha256_file,
            ) as digest:
                dataset = ObservationTextureDecoderCacheDataset(root)
                init_calls = digest.call_count
                _ = dataset[0]
                runtime_paths = [call.args[0] for call in digest.call_args_list[init_calls:]]
            self.assertTrue(runtime_paths)
            self.assertTrue(
                all(path.name == "chunk_007.metadata.json" for path in runtime_paths)
            )

    def test_external_manifest_records_resolved_path_and_stat_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_bundle(root)
            dataset = ObservationTextureDecoderCacheDataset(root)
            entries = dataset._manifest[0].external
            self.assertEqual(len(entries), 2)
            for entry in entries:
                path = Path(entry.resolved_path)
                stat_result = path.stat()
                self.assertEqual(entry.resolved_path, str(path.resolve()))
                self.assertEqual(
                    entry.identity,
                    (
                        stat_result.st_dev,
                        stat_result.st_ino,
                        stat_result.st_mode,
                        stat_result.st_size,
                        stat_result.st_mtime_ns,
                        stat_result.st_ctime_ns,
                    ),
                )

    def test_fdopen_failure_closes_descriptor(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_bundle(root)
            with patch.object(dataset_module.os, "open", return_value=123), patch.object(
                dataset_module.os, "fdopen", side_effect=OSError("fdopen failed")
            ), patch.object(dataset_module.os, "close") as close:
                with self.assertRaisesRegex(ValueError, "fdopen|opened|hash"):
                    dataset_module._stable_file_digest(
                        root / "texture_decoder.pt", "checkpoint"
                    )
            close.assert_called_once_with(123)

    def test_manifest_dataset_is_pickleable_for_dataloader_workers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_bundle(root)
            dataset = ObservationTextureDecoderCacheDataset(root)
            restored = pickle.loads(pickle.dumps(dataset))
            self.assertEqual(len(restored), 1)
            self.assertEqual(restored[0]["sample_id"], "chunk_007")

    def test_cross_file_topology_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_bundle(root)
            pyramid = self._pyramid()
            pyramid.stage_coords["128"][0, 1] = 9
            save_observation_pyramid(root / "chunk_007.observation_pyramid.pt", pyramid)
            metadata = json.loads((root / "chunk_007.metadata.json").read_text())
            metadata["observation_pyramid_sha256"] = sha256_file(
                root / "chunk_007.observation_pyramid.pt"
            )
            (root / "chunk_007.metadata.json").write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "stage coordinates"):
                ObservationTextureDecoderCacheDataset(root)[0]

    def test_invalid_json_schema_traversal_symlink_and_nonregular_artifacts_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = root / "chunk_007.metadata.json"
            metadata.write_text("{", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "JSON"):
                ObservationTextureDecoderCacheDataset(root)

            self._write_bundle(root)
            payload = json.loads(metadata.read_text(encoding="utf-8"))
            payload["decoder_input_file"] = "../decoder.pt"
            metadata.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "basename|path"):
                ObservationTextureDecoderCacheDataset(root)

            self._write_bundle(root)
            outside = root.parent / "outside-decoder.pt"
            outside.write_bytes((root / "chunk_007.decoder_input.pt").read_bytes())
            artifact = root / "chunk_007.decoder_input.pt"
            artifact.unlink()
            artifact.symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "symlink"):
                ObservationTextureDecoderCacheDataset(root)

    def test_collate_only_accepts_one_complete_scene_and_dataset_has_no_max_points(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._write_bundle(root)
            dataset = ObservationTextureDecoderCacheDataset(root)
            sample = dataset[0]
            self.assertFalse(hasattr(dataset, "max_points"))
            with self.assertRaisesRegex(TypeError, "max_points"):
                ObservationTextureDecoderCacheDataset(root, max_points=1)
            self.assertIs(ObservationTextureDecoderCacheDataset.collate_fn([sample]), sample)
            with self.assertRaisesRegex(ValueError, "micro-batch 1"):
                ObservationTextureDecoderCacheDataset.collate_fn([sample, sample])


if __name__ == "__main__":
    unittest.main()
