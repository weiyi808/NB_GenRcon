import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import genrecon.observation_texture.decoder_cache as cache_module
from genrecon.observation_texture.decoder_cache import (
    STAGES,
    DecoderInputCache,
    DecoderObservationRecord,
    ObservationPyramidCache,
    SparseRecord,
    load_decoder_observation_bundle,
    load_decoder_input,
    load_observation_pyramid,
    save_decoder_input,
    save_observation_pyramid,
    write_bundle_metadata,
)


def i32(values: list[list[int]]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32)


class DecoderObservationCacheTests(unittest.TestCase):
    def make_decoder_input(self) -> DecoderInputCache:
        return DecoderInputCache(
            latent=SparseRecord(
                coords=i32([[0, 2, 0, 0], [0, 0, 0, 0]]),
                feats=torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32),
            ),
            guide_subs=tuple(
                SparseRecord(
                    coords=i32([[0, index, 1, 0]]),
                    feats=torch.tensor([[float(index)]], dtype=torch.float32),
                )
                for index in range(4)
            ),
            stage_coords={
                "256": i32([[0, 9, 0, 0], [0, 8, 0, 0]]),
                "128": i32([[0, 5, 0, 0], [0, 4, 0, 0]]),
                "64": i32([[0, 1, 0, 0], [0, 0, 0, 0]]),
            },
            original_output=SparseRecord(
                coords=i32([[0, 1, 0, 0], [0, 0, 0, 0]]),
                feats=torch.tensor(
                    [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [0.6, 0.5, 0.4, 0.3, 0.2, 0.1]],
                    dtype=torch.float32,
                ),
            ),
            owned_output_mask=torch.tensor([True, False]),
            decoder_config_sha256="a" * 64,
            decoder_checkpoint_sha256="b" * 64,
        )

    def make_observation(self) -> DecoderObservationRecord:
        return DecoderObservationRecord(
            coords=i32([[0, 1, 0, 0], [0, 0, 0, 0]]),
            generated_rgb=torch.full((2, 3), 0.25),
            observed_rgb=torch.tensor(
                [
                    [[0.75, 0.75, 0.75], [0.50, 0.50, 0.50]],
                    [[0.75, 0.75, 0.75], [0.00, 0.00, 0.00]],
                ],
                dtype=torch.float32,
            ),
            reliability=torch.tensor(
                [
                    [[1.0] * 4, [1.0] * 4],
                    [[1.0] * 4, [0.0] * 4],
                ],
                dtype=torch.float32,
            ),
            observation_mask=torch.tensor([[True, True], [True, False]]),
            target_rgb=torch.full((2, 3), 0.5),
            target_mask=torch.tensor([True, True]),
            edges=torch.tensor([[0, 1]], dtype=torch.int64),
            camera_ids=torch.tensor([3, 7], dtype=torch.int32),
        )

    def make_pyramid(self) -> ObservationPyramidCache:
        return ObservationPyramidCache(
            final=self.make_observation(),
            stage_coords={
                "256": i32([[0, 9, 0, 0], [0, 8, 0, 0]]),
                "128": i32([[0, 5, 0, 0], [0, 4, 0, 0]]),
                "64": i32([[0, 1, 0, 0], [0, 0, 0, 0]]),
            },
            parent_indices={
                "64_to_128": torch.tensor([1, 0], dtype=torch.int64),
                "128_to_256": torch.tensor([1, 0], dtype=torch.int64),
            },
        )

    def test_valid_records_round_trip_and_preserve_decoder_order(self) -> None:
        decoder_input = self.make_decoder_input()
        pyramid = self.make_pyramid()
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            save_decoder_input(root_path / "chunk_007.decoder_input.pt", decoder_input)
            save_observation_pyramid(
                root_path / "chunk_007.observation_pyramid.pt", pyramid
            )
            write_bundle_metadata(root_path, "chunk_007", source_digests={"scene": "c" * 64})
            loaded_input, loaded_pyramid, metadata = load_decoder_observation_bundle(
                root_path, "chunk_007"
            )

        self.assertEqual(metadata["source_digests"], {"scene": "c" * 64})
        self.assertTrue(torch.equal(loaded_input.latent.coords, decoder_input.latent.coords))
        self.assertTrue(torch.equal(loaded_input.stage_coords["64"], decoder_input.stage_coords["64"]))
        self.assertTrue(torch.equal(loaded_pyramid.final.coords, pyramid.final.coords))
        self.assertTrue(torch.equal(loaded_pyramid.parent_indices["64_to_128"], torch.tensor([1, 0])))
        self.assertEqual(loaded_input.latent.coords.tolist(), [[0, 2, 0, 0], [0, 0, 0, 0]])

        for field in ("coords", "feats"):
            self.assertTrue(torch.equal(getattr(loaded_input.latent, field), getattr(decoder_input.latent, field)))
        for expected, actual in zip(decoder_input.guide_subs, loaded_input.guide_subs):
            self.assertTrue(torch.equal(actual.coords, expected.coords))
            self.assertTrue(torch.equal(actual.feats, expected.feats))
        for stage in STAGES:
            self.assertTrue(torch.equal(loaded_input.stage_coords[stage], decoder_input.stage_coords[stage]))
        self.assertTrue(torch.equal(loaded_input.original_output.coords, decoder_input.original_output.coords))
        self.assertTrue(torch.equal(loaded_input.original_output.feats, decoder_input.original_output.feats))
        self.assertTrue(torch.equal(loaded_input.owned_output_mask, decoder_input.owned_output_mask))
        self.assertEqual(loaded_input.decoder_config_sha256, decoder_input.decoder_config_sha256)
        self.assertEqual(loaded_input.decoder_checkpoint_sha256, decoder_input.decoder_checkpoint_sha256)

        for field in (
            "coords",
            "generated_rgb",
            "observed_rgb",
            "reliability",
            "observation_mask",
            "target_rgb",
            "target_mask",
            "edges",
            "camera_ids",
        ):
            self.assertTrue(torch.equal(getattr(loaded_pyramid.final, field), getattr(pyramid.final, field)))
        for stage in STAGES:
            self.assertTrue(torch.equal(loaded_pyramid.stage_coords[stage], pyramid.stage_coords[stage]))
        for name in ("64_to_128", "128_to_256"):
            self.assertTrue(torch.equal(loaded_pyramid.parent_indices[name], pyramid.parent_indices[name]))

    def test_validate_returns_self(self) -> None:
        decoder_input = self.make_decoder_input()
        pyramid = self.make_pyramid()
        self.assertIs(decoder_input.validate(), decoder_input)
        self.assertIs(decoder_input.latent.validate(), decoder_input.latent)
        self.assertIs(pyramid.validate(), pyramid)
        self.assertIs(pyramid.final.validate(), pyramid.final)

    def test_decoder_input_rejects_zero_owned_points(self) -> None:
        cache = self.make_decoder_input()
        cache.owned_output_mask.zero_()
        with self.assertRaisesRegex(ValueError, "owned_output_mask"):
            cache.validate()

    def test_rejects_duplicate_sparse_coordinates(self) -> None:
        cache = self.make_decoder_input()
        cache.latent.coords[1] = cache.latent.coords[0]
        with self.assertRaisesRegex(ValueError, "unique"):
            cache.validate()

    def test_rejects_nonzero_sparse_batch_coordinates(self) -> None:
        cache = self.make_decoder_input()
        cache.latent.coords[0, 0] = 1
        with self.assertRaisesRegex(ValueError, "batch"):
            cache.validate()

        pyramid = self.make_pyramid()
        pyramid.final.coords[0, 0] = 1
        pyramid.stage_coords["64"] = pyramid.final.coords
        with self.assertRaisesRegex(ValueError, "batch"):
            pyramid.validate()

    def test_rejects_interleaved_sparse_batch_coordinates(self) -> None:
        cache = self.make_decoder_input()
        cache.guide_subs = (
            SparseRecord(
                coords=i32([[0, 0, 1, 0], [1, 0, 2, 0]]),
                feats=torch.ones((2, 1)),
            ),
            *cache.guide_subs[1:],
        )
        with self.assertRaisesRegex(ValueError, "batch"):
            cache.validate()

    def test_loader_rejects_path_replacement_between_hash_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as staging:
            root_path = Path(root)
            staging_path = Path(staging)
            decoder_path = root_path / "chunk_007.decoder_input.pt"
            pyramid_path = root_path / "chunk_007.observation_pyramid.pt"
            save_decoder_input(decoder_path, self.make_decoder_input())
            save_observation_pyramid(pyramid_path, self.make_pyramid())
            write_bundle_metadata(root_path, "chunk_007", source_digests={})

            replacement = staging_path / "replacement.decoder_input.pt"
            changed = self.make_decoder_input()
            changed.latent.feats[0, 0] += 1.0
            save_decoder_input(replacement, changed)
            original_load = torch.load
            replaced = False

            def replace_before_load(source, *args, **kwargs):
                nonlocal replaced
                if not replaced:
                    os.replace(replacement, decoder_path)
                    replaced = True
                return original_load(source, *args, **kwargs)

            with patch("genrecon.observation_texture.decoder_cache.torch.load", side_effect=replace_before_load):
                with self.assertRaisesRegex(ValueError, "changed|replaced|identity|digest"):
                    load_decoder_observation_bundle(root_path, "chunk_007")

    def test_fdopen_failure_closes_descriptor(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            decoder_path = root_path / "chunk_007.decoder_input.pt"
            save_decoder_input(decoder_path, self.make_decoder_input())
            with patch.object(cache_module.os, "open", return_value=123), patch.object(
                cache_module.os, "fdopen", side_effect=OSError("fdopen failed")
            ), patch.object(cache_module.os, "close") as close:
                with self.assertRaisesRegex(ValueError, "fdopen|opened|load"):
                    cache_module.load_decoder_input(decoder_path)
            close.assert_called_once_with(123)

    def test_rejects_sparse_field_dtype_and_shape(self) -> None:
        cache = self.make_decoder_input()
        cache.original_output.coords = cache.original_output.coords.to(torch.int64)
        with self.assertRaisesRegex(ValueError, "coords"):
            cache.validate()

        cache = self.make_decoder_input()
        cache.original_output.feats = torch.zeros((2, 5), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "6 channels"):
            cache.validate()

        cache = self.make_decoder_input()
        cache.latent.feats = torch.zeros((2, 2, 1), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "shape"):
            cache.validate()

        cache = self.make_decoder_input()
        cache.owned_output_mask = torch.ones((2, 1), dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "owned_output_mask"):
            cache.validate()

    def test_rejects_non_exact_stage_keys(self) -> None:
        cache = self.make_decoder_input()
        cache.stage_coords["32"] = cache.stage_coords.pop("64")
        with self.assertRaisesRegex(ValueError, "stage keys"):
            cache.validate()

    def test_observation_rejects_invalid_edges_and_values(self) -> None:
        pyramid = self.make_pyramid()
        pyramid.final.edges = torch.tensor([[1, 0]], dtype=torch.int64)
        with self.assertRaisesRegex(ValueError, "edges"):
            pyramid.validate()

        pyramid = self.make_pyramid()
        pyramid.final.generated_rgb[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            pyramid.validate()

    def test_pyramid_rejects_invalid_parent_indices(self) -> None:
        pyramid = self.make_pyramid()
        pyramid.parent_indices["64_to_128"] = torch.tensor([0], dtype=torch.int64)
        with self.assertRaisesRegex(ValueError, "64_to_128"):
            pyramid.validate()

        pyramid = self.make_pyramid()
        pyramid.parent_indices["128_to_256"] = torch.tensor([0, 2], dtype=torch.int64)
        with self.assertRaisesRegex(ValueError, "128_to_256"):
            pyramid.validate()

    def test_pyramid_rejects_final_stage_64_coordinate_mismatch(self) -> None:
        pyramid = self.make_pyramid()
        pyramid.stage_coords["64"] = i32([[0, 2, 0, 0], [0, 0, 0, 0]])
        with self.assertRaisesRegex(ValueError, "stage_coords.*64"):
            pyramid.validate()

    def test_metadata_rejects_missing_file_and_schema_or_part_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            with self.assertRaisesRegex(ValueError, "metadata"):
                load_decoder_observation_bundle(root_path, "chunk_007")

            save_decoder_input(root_path / "chunk_007.decoder_input.pt", self.make_decoder_input())
            save_observation_pyramid(
                root_path / "chunk_007.observation_pyramid.pt", self.make_pyramid()
            )
            write_bundle_metadata(root_path, "chunk_007", source_digests={})

            metadata_path = root_path / "chunk_007.metadata.json"
            metadata = json.loads(metadata_path.read_text())
            metadata["schema_version"] = 999
            metadata_path.write_text(json.dumps(metadata) + "\n")
            with self.assertRaisesRegex(ValueError, "schema"):
                load_decoder_observation_bundle(root_path, "chunk_007")

            metadata["schema_version"] = 1
            metadata["part_name"] = "other"
            metadata_path.write_text(json.dumps(metadata) + "\n")
            with self.assertRaisesRegex(ValueError, "part_name"):
                load_decoder_observation_bundle(root_path, "chunk_007")

    def test_metadata_rejects_changed_decoder_file(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            save_decoder_input(root_path / "chunk_007.decoder_input.pt", self.make_decoder_input())
            save_observation_pyramid(
                root_path / "chunk_007.observation_pyramid.pt", self.make_pyramid()
            )
            write_bundle_metadata(root_path, "chunk_007", source_digests={"scene": "c" * 64})
            with (root_path / "chunk_007.decoder_input.pt").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "digest"):
                load_decoder_observation_bundle(root_path, "chunk_007")

    def test_metadata_extra_cannot_overwrite_required_fields(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            save_decoder_input(root_path / "chunk_007.decoder_input.pt", self.make_decoder_input())
            save_observation_pyramid(
                root_path / "chunk_007.observation_pyramid.pt", self.make_pyramid()
            )
            write_bundle_metadata(
                root_path,
                "chunk_007",
                source_digests={"scene": "c" * 64},
                extra={"schema_version": 999, "part_name": "other", "custom": 3},
            )
            metadata = json.loads((root_path / "chunk_007.metadata.json").read_text())
        self.assertEqual(metadata["schema_version"], 1)
        self.assertEqual(metadata["part_name"], "chunk_007")
        self.assertEqual(metadata["custom"], 3)

    def test_rejects_nonconforming_part_names_before_path_access(self) -> None:
        invalid_names = ("", "chunk_7", "chunk_0000", "chunk_abc", "../chunk_007", "/tmp/chunk_007")
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            for part_name in invalid_names:
                with self.subTest(part_name=part_name), self.assertRaisesRegex(ValueError, "part_name"):
                    write_bundle_metadata(root_path, part_name, source_digests={})
                with self.subTest(load_part_name=part_name), self.assertRaisesRegex(ValueError, "part_name"):
                    load_decoder_observation_bundle(root_path, part_name)

    def test_rejects_strict_source_digest_types(self) -> None:
        invalid_digests = (
            {"": "a" * 64},
            {"scene": "A" * 64},
            {"scene": "a" * 63},
            {"scene": 4},
            {4: "a" * 64},
        )
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            save_decoder_input(root_path / "chunk_007.decoder_input.pt", self.make_decoder_input())
            save_observation_pyramid(
                root_path / "chunk_007.observation_pyramid.pt", self.make_pyramid()
            )
            for source_digests in invalid_digests:
                with self.subTest(source_digests=source_digests), self.assertRaisesRegex(ValueError, "source_digests"):
                    write_bundle_metadata(root_path, "chunk_007", source_digests=source_digests)

    def test_rejects_bool_schema_and_non_string_filename_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            save_decoder_input(root_path / "chunk_007.decoder_input.pt", self.make_decoder_input())
            save_observation_pyramid(
                root_path / "chunk_007.observation_pyramid.pt", self.make_pyramid()
            )
            write_bundle_metadata(root_path, "chunk_007", source_digests={})
            metadata_path = root_path / "chunk_007.metadata.json"
            metadata = json.loads(metadata_path.read_text())
            metadata["schema_version"] = True
            metadata_path.write_text(json.dumps(metadata) + "\n")
            with self.assertRaisesRegex(ValueError, "schema"):
                load_decoder_observation_bundle(root_path, "chunk_007")

            metadata["schema_version"] = 1
            metadata["decoder_input_file"] = 7
            metadata_path.write_text(json.dumps(metadata) + "\n")
            with self.assertRaisesRegex(ValueError, "decoder_input_file"):
                load_decoder_observation_bundle(root_path, "chunk_007")

    def test_rejects_nan_in_extra_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            save_decoder_input(root_path / "chunk_007.decoder_input.pt", self.make_decoder_input())
            save_observation_pyramid(
                root_path / "chunk_007.observation_pyramid.pt", self.make_pyramid()
            )
            with self.assertRaisesRegex(ValueError, "JSON"):
                write_bundle_metadata(
                    root_path, "chunk_007", source_digests={}, extra={"loss": float("nan")}
                )
            with self.assertRaisesRegex(ValueError, "extra"):
                write_bundle_metadata(
                    root_path, "chunk_007", source_digests={}, extra={1: "not a string key"}
                )

    def test_nested_extra_values_round_trip_as_strict_json(self) -> None:
        extra = {
            "none": None,
            "bool": True,
            "int": 7,
            "float": 1.25,
            "text": "nested",
            "list": [None, False, 3, 2.5, "item", {"deep": [1, 2]}],
            "dict": {"child": {"enabled": False, "value": 9}},
        }
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            save_decoder_input(root_path / "chunk_007.decoder_input.pt", self.make_decoder_input())
            save_observation_pyramid(
                root_path / "chunk_007.observation_pyramid.pt", self.make_pyramid()
            )
            write_bundle_metadata(root_path, "chunk_007", source_digests={}, extra=extra)
            metadata = json.loads((root_path / "chunk_007.metadata.json").read_text())
        self.assertEqual({key: metadata[key] for key in extra}, extra)

    def test_rejects_nested_non_json_extra_values_before_metadata_replacement(self) -> None:
        class CustomValue:
            pass

        invalid_extras = (
            {"nested": {1: "integer key"}},
            {"nested": ("tuple",)},
            {"nested": ["ok", float("nan")]},
            {"nested": {"infinite": float("inf")}},
            {"nested": {"custom": CustomValue()}},
        )
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            save_decoder_input(root_path / "chunk_007.decoder_input.pt", self.make_decoder_input())
            save_observation_pyramid(
                root_path / "chunk_007.observation_pyramid.pt", self.make_pyramid()
            )
            write_bundle_metadata(root_path, "chunk_007", source_digests={}, extra={"stable": True})
            metadata_path = root_path / "chunk_007.metadata.json"
            original_metadata = metadata_path.read_bytes()
            for extra in invalid_extras:
                with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "extra"):
                    write_bundle_metadata(root_path, "chunk_007", source_digests={}, extra=extra)
                self.assertEqual(metadata_path.read_bytes(), original_metadata)

    def test_shared_acyclic_extra_list_round_trips(self) -> None:
        shared = ["same", {"value": 3}]
        extra = {"first": shared, "second": [shared, True]}
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            save_decoder_input(root_path / "chunk_007.decoder_input.pt", self.make_decoder_input())
            save_observation_pyramid(
                root_path / "chunk_007.observation_pyramid.pt", self.make_pyramid()
            )
            write_bundle_metadata(root_path, "chunk_007", source_digests={}, extra=extra)
            metadata = json.loads((root_path / "chunk_007.metadata.json").read_text())
        self.assertEqual(metadata["first"], shared)
        self.assertEqual(metadata["second"], [shared, True])

    def test_rejects_cyclic_extra_values_and_preserves_metadata(self) -> None:
        self_cycle_list: list[object] = []
        self_cycle_list.append(self_cycle_list)
        self_cycle_dict: dict[str, object] = {}
        self_cycle_dict["self"] = self_cycle_dict
        first: list[object] = []
        second: list[object] = [first]
        first.append(second)
        cyclic_extras = (
            {"self_list": self_cycle_list},
            {"self_dict": self_cycle_dict},
            {"mutual": first},
        )
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            save_decoder_input(root_path / "chunk_007.decoder_input.pt", self.make_decoder_input())
            save_observation_pyramid(
                root_path / "chunk_007.observation_pyramid.pt", self.make_pyramid()
            )
            write_bundle_metadata(root_path, "chunk_007", source_digests={}, extra={"stable": True})
            metadata_path = root_path / "chunk_007.metadata.json"
            original_metadata = metadata_path.read_bytes()
            for extra in cyclic_extras:
                with self.subTest(extra_type=type(next(iter(extra.values())))), self.assertRaisesRegex(
                    ValueError, "cyclic metadata"
                ):
                    write_bundle_metadata(root_path, "chunk_007", source_digests={}, extra=extra)
                self.assertEqual(metadata_path.read_bytes(), original_metadata)

    def test_load_rejects_payload_with_extra_field(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "bad.decoder_input.pt"
            payload = {
                "latent": {"coords": i32([[0, 0, 0, 0]]), "feats": torch.ones((1, 1))},
                "guide_subs": [],
                "stage_coords": {},
                "original_output": {},
                "owned_output_mask": torch.ones((1,), dtype=torch.bool),
                "decoder_config_sha256": "a" * 64,
                "decoder_checkpoint_sha256": "b" * 64,
                "unexpected": torch.tensor(1),
            }
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "payload fields"):
                load_decoder_input(path)

            pyramid_path = Path(root) / "bad.observation_pyramid.pt"
            torch.save(
                {
                    "final": {},
                    "stage_coords": {},
                    "parent_indices": {},
                    "unexpected": torch.tensor(1),
                },
                pyramid_path,
            )
            with self.assertRaisesRegex(ValueError, "payload fields"):
                load_observation_pyramid(pyramid_path)

    def test_save_preserves_existing_destination_when_serialization_fails(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            destination = Path(root) / "chunk.decoder_input.pt"
            destination.write_bytes(b"original")
            with patch("genrecon.observation_texture.decoder_cache.torch.save", side_effect=OSError("boom")):
                with self.assertRaises(OSError):
                    save_decoder_input(destination, self.make_decoder_input())
            self.assertEqual(destination.read_bytes(), b"original")
            self.assertEqual(list(Path(root).glob(".*.tmp")), [])

    def test_save_preserves_existing_destination_when_replace_fails(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            destination = Path(root) / "chunk.decoder_input.pt"
            destination.write_bytes(b"original")
            with patch("genrecon.observation_texture.decoder_cache.os.replace", side_effect=OSError("boom")):
                with self.assertRaises(OSError):
                    save_decoder_input(destination, self.make_decoder_input())
            self.assertEqual(destination.read_bytes(), b"original")
            self.assertEqual(list(Path(root).glob(".*.tmp")), [])

    @unittest.skipUnless(hasattr(os, "symlink"), "symlink is unavailable")
    def test_rejects_symlink_metadata_and_cache_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as outside:
            root_path = Path(root)
            outside_path = Path(outside)
            decoder_path = root_path / "chunk_007.decoder_input.pt"
            pyramid_path = root_path / "chunk_007.observation_pyramid.pt"
            save_decoder_input(decoder_path, self.make_decoder_input())
            save_observation_pyramid(pyramid_path, self.make_pyramid())
            write_bundle_metadata(root_path, "chunk_007", source_digests={})

            metadata_target = outside_path / "metadata.json"
            metadata_target.write_bytes((root_path / "chunk_007.metadata.json").read_bytes())
            (root_path / "chunk_007.metadata.json").unlink()
            (root_path / "chunk_007.metadata.json").symlink_to(metadata_target)
            with self.assertRaisesRegex(ValueError, "symlink"):
                load_decoder_observation_bundle(root_path, "chunk_007")

            (root_path / "chunk_007.metadata.json").unlink()
            write_bundle_metadata(root_path, "chunk_007", source_digests={})
            metadata_target = outside_path / "metadata-write-target.json"
            metadata_target.write_bytes(b"outside metadata")
            (root_path / "chunk_007.metadata.json").unlink()
            (root_path / "chunk_007.metadata.json").symlink_to(metadata_target)
            with self.assertRaisesRegex(ValueError, "symlink"):
                write_bundle_metadata(root_path, "chunk_007", source_digests={})
            (root_path / "chunk_007.metadata.json").unlink()
            write_bundle_metadata(root_path, "chunk_007", source_digests={})
            decoder_target = outside_path / "decoder.pt"
            decoder_target.write_bytes(decoder_path.read_bytes())
            decoder_path.unlink()
            decoder_path.symlink_to(decoder_target)
            with self.assertRaisesRegex(ValueError, "symlink"):
                load_decoder_observation_bundle(root_path, "chunk_007")

    @unittest.skipUnless(hasattr(os, "symlink"), "symlink is unavailable")
    def test_writes_refuse_symlink_destinations(self) -> None:
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as outside:
            root_path = Path(root)
            outside_path = Path(outside)
            target = outside_path / "target.pt"
            target.write_bytes(b"outside")
            destination = root_path / "chunk.decoder_input.pt"
            destination.symlink_to(target)
            with self.assertRaisesRegex(ValueError, "symlink"):
                save_decoder_input(destination, self.make_decoder_input())
            self.assertEqual(target.read_bytes(), b"outside")

    def test_atomic_save_cleans_temp_after_failure(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            destination = root_path / "chunk.decoder_input.pt"
            with patch("genrecon.observation_texture.decoder_cache.torch.save", side_effect=OSError("boom")):
                with self.assertRaises(OSError):
                    save_decoder_input(destination, self.make_decoder_input())
            self.assertFalse(destination.exists())
            self.assertEqual(list(root_path.glob(".*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
