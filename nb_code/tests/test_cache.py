import json
import os
import inspect
import hashlib
import io
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

from nb_code.texture_projection.cache import (
    MAX_FACE_COUNT,
    MAX_METADATA_BYTES,
    build_input_fingerprint,
    load_projection_cache,
    prune_projection_cache_generations,
    save_projection_cache,
    validate_cache_inputs,
)
from nb_code.texture_projection.types import ProjectionCache

VALID_FINGERPRINT = "a" * 64


class ProjectionCacheTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.glb = self.root / "scene.glb"
        self.camera_json = self.root / "cameras.json"
        self.transform_json = self.root / "transforms.json"
        self.images = [self.root / "b.png", self.root / "a.png"]
        self.glb.write_bytes(b"tiny glb fixture")
        self.camera_json.write_text('{"camera": 1}', encoding="utf-8")
        self.transform_json.write_text('{"transform": 1}', encoding="utf-8")
        for index, path in enumerate(self.images):
            path.write_bytes(bytes([index + 1]))
        self.parameters = {"top_k": 2, "nested": {"threshold": 0.25}}
        self.fingerprint = self._fingerprint()

    def tearDown(self):
        self.temp_dir.cleanup()

    def _fingerprint(self, parameters=None, images=None, chunk_size=1024 * 1024):
        return build_input_fingerprint(
            self.glb,
            self.camera_json,
            self.transform_json,
            self.images if images is None else images,
            self.parameters if parameters is None else parameters,
            chunk_size=chunk_size,
        )

    def _cache(self, parameters=None, fingerprint=None):
        return ProjectionCache(
            best_camera=np.array([1, -1, 0], dtype=np.int32),
            best_score=np.array([0.75, 0.0, 0.5], dtype=np.float32),
            top_camera_ids=np.array([[1, 0], [-1, -1], [0, 1]], dtype=np.int32),
            top_weights=np.array([[0.75, 0.25], [0.0, 0.0], [0.6, 0.4]], dtype=np.float32),
            input_fingerprint=self.fingerprint if fingerprint is None else fingerprint,
            parameters=self.parameters if parameters is None else parameters,
        )

    def _save(self):
        cache = self._cache()
        save_projection_cache(cache, self.root / "cache")
        return cache

    def _metadata_path(self, cache_dir=None):
        return (self.root / "cache" if cache_dir is None else cache_dir) / "projection_cache.json"

    def _read_metadata(self, cache_dir=None):
        return json.loads(self._metadata_path(cache_dir).read_text(encoding="utf-8"))

    def _write_metadata(self, metadata, cache_dir=None):
        self._metadata_path(cache_dir).write_text(json.dumps(metadata), encoding="utf-8")

    def _generation_path(self, cache_dir=None):
        cache_dir = self.root / "cache" if cache_dir is None else cache_dir
        return cache_dir / self._read_metadata(cache_dir)["generation_file"]

    def _refresh_npz_hash(self, cache_dir=None):
        cache_dir = self.root / "cache" if cache_dir is None else cache_dir
        metadata = self._read_metadata(cache_dir)
        metadata["npz_sha256"] = hashlib.sha256(
            self._generation_path(cache_dir).read_bytes()
        ).hexdigest()
        self._write_metadata(metadata, cache_dir)

    def test_round_trip_is_exact_owned_and_read_only(self):
        source = self._save()
        loaded = load_projection_cache(
            self.root / "cache", self.fingerprint, self.parameters
        )

        for name in ("best_camera", "best_score", "top_camera_ids", "top_weights"):
            expected = getattr(source, name)
            actual = getattr(loaded, name)
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertTrue(actual.flags.owndata)
            self.assertFalse(actual.flags.writeable)

    def test_contract_snapshots_arrays_and_parameters(self):
        best = np.array([0], dtype=np.int32)
        parameters = {"values": [1, 2]}
        cache = ProjectionCache(
            best, np.array([1.0], np.float32), np.array([[0]], np.int32),
            np.array([[1.0]], np.float32), VALID_FINGERPRINT, parameters,
        )
        best[0] = 7
        parameters["values"].append(3)
        self.assertEqual(cache.best_camera.tolist(), [0])
        self.assertEqual(cache.parameters, {"values": [1, 2]})
        with self.assertRaises(TypeError):
            cache.parameters["other"] = 1

    def test_contract_does_not_alias_caller_owned_read_only_arrays(self):
        best = np.array([0], dtype=np.int32)
        best.setflags(write=False)
        cache = ProjectionCache(
            best, np.array([1.0], np.float32), np.array([[0]], np.int32),
            np.array([[1.0]], np.float32), VALID_FINGERPRINT, {},
        )

        self.assertFalse(np.shares_memory(cache.best_camera, best))
        best.setflags(write=True)
        best[0] = 4
        self.assertEqual(cache.best_camera[0], 0)

    def test_contract_rejects_invalid_arrays(self):
        valid = self._cache()
        cases = (
            ("best_camera", np.zeros((3, 1), np.int32), "1D"),
            ("best_score", np.zeros(2, np.float32), "face count"),
            ("top_camera_ids", np.zeros((2, 2), np.int32), "face count"),
            ("top_weights", np.zeros((3, 3), np.float32), "same shape"),
            ("best_camera", np.array([0.5, -1, 0]), "integer"),
            ("best_score", np.array([np.inf, 0, 0]), "finite"),
            ("top_weights", np.array([[1, -0.1], [0, 0], [1, 0]]), "nonnegative"),
            ("top_camera_ids", np.array([[1, -1], [-1, -1], [0, 1]]), "zero weight"),
            ("top_weights", np.array([[0.8, 0.8], [0, 0], [0.6, 0.4]]), "normalized"),
        )
        values = {name: getattr(valid, name) for name in (
            "best_camera", "best_score", "top_camera_ids", "top_weights"
        )}
        for field, value, message in cases:
            with self.subTest(field=field, message=message):
                kwargs = dict(values)
                kwargs[field] = value
                with self.assertRaisesRegex(ValueError, message):
                    ProjectionCache(
                        **kwargs, input_fingerprint=VALID_FINGERPRINT, parameters={}
                    )

    def test_contract_rejects_semantically_inconsistent_rankings(self):
        base = {
            "best_camera": np.array([1, -1], np.int32),
            "best_score": np.array([2.0, 0.0], np.float32),
            "top_camera_ids": np.array([[1, 0], [-1, -1]], np.int32),
            "top_weights": np.array([[0.6, 0.4], [0.0, 0.0]], np.float32),
        }
        cases = (
            ("zero top_k", {"best_camera": np.empty(0, np.int32),
             "best_score": np.empty(0, np.float32),
             "top_camera_ids": np.empty((0, 0), np.int32),
             "top_weights": np.empty((0, 0), np.float32)}, "top_k"),
            ("negative score", {"best_score": np.array([-0.1, 0.0])}, "nonnegative"),
            ("underflow score", {"best_score": np.array([-1e-50, 0.0])}, "nonnegative"),
            ("overflow score", {"best_score": np.array([1e100, 0.0])}, "float32"),
            ("wrong best", {"best_camera": np.array([0, -1])}, "first"),
            ("fallback camera", {"best_camera": np.array([1, 0])}, "fallback"),
            ("fallback score", {"best_score": np.array([2.0, 0.5])}, "fallback"),
            ("zero valid score", {"best_score": np.array([0.0, 0.0])}, "positive"),
            ("duplicate ids", {"top_camera_ids": np.array([[1, 1], [-1, -1]])}, "unique"),
            ("duplicate max ids", {"best_camera": np.array([np.iinfo(np.int32).max, -1]),
             "top_camera_ids": np.array([
                 [np.iinfo(np.int32).max, np.iinfo(np.int32).max], [-1, -1]
             ])}, "unique"),
            ("invalid gap", {
                "top_camera_ids": np.array([[1, -1, 0], [-1, -1, -1]]),
                "top_weights": np.array([[0.6, 0.0, 0.4], [0.0, 0.0, 0.0]])},
             "trailing"),
            ("weight order", {"top_weights": np.array([[0.4, 0.6], [0.0, 0.0]])},
             "nonincreasing"),
            ("underflow weight", {
                "top_weights": np.array([[-1e-50, 1.0], [0.0, 0.0]])}, "nonnegative"),
        )
        for label, changes, message in cases:
            with self.subTest(label=label):
                values = dict(base)
                values.update(changes)
                with self.assertRaisesRegex(ValueError, message):
                    ProjectionCache(
                        **values, input_fingerprint=VALID_FINGERPRINT, parameters={}
                    )

    def test_public_constructor_has_no_trusted_array_bypass(self):
        self.assertNotIn("_trusted_owned_arrays", inspect.signature(ProjectionCache).parameters)

    def test_private_owned_factory_adopts_without_float64_validation_copy(self):
        from nb_code.texture_projection import types as types_module
        arrays = {
            "best_camera": np.array([0], np.int32),
            "best_score": np.array([1.0], np.float32),
            "top_camera_ids": np.array([[0]], np.int32),
            "top_weights": np.array([[1.0]], np.float32),
        }
        for array in arrays.values():
            array.setflags(write=False)
        original_asarray = np.asarray

        def guarded_asarray(value, dtype=None, *args, **kwargs):
            if dtype == np.float64 and getattr(value, "dtype", None) == np.float32:
                raise AssertionError("loaded float32 array was widened")
            return original_asarray(value, dtype=dtype, *args, **kwargs)

        with mock.patch.object(types_module.np, "asarray", side_effect=guarded_asarray):
            cache = types_module._projection_cache_from_owned(
                **arrays, input_fingerprint=VALID_FINGERPRINT, parameters={}
            )
        for name, array in arrays.items():
            self.assertIs(getattr(cache, name), array)

    def test_contract_requires_lowercase_sha256_fingerprint(self):
        values = (
            "abc", "A" * 64, "g" * 64, "a" * 63, "a" * 65,
        )
        for fingerprint in values:
            with self.subTest(fingerprint=fingerprint):
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    ProjectionCache(
                        np.array([0], np.int32), np.array([1.0], np.float32),
                        np.array([[0]], np.int32), np.array([[1.0]], np.float32),
                        fingerprint, {},
                    )

    def test_camera_json_mutation_is_stale(self):
        self._save()
        self.camera_json.write_text('{"camera": 2}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "^stale projection cache$"):
            self._validate()

    def test_parameter_change_is_stale(self):
        self._save()
        with self.assertRaisesRegex(ValueError, "^stale projection cache$"):
            self._validate(parameters={"top_k": 3})

    def test_image_stat_change_is_stale(self):
        self._save()
        self.images[0].write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "^stale projection cache$"):
            self._validate()

    def test_image_order_change_is_stale_from_fresh_baseline(self):
        self._save()
        with self.assertRaisesRegex(ValueError, "^stale projection cache$"):
            validate_cache_inputs(
                self.root / "cache", self.glb, self.camera_json,
                self.transform_json, list(reversed(self.images)), self.parameters,
            )

    def _validate(self, parameters=None):
        return validate_cache_inputs(
            self.root / "cache", self.glb, self.camera_json, self.transform_json,
            self.images, self.parameters if parameters is None else parameters,
        )

    def test_parameter_json_order_has_stable_fingerprint(self):
        left = {"z": 1, "nested": {"b": 2, "a": [3, 4]}}
        right = {"nested": {"a": [3, 4], "b": 2}, "z": 1}
        self.assertEqual(self._fingerprint(left), self._fingerprint(right))

    def test_file_digest_framing_prevents_delimiter_shift_collision(self):
        separator = b"\0camera_json\0"
        shared_transform = self.root / "collision-transform.json"
        shared_image = self.root / "collision-image.png"
        shared_transform.write_bytes(b"same")
        shared_image.write_bytes(b"image")
        fixtures = ((b"A", b"B" + separator + b"C"),
                    (b"A" + separator + b"B", b"C"))
        fingerprints = []
        for index, (glb_bytes, camera_bytes) in enumerate(fixtures):
            glb = self.root / f"collision-{index}.glb"
            camera = self.root / f"collision-{index}.json"
            glb.write_bytes(glb_bytes)
            camera.write_bytes(camera_bytes)
            fingerprints.append(build_input_fingerprint(
                glb, camera, shared_transform, [shared_image], {}, chunk_size=2
            ))
        self.assertNotEqual(*fingerprints)

    def test_image_symlink_and_resolved_target_have_same_fingerprint(self):
        link = self.root / "image-link.png"
        try:
            link.symlink_to(self.images[0])
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are not supported")
        direct = self._fingerprint(images=[self.images[0]])
        through_link = self._fingerprint(images=[link])
        self.assertEqual(direct, through_link)

    def test_save_is_atomic_and_leaves_no_temp_files(self):
        self._save()
        cache_dir = self.root / "cache"
        self.assertTrue((cache_dir / "projection_cache.npz").is_file())
        self.assertTrue((cache_dir / "projection_cache.json").is_file())
        self.assertEqual(list(cache_dir.glob(".projection_cache.*.tmp")), [])
        metadata = self._read_metadata()
        self.assertRegex(metadata["generation_uuid"], r"^[0-9a-f-]{36}$")
        self.assertEqual(
            metadata["generation_file"],
            f"projection_cache.{metadata['generation_uuid']}.npz",
        )
        generation_path = self._generation_path()
        self.assertTrue(generation_path.is_file())
        self.assertEqual(
            metadata["npz_sha256"],
            hashlib.sha256(generation_path.read_bytes()).hexdigest(),
        )
        self.assertNotEqual(
            os.stat(cache_dir / "projection_cache.npz").st_ino,
            os.stat(generation_path).st_ino,
        )

    def test_atomic_writer_failure_cleans_unique_temp_file(self):
        from nb_code.texture_projection import cache as cache_module
        with mock.patch.object(cache_module.np, "savez", side_effect=OSError("write failed")):
            with self.assertRaisesRegex(OSError, "write failed"):
                save_projection_cache(self._cache(), self.root / "failed-cache")
        self.assertEqual(
            list((self.root / "failed-cache").glob(".projection_cache.*.tmp")), []
        )

    def test_failed_manifest_commit_preserves_old_loadable_generation(self):
        original = self._save()
        cache_dir = self.root / "cache"
        old_generations = set(cache_dir.glob("projection_cache.*.npz"))
        changed = ProjectionCache(
            np.array([0, -1, 0], np.int32),
            np.array([0.8, 0.0, 0.5], np.float32),
            np.array([[0, 1], [-1, -1], [0, 1]], np.int32),
            np.array([[0.8, 0.2], [0.0, 0.0], [0.6, 0.4]], np.float32),
            self.fingerprint,
            self.parameters,
        )
        from nb_code.texture_projection import cache as cache_module
        with mock.patch.object(
            cache_module, "_atomic_write", side_effect=OSError("injected manifest failure")
        ):
            with self.assertRaisesRegex(OSError, "injected"):
                save_projection_cache(changed, cache_dir)
        loaded = load_projection_cache(cache_dir, self.fingerprint, self.parameters)
        np.testing.assert_array_equal(loaded.best_camera, original.best_camera)
        self.assertEqual(set(cache_dir.glob("projection_cache.*.npz")), old_generations)

    def test_manifest_post_replace_fsync_failure_retains_new_loadable_generation(self):
        self._save()
        changed = ProjectionCache(
            np.array([0, -1, 0], np.int32),
            np.array([0.8, 0.0, 0.5], np.float32),
            np.array([[0, 1], [-1, -1], [0, 1]], np.int32),
            np.array([[0.8, 0.2], [0.0, 0.0], [0.6, 0.4]], np.float32),
            self.fingerprint,
            self.parameters,
        )
        from nb_code.texture_projection import cache as cache_module
        real_fsync_directory = cache_module._fsync_directory
        calls = 0

        def fail_manifest_directory_fsync(path):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("injected manifest durability failure")
            return real_fsync_directory(path)

        with mock.patch.object(
            cache_module, "_fsync_directory", side_effect=fail_manifest_directory_fsync
        ):
            with self.assertRaisesRegex(OSError, "durability"):
                save_projection_cache(changed, self.root / "cache")
        loaded = load_projection_cache(
            self.root / "cache", self.fingerprint, self.parameters
        )
        np.testing.assert_array_equal(loaded.best_camera, changed.best_camera)

    def test_oversized_parameters_reject_without_breaking_previous_cache(self):
        original = self._save()
        oversized = {"payload": "x" * MAX_METADATA_BYTES}
        with self.assertRaisesRegex(ValueError, "metadata.*too large"):
            save_projection_cache(
                self._cache(parameters=oversized), self.root / "cache"
            )
        loaded = load_projection_cache(
            self.root / "cache", self.fingerprint, self.parameters
        )
        np.testing.assert_array_equal(loaded.best_camera, original.best_camera)

    def test_writer_validates_actual_archive_size_before_commit(self):
        original = self._save()
        from nb_code.texture_projection import cache as cache_module
        with mock.patch.object(cache_module, "MAX_CACHE_COMPRESSED_BYTES", 1):
            with self.assertRaisesRegex(ValueError, "archive.*size"):
                save_projection_cache(self._cache(), self.root / "cache")
        loaded = load_projection_cache(
            self.root / "cache", self.fingerprint, self.parameters
        )
        np.testing.assert_array_equal(loaded.best_camera, original.best_camera)

    def test_compatibility_alias_is_independent_and_untrusted(self):
        original = self._save()
        alias_path = self.root / "cache" / "projection_cache.npz"
        generation_path = self._generation_path()
        self.assertNotEqual(os.stat(alias_path).st_ino, os.stat(generation_path).st_ino)

        alias_path.write_bytes(b"corrupt compatibility snapshot")

        loaded = load_projection_cache(
            self.root / "cache", self.fingerprint, self.parameters
        )
        np.testing.assert_array_equal(loaded.best_camera, original.best_camera)

    def test_fdopen_failure_does_not_leak_generation_descriptor(self):
        if not Path("/proc/self/fd").is_dir():
            self.skipTest("descriptor accounting requires /proc/self/fd")
        self._save()
        before = len(list(Path("/proc/self/fd").iterdir()))
        from nb_code.texture_projection import cache as cache_module
        with mock.patch.object(
            cache_module.os, "fdopen", side_effect=OSError("injected fdopen failure")
        ):
            with self.assertRaisesRegex(ValueError, "fdopen failure"):
                load_projection_cache(
                    self.root / "cache", self.fingerprint, self.parameters
                )
        after = len(list(Path("/proc/self/fd").iterdir()))
        self.assertEqual(after, before)

    def test_prune_removes_only_noncurrent_well_formed_generations(self):
        cache_dir = self.root / "cache"
        self._save()
        first_generation = self._generation_path()
        save_projection_cache(self._cache(), cache_dir)
        current_generation = self._generation_path()
        extra_generation = cache_dir / (
            "projection_cache.00000000-0000-0000-0000-000000000000.npz"
        )
        extra_generation.write_bytes(b"stale")
        malformed = cache_dir / "projection_cache.not-a-uuid.npz"
        malformed.write_bytes(b"keep")
        alias_path = cache_dir / "projection_cache.npz"

        removed = prune_projection_cache_generations(cache_dir)

        self.assertEqual(set(removed), {first_generation, extra_generation})
        self.assertEqual(len(removed), 2)
        self.assertTrue(current_generation.exists())
        self.assertTrue(alias_path.exists())
        self.assertTrue(malformed.exists())

    def test_load_rejects_missing_or_malformed_metadata(self):
        self._save()
        metadata_path = self.root / "cache" / "projection_cache.json"
        metadata_path.unlink()
        with self.assertRaisesRegex(ValueError, "metadata"):
            load_projection_cache(self.root / "cache", self.fingerprint, self.parameters)

    def test_load_rejects_oversized_metadata_before_json_parse(self):
        cache_dir = self.root / "cache"
        cache_dir.mkdir()
        self._metadata_path().write_bytes(b"{" + b" " * MAX_METADATA_BYTES + b"}")
        with self.assertRaisesRegex(ValueError, "metadata.*too large"):
            load_projection_cache(cache_dir, self.fingerprint, self.parameters)

    def test_load_rejects_nonexact_metadata_schema_and_bool_numbers(self):
        mutations = (
            ("extra", lambda data: data.update({"unexpected": 1}), "keys"),
            ("bool version", lambda data: data.update({"version": True}), "version"),
            ("bool face", lambda data: data.update({"face_count": True}), "face_count"),
            ("bool top_k", lambda data: data.update({"top_k": True}), "top_k"),
            ("zero top_k", lambda data: data.update({"top_k": 0}), "top_k"),
            ("huge face", lambda data: data.update({"face_count": MAX_FACE_COUNT + 1}),
             "face_count"),
            ("descriptor extra", lambda data: data["arrays"]["best_camera"].update(
                {"unexpected": 1}), "descriptor"),
        )
        for label, mutate, message in mutations:
            with self.subTest(label=label):
                cache_dir = self.root / label.replace(" ", "-")
                save_projection_cache(self._cache(), cache_dir)
                metadata = self._read_metadata(cache_dir)
                mutate(metadata)
                self._write_metadata(metadata, cache_dir)
                with self.assertRaisesRegex(ValueError, message):
                    load_projection_cache(cache_dir, self.fingerprint, self.parameters)

    def test_load_rejects_generation_filename_outside_exact_uuid_pattern(self):
        cases = (
            "projection_cache.npz",
            "../projection_cache.00000000-0000-0000-0000-000000000000.npz",
            "projection_cache.00000000-0000-0000-0000-000000000000.npz",
        )
        for generation_file in cases:
            with self.subTest(generation_file=generation_file):
                cache_dir = self.root / hashlib.sha256(
                    generation_file.encode()
                ).hexdigest()[:8]
                save_projection_cache(self._cache(), cache_dir)
                metadata = self._read_metadata(cache_dir)
                metadata["generation_file"] = generation_file
                self._write_metadata(metadata, cache_dir)
                with self.assertRaisesRegex(ValueError, "generation_file"):
                    load_projection_cache(cache_dir, self.fingerprint, self.parameters)

    def test_load_rejects_duplicate_metadata_key(self):
        self._save()
        metadata_path = self._metadata_path()
        encoded = metadata_path.read_text(encoding="utf-8")
        metadata_path.write_text(
            '{"schema":"genrecon.projection_cache",' + encoded[1:], encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "duplicate metadata key"):
            load_projection_cache(self.root / "cache", self.fingerprint, self.parameters)

    def test_save_rejects_top_k_above_loader_limit(self):
        cache = ProjectionCache(
            np.empty(0, np.int32), np.empty(0, np.float32),
            np.empty((0, 65), np.int32), np.empty((0, 65), np.float32),
            self.fingerprint, self.parameters,
        )
        with self.assertRaisesRegex(ValueError, "top_k"):
            save_projection_cache(cache, self.root / "too-wide")

    def test_load_rejects_npz_hash_corruption_before_zip_parse(self):
        self._save()
        npz_path = self._generation_path()
        npz_path.write_bytes(npz_path.read_bytes() + b"corruption")
        with self.assertRaisesRegex(ValueError, "invalid projection cache NPZ hash"):
            load_projection_cache(self.root / "cache", self.fingerprint, self.parameters)

    def test_load_rejects_extra_zip_member(self):
        self._save()
        npz_path = self._generation_path()
        with zipfile.ZipFile(npz_path, "a") as archive:
            archive.writestr("extra.npy", b"not an array")
        self._refresh_npz_hash()
        with self.assertRaisesRegex(ValueError, "ZIP members"):
            load_projection_cache(self.root / "cache", self.fingerprint, self.parameters)

    def test_load_rejects_duplicate_zip_member(self):
        self._save()
        npz_path = self._generation_path()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(npz_path, "a") as archive:
                archive.writestr("best_camera.npy", b"duplicate")
        self._refresh_npz_hash()
        with self.assertRaisesRegex(ValueError, "ZIP members"):
            load_projection_cache(self.root / "cache", self.fingerprint, self.parameters)

    def test_load_rejects_zip_size_over_configured_bound(self):
        self._save()
        from nb_code.texture_projection import cache as cache_module
        with mock.patch.object(cache_module, "MAX_CACHE_COMPRESSED_BYTES", 1):
            with mock.patch.object(
                cache_module, "_hash_stream",
                side_effect=AssertionError("hash reached before size check"),
            ):
                with self.assertRaisesRegex(ValueError, "archive.*size"):
                    load_projection_cache(
                        self.root / "cache", self.fingerprint, self.parameters
                    )

    def test_loader_uses_one_open_descriptor_across_validation_and_load(self):
        original = self._save()
        generation_path = self._generation_path()
        replacement = self.root / "replacement.npz"
        with replacement.open("wb") as stream:
            np.savez(
                stream,
                best_camera=np.array([0, -1, 0], np.int32),
                best_score=np.array([0.8, 0, 0.5], np.float32),
                top_camera_ids=np.array([[0, 1], [-1, -1], [0, 1]], np.int32),
                top_weights=np.array([[0.8, 0.2], [0, 0], [0.6, 0.4]], np.float32),
            )
        from nb_code.texture_projection import cache as cache_module
        real_validate = cache_module._validate_npz_stream

        def replace_path_after_validation(stream, metadata):
            result = real_validate(stream, metadata)
            try:
                os.replace(replacement, generation_path)
            except PermissionError:
                # Platforms that lock open files prevent the replacement entirely.
                pass
            return result

        with mock.patch.object(
            cache_module, "_validate_npz_stream",
            side_effect=replace_path_after_validation,
        ):
            loaded = load_projection_cache(
                self.root / "cache", self.fingerprint, self.parameters
            )
        np.testing.assert_array_equal(loaded.best_camera, original.best_camera)

    def test_load_rejects_object_npy_header_before_np_load(self):
        self._save()
        npz_path = self._generation_path()
        arrays = {
            "best_camera": np.array([1, -1, 0], np.int32),
            "best_score": np.array([object(), None, "x"], dtype=object),
            "top_camera_ids": np.array([[1, 0], [-1, -1], [0, 1]], np.int32),
            "top_weights": np.array([[0.75, 0.25], [0, 0], [0.6, 0.4]], np.float32),
        }
        with npz_path.open("wb") as stream:
            np.savez(stream, **arrays)
        self._refresh_npz_hash()
        with mock.patch.object(np, "load", side_effect=AssertionError("np.load reached")):
            with self.assertRaisesRegex(ValueError, "object dtype"):
                load_projection_cache(self.root / "cache", self.fingerprint, self.parameters)

    def test_load_rejects_non_c_order_npy_header_before_np_load(self):
        self._save()
        npz_path = self._generation_path()
        arrays = {
            "best_camera": np.array([1, -1, 0], np.int32),
            "best_score": np.array([0.75, 0, 0.5], np.float32),
            "top_camera_ids": np.asfortranarray(
                np.array([[1, 0], [-1, -1], [0, 1]], np.int32)
            ),
            "top_weights": np.array([[0.75, 0.25], [0, 0], [0.6, 0.4]], np.float32),
        }
        with npz_path.open("wb") as stream:
            np.savez(stream, **arrays)
        self._refresh_npz_hash()
        with mock.patch.object(np, "load", side_effect=AssertionError("np.load reached")):
            with self.assertRaisesRegex(ValueError, "C-order"):
                load_projection_cache(self.root / "cache", self.fingerprint, self.parameters)

    def test_load_rejects_npy_payload_size_mismatch_before_np_load(self):
        self._save()
        npz_path = self._generation_path()
        rewritten = io.BytesIO()
        with zipfile.ZipFile(npz_path, "r") as source, zipfile.ZipFile(
            rewritten, "w", compression=zipfile.ZIP_STORED
        ) as target:
            for info in source.infolist():
                payload = source.read(info.filename)
                if info.filename == "best_score.npy":
                    payload += b"x"
                target.writestr(info.filename, payload)
        npz_path.write_bytes(rewritten.getvalue())
        self._refresh_npz_hash()
        with mock.patch.object(np, "load", side_effect=AssertionError("np.load reached")):
            with self.assertRaisesRegex(ValueError, "payload"):
                load_projection_cache(self.root / "cache", self.fingerprint, self.parameters)

    def test_load_rejects_bad_array_shape_and_dtype(self):
        self._save()
        npz_path = self._generation_path()
        for bad_arrays, message in (
            ({"best_camera": np.zeros((3, 1), np.int32)}, "shape"),
            ({"best_camera": np.zeros(3, np.int64)}, "dtype"),
        ):
            with self.subTest(message=message):
                arrays = {
                    "best_camera": np.array([1, -1, 0], np.int32),
                    "best_score": np.array([0.75, 0, 0.5], np.float32),
                    "top_camera_ids": np.array([[1, 0], [-1, -1], [0, 1]], np.int32),
                    "top_weights": np.array([[0.75, 0.25], [0, 0], [0.6, 0.4]], np.float32),
                }
                arrays.update(bad_arrays)
                with npz_path.open("wb") as stream:
                    np.savez(stream, **arrays)
                self._refresh_npz_hash()
                with self.assertRaisesRegex(ValueError, message):
                    load_projection_cache(self.root / "cache", self.fingerprint, self.parameters)

    def test_load_reports_semantic_array_corruption_as_invalid_cache(self):
        self._save()
        npz_path = self._generation_path()
        with npz_path.open("wb") as stream:
            np.savez(
                stream,
                best_camera=np.array([0, -1, 0], np.int32),
                best_score=np.array([0.75, 0, 0.5], np.float32),
                top_camera_ids=np.array([[1, 0], [-1, -1], [0, 1]], np.int32),
                top_weights=np.array([[0.75, 0.25], [0, 0], [0.6, 0.4]], np.float32),
            )
        self._refresh_npz_hash()
        with self.assertRaisesRegex(ValueError, "^invalid projection cache semantics"):
            load_projection_cache(self.root / "cache", self.fingerprint, self.parameters)

    def test_file_hashing_uses_bounded_reads(self):
        class GuardedReader:
            def __init__(self, stream):
                self.stream = stream

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.stream.close()

            def read(self, size=-1):
                if size < 0 or size > 3:
                    raise AssertionError(f"unbounded read: {size}")
                return self.stream.read(size)

        def guarded_open(path, mode):
            return GuardedReader(open(path, mode))

        build_input_fingerprint(
            self.glb, self.camera_json, self.transform_json, self.images,
            self.parameters, chunk_size=3, file_opener=guarded_open,
        )


if __name__ == "__main__":
    unittest.main()
