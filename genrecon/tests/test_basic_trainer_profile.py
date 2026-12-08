import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call, patch

from genrecon.trainers.basic import BasicTrainer


class _ProfilerContext:
    def __init__(self) -> None:
        self.step = MagicMock()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False


class BasicTrainerProfileTests(unittest.TestCase):
    def test_profile_loads_data_for_every_training_step(self) -> None:
        trainer = object.__new__(BasicTrainer)
        profiler = _ProfilerContext()
        trainer.load_data = MagicMock(side_effect=[["first"], ["second"]])
        trainer.run_step = MagicMock()
        with tempfile.TemporaryDirectory() as root:
            trainer.output_dir = str(Path(root))
            with (
                patch("torch.profiler.schedule", return_value=object()),
                patch(
                    "torch.profiler.tensorboard_trace_handler",
                    return_value=MagicMock(),
                ),
                patch("torch.profiler.profile", return_value=profiler),
            ):
                trainer.profile(wait=0, warmup=0, active=2)

        self.assertEqual(trainer.load_data.call_count, 2)
        self.assertEqual(
            trainer.run_step.call_args_list,
            [call(["first"]), call(["second"])],
        )
        self.assertEqual(profiler.step.call_count, 2)


if __name__ == "__main__":
    unittest.main()
