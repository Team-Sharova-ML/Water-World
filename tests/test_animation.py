from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from animate_fish import compose_background, generate_animation_frames  # noqa: E402


class AnimationPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.creature_bgra = np.zeros((20, 24, 4), dtype=np.uint8)
        self.creature_bgra[5:15, 6:18, :3] = np.array([40, 120, 220], dtype=np.uint8)
        self.creature_bgra[5:15, 6:18, 3] = 255

    def test_generate_animation_frames_preserves_shape_for_all_creatures(self) -> None:
        for creature in ("fish", "ray", "octopus"):
            with self.subTest(creature=creature):
                frames = generate_animation_frames(self.creature_bgra, creature=creature, frame_count=6)
                self.assertEqual(len(frames), 6)
                self.assertTrue(all(frame.shape == self.creature_bgra.shape for frame in frames))
                self.assertTrue(all(frame.dtype == np.uint8 for frame in frames))

    def test_generate_animation_frames_changes_pixels_over_time(self) -> None:
        frames = generate_animation_frames(self.creature_bgra, creature="fish", frame_count=6)
        self.assertTrue(any(np.any(frame != self.creature_bgra) for frame in frames[1:]))

    def test_compose_background_transparent_mode_is_passthrough(self) -> None:
        rgba_frame = np.zeros((4, 4, 4), dtype=np.uint8)
        rgba_frame[1, 1] = np.array([10, 20, 30, 128], dtype=np.uint8)

        composed = compose_background(rgba_frame, background="transparent")

        self.assertTrue(np.array_equal(composed, rgba_frame))

    def test_compose_background_black_mode_returns_opaque_frame(self) -> None:
        rgba_frame = np.zeros((2, 2, 4), dtype=np.uint8)
        rgba_frame[0, 0] = np.array([200, 100, 50, 255], dtype=np.uint8)

        composed = compose_background(rgba_frame, background="black")

        self.assertTrue(np.all(composed[:, :, 3] == 255))
        self.assertTrue(np.array_equal(composed[1, 1], np.array([0, 0, 0, 255], dtype=np.uint8)))
        self.assertTrue(np.array_equal(composed[0, 0], np.array([200, 100, 50, 255], dtype=np.uint8)))


if __name__ == "__main__":
    unittest.main()
