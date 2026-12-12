"""Run: uv run python -m unittest discover -s tests -p test_cell_tracking_pilot.py"""

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cell_tracking_pilot import (VideoWriter, annotation_page, assign, contiguous_segments,
                                 inspect, measure, motion, probe, read_annotations, track, write_csv)


class TrackingTest(unittest.TestCase):
    def test_global_assignment_flags_competing_identities(self):
        objects = [dict(x=5., y=5.)]
        matches = assign({"a": (4, 5), "b": (6, 5)}, objects, 10, 2)
        self.assertEqual(len(matches), 1)
        self.assertTrue(next(iter(matches.values()))[1])
        self.assertEqual(assign({"a": (100, 100)}, objects, 10, 2), {})

    def test_motion_never_bridges_gaps_rejections_or_reseeds(self):
        rows = [dict(frame=0, status="ok", generation=0),
                dict(frame=1, status="missing", generation=0),
                dict(frame=2, status="ok", generation=0),
                dict(frame=3, status="ok", generation=1),
                dict(frame=4, status="ok", generation=1),
                dict(frame=6, status="ok", generation=1)]
        self.assertEqual([len(g) for g in contiguous_segments(rows)], [1, 1, 2, 1])
        self.assertAlmostEqual(motion(np.array([[0, 0], [3, 0], [0, 0]]))["directionality"], 0)
        self.assertIsNone(motion(np.zeros((3, 2)))["directionality"])

    def test_annotations_cannot_silently_use_another_movie(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.json"
            path.write_text(json.dumps(dict(movie_sha256="wrong", points=[])))
            with self.assertRaisesRegex(ValueError, "different movie"):
                read_annotations(path, dict(frames=10, width=50, height=50), "right")

    def test_calibrated_speed_reversal_and_smoothing_endpoints(self):
        import csv
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.json").write_text(json.dumps(dict(config=dict(
                minutes_per_frame=2, um_per_pixel=0.5, time_offset_minutes=16))))
            write_csv(root / "tracks.csv", [dict(track_id="a", frame=i, x=x, y=0,
                status="ok", generation=0) for i, x in enumerate([0, 1, 2, 1, 0])])
            args = argparse.Namespace(run=root, smooth_minutes=0, window_frames=3,
                                      axis_degrees=0, motion_threshold=0.25)
            measure(args)
            with (root / "motion_windows.csv").open() as stream:
                windows = list(csv.DictReader(stream))
            self.assertEqual(len(windows), 2)
            self.assertAlmostEqual(float(windows[0]["mean_speed"]), 0.25)
            with (root / "motion_events.csv").open() as stream:
                events = list(csv.DictReader(stream))
            self.assertEqual([e["state"] for e in events], ["forward", "backward"])
            self.assertEqual(events[1]["reversal"], "True")
            args.smooth_minutes = 6
            measure(args)
            with (root / "motion_positions.csv").open() as stream:
                positions = list(csv.DictReader(stream))
            self.assertEqual([int(p["frame"]) for p in positions], [1, 2, 3])
            self.assertEqual([float(p["time"]) for p in positions], [18, 20, 22])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg required")
    def test_video_to_review_and_calibrated_motion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            movie = root / "synthetic.mp4"
            meta = dict(width=128, height=96, playback_fps=10)
            writer = VideoWriter(movie, meta)
            for i in range(12):
                image = np.full((96, 128, 3), 80, np.uint8)
                image[35:53, 25+i:43+i] = 230
                writer.add(image)
            writer.close()
            self.assertEqual(probe(movie)["frames"], 12)
            inspect(argparse.Namespace(movie=movie, output=root / "inspection"))
            config_path = root / "inspection/config.json"
            cfg = json.loads(config_path.read_text())
            cfg.update(minutes_per_frame=2, um_per_pixel=0.5, max_jump_px=15)
            cfg["segmentation"].update(threshold_quantile=0.95, min_area=100, max_area=2000)
            config_path.write_text(json.dumps(cfg))
            annotation_page(argparse.Namespace(config=config_path, output=root / "annotator.html",
                                                stride=2, max_width=128))
            self.assertNotIn("/*DATA*/null", (root / "annotator.html").read_text())
            inv = json.loads((root / "inspection/inventory.json").read_text())
            annotations = root / "annotations.json"
            annotations.write_text(json.dumps(dict(movie_sha256=inv["sha256"], points=[
                dict(track_id="one", frame=0, x=34, y=44, role="seed"),
                dict(track_id="one", frame=6, x=40, y=44, role="reference") ])))
            out = root / "tracking"
            track(argparse.Namespace(config=config_path, annotations=annotations, output=out, no_video=False))
            self.assertEqual(probe(out / "review.mp4")["frames"], 12)
            measure(argparse.Namespace(run=out, smooth_minutes=0, window_frames=4,
                                      axis_degrees=0, motion_threshold=0.1))
            import csv
            with (out / "motion_positions.csv").open() as stream:
                positions = list(csv.DictReader(stream))
            self.assertEqual(len(positions), 12)
            # Lossy H.264 and thresholding perturb a small object's outline;
            # require endpoint displacement within 1.5 original pixels.
            self.assertAlmostEqual(float(positions[-1]["x"])-float(positions[0]["x"]), 5.5, delta=0.75)
            with (out / "reference_errors.csv").open() as stream:
                references = list(csv.DictReader(stream))
            self.assertEqual(len(references), 1)
            self.assertLess(float(references[0]["error_px"]), 2)
            settings = json.loads((out / "measurement_settings.json").read_text())
            self.assertEqual((settings["distance_unit"], settings["time_unit"]), ("um", "min"))


if __name__ == "__main__":
    unittest.main()
