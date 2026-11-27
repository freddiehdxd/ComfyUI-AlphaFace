"""Batch (video) behaviour of the node: frames where the face is missing, and following one
person through a batch.

The node's own logic is exercised for real; only the ONNX pipeline and the two ComfyUI modules
the node imports are replaced, so the tests need no GPU, model files or ComfyUI install:

    python -m unittest discover -s tests -v

The fake pipeline reads a scene id from the red value of pixel (0, 0), "detects" the faces
listed for that scene, and "swaps" a face by painting its box white.
"""
import importlib.util
import logging
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SIZE = 48

# Inputs of the node before the video options existed: what an existing API graph sends.
OLD_GRAPH_INPUTS = {
    "enabled": True, "swapper": "AlphaFace 256", "pixel_boost": "256", "detector": "YOLOFace 8n",
    "detection_confidence": 0.5, "landmarks": "HRFFA", "source_face_index": 0, "target_face_index": 0,
    "face_selection": "largest", "mask_type": "semantic", "occluder": "XSeg 1", "mask_erode": 2.0,
    "mask_feather": 4.0, "mask_blur": 0.3, "restoration": "GPEN 512", "restoration_blend": 0.5,
    "execution_provider": "CUDA",
}

# Face boxes (x1, y1, x2, y2): a left and a right position, each in a big and a small size.
LEFT_BIG, LEFT_SMALL = (4, 8, 24, 28), (4, 8, 14, 18)
RIGHT_BIG, RIGHT_SMALL = (26, 8, 46, 28), (30, 8, 40, 18)


def unit(degrees):
    """A 512-d identity at the given angle from ANNA's, so cosine similarities are known."""
    vector = np.zeros(512, np.float32)
    vector[0], vector[1] = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return vector


ANNA = unit(0)
BEN = unit(78.46)  # cosine similarity 0.20 with ANNA: a different person


class FakePipeline:
    provider = "fake"
    providers = ["FakeExecutionProvider"]

    def __init__(self, scenes):
        self.scenes = scenes  # scene id -> [(box, identity), ...]

    def load(self, name):
        pass

    def _scene(self, frame):
        return self.scenes[int(frame[0, 0, 2])]

    def detect_faces(self, frame, score_threshold=0.5):
        boxes = sorted((box for box, _ in self._scene(frame)), key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        # The first two "landmarks" carry the box corners so swap() and embedding() can find the face.
        return [(np.array(box, np.float64), np.array([box[:2], box[2:], (0, 0), (0, 0), (0, 0)], np.float64)) for box in boxes]

    def embedding(self, frame, landmark_5):
        corner = tuple(int(v) for v in landmark_5[0])
        identity = next(identity for box, identity in self._scene(frame) if box[:2] == corner)
        return (identity * 23.0).reshape(1, -1)  # raw ArcFace vectors are not unit length

    def swap(self, frame, landmark_5, source_embedding, options=None, return_mask=False):
        (x1, y1), (x2, y2) = landmark_5[0].astype(int), landmark_5[1].astype(int)
        result, mask = frame.copy(), np.zeros(frame.shape[:2], np.float32)
        result[y1:y2, x1:x2] = 255
        mask[y1:y2, x1:x2] = 1.0
        return (result, mask) if return_mask else result


def load_node_module():
    comfy = types.ModuleType("comfy")
    comfy.utils = types.ModuleType("comfy.utils")
    comfy.utils.ProgressBar = lambda total: types.SimpleNamespace(update=lambda amount: None)
    comfy.model_management = types.ModuleType("comfy.model_management")
    comfy.model_management.throw_exception_if_processing_interrupted = lambda: None
    sys.modules.update({"comfy": comfy, "comfy.utils": comfy.utils, "comfy.model_management": comfy.model_management})
    spec = importlib.util.spec_from_file_location("alphaface_node", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    package = importlib.util.module_from_spec(spec)
    sys.modules["alphaface_node"] = package
    spec.loader.exec_module(package)
    return sys.modules["alphaface_node.nodes"]


nodes = load_node_module()
logging.getLogger("AlphaFace").addHandler(logging.NullHandler())  # keep the node's log lines out of the test output
SOURCE_SCENE = 200


def image(scene_id):
    """One mid-grey ComfyUI image tagged with its scene id."""
    pixels = np.full((1, SIZE, SIZE, 3), 100, np.uint8)
    pixels[0, 0, 0, 0] = scene_id
    return torch.from_numpy(pixels).to(torch.float32) / 255.0


class VideoBatchTest(unittest.TestCase):
    def run_node(self, scenes, source_faces=((LEFT_BIG, ANNA),), **inputs):
        """scenes: one list of (box, identity) per target frame. Returns (targets, images, masks)."""
        table = {index: faces for index, faces in enumerate(scenes)}
        table[SOURCE_SCENE] = list(source_faces)
        nodes._embeddings.clear()
        nodes.get_pipeline = lambda provider: FakePipeline(table)
        nodes.require_models = lambda names: None
        targets = torch.cat([image(index) for index in range(len(scenes))])
        images, masks = nodes.AlphaFaceFaceSwap().swap(
            source_image=image(SOURCE_SCENE), target_image=targets, **{**OLD_GRAPH_INPUTS, **inputs})
        return targets, images, masks

    def assertSwapped(self, masks, index, box):
        x1, y1, x2, y2 = box
        self.assertEqual(float(masks[index, y1:y2, x1:x2].min()), 1.0, f"frame {index}: face at {box} was not swapped")

    def assertNotSwapped(self, masks, index, box):
        x1, y1, x2, y2 = box
        self.assertEqual(float(masks[index, y1:y2, x1:x2].max()), 0.0, f"frame {index}: face at {box} was swapped")

    def assertUntouched(self, targets, images, masks, index):
        self.assertTrue(torch.equal(images[index], targets[index]), f"frame {index} was modified")
        self.assertEqual(float(masks[index].max()), 0.0, f"frame {index} has a non-empty mask")

    # ---- frames where the face is missing --------------------------------
    def test_frame_without_a_face_is_an_error_by_default(self):
        with self.assertRaises(ValueError) as raised:
            self.run_node([[(LEFT_BIG, ANNA)], []])
        self.assertIn("batch index 1", str(raised.exception))

    def test_pass_through_returns_a_frame_without_a_face_unchanged(self):
        targets, images, masks = self.run_node([[(LEFT_BIG, ANNA)], [], [(LEFT_BIG, ANNA)]], on_missing_face="pass through")
        self.assertSwapped(masks, 0, LEFT_BIG)
        self.assertUntouched(targets, images, masks, 1)
        self.assertSwapped(masks, 2, LEFT_BIG)

    def test_pass_through_covers_a_face_index_the_frame_does_not_have(self):
        targets, images, masks = self.run_node(
            [[(LEFT_BIG, ANNA), (RIGHT_SMALL, BEN)], [(LEFT_BIG, ANNA)]],
            face_selection="selected index", target_face_index=1, on_missing_face="pass through")
        self.assertSwapped(masks, 0, RIGHT_SMALL)
        self.assertUntouched(targets, images, masks, 1)

    def test_a_source_without_a_face_is_an_error_even_with_pass_through(self):
        with self.assertRaises(ValueError) as raised:
            self.run_node([[(LEFT_BIG, ANNA)]], source_faces=(), on_missing_face="pass through")
        self.assertIn("source_image", str(raised.exception))

    def test_pass_through_keeps_the_alpha_channel_of_an_unswapped_frame(self):
        table = {0: [], SOURCE_SCENE: [(LEFT_BIG, ANNA)]}
        nodes._embeddings.clear()
        nodes.get_pipeline = lambda provider: FakePipeline(table)
        nodes.require_models = lambda names: None
        target = torch.cat([image(0), torch.full((1, SIZE, SIZE, 1), 0.25)], dim=-1)
        images, _ = nodes.AlphaFaceFaceSwap().swap(source_image=image(SOURCE_SCENE), target_image=target,
                                                   **{**OLD_GRAPH_INPUTS, "on_missing_face": "pass through"})
        self.assertTrue(torch.equal(images, target))

    # ---- following one person through the batch --------------------------
    def test_without_tracking_the_largest_face_is_chosen_again_in_every_frame(self):
        _, _, masks = self.run_node([[(LEFT_BIG, ANNA), (RIGHT_SMALL, BEN)], [(LEFT_SMALL, ANNA), (RIGHT_BIG, BEN)]])
        self.assertSwapped(masks, 0, LEFT_BIG)
        self.assertSwapped(masks, 1, RIGHT_BIG)
        self.assertNotSwapped(masks, 1, LEFT_SMALL)

    def test_tracking_keeps_swapping_the_same_person_when_another_face_becomes_larger(self):
        _, _, masks = self.run_node([[(LEFT_BIG, ANNA), (RIGHT_SMALL, BEN)], [(LEFT_SMALL, ANNA), (RIGHT_BIG, BEN)]],
                                    face_tracking=True)
        self.assertSwapped(masks, 0, LEFT_BIG)
        self.assertSwapped(masks, 1, LEFT_SMALL)
        self.assertNotSwapped(masks, 1, RIGHT_BIG)

    def test_tracking_follows_the_person_to_a_different_position(self):
        _, _, masks = self.run_node([[(LEFT_BIG, ANNA), (RIGHT_SMALL, BEN)], [(LEFT_BIG, BEN), (RIGHT_SMALL, ANNA)]],
                                    face_tracking=True)
        self.assertSwapped(masks, 1, RIGHT_SMALL)
        self.assertNotSwapped(masks, 1, LEFT_BIG)

    def test_tracking_does_not_swap_someone_else_when_the_person_is_absent(self):
        targets, images, masks = self.run_node([[(LEFT_BIG, ANNA), (RIGHT_SMALL, BEN)], [(RIGHT_BIG, BEN)]],
                                               face_tracking=True, on_missing_face="pass through")
        self.assertSwapped(masks, 0, LEFT_BIG)
        self.assertUntouched(targets, images, masks, 1)

    def test_tracking_reports_the_frame_where_the_person_is_absent(self):
        with self.assertRaises(ValueError) as raised:
            self.run_node([[(LEFT_BIG, ANNA)], [(RIGHT_BIG, BEN)]], face_tracking=True)
        self.assertIn("batch index 1", str(raised.exception))

    def test_tracking_finds_the_person_again_after_frames_without_them(self):
        _, _, masks = self.run_node(
            [[(LEFT_BIG, ANNA), (RIGHT_SMALL, BEN)], [(RIGHT_BIG, BEN)], [(LEFT_SMALL, ANNA), (RIGHT_BIG, BEN)]],
            face_tracking=True, on_missing_face="pass through")
        self.assertSwapped(masks, 2, LEFT_SMALL)
        self.assertNotSwapped(masks, 2, RIGHT_BIG)

    def test_tracking_starts_at_the_first_frame_that_has_a_face(self):
        targets, images, masks = self.run_node(
            [[], [(LEFT_BIG, ANNA), (RIGHT_SMALL, BEN)], [(LEFT_SMALL, ANNA), (RIGHT_BIG, BEN)]],
            face_tracking=True, on_missing_face="pass through")
        self.assertUntouched(targets, images, masks, 0)
        self.assertSwapped(masks, 1, LEFT_BIG)
        self.assertSwapped(masks, 2, LEFT_SMALL)

    def test_tracking_follows_a_face_that_turns_away_gradually(self):
        # Each frame is 50 degrees from the one before (similarity 0.64), so the last frame is
        # at -0.17 from the first: only the frame-to-frame link keeps the person.
        scenes = [[(LEFT_BIG, unit(angle)), (RIGHT_SMALL, unit(angle + 180))] for angle in (0, 50, 100)]
        _, _, masks = self.run_node(scenes, face_tracking=True, tracking_similarity=0.5)
        for index in range(3):
            self.assertSwapped(masks, index, LEFT_BIG)

    def test_tracking_similarity_sets_how_alike_a_face_must_be(self):
        scenes = [[(LEFT_BIG, ANNA)], [(LEFT_BIG, BEN)]]  # similarity 0.20
        _, _, masks = self.run_node(scenes, face_tracking=True, tracking_similarity=0.1)
        self.assertSwapped(masks, 1, LEFT_BIG)
        targets, images, masks = self.run_node(scenes, face_tracking=True, tracking_similarity=0.3, on_missing_face="pass through")
        self.assertUntouched(targets, images, masks, 1)

    def test_tracking_leaves_selection_all_swapping_every_face(self):
        _, _, masks = self.run_node([[(LEFT_BIG, ANNA)], [(LEFT_SMALL, ANNA), (RIGHT_BIG, BEN)]],
                                    face_selection="all", face_tracking=True)
        self.assertSwapped(masks, 1, LEFT_SMALL)
        self.assertSwapped(masks, 1, RIGHT_BIG)

    # ---- existing API graphs ---------------------------------------------
    def test_every_required_input_is_one_an_existing_api_graph_already_sends(self):
        required = set(nodes.AlphaFaceFaceSwap.INPUT_TYPES()["required"])
        self.assertEqual(required - set(OLD_GRAPH_INPUTS) - {"source_image", "target_image"}, set())

    def test_the_video_options_are_offered_as_inputs(self):
        optional = nodes.AlphaFaceFaceSwap.INPUT_TYPES().get("optional", {})
        self.assertEqual(optional["on_missing_face"][0], ["error", "pass through"])
        self.assertEqual(optional["face_tracking"][0], "BOOLEAN")
        self.assertEqual(optional["tracking_similarity"][0], "FLOAT")


if __name__ == "__main__":
    unittest.main()
