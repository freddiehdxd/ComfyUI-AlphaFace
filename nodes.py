"""ComfyUI node "AlphaFace Face Swap".

A thin adapter around alphaface_engine: it converts ComfyUI IMAGE tensors to the BGR uint8
frames the engine works on, picks faces, and keeps one engine (with its ONNX sessions) alive
per execution provider between runs. All inference, masking and restoration is the engine's.
"""
import hashlib
import logging
import os
import threading
import time
from collections import OrderedDict

import cv2
import numpy as np
import torch

from . import alphaface_engine as engine
from .download_models import model_url

log = logging.getLogger("AlphaFace")

NODE_NAME = "AlphaFace Face Swap"
MODEL_FOLDER = "alphaface"

# Widget label -> engine value.
SWAPPERS = {"AlphaFace 256": "alphaface_256"}
DETECTORS = {"YOLOFace 8n": "yoloface_8n"}
LANDMARKERS = {"HRFFA": "hrffa"}
OCCLUDERS = {"none": "none", "XSeg 1": "xseg_1", "XSeg 2": "xseg_2", "XSeg 3": "xseg_3", "combined": "many"}
RESTORERS = {"none": "none", "GPEN 512": "gpen_bfr_512"}
PROVIDERS = {"CUDA": "cuda", "TensorRT": "tensorrt", "CPU": "cpu"}
FACE_SELECTIONS = ("first", "largest", "selected index", "all")
MISSING_FACE = ("error", "pass through")


def model_folders():
    """Folders searched for the .onnx files: any `alphaface:` entry from extra_model_paths.yaml,
    then ComfyUI/models/alphaface."""
    import folder_paths
    folder_paths.add_model_folder_path(MODEL_FOLDER, os.path.join(folder_paths.models_dir, MODEL_FOLDER))
    return folder_paths.get_folder_paths(MODEL_FOLDER)


def require_models(names):
    """Raise one error naming every missing model file, where to put it and where to get it."""
    folders = model_folders()
    missing = [name for name in names if not any(os.path.isfile(os.path.join(folder, f"{name}.onnx")) for folder in folders)]
    if missing:
        wanted = "\n".join(f"  {name}.onnx  <-  {model_url(name)}" for name in missing)
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "download_models.py")
        raise FileNotFoundError(f"{NODE_NAME}: missing model file(s). Run `python \"{script}\" --all` to fetch them, "
                                f"or download them by hand into {folders[-1]}:\n{wanted}\n"
                                f"Searched: {', '.join(folders)}")


_pipelines = {}  # provider -> engine.Pipeline; sessions stay loaded between executions
_pipelines_lock = threading.Lock()


def get_pipeline(provider):
    with _pipelines_lock:
        if provider not in _pipelines:
            require_models(engine.CORE_MODELS)
            folders, start = model_folders(), time.perf_counter()
            try:
                try:
                    pipeline = engine.Pipeline(provider=provider, model_dir=folders, strict=True, preload_dlls=False)
                except Exception:
                    if provider == "cpu":
                        raise
                    # The CUDA DLLs were not found on the search path. Let onnxruntime load the
                    # ones shipped with PyTorch / the nvidia wheels and try once more.
                    pipeline = engine.Pipeline(provider=provider, model_dir=folders, strict=True, preload_dlls=True)
            except Exception as error:
                label = next(key for key, value in PROVIDERS.items() if value == provider)
                raise RuntimeError(
                    f"{NODE_NAME}: could not start the {label} execution provider, and will not fall back to "
                    f"another one. Check that onnxruntime-gpu matches your CUDA/cuDNN (and TensorRT) install, "
                    f"or choose a different execution_provider. Details: {error}") from error
            log.info("%s: loaded core models on %s in %.1f s", NODE_NAME, pipeline.providers[0], time.perf_counter() - start)
            _pipelines[provider] = pipeline
        return _pipelines[provider]


def to_frame(image):
    """One ComfyUI image ([H, W, C] float 0-1 RGB) -> contiguous BGR uint8 frame."""
    if image.shape[-1] < 3:
        raise ValueError(f"{NODE_NAME}: expected an RGB image, got {image.shape[-1]} channel(s)")
    # mul() allocates the only float temporary; the rest is in place on it (the input is not modified).
    rgb = image[..., :3].detach().cpu().mul(255.0).round_().clamp_(0, 255).to(torch.uint8).numpy()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def write_image(batch_tensor, index, frame):
    """Store a BGR uint8 frame into row `index` of a float RGB batch tensor, in place."""
    rgb = torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    batch_tensor[index, ..., :3] = rgb
    batch_tensor[index, ..., :3].div_(255.0)


_embeddings = OrderedDict()  # (image hash, confidence, face index, provider) -> source embedding
EMBEDDING_CACHE_SIZE = 32


def select_faces(faces, selection, index):
    """faces: (box, landmarks) pairs ordered largest to smallest. Returns the ones the rule picks:
    none when there is no face, or no face with the selected index."""
    if selection == "all":
        return faces
    if selection == "largest":
        return faces[:1]
    if selection == "first":  # left-most face
        return [min(faces, key=lambda face: (face[0][0], face[0][1]))] if faces else []
    return faces[index:index + 1]


def missing_face(faces, index, where, confidence):
    """Why select_faces picked nothing in `where`."""
    if not faces:
        return (f"{NODE_NAME}: no face detected in {where} at detection_confidence {confidence:.2f}. "
                f"Use an image with a visible face, or lower detection_confidence.")
    return (f"{NODE_NAME}: face index {index} requested in {where}, but only {len(faces)} face(s) "
            f"were detected (indices count from 0, largest face first).")


class PersonTracker:
    """Follows one person through a batch by face identity (cosine similarity of ArcFace vectors).

    A face is that person when it is similar enough to the face the track started on, or to the
    last face matched. The first link finds the person again after a cut or an absence; the
    second keeps a head that turns away gradually, whose similarity to the starting face fades."""

    def __init__(self, threshold):
        self.threshold = threshold
        self.anchor = self.latest = None
        self.best = None  # highest similarity seen by the last find(), for error messages

    @staticmethod
    def _unit(embedding):
        vector = np.asarray(embedding, np.float64).reshape(-1)
        return vector / max(np.linalg.norm(vector), 1e-12)

    @property
    def started(self):
        return self.anchor is not None

    def start(self, embedding):
        self.anchor = self.latest = self._unit(embedding)

    def find(self, embeddings):
        """Index of the tracked person among `embeddings`, or None when they are not there."""
        units = [self._unit(embedding) for embedding in embeddings]
        scores = [max(float(unit @ self.anchor), float(unit @ self.latest)) for unit in units]
        match = int(np.argmax(scores))
        self.best = scores[match]
        if self.best < self.threshold:
            return None
        self.latest = units[match]
        return match


def choose_target_faces(pipeline, frame, faces, selection, index, tracker, where, confidence):
    """The target faces to swap in one frame, and the reason when there are none: (faces, reason).

    Without a tracker the selection rule is applied to every frame on its own. With one, the
    rule picks a person in the first frame where it finds a face, and later frames swap
    whichever face is that person."""
    if tracker is None or not tracker.started:
        chosen = select_faces(faces, selection, index)
        if not chosen:
            return [], missing_face(faces, index, where, confidence)
        if tracker is not None:
            tracker.start(pipeline.embedding(frame, chosen[0][1]))
        return chosen, None
    if not faces:
        return [], missing_face(faces, index, where, confidence)
    match = tracker.find([pipeline.embedding(frame, landmark_5) for _, landmark_5 in faces])
    if match is None:
        return [], (f"{NODE_NAME}: the tracked face was not found in {where}: the closest of {len(faces)} face(s) "
                    f"has similarity {tracker.best:.2f}, below tracking_similarity {tracker.threshold:.2f}.")
    return [faces[match]], None


class AlphaFaceFaceSwap:
    CATEGORY = "AlphaFace"
    FUNCTION = "swap"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("IMAGE", "MASK")
    DESCRIPTION = ("Swaps the face from source_image onto target_image with the AlphaFace 256 ONNX model. "
                   "Returns the swapped image at the target's resolution and the mask of the pixels it changed.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "source_image": ("IMAGE", {"tooltip": "Face reference. One image, or one per target image."}),
            "target_image": ("IMAGE", {"tooltip": "Image (or batch) that receives the face."}),
            "enabled": ("BOOLEAN", {"default": True, "tooltip": "Off: the target passes through untouched."}),
            "swapper": (list(SWAPPERS), {"default": "AlphaFace 256"}),
            "pixel_boost": (["256", "512"], {"default": "256", "tooltip": "Crop resolution run through the 256px swapper. 512 runs four sub-grids: about twice the time for little extra detail."}),
            "detector": (list(DETECTORS), {"default": "YOLOFace 8n"}),
            "detection_confidence": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Minimum detector score for a face to count."}),
            "landmarks": (list(LANDMARKERS), {"default": "HRFFA"}),
            "source_face_index": ("INT", {"default": 0, "min": 0, "max": 99, "tooltip": "Which face of the source to use. 0 is the largest."}),
            "target_face_index": ("INT", {"default": 0, "min": 0, "max": 99, "tooltip": "Used when face_selection is 'selected index'. 0 is the largest face."}),
            "face_selection": (list(FACE_SELECTIONS), {"default": "selected index", "tooltip": "Which target face(s) to swap: first = left-most, largest, selected index, or all."}),
            "mask_type": (["semantic", "box"], {"default": "semantic", "tooltip": "semantic keeps original hair, ears, clothing and anything in front of the face. box is a soft square blend."}),
            "occluder": (list(OCCLUDERS), {"default": "XSeg 1", "tooltip": "Occlusion model for the semantic mask. combined runs all three (slower)."}),
            "mask_erode": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 64.0, "step": 0.5, "tooltip": "Semantic mask: shrink radius in px at 256px crop scale."}),
            "mask_feather": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 64.0, "step": 0.5, "tooltip": "Semantic mask: inward feather in px at 256px crop scale."}),
            "mask_blur": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Edge blur of the box mask (also bounds the restore crop)."}),
            "restoration": (list(RESTORERS), {"default": "GPEN 512", "tooltip": "Face restorer applied to the swapped face only."}),
            "restoration_blend": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Strength of the restored face. 0 turns it off."}),
            "execution_provider": (list(PROVIDERS), {"default": "CUDA", "tooltip": "Where the ONNX models run. Never falls back silently: an unavailable provider is an error."}),
        }, "optional": {  # optional so API graphs written before these existed keep running
            "on_missing_face": (list(MISSING_FACE), {"default": "error", "tooltip": "A target image where the face to swap is not found: stop with an error, or pass that image through unchanged with an empty mask (for video)."}),
            "face_tracking": ("BOOLEAN", {"default": False, "tooltip": "For batches (video): apply face_selection once, in the first image that has a face, then follow that same person through the rest of the batch. No effect when face_selection is 'all'."}),
            "tracking_similarity": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "face_tracking: how alike (0-1) a face must be to count as the tracked person. Raise it if someone else gets swapped, lower it if the person is missed."}),
        }}

    def swap(self, source_image, target_image, enabled, swapper, pixel_boost, detector, detection_confidence, landmarks,
             source_face_index, target_face_index, face_selection, mask_type, occluder, mask_erode, mask_feather,
             mask_blur, restoration, restoration_blend, execution_provider,
             on_missing_face="error", face_tracking=False, tracking_similarity=0.35):
        batch, height, width = target_image.shape[:3]
        if not enabled:
            return (target_image, torch.zeros((batch, height, width), dtype=torch.float32))

        sources = source_image.shape[0]
        if sources not in (1, batch):
            raise ValueError(f"{NODE_NAME}: source_image has {sources} images and target_image has {batch}. "
                             f"Provide one source image, or exactly one per target image.")

        restore = RESTORERS[restoration] if restoration_blend > 0 else "none"
        options = engine.SwapOptions(
            pixel_boost=int(pixel_boost), mask=mask_type, mask_blur=mask_blur, mask_erode=mask_erode,
            mask_feather=mask_feather, occluder=OCCLUDERS[occluder], restore=restore, restore_blend=restoration_blend)
        pipeline = get_pipeline(PROVIDERS[execution_provider])
        require_models(options.model_names)
        for name in options.model_names:
            pipeline.load(name)

        import comfy.model_management
        import comfy.utils
        progress = comfy.utils.ProgressBar(batch)

        local = {}

        def source_embedding(index):
            """Identity vector of the chosen source face. Cached by image content, so a source
            that stays the same across executions is detected and embedded only once."""
            if index not in local:
                where = "source_image" if sources == 1 else f"source_image (batch index {index})"
                frame = to_frame(source_image[index])
                key = (hashlib.sha1(frame).hexdigest(), frame.shape, detection_confidence, source_face_index, pipeline.provider)
                if key in _embeddings:
                    _embeddings.move_to_end(key)
                else:
                    faces = pipeline.detect_faces(frame, detection_confidence)
                    chosen = select_faces(faces, "selected index", source_face_index)
                    if not chosen:
                        raise ValueError(missing_face(faces, source_face_index, where, detection_confidence))
                    _embeddings[key] = pipeline.embedding(frame, chosen[0][1])
                    while len(_embeddings) > EMBEDDING_CACHE_SIZE:
                        _embeddings.popitem(last=False)
                local[index] = _embeddings[key]
            return local[index]

        start = time.perf_counter()
        images = torch.empty((batch, height, width, target_image.shape[-1]), dtype=torch.float32)
        masks = torch.zeros((batch, height, width), dtype=torch.float32)
        if target_image.shape[-1] > 3:  # keep the target's alpha channel
            images[..., 3:] = target_image[..., 3:]
        tracker = PersonTracker(tracking_similarity) if face_tracking and face_selection != "all" else None
        unswapped = []  # batch indices passed through because the face was not found
        for index in range(batch):
            comfy.model_management.throw_exception_if_processing_interrupted()
            where = "target_image" if batch == 1 else f"target_image (batch index {index})"
            embedding = source_embedding(0 if sources == 1 else index)
            frame = to_frame(target_image[index])
            faces = pipeline.detect_faces(frame, detection_confidence)
            chosen, reason = choose_target_faces(pipeline, frame, faces, face_selection, target_face_index,
                                                 tracker, where, detection_confidence)
            if chosen:
                mask = masks[index].numpy()  # a view: writes land in the output tensor
                for _, landmark_5 in chosen:
                    frame, face_mask = pipeline.swap(frame, landmark_5, embedding, options, return_mask=True)
                    np.maximum(mask, face_mask, out=mask)
                write_image(images, index, frame)
            elif on_missing_face == "pass through":
                images[index, ..., :3] = target_image[index, ..., :3]  # the original pixels, not an 8-bit round trip
                unswapped.append(index)
            else:
                raise ValueError(f"{reason} To leave such images unswapped instead, set on_missing_face to 'pass through'.")
            progress.update(1)

        if unswapped:
            listed = ", ".join(str(index) for index in unswapped[:20]) + (", ..." if len(unswapped) > 20 else "")
            log.warning("%s: face not found in %d of %d image(s), passed through unswapped (batch index %s)",
                        NODE_NAME, len(unswapped), batch, listed)
        log.info("%s: %d frame(s), %.1f ms/frame on %s", NODE_NAME, batch,
                 (time.perf_counter() - start) * 1000 / batch, pipeline.providers[0])
        return (images, masks)


NODE_CLASS_MAPPINGS = {"AlphaFaceFaceSwap": AlphaFaceFaceSwap}
NODE_DISPLAY_NAME_MAPPINGS = {"AlphaFaceFaceSwap": NODE_NAME}
