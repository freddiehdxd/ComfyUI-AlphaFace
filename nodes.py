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

# Where each model file is published (https://huggingface.co/facefusion/<repo>).
MODEL_REPOS = {
    "alphaface_256": "models-3.9.0", "hrffa": "models-3.9.0",
    "arcface_w600k_r50": "models-3.0.0", "yoloface_8n": "models-3.0.0",
    "bisenet_resnet_34": "models-3.0.0", "gpen_bfr_512": "models-3.0.0",
    "xseg_1": "models-3.1.0", "xseg_2": "models-3.1.0", "xseg_3": "models-3.2.0",
}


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
        wanted = "\n".join(f"  {name}.onnx  <-  https://huggingface.co/facefusion/{MODEL_REPOS[name]}/resolve/main/{name}.onnx"
                           for name in missing)
        raise FileNotFoundError(f"{NODE_NAME}: missing model file(s). Download them into {folders[-1]}:\n{wanted}\n"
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


def select_faces(faces, selection, index, where):
    """faces: (box, landmarks) pairs ordered largest to smallest."""
    if selection == "all":
        return faces
    if selection == "largest":
        return faces[:1]
    if selection == "first":  # left-most face
        return [min(faces, key=lambda face: (face[0][0], face[0][1]))]
    if index >= len(faces):
        raise ValueError(f"{NODE_NAME}: face index {index} requested in {where}, but only {len(faces)} face(s) "
                         f"were detected (indices count from 0, largest face first)")
    return [faces[index]]


def no_face_error(where, confidence):
    return ValueError(f"{NODE_NAME}: no face detected in {where} at detection_confidence {confidence:.2f}. "
                      f"Use an image with a visible face, or lower detection_confidence.")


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
        }}

    def swap(self, source_image, target_image, enabled, swapper, pixel_boost, detector, detection_confidence, landmarks,
             source_face_index, target_face_index, face_selection, mask_type, occluder, mask_erode, mask_feather,
             mask_blur, restoration, restoration_blend, execution_provider):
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
                    if not faces:
                        raise no_face_error(where, detection_confidence)
                    _, landmark_5 = select_faces(faces, "selected index", source_face_index, where)[0]
                    _embeddings[key] = pipeline.embedding(frame, landmark_5)
                    while len(_embeddings) > EMBEDDING_CACHE_SIZE:
                        _embeddings.popitem(last=False)
                local[index] = _embeddings[key]
            return local[index]

        start = time.perf_counter()
        images = torch.empty((batch, height, width, target_image.shape[-1]), dtype=torch.float32)
        masks = torch.zeros((batch, height, width), dtype=torch.float32)
        if target_image.shape[-1] > 3:  # keep the target's alpha channel
            images[..., 3:] = target_image[..., 3:]
        for index in range(batch):
            comfy.model_management.throw_exception_if_processing_interrupted()
            where = "target_image" if batch == 1 else f"target_image (batch index {index})"
            embedding = source_embedding(0 if sources == 1 else index)
            frame = to_frame(target_image[index])
            faces = pipeline.detect_faces(frame, detection_confidence)
            if not faces:
                raise no_face_error(where, detection_confidence)
            mask = masks[index].numpy()  # a view: writes land in the output tensor
            for _, landmark_5 in select_faces(faces, face_selection, target_face_index, where):
                frame, face_mask = pipeline.swap(frame, landmark_5, embedding, options, return_mask=True)
                np.maximum(mask, face_mask, out=mask)
            write_image(images, index, frame)
            progress.update(1)

        log.info("%s: %d frame(s), %.1f ms/frame on %s", NODE_NAME, batch,
                 (time.perf_counter() - start) * 1000 / batch, pipeline.providers[0])
        return (images, masks)


NODE_CLASS_MAPPINGS = {"AlphaFaceFaceSwap": AlphaFaceFaceSwap}
NODE_DISPLAY_NAME_MAPPINGS = {"AlphaFaceFaceSwap": NODE_NAME}
