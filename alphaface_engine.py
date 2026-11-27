"""AlphaFace ONNX face swap engine.

The inference pipeline behind the ComfyUI node in this folder. It has no ComfyUI or PyTorch
dependency, so it can also be imported on its own: frames are BGR uint8 numpy arrays and the
models run through onnxruntime.

Pipeline per image:
  yoloface_8n (face box) -> hrffa (68 landmarks) -> 5 landmarks
  source: align to 112px -> arcface_w600k_r50 -> raw 512-d embedding
  target: align to 256px or 512px -> alphaface_256 (target crop + source embedding) -> mask -> paste back
  optional: gpen_bfr_512 face restore, blended only where the swap mask wrote pixels

SwapOptions defaults reproduce the original 256px square-blend baseline. README.md lists the
model files and where to get them.
"""
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "models"
PROVIDERS = {"cuda": "CUDAExecutionProvider", "tensorrt": "TensorrtExecutionProvider", "cpu": "CPUExecutionProvider"}
CORE_MODELS = ("yoloface_8n", "hrffa", "arcface_w600k_r50", "alphaface_256")
MODEL_SIZE = 256  # native resolution of alphaface_256
PIXEL_BOOSTS = (256, 512)
OCCLUDERS = ("xseg_1", "xseg_2", "xseg_3")
PARSER = "bisenet_resnet_34"
RESTORERS = ("gpen_bfr_512",)
RESTORE_SIZE = 512  # crop resolution of the face restorers
# bisenet classes that count as "face": skin, brows, eyes, glasses, nose, mouth, lips.
# Hair (17), ears (7, 8), neck (14), clothing (16) and background are left out on purpose.
FACE_REGION_IDS = (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)

# Normalised 5-point alignment templates (eyes, nose, mouth corners).
TEMPLATE_ARCFACE_112_V2 = np.array([
    [0.34191607, 0.46157411],
    [0.65653393, 0.45983393],
    [0.50022500, 0.64050536],
    [0.37097589, 0.82469196],
    [0.63151696, 0.82325089],
])
TEMPLATE_ARCFACE_128 = np.array([
    [0.36167656, 0.40387734],
    [0.63696719, 0.40235469],
    [0.50019687, 0.56044219],
    [0.38710391, 0.72160547],
    [0.61507734, 0.72034453],
])
TEMPLATE_FFHQ_512 = np.array([
    [0.37691676, 0.46864664],
    [0.62285697, 0.46912813],
    [0.50123859, 0.61331904],
    [0.39308822, 0.72541100],
    [0.61150205, 0.72490465],
])


@dataclass
class SwapOptions:
    pixel_boost: int = 256      # crop resolution fed through the swapper: 256 (native) or 512
    mask: str = "box"           # "box" = square blend (baseline), "semantic" = parser + occlusion
    mask_blur: float = 0.3      # box mask: edge blur as a fraction of half the crop
    mask_erode: float = 2.0     # semantic mask: shrink radius, px at 256px crop scale
    mask_feather: float = 4.0   # semantic mask: inward feather sigma, px at 256px crop scale
    occluder: str = "xseg_1"    # xseg_1 | xseg_2 | xseg_3 | many (all three) | none
    restore: str = "none"       # face restorer run after the swap: none | gpen_bfr_512
    restore_blend: float = 1.0  # 0-1, how much of the restored face replaces the swapped one

    def __post_init__(self):
        if self.pixel_boost not in PIXEL_BOOSTS:
            raise ValueError(f"pixel_boost must be one of {PIXEL_BOOSTS}")
        if self.mask not in ("box", "semantic"):
            raise ValueError("mask must be 'box' or 'semantic'")
        if self.occluder not in OCCLUDERS + ("many", "none"):
            raise ValueError(f"occluder must be one of {OCCLUDERS + ('many', 'none')}")
        if self.restore not in RESTORERS + ("none",):
            raise ValueError(f"restore must be one of {RESTORERS + ('none',)}")
        if not 0.0 <= self.restore_blend <= 1.0:
            raise ValueError("restore_blend must be between 0 and 1")

    @property
    def occluder_names(self):
        if self.occluder == "none":
            return ()
        return OCCLUDERS if self.occluder == "many" else (self.occluder,)

    @property
    def mask_model_names(self):
        return (PARSER,) + self.occluder_names if self.mask == "semantic" else ()

    @property
    def restore_model_names(self):
        return () if self.restore == "none" else (self.restore,)

    @property
    def model_names(self):
        """Extra models this configuration needs beyond the four core ones."""
        return self.mask_model_names + self.restore_model_names


class Pipeline:
    def __init__(self, use_cpu=False, provider=None, model_dir=None, strict=False, preload_dlls=True, trt_cache_dir=None):
        """provider: "cuda" (default), "tensorrt" or "cpu"; use_cpu=True is shorthand for "cpu".
        model_dir: a folder, or a list of folders searched in order, holding the .onnx files.
        strict: raise when the requested provider cannot be loaded, instead of letting
        onnxruntime fall back to another one.
        preload_dlls: let onnxruntime load the CUDA/cuDNN DLLs shipped in the nvidia wheels or
        PyTorch before the first session is created.
        trt_cache_dir: where TensorRT engines are cached (default <model_dir>/trt_cache)."""
        self.provider = provider or ("cpu" if use_cpu else "cuda")
        if self.provider not in PROVIDERS:
            raise ValueError(f"provider must be one of {tuple(PROVIDERS)}")
        folders = [model_dir] if isinstance(model_dir, (str, Path)) else list(model_dir or [DEFAULT_MODEL_DIR])
        self.model_dirs = [Path(folder) for folder in folders]
        self.strict = strict
        self._provider_request = ["CPUExecutionProvider"]
        if self.provider != "cpu":
            # Load the CUDA/cuDNN DLLs from the nvidia wheels (or PyTorch) for onnxruntime.
            if preload_dlls and hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
            self._provider_request = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if self.provider == "tensorrt":
            cache = Path(trt_cache_dir or self.model_dirs[0] / "trt_cache")
            cache.mkdir(parents=True, exist_ok=True)
            self._provider_request.insert(0, ("TensorrtExecutionProvider", {
                "trt_engine_cache_enable": True, "trt_engine_cache_path": str(cache)}))
        self._sessions = {}
        self.run_times = {}  # model name -> accumulated seconds spent inside session.run
        self.batch_tiles = True  # run the pixel-boost sub-grids as one batch
        for name in CORE_MODELS:
            self.load(name)
        self.providers = self._sessions["alphaface_256"].get_providers()

    def model_path(self, name):
        for folder in self.model_dirs:
            path = folder / f"{name}.onnx"
            if path.is_file():
                return path
        raise FileNotFoundError(f"model file {name}.onnx not found in: " + ", ".join(str(folder) for folder in self.model_dirs))

    def load(self, name):
        """Create the session for a model if needed. Mask models are loaded on first use."""
        if name not in self._sessions:
            session = ort.InferenceSession(str(self.model_path(name)), providers=self._provider_request)
            active = session.get_providers()
            if self.strict and PROVIDERS[self.provider] not in active:
                raise RuntimeError(
                    f"onnxruntime could not load {PROVIDERS[self.provider]} for {name}.onnx "
                    f"(it offered {active}); refusing to fall back to another provider")
            self._sessions[name] = session
        return self._sessions[name]

    def _run(self, name, feeds):
        session = self.load(name)
        start = time.perf_counter()
        outputs = session.run(None, feeds)
        self.run_times[name] = self.run_times.get(name, 0.0) + time.perf_counter() - start
        return outputs

    # ---- detection -------------------------------------------------------
    def detect_boxes(self, frame, score_threshold=0.5, nms_threshold=0.4):
        """Return face boxes [x1, y1, x2, y2], largest first."""
        height, width = frame.shape[:2]
        scale = min(640 / height, 640 / width, 1.0)
        small = cv2.resize(frame, (int(width * scale), int(height * scale))) if scale < 1.0 else frame
        canvas = np.zeros((640, 640, 3), dtype=np.float32)
        canvas[:small.shape[0], :small.shape[1]] = small
        blob = canvas.transpose(2, 0, 1)[None] / 255.0
        detection = np.squeeze(self._run("yoloface_8n", {"input": blob})[0]).T  # (8400, 20)
        scores = detection[:, 4]
        keep = scores > score_threshold
        raw, scores = detection[keep, :4], scores[keep]
        if len(raw) == 0:
            return []
        boxes = np.stack([
            raw[:, 0] - raw[:, 2] / 2, raw[:, 1] - raw[:, 3] / 2,
            raw[:, 0] + raw[:, 2] / 2, raw[:, 1] + raw[:, 3] / 2,
        ], axis=1) / scale
        xywh = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes]
        indices = cv2.dnn.NMSBoxes(xywh, scores.tolist(), score_threshold, nms_threshold)
        boxes = [boxes[i] for i in np.array(indices).reshape(-1)]
        return sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)

    # ---- landmarks -------------------------------------------------------
    def landmarks_68(self, frame, box):
        scale = 256 / (max(box[2] - box[0], box[3] - box[1], 1) * 1.7)
        translation = (256 - np.array([box[0] + box[2], box[1] + box[3]]) * scale) * 0.5
        matrix = np.array([[scale, 0, translation[0]], [0, scale, translation[1]]])
        crop = cv2.warpAffine(frame, matrix, (256, 256))
        blob = crop[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        blob = ((blob - 0.5) / 0.5)[None]
        points = self._run("hrffa", {"input": blob})[0].reshape(-1, 2) * 256
        return cv2.transform(points.reshape(1, -1, 2), cv2.invertAffineTransform(matrix)).reshape(-1, 2)

    def landmark_5(self, frame, box):
        """The 5 alignment points (eye centres, nose tip, mouth corners) for one face box."""
        points = self.landmarks_68(frame, box)
        return np.array([
            points[36:42].mean(axis=0), points[42:48].mean(axis=0),
            points[30], points[48], points[54],
        ])

    def detect_faces(self, frame, score_threshold=0.5):
        """Detected faces as (box, 5-point landmarks) pairs, largest first; empty if none.
        Unlike find_faces this never assumes a face is present."""
        return [(box, self.landmark_5(frame, box)) for box in self.detect_boxes(frame, score_threshold)]

    def find_faces(self, frame):
        """Return a list of 5-point landmark arrays, largest face first."""
        boxes = self.detect_boxes(frame)
        detected = bool(boxes)
        if not boxes:
            # Pre-cropped face images can fill the frame so tightly that the detector
            # misses them; treat the whole image as the face in that case.
            height, width = frame.shape[:2]
            side = min(height, width) / 1.7
            boxes = [np.array([(width - side) / 2, (height - side) / 2, (width + side) / 2, (height + side) / 2])]
        return [self.landmark_5(frame, box) for box in boxes], detected

    # ---- identity --------------------------------------------------------
    def embedding(self, frame, landmark_5):
        matrix = estimate_matrix(landmark_5, TEMPLATE_ARCFACE_112_V2, 112)
        crop = cv2.warpAffine(frame, matrix, (112, 112), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_AREA)
        blob = (crop / 127.5 - 1)[:, :, ::-1].transpose(2, 0, 1).astype(np.float32)[None]
        # The swapper applies its own embedding mapping + normalisation, so pass the raw vector.
        return self._run("arcface_w600k_r50", {"input": blob})[0].reshape(1, -1)

    # ---- swap ------------------------------------------------------------
    def swap(self, frame, landmark_5, source_embedding, options=None, return_mask=False):
        """Swap one face. With default options this is the original 256px square-blend baseline."""
        options = options or SwapOptions()
        size = options.pixel_boost
        matrix = estimate_matrix(landmark_5, TEMPLATE_ARCFACE_128, size)
        crop = cv2.warpAffine(frame, matrix, (size, size), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_AREA)
        swapped = self._swap_crop(crop, source_embedding, size // MODEL_SIZE)

        if options.mask == "semantic":
            mask = self._semantic_mask(crop, options)
        else:
            mask = create_box_mask(size, options.mask_blur)

        result, back_mask = paste_back(frame, swapped, mask, matrix)
        if options.restore != "none":
            result = self._restore(result, landmark_5, matrix, mask, options)
        return (result, back_mask) if return_mask else result

    def _restore(self, frame, landmark_5, swap_matrix, swap_mask, options):
        """Run the face restorer on a 512px FFHQ-aligned crop of the swapped frame and blend it
        back only where the swap mask wrote pixels, so the mask's guarantees carry over."""
        matrix = estimate_matrix(landmark_5, TEMPLATE_FFHQ_512, RESTORE_SIZE)
        crop = cv2.warpAffine(frame, matrix, (RESTORE_SIZE, RESTORE_SIZE), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_AREA)
        blob = ((crop[:, :, ::-1] / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None].astype(np.float32)
        output = self._run(options.restore, {"input": blob})[0][0]
        restored = (((output.clip(-1, 1) + 1) / 2).transpose(1, 2, 0)[:, :, ::-1] * 255).astype(np.float32)

        # Affine that carries the swap crop into the restore crop: frame->restore after swap->frame.
        swap_to_restore = np.vstack([matrix, [0, 0, 1]]) @ np.linalg.inv(np.vstack([swap_matrix, [0, 0, 1]]))
        mask = cv2.warpAffine(swap_mask, swap_to_restore[:2], (RESTORE_SIZE, RESTORE_SIZE))
        mask = np.minimum(mask, create_box_mask(RESTORE_SIZE, options.mask_blur)) * options.restore_blend
        return paste_back(frame, restored, mask, matrix)[0]

    def _swap_crop(self, crop, source_embedding, boost_total):
        """Run the 256px swapper over a crop of side 256 * boost_total (BGR in, BGR float32 out)."""
        tiles = implode_pixel_boost(crop, boost_total)
        blob = (tiles[:, :, :, ::-1] / 255.0).transpose(0, 3, 1, 2).astype(np.float32)
        source = np.repeat(source_embedding.astype(np.float32), len(blob), axis=0)
        if len(blob) == 1 or self.batch_tiles:
            output = self._run("alphaface_256", {"target": blob, "source": source})[0]
        else:
            output = np.concatenate([
                self._run("alphaface_256", {"target": blob[i:i + 1], "source": source[i:i + 1]})[0]
                for i in range(len(blob))
            ])
        tiles = output.transpose(0, 2, 3, 1).clip(0, 1)[:, :, :, ::-1] * 255
        return explode_pixel_boost(tiles, boost_total).astype(np.float32)

    # ---- masks -----------------------------------------------------------
    def _semantic_mask(self, crop, options):
        """Face-only mask from the ORIGINAL target crop, so everything that is not visible
        face skin/features there (hair, ears, clothing, hands, objects) keeps its pixels."""
        mask = self._region_mask(crop)
        for name in options.occluder_names:
            mask = np.minimum(mask, self._occlusion_mask(crop, name))
        scale = crop.shape[0] / MODEL_SIZE
        return refine_mask(mask, options.mask_erode * scale, options.mask_feather * scale)

    def _region_mask(self, crop):
        size = crop.shape[0]
        blob = cv2.resize(crop, (512, 512))[:, :, ::-1].astype(np.float32) / 255.0
        blob = (blob - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        logits = self._run(PARSER, {"input": blob.transpose(2, 0, 1)[None]})[0][0]
        region = np.isin(logits.argmax(0), FACE_REGION_IDS).astype(np.float32)
        return (cv2.resize(region, (size, size)) > 0.5).astype(np.float32)

    def _occlusion_mask(self, crop, name):
        size = crop.shape[0]
        blob = cv2.resize(crop, (256, 256)).astype(np.float32)[None] / 255.0  # NHWC, BGR
        visible = self._run(name, {"input": blob})[0][0, :, :, 0].clip(0, 1)
        return (cv2.resize(visible, (size, size)) > 0.5).astype(np.float32)


def estimate_matrix(landmark_5, template, size):
    return cv2.estimateAffinePartial2D(landmark_5, template * size, method=cv2.RANSAC, ransacReprojThreshold=100)[0]


def paste_back(frame, crop, mask, matrix):
    """Blend a processed crop back into the frame through its mask.
    matrix is the frame->crop affine. Returns (result, mask in frame space)."""
    height, width = frame.shape[:2]
    inverse = cv2.invertAffineTransform(matrix)
    back = cv2.warpAffine(crop, inverse, (width, height), borderMode=cv2.BORDER_REPLICATE)
    back_mask = cv2.warpAffine(mask, inverse, (width, height)).clip(0, 1)[:, :, None]
    result = (frame * (1 - back_mask) + back * back_mask).clip(0, 255).astype(np.uint8)
    return result, back_mask[:, :, 0]


def implode_pixel_boost(crop, boost_total):
    """Split a (256*n)px crop into n*n interleaved 256px sub-grids (n = boost_total)."""
    tiles = crop.reshape(MODEL_SIZE, boost_total, MODEL_SIZE, boost_total, 3)
    return tiles.transpose(1, 3, 0, 2, 4).reshape(boost_total ** 2, MODEL_SIZE, MODEL_SIZE, 3)


def explode_pixel_boost(tiles, boost_total):
    """Inverse of implode_pixel_boost: weave the sub-grids back into one crop."""
    crop = tiles.reshape(boost_total, boost_total, MODEL_SIZE, MODEL_SIZE, 3)
    return crop.transpose(2, 0, 3, 1, 4).reshape(MODEL_SIZE * boost_total, MODEL_SIZE * boost_total, 3)


def create_box_mask(size, mask_blur):
    blur_amount = int(size * 0.5 * mask_blur)
    edge = max(blur_amount // 2, 1)
    mask = np.ones((size, size), dtype=np.float32)
    mask[:edge, :] = mask[-edge:, :] = 0
    mask[:, :edge] = mask[:, -edge:] = 0
    if blur_amount > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), blur_amount * 0.25)
    return mask


def refine_mask(mask, erode_px, feather_px):
    """Shrink a binary mask by erode_px, then feather it inward only: the result is zero
    everywhere the eroded mask was zero, so nothing outside the face region is blended."""
    radius = int(round(erode_px))
    if radius > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        mask = cv2.erode(mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if feather_px > 0:
        blurred = cv2.GaussianBlur(mask, (0, 0), feather_px, borderType=cv2.BORDER_CONSTANT)
        mask = (blurred.clip(0.5, 1) - 0.5) * 2
    return mask.astype(np.float32)
