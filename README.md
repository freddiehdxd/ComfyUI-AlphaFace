# ComfyUI-AlphaFace

A single ComfyUI node, **AlphaFace Face Swap**, that puts the face from one image onto another using the AlphaFace 256 ONNX model. It runs on onnxruntime only: ReActor, FaceFusion and InsightFace are not required.

The inference code is `alphaface_engine.py`, a self-contained ONNX pipeline with no ComfyUI or PyTorch dependency; `nodes.py` is a thin adapter around it.

## Install

1. Clone this repository into `ComfyUI/custom_nodes/`:

   ```
   git clone https://github.com/freddiehdxd/ComfyUI-AlphaFace ComfyUI/custom_nodes/ComfyUI-AlphaFace
   ```

2. Install the Python packages into the Python that runs ComfyUI. Most ComfyUI installs already have all three:

   ```
   python -m pip install -r ComfyUI/custom_nodes/ComfyUI-AlphaFace/requirements.txt
   ```

   For the portable build use `python_embeded\python.exe -m pip ...`. On a machine without an NVIDIA GPU install `onnxruntime` instead of `onnxruntime-gpu` and set `execution_provider` to `CPU`.
3. Download the models into `ComfyUI/models/alphaface/`:

   ```
   python ComfyUI/custom_nodes/ComfyUI-AlphaFace/download_models.py
   ```

4. Restart ComfyUI. The node appears under **AlphaFace**.

To keep the models somewhere else, add an `alphaface:` entry to ComfyUI's `extra_model_paths.yaml`:

```yaml
my_models:
  alphaface: D:/models/alphaface
```

## Models

All files are published by FaceFusion on Hugging Face. Put them, unrenamed, in `ComfyUI/models/alphaface/`.

| File | Repository | Size | Needed for | CRC32 |
|---|---|---|---|---|
| `alphaface_256.onnx` | `facefusion/models-3.9.0` | 556 MB | always (swapper) | `e73fddf3` |
| `hrffa.onnx` | `facefusion/models-3.9.0` | 36 MB | always (landmarks) | `e3cb23a5` |
| `arcface_w600k_r50.onnx` | `facefusion/models-3.0.0` | 174 MB | always (source identity) | `1f5fefb8` |
| `yoloface_8n.onnx` | `facefusion/models-3.0.0` | 13 MB | always (face detector) | `f9a0382f` |
| `bisenet_resnet_34.onnx` | `facefusion/models-3.0.0` | 94 MB | `mask_type` = semantic | `35d17a50` |
| `xseg_1.onnx` | `facefusion/models-3.1.0` | 70 MB | `occluder` = XSeg 1 or combined | `f207afe3` |
| `xseg_2.onnx` | `facefusion/models-3.1.0` | 70 MB | `occluder` = XSeg 2 or combined | `1cae7137` |
| `xseg_3.onnx` | `facefusion/models-3.2.0` | 70 MB | `occluder` = XSeg 3 or combined | `e99b694c` |
| `gpen_bfr_512.onnx` | `facefusion/models-3.0.0` | 284 MB | `restoration` = GPEN 512 | `30505711` |

`download_models.py` fetches them for you. It needs only the Python standard library, so ComfyUI's embedded Python works too (`python_embeded\python.exe` on the portable build):

| Command | What it does |
|---|---|
| `python download_models.py` | Downloads the seven files the default settings need (about 1.2 GB). |
| `python download_models.py --all` | Also downloads `xseg_2.onnx` and `xseg_3.onnx` (about 1.4 GB in total). |
| `python download_models.py --check` | Verifies the files already present and downloads nothing. |
| `python download_models.py --dir PATH` | Uses another folder, for example one listed in `extra_model_paths.yaml`. |

Files that are already present and pass their checksum are skipped, an interrupted download resumes where it stopped, and every file is checked against its published CRC32.

To download by hand instead, the URL for each file is `https://huggingface.co/<repository>/resolve/main/<file>`. With the default settings you need the four "always" files plus `bisenet_resnet_34.onnx`, `xseg_1.onnx` and `gpen_bfr_512.onnx`.

If a file is missing, the node stops with an error that names the file, the folder it looked in and the URL to fetch it from.

## Inputs

| Input | Default | Meaning |
|---|---|---|
| `source_image` | – | Face reference. One image, or a batch with exactly one image per target image. |
| `target_image` | – | Image or batch that receives the face. |
| `enabled` | true | Off: the target passes through untouched and the mask is empty. |
| `swapper` | AlphaFace 256 | Swap model. |
| `pixel_boost` | 256 | Crop resolution fed through the 256 px swapper. 512 runs four interleaved sub-grids: roughly twice the time for little visible gain. |
| `detector` | YOLOFace 8n | Face detector. |
| `detection_confidence` | 0.50 | Minimum detector score (0–1) for a face to count. |
| `landmarks` | HRFFA | 68-point landmark model used for alignment. |
| `source_face_index` | 0 | Which face of the source to use. Faces are counted from the largest. |
| `target_face_index` | 0 | Which target face to swap when `face_selection` is `selected index`. Counted from the largest. |
| `face_selection` | selected index | `first` = left-most face, `largest`, `selected index`, or `all` faces in the target. |
| `mask_type` | semantic | `semantic` replaces only visible face skin and features, so hair, ears, clothing, background and anything in front of the face keep their original pixels. `box` is a soft square blend. |
| `occluder` | XSeg 1 | Occlusion model used by the semantic mask: none, XSeg 1, XSeg 2, XSeg 3, or combined (all three, slower). |
| `mask_erode` | 2 | Semantic mask: shrink radius, in px at 256 px crop scale. |
| `mask_feather` | 4 | Semantic mask: inward feather, in px at 256 px crop scale. Feathering never extends outside the eroded face region. |
| `mask_blur` | 0.30 | Edge blur of the box mask, as a fraction of half the crop. Also bounds the restoration crop. |
| `restoration` | GPEN 512 | Face restorer run on the swapped face. It is blended only where the swap mask wrote pixels. |
| `restoration_blend` | 0.50 | Strength of the restored face (0–1). 0 skips restoration. |
| `execution_provider` | CUDA | CUDA, TensorRT or CPU. |
| `on_missing_face` | error | What to do with a target image where the face to swap is not found. `error` stops the run and names the image. `pass through` returns that image unchanged with an empty mask. |
| `face_tracking` | off | For batches: apply `face_selection` once, in the first image that has a face, then follow that same person through the rest of the batch. No effect when `face_selection` is `all`. |
| `tracking_similarity` | 0.35 | With `face_tracking`: how alike (0–1) a face must be to count as the tracked person. Raise it if someone else gets swapped, lower it if the person is missed. |

The last three are optional inputs: an API graph that does not send them gets the defaults, which is the behaviour the node had before they existed.

## Outputs

| Output | Meaning |
|---|---|
| `IMAGE` | The swapped image(s), same batch size and resolution as `target_image`. An alpha channel on the target is passed through. |
| `MASK` | The compositing mask per image: 1 where the swapped face fully replaced the target, 0 where the target is untouched. |

## Video

The node swaps a batch one image at a time, so a video is a batch of frames: connect a video loader (for example VideoHelperSuite's Load Video) to `target_image` and send `IMAGE` to a video writer. Two settings matter for video:

- **`on_missing_face` = `pass through`.** Frames without a face (a cutaway, a head turned away, a face the detector misses) are returned unchanged instead of stopping the run. The node logs which batch indices it passed through, and their mask is empty.
- **`face_tracking` = on**, when more than one person appears. Without it, `face_selection` is applied to every frame on its own, and "largest" or "selected index" can land on a different person from one frame to the next as people move. With it, the rule picks a person once and the node follows that person by face identity: it compares each face's ArcFace vector with the face it started on and with the last face it matched, and swaps the best match if its similarity reaches `tracking_similarity`. A frame where the person is not found is handled by `on_missing_face`.

Limits to know about:

- Tracking starts over with every execution. If a long video is fed in chunks, each chunk picks its person again from its own first frame.
- The person is recognised by identity, not position. After a cut to a very different view of the same person (a full profile, heavy occlusion) the similarity can fall below `tracking_similarity`, and those frames are treated as "face not found" until a more familiar view returns.
- Frames are swapped independently: there is no smoothing of landmarks or masks between frames.
- The whole batch is held in RAM as float tensors (input, output and mask): about 60 MB per 1080p frame. Load long videos in chunks.
- Tracking adds one ArcFace run per detected face per frame. On CUDA with two faces in frame that measured under 1 ms per frame.

## Behaviour to know about

- **A missing face is an error by default.** If no face reaches `detection_confidence` in the source, or in any target image, the node raises an error that says which input and which batch index. With `on_missing_face` = `pass through`, target images are returned unchanged instead; a source without a face is always an error.
- **Face indices** count from the largest face. Asking for an index that does not exist is treated like a missing face.
- **Execution provider is strict.** If the chosen provider cannot be loaded the node raises an error instead of falling back. A few operators inside the XSeg models have no CUDA kernel in onnxruntime and always run on the CPU; that is inside a CUDA session and is not a fallback of the node.
- **TensorRT** is not shipped with the node: it needs a TensorRT install that onnxruntime can find on the system path. It was tested with TensorRT 10.13.3 under onnxruntime-gpu 1.23.2. It builds an engine per model on first use and caches it in `<models folder>/trt_cache`. On the test machine the first execution took about 3.5 minutes; with the cache in place a fresh start took 9 seconds. Engines are tied to the TensorRT version and GPU, so they are rebuilt on another machine. Its output is close to, but not bit-identical with, CUDA.
- **The API pauses while models load.** ComfyUI's HTTP server does not answer while onnxruntime creates a session. That is a few seconds on CUDA the first time each model is used, and minutes for a first TensorRT build, so API clients need a generous timeout on their first call.
- **Models stay loaded.** ONNX sessions are created once per execution provider and kept for the life of the ComfyUI process. Their VRAM is held by onnxruntime, outside ComfyUI's model manager, so "unload models" in ComfyUI does not free it; restart ComfyUI to release it. Switching `execution_provider` loads a second set of sessions next to the first.
- **Images stay on the CPU.** ComfyUI hands the node CPU tensors; each frame is converted to 8-bit once, run through the pipeline, and written back once into a preallocated output batch. The only GPU transfers are onnxruntime's own model inputs and outputs.
- **The source face is cached.** The source's identity vector is cached by image content, so a source that stays the same across executions is detected and embedded once.
- **Reproducibility.** The same inputs give the same pixels in the same environment, apart from a possible 1-level (1/255) flicker in GPEN's output between process launches. Results depend slightly on which CUDA/cuDNN libraries onnxruntime ends up using: inside ComfyUI it uses PyTorch's, and a different onnxruntime or CUDA version shifts the landmark estimate by a few hundredths of a pixel. That changes edge pixels by a few levels with no visible difference.

## Validation and performance

The node was run through the ComfyUI API and compared with the same pipeline run standalone, outside ComfyUI. Measured on an RTX 5090 with ComfyUI 0.44, onnxruntime-gpu 1.23.2, TensorRT 10.13.3 and PyTorch 2.14 (CUDA 13), on 1.6-megapixel targets with one face:

| Check | Result |
|---|---|
| Node vs standalone on the same ONNX sessions, 8 setting/selection cases | bit-identical images and masks |
| Node via API vs standalone in a separate process with the same libraries, 36 image pairs | identical, except a 1-level difference on a few hundred pixels where GPEN is used |
| Node vs standalone under a different onnxruntime (1.32, CUDA 13 wheels) | up to 32 levels on edge pixels, image PSNR 57.8 dB or better |
| Latency, default settings, CUDA | 194 ms per frame (standalone pipeline in the same environment: 170 ms) |
| Latency, default settings, TensorRT | 164 ms per frame |
| Latency, default settings, CPU | about 1.3 s per frame |
| VRAM, default settings, CUDA | 5.0–6.0 GB added to the ComfyUI process over three runs (standalone process: 5.4 GB) |

The node's extra 24 ms per frame over the bare pipeline is the conversion between ComfyUI's float tensors and the 8-bit frames the pipeline works on.

The batch logic (`on_missing_face`, `face_tracking`) has unit tests that replace the ONNX pipeline with a stand-in, so they need no GPU, model files or ComfyUI, only the packages in `requirements.txt` and PyTorch:

```
python -m unittest discover -s tests -v
```

## Using it through the API

`examples/alphaface_api_workflow.json` is a ready-to-post graph (load two images, swap, save image and mask). Upload the images with `POST /upload/image`, then:

```
POST /prompt
{"prompt": <contents of alphaface_api_workflow.json>, "client_id": "any-string"}
```

Poll `GET /history/<prompt_id>` for the result. Errors (missing model, no face, unavailable provider) come back in the history entry as `execution_error` with the message in `exception_message`. The node needs no browser session or front-end extension.

## Consent and acceptable use

Face swapping creates images of people doing or wearing things they did not. Before using this node on a real person's face:

- Get that person's informed consent for the specific use, and keep a record of it. This applies to both the source face and the person in the target image.
- Do not create sexual, intimate, defamatory, harassing or deceptive content of real people. Do not use it on images of minors.
- Label swapped images as synthetic wherever they could be mistaken for real, and follow the disclosure, likeness and biometric-data laws that apply where you and your users are.
- If you expose this node behind a website or API, you are responsible for collecting consent from your users, for moderation, and for honouring removal requests.

The node does not check any of this for you.

## Licensing and commercial use

The code in this repository is MIT-licensed (see `LICENSE`). **The model weights are separate works with their own terms, and several are not licensed for commercial use.** As listed in FaceFusion's model metadata at the time of writing:

| Model | Origin | Licence listed |
|---|---|---|
| `alphaface_256` | AlphaFace | Non-Commercial |
| `arcface_w600k_r50` | InsightFace | Non-Commercial |
| `gpen_bfr_512` | yangxy (GPEN) | Non-Commercial |
| `yoloface_8n` | derronqi | GPL-3.0 |
| `xseg_1`, `xseg_2`, `xseg_3` | DeepFaceLab | GPL-3.0 |
| `hrffa` | PINTO0309 | MIT |
| `bisenet_resnet_34` | yakhyo | MIT |

The swapper and the identity model are both required and both listed as non-commercial, so **a paid product or service cannot use this node as-is without separate licences from those rights holders.** Verify each licence with its upstream source and take legal advice before any commercial deployment; this table is a summary, not legal advice.

## Acknowledgements

- [AlphaFace](https://github.com/andrewyu90/Alphaface_Official) by Yu et al. ("AlphaFace: High Fidelity and Real-time Face Swapper Robust to Facial Pose", arXiv:2601.16429) for the swap model.
- [FaceFusion](https://github.com/facefusion/facefusion) for publishing the ONNX models used here. The alignment templates, pixel-boost scheme and model pre/post-processing follow FaceFusion's conventions so that those models behave as intended.
