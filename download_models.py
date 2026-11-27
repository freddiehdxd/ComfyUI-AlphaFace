"""Download the ONNX models for the AlphaFace Face Swap node.

Uses only the Python standard library, so any Python works, including ComfyUI's embedded one:

  python download_models.py              models for the node's default settings (about 1.2 GB)
  python download_models.py --all        also XSeg 2 and XSeg 3 (about 1.4 GB in total)
  python download_models.py --check      verify what is already there, download nothing
  python download_models.py --dir PATH   put the models somewhere else

When this folder sits in ComfyUI/custom_nodes/, the models go to ComfyUI/models/alphaface/.
Files that are already present and pass their checksum are skipped, an interrupted download
resumes where it stopped, and every file is verified against its published CRC32.
"""
import argparse
import sys
import urllib.error
import urllib.request
import zlib
from pathlib import Path

BASE_URL = "https://huggingface.co/facefusion/{repo}/resolve/main/{name}.onnx"
# name: (Hugging Face repository under facefusion/, size in bytes, CRC32, needed for)
MODELS = {
    "alphaface_256": ("models-3.9.0", 555624110, "e73fddf3", "swapper"),
    "hrffa": ("models-3.9.0", 35786177, "e3cb23a5", "landmarks"),
    "arcface_w600k_r50": ("models-3.0.0", 174388474, "1f5fefb8", "source identity"),
    "yoloface_8n": ("models-3.0.0", 12659761, "f9a0382f", "face detector"),
    "bisenet_resnet_34": ("models-3.0.0", 93632546, "35d17a50", "semantic mask"),
    "xseg_1": ("models-3.1.0", 70324286, "f207afe3", "occluder XSeg 1"),
    "gpen_bfr_512": ("models-3.0.0", 284340240, "30505711", "GPEN 512 restoration"),
    "xseg_2": ("models-3.1.0", 70324286, "1cae7137", "occluder XSeg 2"),
    "xseg_3": ("models-3.2.0", 70327709, "e99b694c", "occluder XSeg 3"),
}
OPTIONAL = ("xseg_2", "xseg_3")  # only needed for those occluder choices, or "combined"
CHUNK = 1 << 20


def model_url(name):
    return BASE_URL.format(repo=MODELS[name][0], name=name)


def default_directory():
    here = Path(__file__).resolve().parent
    if here.parent.name == "custom_nodes":
        return here.parent.parent / "models" / "alphaface"
    return None


def crc32_of(path):
    value = 0
    with open(path, "rb") as handle:
        while chunk := handle.read(CHUNK):
            value = zlib.crc32(chunk, value)
    return f"{value:08x}"


def is_valid(path, name):
    _, size, crc, _ = MODELS[name]
    return path.is_file() and path.stat().st_size == size and crc32_of(path) == crc


def download(name, directory):
    """Fetch one model into directory, resuming a partial file if there is one."""
    _, size, crc, _ = MODELS[name]
    target, partial = directory / f"{name}.onnx", directory / f"{name}.onnx.part"
    done = partial.stat().st_size if partial.is_file() else 0
    if done >= size:  # a stale or oversized partial file: start again
        partial.unlink()
        done = 0
    request = urllib.request.Request(model_url(name), headers={"User-Agent": "ComfyUI-AlphaFace-downloader"})
    if done:
        request.add_header("Range", f"bytes={done}-")
    with urllib.request.urlopen(request, timeout=60) as response:
        resumed = done and response.status == 206
        if not resumed:
            done = 0
        with open(partial, "ab" if resumed else "wb") as handle:
            while chunk := response.read(CHUNK):
                handle.write(chunk)
                done += len(chunk)
                print(f"\r  {name}.onnx  {done / 1e6:7.1f} / {size / 1e6:.1f} MB", end="", flush=True)
    print()
    actual = crc32_of(partial)
    if partial.stat().st_size != size or actual != crc:
        partial.unlink()
        raise ValueError(f"{name}.onnx failed verification (crc32 {actual}, expected {crc}); the partial file was removed")
    partial.replace(target)


def main():
    parser = argparse.ArgumentParser(description="Download the AlphaFace Face Swap models")
    parser.add_argument("--dir", help="folder to put the models in (default: ComfyUI/models/alphaface)")
    parser.add_argument("--all", action="store_true", help="also download the optional XSeg 2 and XSeg 3 occluders")
    parser.add_argument("--check", action="store_true", help="only verify the files that are present")
    args = parser.parse_args()

    directory = Path(args.dir) if args.dir else default_directory()
    if directory is None:
        parser.error("this folder is not inside ComfyUI/custom_nodes/, so pass --dir with the folder to use")
    names = [name for name in MODELS if args.all or name not in OPTIONAL]
    print(f"Model folder: {directory}")

    if args.check:
        missing = 0
        for name in MODELS:
            path = directory / f"{name}.onnx"
            state = "ok" if is_valid(path, name) else ("CORRUPT" if path.is_file() else "missing")
            optional = " (optional)" if name in OPTIONAL else ""
            print(f"  {name + '.onnx':26s} {state:8s} {MODELS[name][3]}{optional}")
            missing += state != "ok" and name not in OPTIONAL
        return 1 if missing else 0

    directory.mkdir(parents=True, exist_ok=True)
    failed = []
    for name in names:
        path = directory / f"{name}.onnx"
        if is_valid(path, name):
            print(f"  {name}.onnx  already present, checksum ok")
            continue
        if path.is_file():
            print(f"  {name}.onnx  present but wrong size or checksum, downloading again")
            path.unlink()
        try:
            download(name, directory)
        except (urllib.error.URLError, OSError, ValueError) as error:
            print(f"\n  FAILED {name}.onnx: {error}")
            failed.append(name)
    if failed:
        print(f"{len(failed)} file(s) failed: {', '.join(failed)}. Run the script again to retry; finished parts are kept.")
        return 1
    print("All models are in place.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
