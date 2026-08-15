#!/usr/bin/env python
"""Isolate the MindSpore Wan VAE with a reference-video round-trip test."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-video", required=True, help="Reference video used by CameraSquad inference")
    parser.add_argument("--vae", required=True, help="Converted Wan2.2 VAE .ckpt")
    parser.add_argument("--output-dir", default="outputs_vae_roundtrip")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num-frames", type=int, default=61)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--device-target", default="Ascend")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--mode", choices=("pynative", "graph"), default="pynative")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--tiled",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the source VAE spatial tiling path (use --no-tiled for full-frame)",
    )
    parser.add_argument("--tile-size", type=int, nargs=2, default=(30, 52), metavar=("H", "W"))
    parser.add_argument("--tile-stride", type=int, nargs=2, default=(15, 26), metavar=("H", "W"))
    return parser.parse_args()


def validate_args(args):
    reference_path = Path(args.reference_video)
    vae_path = Path(args.vae)
    if not reference_path.is_file():
        raise FileNotFoundError(f"Reference video not found: {reference_path}")
    if not vae_path.is_file():
        raise FileNotFoundError(f"VAE checkpoint not found: {vae_path}")
    if args.height <= 0 or args.width <= 0:
        raise ValueError("--height and --width must be positive")
    if args.height % 16 or args.width % 16:
        raise ValueError("--height and --width must be divisible by the VAE spatial factor 16")
    if args.num_frames <= 0 or args.num_frames % 4 != 1:
        raise ValueError("--num-frames must satisfy num_frames % 4 == 1 (for example 17 or 61)")
    if args.fps <= 0:
        raise ValueError("--fps must be positive")
    if min(*args.tile_size, *args.tile_stride) <= 0:
        raise ValueError("--tile-size and --tile-stride values must be positive")


def load_reference_frames(path, num_frames, height, width):
    # Match SuperSquadDataset_v2's in-the-wild reference-video loader exactly.
    from diffsynth_ms.core.data.operators import ImageCropAndResize, LoadVideo

    loader = LoadVideo(
        num_frames=num_frames,
        frame_processor=ImageCropAndResize(height, width, height * width, 16, 16),
    )
    return loader(str(path), frame_wise=1.0, in_the_wild=True)


def tensor_stats(tensor):
    array = tensor.asnumpy().astype(np.float32, copy=False)
    return {
        "shape": list(array.shape),
        "dtype": str(tensor.dtype),
        "finite": bool(np.isfinite(array).all()),
        "min": float(array.min()),
        "max": float(array.max()),
        "mean": float(array.mean()),
        "std": float(array.std()),
    }


def to_uint8_video(tensor):
    array = tensor.asnumpy().astype(np.float32, copy=False)
    if array.ndim != 5 or array.shape[0] != 1:
        raise ValueError(f"Expected B,C,T,H,W with B=1, got {array.shape}")
    array = np.transpose(array[0], (1, 2, 3, 0))
    return np.clip((array + 1.0) * 127.5, 0, 255).round().astype(np.uint8)


def reconstruction_metrics(source, reconstructed):
    source_f = source.astype(np.float32) / 127.5 - 1.0
    reconstructed_f = reconstructed.astype(np.float32) / 127.5 - 1.0
    difference = reconstructed_f - source_f
    mse = float(np.mean(np.square(difference)))
    rmse = math.sqrt(mse)
    psnr = float("inf") if rmse == 0 else 20.0 * math.log10(2.0 / rmse)
    source_channel_mean = source_f.mean(axis=(0, 1, 2))
    reconstructed_channel_mean = reconstructed_f.mean(axis=(0, 1, 2))
    return {
        "mae": float(np.mean(np.abs(difference))),
        "rmse": rmse,
        "psnr_db": psnr,
        "source_rgb_mean": source_channel_mean.tolist(),
        "reconstructed_rgb_mean": reconstructed_channel_mean.tolist(),
        "rgb_mean_delta": (reconstructed_channel_mean - source_channel_mean).tolist(),
    }


def save_video(path, frames, fps):
    imageio.mimsave(path, list(frames), fps=fps, quality=5, macro_block_size=None)


def main():
    args = parse_args()
    validate_args(args)
    import mindspore as ms

    from diffsynth_ms.core import ModelConfig
    from diffsynth_ms.pipelines.wan_video_guidance import WanVideoPipeline_CA

    mode = ms.PYNATIVE_MODE if args.mode == "pynative" else ms.GRAPH_MODE
    ms.set_context(mode=mode, device_target=args.device_target, device_id=args.device_id)
    ms.set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading and preprocessing reference video", flush=True)
    frames = load_reference_frames(
        args.reference_video,
        args.num_frames,
        args.height,
        args.width,
    )
    pipe = WanVideoPipeline_CA(device=args.device_target, torch_dtype=ms.bfloat16)
    source_tensor = pipe.preprocess_video(frames, torch_dtype=ms.bfloat16)

    print("[2/4] Loading converted VAE checkpoint", flush=True)
    model_pool = pipe.download_and_load_models([ModelConfig(path=args.vae)])
    vae = model_pool.fetch_model("wan_video_vae")
    if vae is None:
        raise RuntimeError(f"The MindSpore loader did not recognize {args.vae} as a Wan VAE")

    print("[3/4] Running VAE encode -> decode", flush=True)
    tile_size = tuple(args.tile_size)
    tile_stride = tuple(args.tile_stride)
    latent = vae.encode(
        source_tensor,
        device=pipe.device,
        tiled=args.tiled,
        tile_size=tile_size,
        tile_stride=tile_stride,
    ).astype(pipe.torch_dtype)
    reconstructed_tensor = vae.decode(
        latent,
        device=pipe.device,
        tiled=args.tiled,
        tile_size=tile_size,
        tile_stride=tile_stride,
    )
    if tuple(reconstructed_tensor.shape) != tuple(source_tensor.shape):
        raise ValueError(
            "VAE round-trip shape mismatch: "
            f"source={tuple(source_tensor.shape)}, reconstructed={tuple(reconstructed_tensor.shape)}"
        )

    source_stats = tensor_stats(source_tensor)
    latent_stats = tensor_stats(latent)
    reconstructed_stats = tensor_stats(reconstructed_tensor)
    if not latent_stats["finite"] or not reconstructed_stats["finite"]:
        raise FloatingPointError("VAE produced NaN or Inf; inspect metrics.json for tensor statistics")

    print("[4/4] Saving source, reconstruction, comparison, and metrics", flush=True)
    source_video = to_uint8_video(source_tensor)
    reconstructed_video = to_uint8_video(reconstructed_tensor)
    separator = np.full((source_video.shape[0], source_video.shape[1], 8, 3), 255, dtype=np.uint8)
    comparison_video = np.concatenate((source_video, separator, reconstructed_video), axis=2)

    source_path = output_dir / "source_processed.mp4"
    reconstructed_path = output_dir / "reconstructed.mp4"
    comparison_path = output_dir / "comparison_source_left_reconstruction_right.mp4"
    metrics_path = output_dir / "metrics.json"
    save_video(source_path, source_video, args.fps)
    save_video(reconstructed_path, reconstructed_video, args.fps)
    save_video(comparison_path, comparison_video, args.fps)
    Image.fromarray(source_video[0]).save(output_dir / "source_frame0.png")
    Image.fromarray(reconstructed_video[0]).save(output_dir / "reconstructed_frame0.png")
    Image.fromarray(comparison_video[0]).save(output_dir / "comparison_frame0.png")

    metrics = {
        "checkpoint": {
            "path": str(Path(args.vae).resolve()),
            "parameters": sum(1 for _ in vae.get_parameters()),
            "elements": int(sum(np.prod(parameter.shape) for parameter in vae.get_parameters())),
        },
        "execution": {
            "implementation": "diffsynth_ms",
            "dtype": "bfloat16",
            "tiled": args.tiled,
            "tile_size": list(tile_size),
            "tile_stride": list(tile_stride),
        },
        "source": source_stats,
        "latent": latent_stats,
        "reconstructed": reconstructed_stats,
        "reconstruction": reconstruction_metrics(source_video, reconstructed_video),
        "notes": [
            "The VAE is lossy, so small detail loss is expected.",
            "Regular stripes, strong RGB shifts, NaN/Inf, or spatial deformation are not expected.",
            "tiled=True runs the source VAE overlap-and-blend spatial tiling path.",
        ],
    }
    metrics_path.write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    print(
        "vae_roundtrip=ok "
        f"mae={metrics['reconstruction']['mae']:.6f} "
        f"psnr_db={metrics['reconstruction']['psnr_db']:.3f} "
        f"comparison={comparison_path} metrics={metrics_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
