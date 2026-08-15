#!/usr/bin/env python
"""CameraSquad camera-controlled multiview video inference with MindSpore."""

import argparse
import json
import random
from pathlib import Path

import mindspore as ms
import numpy as np
from mindspore import mint, ops
from mindspore.mint.nn.functional import normalize as mint_normalize

from diffsynth_ms.core import ModelConfig, load_state_dict
from diffsynth_ms.core.data.operators import ImageCropAndResize, LoadVideo
from diffsynth_ms.pipelines.wan_video_guidance import WanVideoPipeline_CA
from diffsynth_ms.utils.data import save_video


NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走"
)

# Explicitly allow the two legacy checkpoint entries unused by this model.
CAMERASQUAD_UNUSED_CHECKPOINT_KEYS = {
    "cam_embedding.bias",
    "cam_embedding.weight",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference-video",
        default="examples/recammaster_case_000/input_video.mp4",
        help="Input reference video",
    )
    parser.add_argument(
        "--recammaster-camera-json",
        default="examples/recammaster_case_000/cameras/camera_extrinsics.json",
        help="ReCamMaster camera_extrinsics.json for compact examples",
    )
    parser.add_argument("--recammaster-focal-mm", type=float, default=24.0)
    parser.add_argument("--recammaster-input-cam", type=int, default=4)
    parser.add_argument(
        "--recammaster-target-cams",
        type=int,
        nargs="+",
        default=[1, 2, 5, 3, 8, 6],
    )
    parser.add_argument("--text-encoder", required=True, help="Converted Wan UMT5 .ckpt")
    parser.add_argument("--dit-path", required=True, nargs="+", help="Converted Wan DiT .ckpt shard(s)")
    parser.add_argument("--vae", required=True, help="Converted Wan VAE .ckpt")
    parser.add_argument("--checkpoint", default=None, help="Optional converted CameraSquad .ckpt")
    parser.add_argument("--output-dir", default="outputs_camerasquad")
    parser.add_argument("--tokenizer-model-id", default="Wan-AI/Wan2.2-TI2V-5B")
    parser.add_argument("--tokenizer-pattern", default="google/umt5-xxl/")
    parser.add_argument("--tokenizer-path", default=None, help="Local tokenizer directory")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num-frames", type=int, default=61)
    parser.add_argument("--num-views", type=int, default=6)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--device-target", default="Ascend")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--mode", choices=("pynative", "graph"), default="pynative")
    parser.add_argument("--negative-prompt", default=NEGATIVE_PROMPT)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--checkpoint-check-only",
        action="store_true",
        help="Load and diagnose the CameraSquad checkpoint, then exit before inference",
    )
    parser.add_argument("--disable-staged-offload", action="store_true")
    return parser.parse_args()


def require_files(paths):
    missing = [str(path) for path in paths if path and not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))


def parse_matrix(matrix_str):
    rows = matrix_str.strip().split("] [")
    matrix = []
    for row in rows:
        row = row.replace("[", "").replace("]", "")
        matrix.append(list(map(float, row.split())))
    return np.array(matrix)


def load_recammaster_trajectory(cam_data, cam_idx, num_frames):
    frame_indices = np.linspace(0, 80, num_frames, dtype=int)
    traj = [
        parse_matrix(cam_data[f"frame{idx}"][f"cam{cam_idx:02d}"])
        for idx in frame_indices
    ]
    traj = np.stack(traj).transpose(0, 2, 1)
    c2ws = []
    for c2w in traj:
        c2w = c2w[:, [1, 2, 0, 3]]
        c2w[:3, 1] *= -1.0
        c2w[:3, 3] /= 100.0
        c2ws.append(c2w)
    return np.stack(c2ws)


def relative_camera_matrices(input_pose, target_pose):
    return np.matmul(np.linalg.inv(input_pose[0]), target_pose)


def create_raymaps(pose, intrinsics, height, width):
    prefix_shape = pose.shape[:-2]
    num_frames = pose.shape[0]
    c2w = ms.Tensor(pose, dtype=ms.float32)
    fx, fy, cx, cy = mint.chunk(
        ms.Tensor(intrinsics, dtype=ms.float32), 4, dim=-1
    )
    inds = ops.broadcast_to(
        mint.arange(0, height * width).reshape((1, -1)),
        (num_frames, height * width),
    )
    i = inds % width + 0.5
    j = mint.div(inds, width, rounding_mode="floor") + 0.5
    u = i / cx
    v = j / cy
    zs = -mint.ones_like(i)
    xs = -(u - 1) * cx / fx * zs
    ys = (v - 1) * cy / fy * zs
    directions = mint.stack((xs, ys, zs), dim=-1)
    rays_d = mint_normalize(
        directions @ c2w[:, :3, :3].transpose(-1, -2), dim=-1
    )
    rays_o = c2w[..., :3, 3][..., None, :].expand_as(rays_d)
    rays_o = rays_o.reshape(*prefix_shape, height, width, 3)
    rays_d = rays_d.reshape(*prefix_shape, height, width, 3)
    return mint.cat(
        [
            rays_d,
            rays_o
            - (rays_o * rays_d).sum(axis=-1, keepdims=True) * rays_d,
        ],
        dim=-1,
    )


def build_recammaster_sample(args):
    with open(args.recammaster_camera_json, "r") as file:
        cam_data = json.load(file)

    sensor_size_mm = 23.76
    fx = (args.recammaster_focal_mm / sensor_size_mm) * args.width
    fy = (args.recammaster_focal_mm / sensor_size_mm) * args.height
    cx = args.width / 2.0
    cy = args.height / 2.0
    intrinsics = np.tile(
        np.array([fx, fy, cx, cy], dtype=np.float32)[None, :],
        (args.num_frames, 1),
    )
    intrinsics_full = ms.Tensor(
        [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=ms.float32
    )

    load_video = LoadVideo(
        num_frames=args.num_frames,
        frame_processor=ImageCropAndResize(
            args.height,
            args.width,
            args.height * args.width,
            16,
            16,
        ),
    )
    input_pose = load_recammaster_trajectory(
        cam_data, args.recammaster_input_cam, args.num_frames
    )
    batch = {
        "num_views": len(args.recammaster_target_cams),
        "input_video": load_video(
            data=args.reference_video, frame_wise=1.0, in_the_wild=True
        ),
        "guidance_video_latent_path": [
            args.reference_video + ".vae2.2.tensors.pth"
        ],
        "input_video_latent_path": [],
        "prompt": [],
        "rel_cam": [],
        "ray_map": [],
        "target_intrinsics": [],
    }

    latent_frames = (args.num_frames - 1) // 4 + 1
    for cam_idx in args.recammaster_target_cams:
        target_pose = load_recammaster_trajectory(
            cam_data, cam_idx, args.num_frames
        )
        rel_cam = relative_camera_matrices(input_pose, target_pose)
        ray_map = create_raymaps(rel_cam, intrinsics, args.height, args.width)
        ray_map = ray_map.transpose(3, 0, 1, 2).unsqueeze(0)
        ray_map = ops.interpolate(
            ray_map,
            size=(latent_frames, args.height // 16, args.width // 16),
            mode="trilinear",
            align_corners=False,
        ).squeeze(0)
        rel_cam = ops.interpolate(
            ms.Tensor(rel_cam, dtype=ms.float32).unsqueeze(0).unsqueeze(0),
            size=(latent_frames, 4, 4),
            mode="trilinear",
            align_corners=False,
        ).squeeze(0)
        batch["input_video_latent_path"].append(
            f"{args.output_dir}/target_cam{cam_idx:02d}.vae2.2.tensors.pth"
        )
        batch["prompt"].append("A dynamic and clear scene.")
        batch["rel_cam"].append(rel_cam)
        batch["ray_map"].append(ray_map)
        batch["target_intrinsics"].append(intrinsics_full)

    batch["ray_map"] = mint.stack(batch["ray_map"], dim=0)
    batch["rel_cam"] = mint.stack(batch["rel_cam"], dim=0).squeeze(1)
    batch["target_intrinsics"] = mint.stack(
        batch["target_intrinsics"], dim=0
    )
    batch["target_intrinsics"] = ops.tile(
        batch["target_intrinsics"].unsqueeze(1),
        (1, latent_frames, 1, 1),
    )
    return batch


def print_name_sample(label, names, limit=20):
    names = [str(name) for name in names]
    print(f"{label}_count={len(names)}", flush=True)
    for name in names[:limit]:
        print(f"{label}={name}", flush=True)


def diagnose_checkpoint_keys(model, state_dict):
    """Report raw checkpoint name and shape differences without modifying state."""
    model_parameters = model.parameters_dict()
    model_names = set(model_parameters)
    checkpoint_names = set(state_dict)
    exact_matches = sorted(model_names & checkpoint_names)
    model_only = sorted(model_names - checkpoint_names)
    checkpoint_only = sorted(checkpoint_names - model_names)
    shape_mismatches = sorted(
        name
        for name in exact_matches
        if tuple(model_parameters[name].shape) != tuple(state_dict[name].shape)
    )
    print(
        f"checkpoint_key_diagnostics model_parameters={len(model_names)} "
        f"checkpoint_parameters={len(checkpoint_names)} "
        f"exact_name_matches={len(exact_matches)} "
        f"exact_shape_matches={len(exact_matches) - len(shape_mismatches)}",
        flush=True,
    )
    print_name_sample("checkpoint_model_only_sample", model_only)
    print_name_sample("checkpoint_file_only_sample", checkpoint_only)
    print_name_sample("checkpoint_shape_mismatch_sample", shape_mismatches)


def normalize_checkpoint_state(model, state_dict, model_prefix="dit."):
    """Map checkpoint-local names to MindSpore model names and validate shapes."""
    model_parameters = model.parameters_dict()
    normalized = {}
    unmapped = []
    ignored = []
    shape_mismatches = []
    for source_name, value in state_dict.items():
        candidates = [source_name]
        if not source_name.startswith(model_prefix):
            candidates.append(model_prefix + source_name)
        target_name = next(
            (name for name in candidates if name in model_parameters), None
        )
        if target_name is None:
            if source_name in CAMERASQUAD_UNUSED_CHECKPOINT_KEYS:
                ignored.append(source_name)
                continue
            unmapped.append(source_name)
            continue
        if target_name in normalized:
            raise ValueError(
                f"Multiple checkpoint parameters map to {target_name}: {source_name}"
            )
        target_parameter = model_parameters[target_name]
        if tuple(target_parameter.shape) != tuple(value.shape):
            shape_mismatches.append(
                f"{source_name}->{target_name}: checkpoint={tuple(value.shape)} "
                f"model={tuple(target_parameter.shape)}"
            )
            continue
        normalized[target_name] = ms.Parameter(
            value.astype(target_parameter.dtype),
            name=target_name,
            requires_grad=False,
        )
    print(
        f"checkpoint_normalization mapped={len(normalized)} "
        f"ignored={len(ignored)} unmapped={len(unmapped)} "
        f"shape_mismatches={len(shape_mismatches)}",
        flush=True,
    )
    print_name_sample("checkpoint_normalization_ignored_sample", ignored)
    print_name_sample("checkpoint_normalization_unmapped_sample", unmapped)
    print_name_sample(
        "checkpoint_normalization_shape_mismatch_sample", shape_mismatches
    )
    if unmapped or shape_mismatches:
        raise ValueError(
            "CameraSquad checkpoint does not match the normalized DiT parameter "
            f"structure: unmapped={len(unmapped)} "
            f"shape_mismatches={len(shape_mismatches)}"
        )
    return normalized


def main():
    args = parse_args()
    if args.checkpoint_check_only and args.checkpoint is None:
        raise ValueError("--checkpoint-check-only requires --checkpoint")
    required_paths = [
        args.text_encoder,
        *args.dit_path,
        args.vae,
        args.checkpoint,
    ]
    if not args.checkpoint_check_only:
        required_paths.append(args.reference_video)
        required_paths.append(args.recammaster_camera_json)
    require_files(required_paths)
    if args.tokenizer_path and not Path(args.tokenizer_path).exists():
        raise FileNotFoundError(f"Tokenizer path not found: {args.tokenizer_path}")
    if args.check_only:
        print("check=ok framework=mindspore package=diffsynth_ms")
        return

    mode = ms.PYNATIVE_MODE if args.mode == "pynative" else ms.GRAPH_MODE
    ms.set_context(mode=mode, device_target=args.device_target, device_id=args.device_id)
    ms.set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = None
    if not args.checkpoint_check_only:
        print("[1/4] Loading dataset sample", flush=True)
        data = build_recammaster_sample(args)
    else:
        print("[1/4] Skipping dataset sample for checkpoint-only check", flush=True)

    print("[2/4] Loading Wan2.2 base models", flush=True)
    tokenizer_config = (
        ModelConfig(path=args.tokenizer_path)
        if args.tokenizer_path
        else ModelConfig(model_id=args.tokenizer_model_id, origin_file_pattern=args.tokenizer_pattern)
    )
    pipe = WanVideoPipeline_CA.from_pretrained(
        torch_dtype=ms.bfloat16,
        device=args.device_target,
        model_configs=[
            ModelConfig(path=args.text_encoder),
            ModelConfig(path=args.dit_path),
            ModelConfig(path=args.vae),
        ],
        tokenizer_config=tokenizer_config,
    )
    pipe.staged_offload_enabled = not args.disable_staged_offload
    pipe.staged_vae_checkpoint = args.vae

    print("[3/4] Loading CameraSquad checkpoint", flush=True)
    if args.checkpoint is None:
        print("checkpoint_loaded=False", flush=True)
    else:
        checkpoint_state = load_state_dict(args.checkpoint)
        diagnose_checkpoint_keys(pipe.dit, checkpoint_state)
        checkpoint_state = normalize_checkpoint_state(pipe.dit, checkpoint_state)
        not_loaded, not_used = ms.load_param_into_net(
            pipe.dit,
            checkpoint_state,
            strict_load=False,
        )
        print(
            f"checkpoint_loaded=True checkpoint_missing_keys={len(not_loaded)} "
            f"checkpoint_unexpected_keys={len(not_used)}",
            flush=True,
        )
        print_name_sample("checkpoint_missing_sample", not_loaded)
        print_name_sample("checkpoint_unexpected_sample", not_used)
        if not_used:
            raise ValueError(
                "Normalized CameraSquad checkpoint parameters were not loaded: "
                f"{not_used[:20]}"
            )

    if args.checkpoint_check_only:
        print("checkpoint_check=complete inference_skipped=True", flush=True)
        return

    print("[4/4] Running inference", flush=True)
    videos = pipe(
        prompt=data["prompt"],
        negative_prompt=args.negative_prompt,
        seed=args.seed,
        tiled=True,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        multiview_mode=True,
        ray_map=data["ray_map"].astype(ms.bfloat16),
        guidance_video=data["input_video"],
        input_video_latent_path=data["input_video_latent_path"],
        guidance_video_latent_path=data["guidance_video_latent_path"],
        cfg_scale=args.cfg_scale,
        has_seq=False,
        target_intrinsics=data["target_intrinsics"].astype(ms.bfloat16),
        rel_cam=data["rel_cam"].astype(ms.bfloat16),
        num_inference_steps=args.num_inference_steps,
    )
    for view_index, video in enumerate(videos):
        path = output_dir / f"output{view_index}.mp4"
        save_video(video, str(path), fps=args.fps, quality=5)
        print(f"saved={path}", flush=True)


if __name__ == "__main__":
    main()
