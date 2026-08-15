"""Load converted CameraSquad components from MindSpore checkpoints."""

import json
import os

import mindspore as ms

from ..core.loader import load_model
from ..utils.state_dict_converters.wan_video_vae import (
    WanVideoVAEStateDictConverter,
)
from .wan_video_dit import WanModel
from .wan_video_text_encoder import WanTextEncoder
from .wan_video_vae import WanVideoVAE38


COMPONENT_CONFIGS = {
    "t5": {
        "model_name": "wan_video_text_encoder",
        "model_class": WanTextEncoder,
    },
    "dit": {
        "model_name": "wan_video_dit",
        "model_class": WanModel,
        "extra_kwargs": {
            "has_image_input": False,
            "patch_size": [1, 2, 2],
            "in_dim": 48,
            "dim": 3072,
            "ffn_dim": 14336,
            "freq_dim": 256,
            "text_dim": 4096,
            "out_dim": 48,
            "num_heads": 24,
            "num_layers": 30,
            "eps": 1e-6,
            "seperated_timestep": True,
            "require_clip_embedding": False,
            "require_vae_embedding": False,
            "fuse_vae_embedding_in_latents": True,
        },
    },
    "vae": {
        "model_name": "wan_video_vae",
        "model_class": WanVideoVAE38,
        "state_dict_converter": WanVideoVAEStateDictConverter,
    },
}


class ModelPool:
    def __init__(self):
        self.model = []
        self.model_name = []
        self.model_path = []

    @staticmethod
    def _component_from_manifest(path):
        paths = path if isinstance(path, list) else [path]
        components = set()
        for item in paths:
            manifest_path = str(item) + ".manifest.json"
            if not os.path.isfile(manifest_path):
                raise FileNotFoundError(
                    f"Converted checkpoint manifest not found: {manifest_path}"
                )
            with open(manifest_path, "r", encoding="utf-8") as file:
                components.add(json.load(file).get("component"))
        if len(components) != 1:
            raise ValueError(f"Checkpoint shards have inconsistent components: {components}")
        component = components.pop()
        if component not in COMPONENT_CONFIGS:
            raise ValueError(f"Unsupported MindSpore component: {component}")
        return component

    @staticmethod
    def default_vram_config():
        return {
            "offload_dtype": None,
            "offload_device": None,
            "onload_dtype": ms.bfloat16,
            "onload_device": "cpu",
            "preparing_dtype": ms.bfloat16,
            "preparing_device": "cpu",
            "computation_dtype": ms.bfloat16,
            "computation_device": "cpu",
        }

    def auto_load_model(
        self,
        path,
        vram_config=None,
        vram_limit=None,
        clear_parameters=False,
    ):
        del vram_limit
        component = self._component_from_manifest(path)
        config = COMPONENT_CONFIGS[component]
        vram_config = vram_config or self.default_vram_config()
        model = load_model(
            config["model_class"],
            path,
            config=config.get("extra_kwargs"),
            torch_dtype=vram_config["computation_dtype"],
            device=vram_config["computation_device"],
            state_dict_converter=config.get("state_dict_converter"),
        )
        if clear_parameters:
            self.clear_parameters(model)
        self.model.append(model)
        self.model_name.append(config["model_name"])
        self.model_path.append(path)
        print(f"Loaded converted MindSpore component: {component}")

    def fetch_model(self, model_name, index=None):
        matches = [
            (model, path)
            for model, path, name in zip(
                self.model, self.model_path, self.model_name
            )
            if name == model_name
        ]
        if not matches:
            print(f"No {model_name} models available. This is not an error.")
            return None
        models = [item[0] for item in matches]
        if len(models) == 1:
            return models[0]
        if isinstance(index, int):
            return models[:index]
        return models if index is not None else models[0]

    def clear_parameters(self, model):
        for child in model.name_cells().values():
            if child is not model:
                self.clear_parameters(child)
        for name in model._params:
            setattr(model, name, None)
