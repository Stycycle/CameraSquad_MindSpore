"""Direct MindSpore migration of diffsynth/diffusion/base_pipeline.py."""

from __future__ import annotations

from PIL import Image
import mindspore as ms
from mindspore import mint, nn, ops
import numpy as np
from typing import Union

class PipelineUnit:
    def __init__(
        self,
        seperate_cfg: bool = False,
        take_over: bool = False,
        input_params: tuple[str] = None,
        output_params: tuple[str] = None,
        input_params_posi: dict[str, str] = None,
        input_params_nega: dict[str, str] = None,
        onload_model_names: tuple[str] = None
    ):
        self.seperate_cfg = seperate_cfg
        self.take_over = take_over
        self.input_params = input_params
        self.output_params = output_params
        self.input_params_posi = input_params_posi
        self.input_params_nega = input_params_nega
        self.onload_model_names = onload_model_names

    def fetch_input_params(self):
        params = []
        if self.input_params is not None:
            for param in self.input_params:
                params.append(param)
        if self.input_params_posi is not None:
            for _, param in self.input_params_posi.items():
                params.append(param)
        if self.input_params_nega is not None:
            for _, param in self.input_params_nega.items():
                params.append(param)
        params = sorted(list(set(params)))
        return params

    def fetch_output_params(self):
        params = []
        if self.output_params is not None:
            for param in self.output_params:
                params.append(param)
        return params

    def process(self, pipe, **kwargs) -> dict:
        return {}

    def post_process(self, pipe, **kwargs) -> dict:
        return {}


class BasePipeline(nn.Cell):

    def __init__(
        self,
        device="cuda", torch_dtype=ms.float16,
        height_division_factor=64, width_division_factor=64,
        time_division_factor=None, time_division_remainder=None,
    ):
        super().__init__()
        # The device and torch_dtype is used for the storage of intermediate variables, not models.
        self.device = device
        self.torch_dtype = torch_dtype
        # The following parameters are used for shape check.
        self.height_division_factor = height_division_factor
        self.width_division_factor = width_division_factor
        self.time_division_factor = time_division_factor
        self.time_division_remainder = time_division_remainder
        # VRAM management
        self.vram_management_enabled = False
        # Pipeline Unit Runner
        self.unit_runner = PipelineUnitRunner()
        # LoRA Loader
        self.lora_loader = None


    def to(self, *args, **kwargs):
        dtype = kwargs.get("dtype")
        if dtype is None and args:
            dtype = args[0]
        if dtype is not None:
            self.torch_dtype = dtype
            self.to_float(dtype)
        return self


    def check_resize_height_width(self, height, width, num_frames=None):
        # Shape check
        if height % self.height_division_factor != 0:
            height = (height + self.height_division_factor - 1) // self.height_division_factor * self.height_division_factor
            print(f"height % {self.height_division_factor} != 0. We round it up to {height}.")
        if width % self.width_division_factor != 0:
            width = (width + self.width_division_factor - 1) // self.width_division_factor * self.width_division_factor
            print(f"width % {self.width_division_factor} != 0. We round it up to {width}.")
        if num_frames is None:
            return height, width
        else:
            if num_frames % self.time_division_factor != self.time_division_remainder:
                num_frames = (num_frames + self.time_division_factor - 1) // self.time_division_factor * self.time_division_factor + self.time_division_remainder
                print(f"num_frames % {self.time_division_factor} != {self.time_division_remainder}. We round it up to {num_frames}.")
            return height, width, num_frames


    def preprocess_image(self, image, torch_dtype=None, device=None, pattern="B C H W", min_value=-1, max_value=1):
        # Transform a PIL.Image to ms.Tensor
        image = ms.Tensor(np.array(image, dtype=np.float32))
        image = image.astype(torch_dtype or self.torch_dtype)
        image = image * ((max_value - min_value) / 255) + min_value
        source_axes = ["H", "W", "C"]
        if "B" in pattern.split():
            image = image.unsqueeze(0)
            source_axes.insert(0, "B")
        image = image.transpose(tuple(source_axes.index(axis) for axis in pattern.split()))
        return image


    def preprocess_video(self, video, torch_dtype=None, device=None, pattern="B C T H W", min_value=-1, max_value=1):
        # Transform a list of PIL.Image to ms.Tensor
        video = [self.preprocess_image(image, torch_dtype=torch_dtype, device=device, min_value=min_value, max_value=max_value) for image in video]
        video = ops.stack(video, axis=pattern.index("T") // 2)
        return video

    # def preprocess_multivideo(self, videos, torch_dtype=None, device=None, pattern="B C T H W", min_value=-1, max_value=1):
    #     # Transform a list of PIL.Image to ms.Tensor
    #     video = [
    #         [self.preprocess_image(image, torch_dtype=torch_dtype, device=device, min_value=min_value, max_value=max_value) for image in video]
    #         for video in videos
    #     ]
    #     video = ops.stack(video, axis=pattern.index("T") // 2)
    #     return video
    def preprocess_multivideo(self, video_list, torch_dtype=None, device=None, pattern="B C T H W", min_value=-1, max_value=1):
        # Initialize a list to hold processed videos
        processed_videos = []
        # print(len(video_list))
        for video in video_list:
            # Transform each video (which is a list of frames) into a tensor
            processed_video = [self.preprocess_image(image, torch_dtype=torch_dtype, device=device, min_value=min_value, max_value=max_value) for image in video]
            # Stack the frames into a tensor
            processed_video = ops.stack(processed_video, axis=pattern.index("T") // 2).squeeze(0)
            processed_videos.append(processed_video)

        # Stack all processed videos into a single tensor
        final_output = ops.stack(processed_videos, axis=0)
        # final_output = ops.stack(processed_videos, axis=0).squeeze(0)  # 0 for batch dimension
        # print(final_output.shape)
        return final_output
    def vae_output_to_image(self, vae_output, pattern="B C H W", min_value=-1, max_value=1):
        # Transform a ms.Tensor to PIL.Image
        if pattern != "H W C":
            axes = pattern.split()
            reduce_axes = tuple(i for i, axis in enumerate(axes) if axis not in ("H", "W", "C"))
            if reduce_axes:
                vae_output = vae_output.mean(axis=reduce_axes)
                axes = [axis for axis in axes if axis in ("H", "W", "C")]
            vae_output = vae_output.transpose(tuple(axes.index(axis) for axis in ("H", "W", "C")))
        image = ((vae_output - min_value) * (255 / (max_value - min_value))).clip(0, 255)
        image = image.astype(ms.uint8)
        image = Image.fromarray(image.asnumpy())
        return image


    def vae_output_to_video(self, vae_output, pattern="B C T H W", min_value=-1, max_value=1):
        # Transform a ms.Tensor to list of PIL.Image
        if pattern != "T H W C":
            axes = pattern.split()
            reduce_axes = tuple(i for i, axis in enumerate(axes) if axis not in ("T", "H", "W", "C"))
            if reduce_axes:
                vae_output = vae_output.mean(axis=reduce_axes)
                axes = [axis for axis in axes if axis in ("T", "H", "W", "C")]
            vae_output = vae_output.transpose(tuple(axes.index(axis) for axis in ("T", "H", "W", "C")))
        video = [self.vae_output_to_image(image, pattern="H W C", min_value=min_value, max_value=max_value) for image in vae_output]
        return video
    def batch_vae_output_to_video(self, vae_output, pattern="B C T H W", min_value=-1, max_value=1):
        # Transform a ms.Tensor to list of videos (batch of frame lists)
        if pattern != "B T H W C":
            # Rearrange to B T H W C format without reducing
            axes = pattern.split()
            vae_output = vae_output.transpose(tuple(axes.index(axis) for axis in ("B", "T", "H", "W", "C")))

        # Convert to list of videos
        videos = []
        for batch_idx in range(vae_output.shape[0]):  # Iterate over batch dimension
            video_frames = []
            for frame_idx in range(vae_output.shape[1]):  # Iterate over time dimension
                frame = vae_output[batch_idx, frame_idx]
                frame_image = self.vae_output_to_image(frame, pattern="H W C", min_value=min_value, max_value=max_value)
                video_frames.append(frame_image)
            videos.append(video_frames)

        return videos

    def load_models_to_device(self, model_names):
        if self.vram_management_enabled:
            # offload models
            for name, model in self.cells_and_names():
                if name not in model_names:
                    if hasattr(model, "vram_management_enabled") and model.vram_management_enabled:
                        if hasattr(model, "offload"):
                            model.offload()
                        else:
                            for _, module in model.cells_and_names():
                                if hasattr(module, "offload"):
                                    module.offload()
            if hasattr(ms, "hal") and hasattr(ms.hal, "empty_cache"):
                ms.hal.empty_cache()
            # onload models
            for name, model in self.cells_and_names():
                if name in model_names:
                    if hasattr(model, "vram_management_enabled") and model.vram_management_enabled:
                        if hasattr(model, "onload"):
                            model.onload()
                        else:
                            for _, module in model.cells_and_names():
                                if hasattr(module, "onload"):
                                    module.onload()


    def generate_noise(self, shape, seed=None, rand_device="cpu", rand_torch_dtype=ms.float32, device=None, torch_dtype=None):
        # Initialize Gaussian noise
        del rand_device, device
        if seed is not None:
            ms.set_seed(seed)
        noise = mint.randn(tuple(shape), dtype=rand_torch_dtype)

        import hashlib

        noise_np = noise.astype(ms.float32).asnumpy()
        checksum = hashlib.sha256(noise_np.tobytes()).hexdigest()
        print(
            f"noise_source=mindspore_mint_randn seed={seed} shape={tuple(shape)} "
            f"mean={float(noise_np.mean()):.8g} std={float(noise_np.std()):.8g} "
            f"sha256={checksum}",
            flush=True,
        )
        return noise.astype(torch_dtype or self.torch_dtype)


    def get_vram(self):
        return 0.0

    def get_module(self, model, name):
        if "." in name:
            name, suffix = name[:name.index(".")], name[name.index(".") + 1:]
            if name.isdigit():
                return self.get_module(model[int(name)], suffix)
            else:
                return self.get_module(getattr(model, name), suffix)
        else:
            return getattr(model, name)

    def freeze_except(self, model_names):
        self.set_train(False)
        for parameter in self.get_parameters():
            parameter.requires_grad = False
        for name in model_names:
            module = self.get_module(self, name)
            if module is None:
                print(f"No {name} models in the pipeline. We cannot enable training on the model. If this occurs during the data processing stage, it is normal.")
                continue
            module.set_train(True)
            for parameter in module.get_parameters():
                parameter.requires_grad = True

    def enable_train(self, model_names):
        for name in model_names:
            module = self.get_module(self, name)
            if module is None:
                print(f"No {name} models in the pipeline. We cannot enable training on the model. If this occurs during the data processing stage, it is normal.")
                continue
            module.set_train(True)
            for parameter in module.get_parameters():
                parameter.requires_grad = True

    def blend_with_mask(self, base, addition, mask):
        return base * (1 - mask) + addition * mask


    def step(self, scheduler, latents, progress_id, noise_pred, input_latents=None, inpaint_mask=None, **kwargs):
        timestep = scheduler.timesteps[progress_id]
        if inpaint_mask is not None:
            noise_pred_expected = scheduler.return_to_timestep(scheduler.timesteps[progress_id], latents, input_latents)
            noise_pred = self.blend_with_mask(noise_pred_expected, noise_pred, inpaint_mask)
        latents_next = scheduler.step(noise_pred, timestep, latents)
        return latents_next


    def split_pipeline_units(self, model_names: list[str]):
        return PipelineUnitGraph().split_pipeline_units(self.units, model_names)


    def flush_vram_management_device(self, device):
        for _, module in self.cells_and_names():
            if all(hasattr(module, name) for name in (
                "offload_device", "onload_device", "preparing_device", "computation_device"
            )):
                module.offload_device = device
                module.onload_device = device
                module.preparing_device = device
                module.computation_device = device


    def load_lora(
        self,
        module: nn.Cell,
        lora_config: Union[ModelConfig, str] = None,
        alpha=1,
        hotload=None,
        state_dict=None,
    ):
        if self.lora_loader is None:
            raise NotImplementedError("LoRA loading is not part of CameraSquad inference")
        if state_dict is None:
            from ..core import load_state_dict
            if isinstance(lora_config, str):
                lora = load_state_dict(lora_config, torch_dtype=self.torch_dtype, device=self.device)
            else:
                lora_config.download_if_necessary()
                lora = load_state_dict(lora_config.path, torch_dtype=self.torch_dtype, device=self.device)
        else:
            lora = state_dict
        lora_loader = self.lora_loader(torch_dtype=self.torch_dtype, device=self.device)
        lora = lora_loader.convert_state_dict(lora)
        if hotload is None:
            hotload = hasattr(module, "vram_management_enabled") and getattr(module, "vram_management_enabled")
        if hotload:
            if not (hasattr(module, "vram_management_enabled") and getattr(module, "vram_management_enabled")):
                raise ValueError("VRAM Management is not enabled. LoRA hotloading is not supported.")
            updated_num = 0
            for _, module in module.cells_and_names():
                if hasattr(module, "lora_A_weights") and hasattr(module, "lora_B_weights"):
                    name = module.name
                    lora_a_name = f'{name}.lora_A.weight'
                    lora_b_name = f'{name}.lora_B.weight'
                    if lora_a_name in lora and lora_b_name in lora:
                        updated_num += 1
                        module.lora_A_weights.append(lora[lora_a_name] * alpha)
                        module.lora_B_weights.append(lora[lora_b_name])
            print(f"{updated_num} tensors are patched by LoRA. You can use `pipe.clear_lora()` to clear all LoRA layers.")
        else:
            lora_loader.fuse_lora_to_base_model(module, lora, alpha=alpha)


    def clear_lora(self):
        cleared_num = 0
        for name, module in self.cells_and_names():
            if hasattr(module, "lora_A_weights") and hasattr(module, "lora_B_weights"):
                if hasattr(module, "lora_A_weights"):
                    if len(module.lora_A_weights) > 0:
                        cleared_num += 1
                    module.lora_A_weights.clear()
                if hasattr(module, "lora_B_weights"):
                    module.lora_B_weights.clear()
        print(f"{cleared_num} LoRA layers are cleared.")


    def download_and_load_models(self, model_configs: list[ModelConfig] = [], vram_limit: float = None):
        from ..models.model_loader import ModelPool
        model_pool = ModelPool()
        for model_config in model_configs:
            model_config.download_if_necessary()
            vram_config = model_config.vram_config()
            vram_config["computation_dtype"] = vram_config["computation_dtype"] or self.torch_dtype
            vram_config["computation_device"] = vram_config["computation_device"] or self.device
            model_pool.auto_load_model(
                model_config.path,
                vram_config=vram_config,
                vram_limit=vram_limit,
                clear_parameters=model_config.clear_parameters,
            )
        return model_pool


    def check_vram_management_state(self):
        vram_management_enabled = False
        for module in self.cells():
            if hasattr(module, "vram_management_enabled") and getattr(module, "vram_management_enabled"):
                vram_management_enabled = True
        return vram_management_enabled


    def cfg_guided_model_fn(self, model_fn, cfg_scale, inputs_shared, inputs_posi, inputs_nega, **inputs_others):
        noise_pred_posi = model_fn(**inputs_posi, **inputs_shared, **inputs_others)
        if cfg_scale != 1.0:
            noise_pred_nega = model_fn(**inputs_nega, **inputs_shared, **inputs_others)
            noise_pred = noise_pred_nega + cfg_scale * (noise_pred_posi - noise_pred_nega)
        else:
            noise_pred = noise_pred_posi
        return noise_pred


class PipelineUnitGraph:
    def __init__(self):
        pass

    def build_edges(self, units: list[PipelineUnit]):
        # Establish dependencies between units
        # to search for subsequent related computation units.
        last_compute_unit_id = {}
        edges = []
        for unit_id, unit in enumerate(units):
            for input_param in unit.fetch_input_params():
                if input_param in last_compute_unit_id:
                    edges.append((last_compute_unit_id[input_param], unit_id))
            for output_param in unit.fetch_output_params():
                last_compute_unit_id[output_param] = unit_id
        return edges

    def build_chains(self, units: list[PipelineUnit]):
        # Establish updating chains for each variable
        # to track their computation process.
        params = sum([unit.fetch_input_params() + unit.fetch_output_params() for unit in units], [])
        params = sorted(list(set(params)))
        chains = {param: [] for param in params}
        for unit_id, unit in enumerate(units):
            for param in unit.fetch_output_params():
                chains[param].append(unit_id)
        return chains

    def search_direct_unit_ids(self, units: list[PipelineUnit], model_names: list[str]):
        # Search for units that directly participate in the model's computation.
        related_unit_ids = []
        for unit_id, unit in enumerate(units):
            for model_name in model_names:
                if unit.onload_model_names is not None and model_name in unit.onload_model_names:
                    related_unit_ids.append(unit_id)
                    break
        return related_unit_ids

    def search_related_unit_ids(self, edges, start_unit_ids, direction="target"):
        # Search for subsequent related computation units.
        related_unit_ids = [unit_id for unit_id in start_unit_ids]
        while True:
            neighbors = []
            for source, target in edges:
                if direction == "target" and source in related_unit_ids and target not in related_unit_ids:
                    neighbors.append(target)
                elif direction == "source" and source not in related_unit_ids and target in related_unit_ids:
                    neighbors.append(source)
            neighbors = sorted(list(set(neighbors)))
            if len(neighbors) == 0:
                break
            else:
                related_unit_ids.extend(neighbors)
        related_unit_ids = sorted(list(set(related_unit_ids)))
        return related_unit_ids

    def search_updating_unit_ids(self, units: list[PipelineUnit], chains, related_unit_ids):
        # If the input parameters of this subgraph are updated outside the subgraph,
        # search for the units where these updates occur.
        first_compute_unit_id = {}
        for unit_id in related_unit_ids:
            for param in units[unit_id].fetch_input_params():
                if param not in first_compute_unit_id:
                    first_compute_unit_id[param] = unit_id
        updating_unit_ids = []
        for param in first_compute_unit_id:
            unit_id = first_compute_unit_id[param]
            chain = chains[param]
            if unit_id in chain and chain.index(unit_id) != len(chain) - 1:
                for unit_id_ in chain[chain.index(unit_id) + 1:]:
                    if unit_id_ not in related_unit_ids:
                        updating_unit_ids.append(unit_id_)
        related_unit_ids.extend(updating_unit_ids)
        related_unit_ids = sorted(list(set(related_unit_ids)))
        return related_unit_ids

    def split_pipeline_units(self, units: list[PipelineUnit], model_names: list[str]):
        # Split the computation graph,
        # separating all model-related computations.
        related_unit_ids = self.search_direct_unit_ids(units, model_names)
        edges = self.build_edges(units)
        chains = self.build_chains(units)
        while True:
            num_related_unit_ids = len(related_unit_ids)
            related_unit_ids = self.search_related_unit_ids(edges, related_unit_ids, "target")
            related_unit_ids = self.search_updating_unit_ids(units, chains, related_unit_ids)
            if len(related_unit_ids) == num_related_unit_ids:
                break
            else:
                num_related_unit_ids = len(related_unit_ids)
        related_units = [units[i] for i in related_unit_ids]
        unrelated_units = [units[i] for i in range(len(units)) if i not in related_unit_ids]
        return related_units, unrelated_units


class PipelineUnitRunner:
    def __init__(self):
        pass

    def __call__(self, unit: PipelineUnit, pipe: BasePipeline, inputs_shared: dict, inputs_posi: dict, inputs_nega: dict) -> tuple[dict, dict]:
        if unit.take_over:
            # Let the pipeline unit take over this function.
            inputs_shared, inputs_posi, inputs_nega = unit.process(pipe, inputs_shared=inputs_shared, inputs_posi=inputs_posi, inputs_nega=inputs_nega)
        elif unit.seperate_cfg:
            # Positive side
            processor_inputs = {name: inputs_posi.get(name_) for name, name_ in unit.input_params_posi.items()}
            if unit.input_params is not None:
                for name in unit.input_params:
                    processor_inputs[name] = inputs_shared.get(name)
            processor_outputs = unit.process(pipe, **processor_inputs)
            inputs_posi.update(processor_outputs)
            # Negative side
            if inputs_shared["cfg_scale"] != 1:
                processor_inputs = {name: inputs_nega.get(name_) for name, name_ in unit.input_params_nega.items()}
                if unit.input_params is not None:
                    for name in unit.input_params:
                        processor_inputs[name] = inputs_shared.get(name)
                processor_outputs = unit.process(pipe, **processor_inputs)
                inputs_nega.update(processor_outputs)
            else:
                inputs_nega.update(processor_outputs)
        else:
            processor_inputs = {name: inputs_shared.get(name) for name in unit.input_params}
            processor_outputs = unit.process(pipe, **processor_inputs)
            inputs_shared.update(processor_outputs)
        return inputs_shared, inputs_posi, inputs_nega
