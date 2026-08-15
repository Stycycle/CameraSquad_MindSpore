from .file import load_state_dict
import mindspore as ms


def load_model(model_class, path, config=None, torch_dtype=ms.bfloat16, device="cpu", state_dict_converter=None, use_disk_map=False, module_map=None, vram_config=None, vram_limit=None):
    config = {} if config is None else config
    # Why do we use `skip_model_initialization`?
    # It skips the random initialization of model parameters,
    # thereby speeding up model loading and avoiding excessive memory usage.
    model = model_class(**config)
    model.to_float(torch_dtype)
    # What is `module_map`?
    # This is a module mapping table for VRAM management.
    if module_map is not None:
        state_dict = load_state_dict(path, torch_dtype, device)
        if state_dict_converter is not None:
            state_dict = state_dict_converter(state_dict)
        else:
            state_dict = {i: state_dict[i] for i in state_dict}
        model_parameters = model.parameters_dict()
        state_dict = {
            name: ms.Parameter(
                value.astype(model_parameters[name].dtype)
                if name in model_parameters else value,
                name=name,
                requires_grad=False,
            )
            for name, value in state_dict.items()
        }
        not_loaded, not_used = ms.load_param_into_net(model, state_dict, strict_load=True)
        if not_loaded or not_used:
            raise ValueError(
                f"Strict checkpoint load failed: missing={not_loaded[:20]} "
                f"unexpected={not_used[:20]}"
            )
    else:
        # Why do we use `DiskMap`?
        # Sometimes a model file contains multiple models,
        # and DiskMap can load only the parameters of a single model,
        # avoiding the need to load all parameters in the file.
        state_dict = load_state_dict(path, torch_dtype, device)
        # Why do we use `state_dict_converter`?
        # Some models are saved in complex formats,
        # and we need to convert the state dict into the appropriate format.
        if state_dict_converter is not None:
            state_dict = state_dict_converter(state_dict)
        else:
            state_dict = {i: state_dict[i] for i in state_dict}
        model_parameters = model.parameters_dict()
        state_dict = {
            name: ms.Parameter(
                value.astype(model_parameters[name].dtype)
                if name in model_parameters else value,
                name=name,
                requires_grad=False,
            )
            for name, value in state_dict.items()
        }
        not_loaded, not_used = ms.load_param_into_net(model, state_dict, strict_load=True)
        if not_loaded or not_used:
            raise ValueError(
                f"Strict checkpoint load failed: missing={not_loaded[:20]} "
                f"unexpected={not_used[:20]}"
            )
        # Why do we call `to()`?
        # Because some models override the behavior of `to()`,
        # especially those from libraries like Transformers.
        model.to_float(torch_dtype)
    model.to_float(torch_dtype)
    if hasattr(model, "set_train"):
        model.set_train(False)
    for parameter in model.get_parameters():
        parameter.requires_grad = False
    return model


def load_model_with_disk_offload(model_class, path, config=None, torch_dtype=ms.bfloat16, device="cpu", state_dict_converter=None, module_map=None):
    if isinstance(path, str):
        path = [path]
    config = {} if config is None else config
    model = load_model(
        model_class, path, config, torch_dtype, device,
        state_dict_converter, use_disk_map=False,
    )
    if hasattr(model, "set_train"):
        model.set_train(False)
    disk_map = None
    vram_config = {
        "offload_dtype": "disk",
        "offload_device": "disk",
        "onload_dtype": "disk",
        "onload_device": "disk",
        "preparing_dtype": ms.float16,
        "preparing_device": device,
        "computation_dtype": torch_dtype,
        "computation_device": device,
    }
    return model
