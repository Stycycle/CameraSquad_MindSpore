def create_custom_forward(module):
    def custom_forward(*inputs, **kwargs):
        return module(*inputs, **kwargs)
    return custom_forward


def gradient_checkpoint_forward(
    model,
    use_gradient_checkpointing,
    use_gradient_checkpointing_offload,
    *args,
    **kwargs,
):
    if use_gradient_checkpointing_offload:
        model_output = create_custom_forward(model)(*args, **kwargs)
    elif use_gradient_checkpointing:
        model_output = create_custom_forward(model)(*args, **kwargs)
    else:
        model_output = model(*args, **kwargs)
    return model_output
