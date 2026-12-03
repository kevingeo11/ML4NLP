import gc
import os
import time

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, TrainingArguments

from utils import make_trainer, num_trainable_parameters

# Complete the four TODO[student] sections in assignment section 4.
# Layer replacement, training, and saving are provided.


class LoRA(nn.Module):
    """LoRA wrapper: y = pretrained(x) + (alpha / rank) * B(A(x))."""

    def __init__(self, pretrained, rank=8, alpha=16):
        super().__init__()
        self.pretrained = pretrained
        self.rank = rank
        self.alpha = alpha

        # TODO[student], section 4.1:
        # 1. Create bias-free A (in_features -> rank) and B (rank -> out_features).
        # 2. Match pretrained.weight device/dtype; initialize A ~ N(0, 0.01), B = 0.
        # 3. Store alpha / rank in self.scaling.

        self.A = nn.Linear(self.pretrained.in_features, rank, bias=False).to(self.pretrained.weight.device, self.pretrained.weight.dtype)
        self.A.weight.data.normal_(mean=0.0, std=0.01)

        self.B = nn.Linear(rank, self.pretrained.out_features, bias=False).to(self.pretrained.weight.device, self.pretrained.weight.dtype)
        self.B.weight.data.zero_()

        self.scaling = self.alpha / self.rank

        return self
        raise NotImplementedError("Initialize LoRA adapter weights (A, B) and scaling.")

    def forward(self, x):
        # TODO[student], section 4.2: combine the original projection and scaled update.
        # Use ordinary module operations; gradients must pass through frozen layers.

        return self.pretrained(x) + self.scaling * self.B(self.A(x))
        raise NotImplementedError("Implement the LoRA forward pass.")


def extract_lora_targets(model):
    """Return {qualified_name: layer} for attention query/value Linear layers.

    Inspect model.named_modules(). Select q_proj and v_proj inside self_attn;
    do not select k_proj, o_proj, feed-forward layers, or the language-model head.
    For OLMo-2-0425-1B, there are 32 targets (two in each of 16 blocks).
    """
    # TODO[student], section 4.3: select and return the original query/value layers.

    target_layers = {}
    for name, layer in model.self_attn.named_modules():
        if (isinstance(layer, nn.Linear) and ("q_proj" in name or "v_proj" in name)):
            target_layers[name] = layer

    return target_layers
    raise NotImplementedError("Select and return the target Linear layers.")




def apply_lora(model, rank=8, alpha=16):
    """Freeze the original model, install adapters in place, and return it."""
    for layer in model.modules():
        if isinstance(layer, LoRA):
            raise ValueError("LoRA has already been applied to this model.")
    # TODO[student], section 4.4:
    # 1. Freeze every existing parameter before adding adapters.
    # 2. Call extract_lora_targets(); reject an empty result.
    # 3. Wrap each selected layer with LoRA(layer, rank, alpha).
    # 4. Install the wrappers using replace_layers() and return the model.

    model = model.require_grad_(False)

    target_layers = extract_lora_targets(model)
    if not target_layers:
        raise ValueError("No target layers found for LoRA.")
    
    for target_name, target_layer in target_layers.items():
        lora_layer = LoRA(target_layer, rank=rank, alpha=alpha)
        target_layers[target_name] = lora_layer
    
    model = replace_layers(model, target_layers)
    
    return model
    raise NotImplementedError("Freeze the base model and apply LoRA adapters.")


def replace_layers(model, named_layers):
    """Replace submodules in model by their qualified names."""
    for name, layer in named_layers.items():
        components = name.split(".")
        submodule = model
        for comp in components[:-1]:
            submodule = getattr(submodule, comp)
        setattr(submodule, components[-1], layer)
    return model


def save_lora_adapter(model, adapter_path, model_name_or_path, rank, alpha):
    """Save the adapter in the format used by predict.py."""
    target_names = []
    for name, layer in model.named_modules():
        if isinstance(layer, LoRA):
            target_names.append(name)
    target_names.sort()

    adapter_keys = []
    for name in target_names:
        adapter_keys.append(f"{name}.A.weight")
        adapter_keys.append(f"{name}.B.weight")

    os.makedirs(os.path.dirname(adapter_path), exist_ok=True)
    state = model.state_dict()
    adapter_weights = {}
    for key in sorted(adapter_keys):
        adapter_weights[key] = state[key].detach().cpu().clone()

    config = model.config.to_dict()
    base_config = {}
    for key in (
        "model_type", "hidden_size", "intermediate_size", "num_hidden_layers",
        "num_attention_heads", "num_key_value_heads", "vocab_size", "tie_word_embeddings"
    ):
        base_config[key] = config.get(key)

    adapter_state = {
        "rank": rank,
        "alpha": alpha,
        "base_model": model_name_or_path,
        "target_names": target_names,
        "base_config": base_config,
        "state_dict": adapter_weights,
    }
    torch.save(adapter_state, adapter_path)
    print(f"Saved LoRA adapter to {adapter_path}")


def make_lora_model(
    rank,
    name,
    n_epochs,
    model_name_or_path,
    device,
    output_dir,
    tokenized_ds_sft,
    data_collator,
    seed=101,
):
    """Train a LoRA adapter, save it, and evaluate held-out loss."""
    alpha = 2 * rank
    is_cuda = torch.device(device).type == "cuda"
    # FP32 trainable weights are needed for the standard FP16 AMP optimizer.
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path, dtype=torch.float32
    ).to(device)
    lora_model = apply_lora(base_model, rank=rank, alpha=alpha)

    # Small checks before training: only query/value adapters may be trainable.
    target_names = []
    for layer_name, layer in lora_model.named_modules():
        if isinstance(layer, LoRA):
            target_names.append(layer_name)

    adapter_keys = set()
    for layer_name in target_names:
        adapter_keys.add(f"{layer_name}.A.weight")
        adapter_keys.add(f"{layer_name}.B.weight")
    trainable_keys = set()
    for parameter_name, parameter in lora_model.named_parameters():
        if parameter.requires_grad:
            trainable_keys.add(parameter_name)
    assert trainable_keys == adapter_keys
    print(f"Number of LoRA target layers: {len(target_names)}")
    print(f"Trainable params (LoRA): {num_trainable_parameters(lora_model)}")

    lora_training_args = TrainingArguments(
        output_dir=os.path.join(output_dir, f"trainer_lora_{name}"),
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=2000,
        num_train_epochs=n_epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        fp16=is_cuda,
        use_cpu=not is_cuda,
        report_to="none",
        dataloader_pin_memory=is_cuda,
        prediction_loss_only=True,
        seed=seed,
        data_seed=seed,
    )
    lora_trainer = make_trainer(
        lora_model, lora_training_args, tokenized_ds_sft, data_collator
    )
    lora_model.config.use_cache = False
    if is_cuda:
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    lora_trainer.train()
    if is_cuda:
        torch.cuda.synchronize(device)
    lora_train_time = time.perf_counter() - t0

    adapter_path = os.path.join(
        output_dir, f"trainer_lora_{name}", f"finetuned_sft_lora_{name}.model", "lora_state_dict.pt"
    )
    save_lora_adapter(lora_model, adapter_path, model_name_or_path, rank, alpha)

    # Teacher-forced response loss only; no vocabulary logits are accumulated.
    if is_cuda:
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    lora_eval_metrics = lora_trainer.evaluate()
    if is_cuda:
        torch.cuda.synchronize(device)
    lora_eval_time = time.perf_counter() - t0

    # Release the optimizer and AMP hooks before main.py generates or loads
    # another model. Only this trained model is returned to the caller.
    lora_trainer.accelerator.unwrap_model(lora_model, keep_fp32_wrapper=False)
    lora_trainer.accelerator.free_memory()
    del lora_trainer
    del base_model
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()
    lora_model.config.use_cache = True
    return lora_model, lora_train_time, lora_eval_metrics, lora_eval_time
