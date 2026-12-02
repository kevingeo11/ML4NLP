import argparse
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from lora import apply_lora
from main import PROMPT_NO_INPUT, PROMPT_WITH_INPUT
from utils import generate_response

DEFAULT_MODEL = "/data/courses/2025_dat450_dit247/models/OLMo-2-0425-1B"


def parse_args():
    parser = argparse.ArgumentParser(description="Run text-generation inference without training.")
    parser.add_argument("instruction", help="Instruction for the model")
    parser.add_argument("--input", dest="user_input", default="", help="Optional input/context string")
    parser.add_argument("--model-path", default=os.environ.get("MODEL_NAME_OR_PATH"),
                        help="Base/full model path, or relocated base for an adapter.")
    parser.add_argument("--adapter-path", default=os.environ.get("LORA_ADAPTER_PATH", ""),
                        help="Optional path to lora_state_dict.pt.")
    parser.add_argument("--max-length", type=int, default=512, help="Max encoded prompt length")
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Max tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy generation")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--device", default=None, help="Defaults to CUDA if available, otherwise CPU.")
    return parser.parse_args()


def load_lora_model(adapter_path, model_path, device):
    """Load the base model and put the saved weights into its LoRA adapter."""
    checkpoint = torch.load(adapter_path, map_location="cpu", weights_only=True)
    base_path = model_path or checkpoint["base_model"]
    model = AutoModelForCausalLM.from_pretrained(base_path, dtype=torch.float32).to(device)
    model = apply_lora(model, rank=checkpoint["rank"], alpha=checkpoint["alpha"])

    weights = model.state_dict()
    for name, tensor in checkpoint["state_dict"].items():
        weights[name] = tensor
    model.load_state_dict(weights)
    model.eval()
    return model, base_path


def main():
    args = parse_args()
    set_seed(args.seed)
    device_name = args.device
    if not device_name:
        device_name = "cpu"
        if torch.cuda.is_available():
            device_name = "cuda"
    device = torch.device(device_name)
    if args.adapter_path:
        model, tokenizer_source = load_lora_model(args.adapter_path, args.model_path, device)
    else:
        tokenizer_source = args.model_path or DEFAULT_MODEL
        model = AutoModelForCausalLM.from_pretrained(
            tokenizer_source, dtype=torch.float32
        ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    response = generate_response(
        model=model, tokenizer=tokenizer, instruction=args.instruction, inp=args.user_input,
        max_length=args.max_length, max_new_tokens=args.max_new_tokens,
        temperature=args.temperature, prompt_no_input=PROMPT_NO_INPUT,
        prompt_with_input=PROMPT_WITH_INPUT,
    )
    print(f"Instruction: {args.instruction}")
    print(f"Input: {args.user_input or '<NO INPUT>'}")
    print()
    print("Model response")
    print(response or "<NO OUTPUT>")


if __name__ == "__main__":
    main()
