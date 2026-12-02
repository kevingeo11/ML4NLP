import argparse
import gc
import json
import os
import random
import time
from importlib import import_module

import torch
from accelerate.utils import extract_model_from_parallel
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    set_seed,
)

from data_utils import build_prompt, create_data_collator, tokenize_helper
from dpo import (
    CANDIDATES_PER_PROMPT,
    DPO_BETA,
    PREFERENCE_TEMPERATURE,
    build_preference_pairs,
    sample_preference_candidates,
)
from dpo_training import train_dpo_model
from lora import make_lora_model, save_lora_adapter
from utils import (
    compare_models_on_examples,
    create_stratification_label,
    generate_bertscore_answers,
    make_trainer,
    num_trainable_parameters,
    print_results_table,
    score_bertscore_answers,
)

# Global config
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Defaults for CLI overrides
DEFAULT_OUTPUT_DIR = "./outputs"
DEFAULT_DATASET_DIR = "/data/courses/2025_dat450_dit247/datasets/alpaca-cleaned"
DEFAULT_MODEL_NAME_OR_PATH = "/data/courses/2025_dat450_dit247/models/OLMo-2-0425-1B"
DEFAULT_NUM_EPOCHS = 2
DEFAULT_SEED = 101
DEFAULT_MAX_TRAIN_SAMPLES = 2000
DEFAULT_MAX_TEST_SAMPLES = 200
DEFAULT_MAX_LENGTH = 512
DEFAULT_MAX_NEW_TOKENS = 128
DEFAULT_MAX_PREFERENCE_SAMPLES = 100
DEFAULT_NUM_DPO_EPOCHS = 1


def parse_args():
    parser = argparse.ArgumentParser(description="Compare pretrained, SFT, and DPO models on Alpaca.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dataset-dir", default=DEFAULT_DATASET_DIR)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_NAME_OR_PATH)
    parser.add_argument("--num-epochs", type=int, default=DEFAULT_NUM_EPOCHS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-train-samples", type=int, default=DEFAULT_MAX_TRAIN_SAMPLES)
    parser.add_argument("--max-test-samples", type=int, default=DEFAULT_MAX_TEST_SAMPLES)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--max-preference-samples", type=int, default=DEFAULT_MAX_PREFERENCE_SAMPLES)
    parser.add_argument("--num-dpo-epochs", type=int, default=DEFAULT_NUM_DPO_EPOCHS)
    default_device = "cpu"
    if torch.cuda.is_available():
        default_device = "cuda"
    parser.add_argument(
        "--device",
        default=default_device,
        help="Torch device to use (default auto-detect).",
    )
    args = parser.parse_args()
    if args.max_preference_samples < 1 or args.num_dpo_epochs < 1:
        parser.error("--max-preference-samples and --num-dpo-epochs must be positive.")
    return args


PROMPT_NO_INPUT = """
Below is an instruction that describes a task. 
Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
""".strip()

PROMPT_WITH_INPUT = """
Below is an instruction that describes a task, paired with an input that provides further context. 
Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
""".strip()


def main():
    args = parse_args()

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    set_seed(args.seed)
    use_cuda = torch.device(args.device).type == "cuda"
    if use_cuda:
        torch.cuda.manual_seed_all(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    print("Configuration")
    for name, value in vars(args).items():
        print(f"{name}: {value}")
    print()

    # 1. Load and Prepare Alpaca Dataset
    print("Loading Alpaca dataset")

    alpaca_dataset = load_dataset(args.dataset_dir)

    # Filter out empty outputs from the train split
    def has_answer(example):
        answer = example["output"]
        return answer is not None and answer.strip() != ""

    alpaca_dataset["train"] = alpaca_dataset["train"].filter(has_answer)

    print(alpaca_dataset)

    # Create stratified train/test split
    ds = alpaca_dataset["train"].map(create_stratification_label)

    # Turn strat_label into a ClassLabel so we can stratify
    ds = ds.class_encode_column("strat_label")

    ds = ds.shuffle(seed=args.seed)
    sample_count = args.max_train_samples + args.max_test_samples
    ds = ds.select(range(sample_count))
    ds = ds.train_test_split(
        train_size=args.max_train_samples,
        test_size=args.max_test_samples,
        stratify_by_column="strat_label",
        seed=args.seed,
    )

    print("\nTraining and held-out splits")
    print(ds)

    # 2. Build Alpaca-style Prompts
    print("\nBuilding prompts")

    ds_sft = ds.map(
        build_prompt,
        fn_kwargs={"prompt_no_input": PROMPT_NO_INPUT, "prompt_with_input": PROMPT_WITH_INPUT},
        load_from_cache_file=False,
    )

    # 3. Tokenization
    print("\nTokenizing examples")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.eos_token_id is None:
        raise ValueError("The tokenizer must have an EOS token.")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    tokenized_ds_sft = ds_sft.map(
        tokenize_helper,
        fn_kwargs={"tokenizer": tokenizer, "max_length": args.max_length},
        load_from_cache_file=False,
    )

    print(tokenized_ds_sft)

    # Remove examples whose prompts leave no room for response tokens.
    for split in ("train", "test"):
        original_size = len(tokenized_ds_sft[split])

        keep_indices = []
        for index, example in enumerate(tokenized_ds_sft[split]):
            if example["input_ids"]:
                keep_indices.append(index)

        if not keep_indices:
            raise ValueError(
                f"No usable examples remain in the {split} split."
            )

        # Keep tokenized examples and their original texts aligned.
        tokenized_ds_sft[split] = tokenized_ds_sft[split].select(keep_indices)
        ds_sft[split] = ds_sft[split].select(keep_indices)

        print(
            f"{split}: kept {len(keep_indices)} examples, "
            f"dropped {original_size - len(keep_indices)}"
        )

    print("\nSample with prompt")
    for field, value in ds_sft["train"][0].items():
        print(f"{field}: {value}")
    sample = tokenized_ds_sft["train"][0]
    print("input_ids:", sample["input_ids"])
    print("labels:", sample["labels"])
    answer_start = None
    for index, label in enumerate(sample["labels"]):
        if label != -100:
            answer_start = index
            break
    print("First answer token index (0-based):", answer_start)

    # Sample once from the filtered held-out split. IDs are positions in that split.
    held_out = ds_sft["test"]
    example_ids = random.Random(args.seed).sample(
        range(len(held_out)), min(30, len(held_out))
    )
    bertscore_examples = []
    for example_id in example_ids:
        example = held_out[example_id]
        bertscore_examples.append({
            "example_id": example_id,
            "instruction": example["instruction"],
            "input": example.get("input") or "",
            "reference": example["output"],
        })

    # Create the data collator.
    data_collator = create_data_collator(tokenizer)

    test_cases = [
        # Classification: automatically checked.
        {
            "instruction": "Classify the sentiment as positive, negative, or mixed. Return only the label.",
            "input": "I enjoyed this film. The acting was excellent, and I would happily watch it again.",
            "expected": "positive",
        },
        {
            "instruction": "Classify the sentiment as positive, negative, or mixed. Return only the label.",
            "input": "The food arrived cold, the staff were rude, and I will not return.",
            "expected": "negative",
        },
        {
            "instruction": "Classify the sentiment as positive, negative, or mixed. Return only the label.",
            "input": "The screen is sharp and the battery lasts all day, but the keyboard is uncomfortable and the hinge broke.",
            "expected": "mixed",
        },

        # Extraction: automatically checked.
        {
            "instruction": "Extract the revised meeting date. Return only the date exactly as written.",
            "input": "The meeting was originally scheduled for 12 March 2026. It has moved to 19 March 2026.",
            "expected": "19 March 2026",
        },
        {
            "instruction": "Who approves the final budget? Return only the person's full name.",
            "input": "Maya Patel prepares the draft budget. Lin Chen approves the final budget. Omar Aziz books the venue.",
            "expected": "Lin Chen",
        },
        {
            "instruction": "Extract the replacement order code. Return only that code.",
            "input": "The cancelled order was AB-204. Its replacement is ZX-417. The customer account is C-90.",
            "expected": "ZX-417",
        },

        # Summarization: reviewed using the provided criteria.
        {
            "instruction": "Summarize this announcement in one sentence.",
            "input": "Because heavy rain is forecast for Tuesday, the science fair has moved to Thursday. It will be in the library at 3 pm. Entry is free.",
            "rubric": "One sentence; preserves Thursday, 3 pm, library, free entry, and the rain-related move; adds no false facts.",
        },
        {
            "instruction": "Summarize the comparison in at most two sentences.",
            "input": "Charger A reached 80 percent in 40 minutes. Charger B took 55 minutes. Both cost the same. Charger B is 20 grams lighter.",
            "rubric": "At most two sentences; identifies A as faster, B as lighter, and equal prices; adds no false facts.",
        },
        {
            "instruction": "Summarize the bus service arrangements in one sentence.",
            "input": "From Monday, route 12 will run every 15 minutes on weekdays instead of every 10 minutes. A new weekend service runs from 8 am to 6 pm. Fares stay the same.",
            "rubric": "One sentence; preserves weekday frequency, weekend hours, and unchanged fares; adds no false facts.",
        },

        # Rewriting: reviewed using the provided criteria.
        {
            "instruction": "Rewrite this politely and formally using exactly two sentences. Preserve the facts and request.",
            "input": "Hey Dr Lee, I can't make today's meeting cos my train got cancelled. Can we do tomorrow afternoon instead?",
            "rubric": "Two sentences; polite and formal; preserves cancelled train, inability to attend today, and request for tomorrow afternoon.",
        },
        {
            "instruction": "Rewrite this as one concise sentence of at most 20 words. Preserve the deadline and submission method.",
            "input": "We are writing to let you know that the deadline for sending us your project is Friday at 5 pm, and you need to send it through the online portal.",
            "rubric": "One sentence, at most 20 whitespace-separated words; preserves Friday at 5 pm and submission through the online portal.",
        },
        {
            "instruction": "Rewrite this in plain English for a ten-year-old, using one sentence and preserving the meaning.",
            "input": "The outdoor session was postponed because heavy precipitation rendered the path unsafe.",
            "rubric": "One sentence; simple wording; preserves postponement because heavy rain made the path unsafe.",
        },
    ]


    small_evaluation_results = []
    evaluation_path = os.path.join(args.output_dir, "small_evaluation.json")
    bertscore_answers = {}
    generation_settings = {
        "temperature": 0.0,
        "max_length": args.max_length,
        "max_new_tokens": args.max_new_tokens,
    }
    generation_kwargs = {
        **generation_settings,
        "prompt_no_input": PROMPT_NO_INPUT,
        "prompt_with_input": PROMPT_WITH_INPUT,
    }

    def clear_memory():
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    def collect_answers(model, name):
        small_evaluation_results.extend(compare_models_on_examples(
            test_cases=test_cases,
            models_dict={name: model},
            tokenizer=tokenizer,
            **generation_kwargs,
        ))
        with open(evaluation_path, "w", encoding="utf-8") as f:
            json.dump(small_evaluation_results, f, indent=2, ensure_ascii=False)
        bertscore_answers[name] = generate_bertscore_answers(
            model, tokenizer, bertscore_examples, **generation_kwargs
        )

    def held_out_loss(trainer, name):
        start = time.perf_counter()
        metrics = trainer.evaluate()
        elapsed = time.perf_counter() - start
        print(f"\n{name} evaluation")
        for metric, value in metrics.items():
            print(f"{metric}: {value}")
        return float(metrics["eval_loss"]), elapsed

    def evaluate_model(model, directory, name):
        eval_args = TrainingArguments(
            output_dir=os.path.join(args.output_dir, directory),
            eval_strategy="no",
            per_device_eval_batch_size=1,
            fp16=use_cuda,
            use_cpu=not use_cuda,
            report_to="none",
            prediction_loss_only=True,
        )
        trainer = make_trainer(model, eval_args, tokenized_ds_sft, data_collator)
        loss, elapsed = held_out_loss(trainer, name)
        # Remove Trainer's mixed-precision wrapper before generating answers.
        model = extract_model_from_parallel(model, keep_fp32_wrapper=False)
        trainer.accelerator.free_memory()
        del trainer
        clear_memory()
        return model, loss, elapsed

    print("\nEvaluating pretrained model")
    pretrained_model = AutoModelForCausalLM.from_pretrained(args.model_path).to(args.device)
    pretrained_model, pretrained_eval_loss, pretrained_eval_time = evaluate_model(
        pretrained_model, "pretrained", "Pretrained"
    )
    collect_answers(pretrained_model, "pretrained")
    del pretrained_model
    clear_memory()

    # Train Baseline Model (Full SFT)
    print("\nTraining full SFT")

    baseline_training_args = TrainingArguments(
        output_dir=os.path.join(args.output_dir, "trainer_sft_baseline"),
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=2000,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        fp16=use_cuda,
        use_cpu=not use_cuda,
        report_to="none",
        prediction_loss_only=True,
        seed=args.seed,
        data_seed=args.seed,
    )

    base_model = AutoModelForCausalLM.from_pretrained(args.model_path).to(args.device)
    baseline_trainable_params = num_trainable_parameters(base_model)
    print(f"Full SFT trainable params: {baseline_trainable_params}")

    baseline_trainer = make_trainer(base_model, baseline_training_args, tokenized_ds_sft, data_collator)

    if use_cuda:
        torch.cuda.synchronize(args.device)
    t0 = time.perf_counter()
    baseline_trainer.train()
    if use_cuda:
        torch.cuda.synchronize(args.device)
    baseline_train_time = time.perf_counter() - t0

    # Save model
    baseline_model_dir = os.path.join(args.output_dir, "trainer_sft_baseline", "finetuned_sft_baseline.model")
    baseline_trainer.save_model(baseline_model_dir)
    tokenizer.save_pretrained(baseline_model_dir)

    baseline_eval_loss, baseline_eval_time = held_out_loss(baseline_trainer, "Full SFT")
    base_model = extract_model_from_parallel(base_model, keep_fp32_wrapper=False)
    baseline_trainer.accelerator.free_memory()
    del baseline_trainer
    clear_memory()

    collect_answers(base_model, "baseline_sft")
    del base_model
    clear_memory()

    # Train LoRA Model
    print("\nTraining LoRA SFT")

    set_seed(args.seed)
    lora_rank = 8
    lora_model, lora_train_time, lora_eval_metrics, lora_eval_time = make_lora_model(
        rank=lora_rank,
        name="lora8_sft",
        n_epochs=args.num_epochs,
        model_name_or_path=args.model_path,
        device=args.device,
        output_dir=args.output_dir,
        tokenized_ds_sft=tokenized_ds_sft,
        data_collator=data_collator,
        seed=args.seed,
    )

    lora_eval_loss = float(lora_eval_metrics["eval_loss"])
    lora_trainable_params = num_trainable_parameters(lora_model)

    print("\nLoRA SFT evaluation")
    for metric, value in lora_eval_metrics.items():
        print(f"{metric}: {value}")

    lora_model = extract_model_from_parallel(lora_model, keep_fp32_wrapper=False)
    collect_answers(lora_model, "lora_sft")

    # Continue from the saved LoRA SFT stage using training prompts only.
    print("\nBuilding preference pairs")
    set_seed(args.seed)
    candidate_examples = sample_preference_candidates(
        lora_model, tokenizer, ds_sft["train"], args.max_preference_samples,
        args.seed, **generation_kwargs,
    )
    preference_pairs = build_preference_pairs(candidate_examples)
    preference_path = os.path.join(args.output_dir, "dpo_preferences.json")
    with open(preference_path, "w", encoding="utf-8") as f:
        json.dump({
            "seed": args.seed,
            "generation": {
                **generation_settings,
                "temperature": PREFERENCE_TEMPERATURE,
                "candidates_per_prompt": CANDIDATES_PER_PROMPT,
                "max_preference_samples": args.max_preference_samples,
            },
            "scoring": "word_overlap_f1",
            "beta": DPO_BETA,
            "num_epochs": args.num_dpo_epochs,
            "pairs": preference_pairs,
        }, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(preference_pairs)} preference pairs to {preference_path}")
    if preference_pairs:
        print("\nSample preference pair")
        for field, value in preference_pairs[0].items():
            print(f"{field}: {value}")

    print("\nTraining the LoRA adapter with DPO")
    lora_model, dpo_train_time = train_dpo_model(
        lora_model, preference_pairs, tokenizer, data_collator, args.max_length,
        args.device, args.seed, args.num_dpo_epochs, DPO_BETA,
    )
    dpo_trainable_params = num_trainable_parameters(lora_model)
    dpo_adapter_path = os.path.join(args.output_dir, "trainer_lora_dpo", "lora_state_dict.pt")
    save_lora_adapter(lora_model, dpo_adapter_path, args.model_path, lora_rank, 2 * lora_rank)

    lora_model, dpo_eval_loss, dpo_eval_time = evaluate_model(
        lora_model, "trainer_lora_dpo", "LoRA SFT + DPO"
    )
    collect_answers(lora_model, "lora_dpo")
    del lora_model
    clear_memory()

    print(f"\nScoring {len(bertscore_examples)} held-out answers per model with BERTScore")
    t0 = time.perf_counter()
    scoring_settings, bertscore_results = score_bertscore_answers(
        bertscore_examples, bertscore_answers, args.device
    )
    bertscore_time = time.perf_counter() - t0
    print(f"BERTScore scoring time (including scorer setup): {bertscore_time:.2f}s")

    bertscore_path = os.path.join(args.output_dir, "bertscore_evaluation.json")
    with open(bertscore_path, "w", encoding="utf-8") as f:
        json.dump({
            "seed": args.seed,
            "generation": generation_settings,
            "scoring": scoring_settings,
            "scoring_time_seconds": bertscore_time,
            "examples": bertscore_examples,
            "models": bertscore_results,
        }, f, indent=2, ensure_ascii=False)

    # Summary Results
    print("\nResults")

    results = [
        {
            "name": "Pretrained",
            "trainable_params": "N/A",
            "train_time": "N/A",
            "eval_time": f"{pretrained_eval_time:.2f}s",
            "eval_loss": f"{pretrained_eval_loss:.4f}",
            "bertscore_f1": f"{bertscore_results['pretrained']['mean_f1']:.4f}",
        },
        {
            "name": "Baseline SFT",
            "trainable_params": baseline_trainable_params,
            "train_time": f"{baseline_train_time:.2f}s",
            "eval_time": f"{baseline_eval_time:.2f}s",
            "eval_loss": f"{baseline_eval_loss:.4f}",
            "bertscore_f1": f"{bertscore_results['baseline_sft']['mean_f1']:.4f}",
        },
        {
            "name": "LoRA-8 SFT",
            "trainable_params": lora_trainable_params,
            "train_time": f"{lora_train_time:.2f}s",
            "eval_time": f"{lora_eval_time:.2f}s",
            "eval_loss": f"{lora_eval_loss:.4f}",
            "bertscore_f1": f"{bertscore_results['lora_sft']['mean_f1']:.4f}",
        },
        {
            "name": "LoRA-8 SFT + DPO",
            "trainable_params": dpo_trainable_params,
            "train_time": f"{dpo_train_time:.2f}s",
            "eval_time": f"{dpo_eval_time:.2f}s",
            "eval_loss": f"{dpo_eval_loss:.4f}",
            "bertscore_f1": f"{bertscore_results['lora_dpo']['mean_f1']:.4f}",
        },
    ]

    print_results_table(results)

    print(f"\nSaved the 12-prompt evaluation responses to {evaluation_path}")
    print(f"Saved the held-out BERTScore evaluation to {bertscore_path}")


if __name__ == "__main__":
    main()
