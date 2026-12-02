import torch
from transformers import Trainer

from data_utils import build_prompt


def print_results_table(results):
    """Print the results with one row per model."""

    columns = [
        "name",
        "trainable_params",
        "train_time",
        "eval_time",
        "eval_loss",
        "bertscore_f1",
    ]
    print(" | ".join(columns))
    for row in results:
        cells = []
        for column in columns:
            cells.append(str(row.get(column, "")))
        print(" | ".join(cells))


def create_stratification_label(example):
    """Group examples by whether they have extra input."""
    extra_input = example.get("input") or ""
    if extra_input.strip():
        return {"strat_label": "1"}
    return {"strat_label": "0"}


def num_trainable_parameters(model):
    """Count number of trainable parameters (requires_grad=True)."""
    total = 0
    for parameter in model.parameters():
        if parameter.requires_grad:
            total += parameter.numel()
    return total


def make_trainer(model, training_args, tokenized_ds_sft, data_collator):
    """Create a Trainer that evaluates response loss."""
    training_args.prediction_loss_only = True
    return Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds_sft["train"],
        eval_dataset=tokenized_ds_sft["test"],
        data_collator=data_collator,
    )


def build_prompt_from_instruction(instruction, inp, prompt_no_input, prompt_with_input):
    """
    Build the prompt string from an instruction and optional input by
    delegating to the shared `build_prompt` helper.

    Args:
        instruction: The task description.
        inp: Optional input/context string.
    """
    example = {"instruction": instruction, "input": inp or "", "output": ""}
    prompt_bundle = build_prompt(example, prompt_no_input, prompt_with_input)
    return prompt_bundle["prompt"]


def generate_response(
    model,
    tokenizer,
    instruction,
    inp="",
    max_length=512,
    max_new_tokens=128,
    temperature=0.0,
    prompt_no_input="",
    prompt_with_input="",
):
    """
    Generate a response for a given instruction (+ optional input).

    Args:
        model: Causal LM (baseline SFT, LoRA, etc.).
        tokenizer: Corresponding tokenizer.
        instruction: Instruction string.
        inp: Optional input string.
        max_new_tokens: Max tokens to generate.
        temperature: 0.0 = greedy, >0.0 = sampling.
    """
    model.eval()
    device = next(model.parameters()).device

    prompt = build_prompt_from_instruction(
        instruction, inp, prompt_no_input, prompt_with_input
    )

    # Reserve context space for the continuation and retain the prompt suffix.
    context_length = getattr(model.config, "max_position_embeddings", None)
    prompt_limit = max_length
    if context_length is not None:
        prompt_limit = min(prompt_limit, context_length - max_new_tokens)
    if prompt_limit < 1 or max_new_tokens < 1 or temperature < 0:
        raise ValueError("Invalid generation lengths or temperature.")

    inputs = tokenizer(
        prompt,
        add_special_tokens=False,
        return_tensors="pt",
        return_token_type_ids=False,
    ).to(device)
    inputs["input_ids"] = inputs["input_ids"][:, -prompt_limit:]
    inputs["attention_mask"] = inputs["attention_mask"][:, -prompt_limit:]

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "do_sample": temperature > 0.0,
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature

    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)

    # Only decode the new tokens beyond the prompt
    gen_ids = out[0][inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return text.strip()


def generate_bertscore_answers(model, tokenizer, examples, **generation_kwargs):
    """Generate from instructions and inputs in the shared held-out sample."""
    answers = []
    for example in examples:
        answer = generate_response(
            model=model,
            tokenizer=tokenizer,
            instruction=example["instruction"],
            inp=example["input"],
            **generation_kwargs,
        )
        answers.append(answer)
    return answers


def score_bertscore_answers(examples, answers_by_model, device):
    """Score collected answers after the language models have been released."""
    from bert_score import BERTScorer

    settings = {
        "model_type": "roberta-large",
        "lang": "en",
        "num_layers": 17,
        "idf": False,
        "rescale_with_baseline": False,
        "use_fast_tokenizer": False,
        "device": device,
    }
    batch_size = 16
    scorer = BERTScorer(**settings)
    references = []
    for example in examples:
        references.append(example["reference"])
    results = {}
    for model_name, answers in answers_by_model.items():
        _, _, f1 = scorer.score(answers, references, batch_size=batch_size)
        scores = f1.tolist()
        scored_answers = []
        for example, answer, score in zip(examples, answers, scores):
            scored_answers.append({
                "example_id": example["example_id"],
                "prediction": answer,
                "f1": score,
            })
        results[model_name] = {
            "mean_f1": sum(scores) / len(scores),
            "answers": scored_answers,
        }
    settings["batch_size"] = batch_size
    settings["hash"] = scorer.hash
    return settings, results


def compare_models_on_examples(
    test_cases,
    models_dict,
    tokenizer,
    temperature=0.0,
    max_length=512,
    max_new_tokens=128,
    prompt_no_input="",
    prompt_with_input="",
):
    """Generate answers, check short answers, and prepare open answers for review.

    Args:
        test_cases: List of dictionaries containing instruction, optional input,
            and either expected (a short answer) or rubric (review criteria).
        models_dict: Dict mapping model names to model objects
        tokenizer: Tokenizer to use
        temperature: Sampling temperature (0.0 = greedy)
        max_length: Max input length
        max_new_tokens: Max tokens to generate
        prompt_no_input: Template for prompts without input
        prompt_with_input: Template for prompts with input

    Short answers use exact match after normalizing capitalization/whitespace.
    Extra words and punctuation are retained during comparison.

    Open answers require a manual score:
        0 = unsuccessful or mostly incorrect
        1 = partially successful; misses an important requirement
        2 = successful; satisfies the task and its requirements

    Manual scores remain None until reviewed. They are not automatic failures.
    Return a list of result dictionaries that main.py can save as JSON.
    """
    print("\nShared evaluation tasks")

    results = []

    for idx, case in enumerate(test_cases, 1):
        instruction = case["instruction"]
        user_input = case.get("input") or ""
        print(f"\nExample {idx}/{len(test_cases)}")
        print(f"Instruction: {instruction}")
        print(f"Input: {user_input or '<NO INPUT>'}")

        # Only the instruction and input go to the model.
        # Expected answers and rubrics are used for evaluation afterward.
        for model_name, model in models_dict.items():
            print(f"Model: {model_name}")
            prediction = generate_response(
                model=model,
                tokenizer=tokenizer,
                instruction=instruction,
                inp=user_input,
                max_length=max_length,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                prompt_no_input=prompt_no_input,
                prompt_with_input=prompt_with_input,
            )
            print("Response:", prediction or "<NO OUTPUT>")

            correct = None

            if "expected" in case:
                actual = " ".join(prediction.casefold().split())
                expected = " ".join(case["expected"].casefold().split())
                correct = actual == expected

                print("Expected:", case["expected"])
                if correct:
                    print("Automatic check: PASS")
                else:
                    print("Automatic check: FAIL")
            else:
                print("Review criteria:", case["rubric"])
                print("Manual score: assign 0, 1, or 2 after reviewing.")

            results.append({
                "example": idx,
                "model": model_name,
                "instruction": instruction,
                "input": user_input,
                "prediction": prediction,
                "expected": case.get("expected"),
                "rubric": case.get("rubric"),
                "automatic_correct": correct,
                "manual_score": None,
            })

    # Report only the cases with automatic checks.
    # Manual cases stay unscored until a person reviews them.
    for model_name in models_dict:
        checked = 0
        passed = 0
        for row in results:
            if row["model"] == model_name and row["automatic_correct"] is not None:
                checked += 1
                if row["automatic_correct"]:
                    passed += 1
        if checked:
            print(f"\n{model_name}: {passed}/{checked} short-answer checks passed")

    return results
