## Kevin George, Thémis Halka, Sofia Larsson

import random
import re

import torch.nn.functional as F

from utils import generate_response


CANDIDATES_PER_PROMPT = 3
PREFERENCE_TEMPERATURE = 0.8
DPO_BETA = 0.1


def answer_overlap(answer, reference):
    """Return word-overlap F1, counting repeated words and ignoring case."""
    # Treat punctuation as a word boundary and ignore case.
    answer_words = re.findall(r"[^\W_]+", answer.casefold())
    reference_words = re.findall(r"[^\W_]+", reference.casefold())
    total_words = len(answer_words) + len(reference_words)
    if total_words == 0:
        return 0.0

    reference_counts = {}
    for word in reference_words:
        reference_counts[word] = reference_counts.get(word, 0) + 1

    shared_words = 0
    for word in answer_words:
        if reference_counts.get(word, 0) > 0:
            shared_words += 1
            reference_counts[word] -= 1
    return 2 * shared_words / total_words



def build_preference_pairs(examples):
    """Turn sampled answers into chosen/rejected pairs for DPO."""
    # TODO[student], section 4.5:
    # 1. For each example, skip blank and duplicate candidates. Ignore case
    #    and repeated whitespace when checking for duplicates.
    # 2. Score each remaining candidate with answer_overlap(candidate, reference).
    # 3. Choose the highest and lowest scores. Use the first candidate in a tie
    #    and skip the example if fewer than two answers remain or all scores tie.
    # 4. Keep the example fields except candidates. Add chosen, rejected,
    #    chosen_score, and rejected_score, then return the list of pairs.

    preference_pairs = []
    for example in examples:
        seen = set()
        candidates = []
        for candidate in example["candidates"]:
            normalized = " ".join(candidate.split()).casefold() # normalize by collapsing whitespace and lowercasing.
            if normalized and normalized not in seen: # keep non-blank candidates and skip duplicates.
                seen.add(normalized)
                candidates.append(candidate)
        if len(candidates) < 2: # skip examples with fewer than two valid candidates
            continue
        scores = [answer_overlap(c, example["reference"]) for c in candidates]
        max_score = max(scores)
        min_score = min(scores)
        if max_score == min_score: # skip examples where all scores tie
            continue
        chosen_idx = scores.index(max_score) # takes the first one if multiple
        rejected_idx = scores.index(min_score) # takes the first one if multiple
  
        preference_pairs.append({
            **{k: v for k, v in example.items() if k != "candidates"},
            "chosen": candidates[chosen_idx],
            "rejected": candidates[rejected_idx],
            "chosen_score": max_score,
            "rejected_score": min_score,
        })
    return preference_pairs




def dpo_loss(chosen_logps, rejected_logps, ref_chosen_logps, ref_rejected_logps, beta):
    """Return the mean DPO loss from four tensors of shape (batch_size,)."""
    # TODO[student], section 4.5:
    # 1. Subtract rejected from chosen for each model to get two score gaps.
    # 2. Subtract the fixed reference gap from the current model's gap.
    # 3. Multiply by beta, apply the negative log-sigmoid, and average the batch.
    
    model_gap = chosen_logps - rejected_logps
    ref_gap = ref_chosen_logps - ref_rejected_logps
    adjusted_gap = model_gap - ref_gap
    loss = -F.logsigmoid(beta * adjusted_gap)
    return loss.mean()

def sample_preference_candidates(model, tokenizer, train_examples, max_samples, seed, **generation_kwargs):
    """Generate candidate answers on a seeded subset of training prompts."""
    eligible = []
    for example_id, example in enumerate(train_examples):
        prompt_ids = tokenizer(example["prompt"], add_special_tokens=False)["input_ids"]
        # Reserve a token for EOS when the response is used for training.
        answer_budget = min(
            generation_kwargs["max_new_tokens"],
            generation_kwargs["max_length"] - len(prompt_ids) - 1,
        )
        if answer_budget < 1:
            continue
        reference_ids = tokenizer(" " + example["output"], add_special_tokens=False)["input_ids"]
        if 1 <= len(reference_ids) <= answer_budget:
            eligible.append((example_id, answer_budget))

    print(f"DPO length filter: kept {len(eligible)}, excluded {len(train_examples) - len(eligible)}")
    selected = random.Random(seed).sample(eligible, min(max_samples, len(eligible)))
    examples = []
    for example_id, answer_budget in selected:
        example = train_examples[example_id]
        instruction = example["instruction"]
        inp = example.get("input") or ""
        settings = {
            **generation_kwargs,
            "temperature": PREFERENCE_TEMPERATURE,
            "max_new_tokens": answer_budget,
        }
        candidates = []
        for _ in range(CANDIDATES_PER_PROMPT):
            answer = generate_response(model, tokenizer, instruction, inp=inp, **settings)
            candidates.append(answer)
        examples.append({
            "example_id": example_id,
            "instruction": instruction,
            "input": inp,
            "prompt": example["prompt"],
            "reference": example["output"],
            "candidates": candidates,
        })
    return examples
