import random
import time

import torch
import torch.nn.functional as F

from data_utils import tokenize_helper
from dpo import dpo_loss


def response_log_probs(model, batch):
    """Return the total log probability of each answer in the batch."""
    logits = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        use_cache=False,
    ).logits
    # The logits at one position predict the token at the next position.
    # Prompt and padding labels are -100, so they add zero to the loss.
    token_losses = F.cross_entropy(
        logits[:, :-1].transpose(1, 2),
        batch["labels"][:, 1:],
        ignore_index=-100,
        reduction="none",
    )
    return -token_losses.sum(dim=1)


def train_dpo_model(
    model, pairs, tokenizer, data_collator, max_length, device, seed,
    num_epochs=1, beta=0.1,
):
    """Continue training the LoRA adapter on chosen/rejected pairs."""
    batches = []
    for pair in pairs:
        # Put the chosen answer first and the rejected answer second.
        examples = []
        for key in ("chosen", "rejected"):
            answer = {"prompt": pair["prompt"], "answer": pair[key]}
            tokens = tokenize_helper(answer, tokenizer, max_length)
            examples.append(tokens)
        chosen_labels = examples[0]["labels"]
        rejected_labels = examples[1]["labels"]
        # Skip identical answers and answers cut short during tokenization.
        if not chosen_labels or not rejected_labels:
            continue
        if chosen_labels == rejected_labels:
            continue
        if chosen_labels[-1] != tokenizer.eos_token_id or rejected_labels[-1] != tokenizer.eos_token_id:
            continue
        batch = data_collator(examples)
        for key in batch:
            batch[key] = batch[key].to(device)
        batches.append(batch)

    print(f"DPO preference pairs: kept {len(batches)}, dropped {len(pairs) - len(batches)}")
    if not batches:
        raise ValueError("No usable DPO pairs. Try more training prompts or a larger generation budget.")

    # Save the starting model's scores before changing any weights.
    model.eval()
    reference_scores = []
    with torch.no_grad():
        for batch in batches:
            chosen, rejected = response_log_probs(model, batch).chunk(2)
            reference_scores.append((chosen, rejected))

    # LoRA has already frozen the original model weights.
    trainable = []
    for parameter in model.parameters():
        if parameter.requires_grad:
            trainable.append(parameter)
    optimizer = torch.optim.AdamW(trainable, lr=5e-5, weight_decay=0.0)
    order = list(range(len(batches)))
    rng = random.Random(seed)
    model.train()
    start = time.perf_counter()
    for epoch in range(num_epochs):
        rng.shuffle(order)
        total_loss = 0.0
        for index in order:
            optimizer.zero_grad()
            chosen, rejected = response_log_probs(model, batches[index]).chunk(2)
            ref_chosen, ref_rejected = reference_scores[index]
            loss = dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"DPO epoch {epoch + 1}: mean training loss {total_loss / len(batches):.4f}")
    return model, time.perf_counter() - start
