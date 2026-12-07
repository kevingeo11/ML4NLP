## Kevin George, Thémis Halka, Sofia Larsson

import torch


def build_prompt(example, prompt_no_input, prompt_with_input):
    """Return {"prompt": formatted_template, "answer": example["output"]}.

    Choose the template according to whether input contains non-whitespace text.
    Keep the answer separate; an empty output at inference still needs a prompt.
    """
    instruction = example["instruction"]
    inp = example.get("input", "") or ""
    output = example["output"]

    if inp.strip():
        prompt = prompt_with_input.format(instruction=instruction, input=inp)
    else:
        prompt = prompt_no_input.format(instruction=instruction)

    return {"prompt": prompt, "answer": output}


def tokenize_helper(batch, tokenizer, max_length):
    """Tokenize ONE prompt/answer example into unpadded SFT lists.

    Return equally sized input_ids, attention_mask, and labels lists. Supervise
    response tokens only. For an unusable example, return three empty lists.
    Follow the EOS/truncation and boundary convention in assignment.md, Step 1.2.
    """
    # TODO[student]: Tokenize, append EOS, truncate, and create response-only labels.
    prompt_ids = tokenizer(batch["prompt"], add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(" " + batch["answer"], add_special_tokens=False)["input_ids"]
    answer_ids = answer_ids + [tokenizer.eos_token_id]

    # The prompt must fit with room for at least one answer token.
    if len(prompt_ids) >= max_length:
        return {"input_ids": [], "attention_mask": [], "labels": []}

    answer_ids = answer_ids[: max_length - len(prompt_ids)]

    input_ids = prompt_ids + answer_ids
    attention_mask = [1] * len(input_ids)
    labels = [-100] * len(prompt_ids) + answer_ids

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def create_data_collator(tokenizer):
    """Return a collator that dynamically right-pads a nonempty batch.

    Padding values: input_ids=PAD, attention_mask=0, labels=-100. Return three
    torch.long tensors of shape (batch_size, longest_length). See Step 1.3.
    """
    def data_collator(batch):
        # Provided: convert the examples' lists into integer tensors.
        input_ids_list = []
        attention_masks_list = []
        labels_list = []
        for example in batch:
            input_ids = torch.tensor(example["input_ids"], dtype=torch.long)
            attention_mask = torch.tensor(example["attention_mask"], dtype=torch.long)
            labels = torch.tensor(example["labels"], dtype=torch.long)
            input_ids_list.append(input_ids)
            attention_masks_list.append(attention_mask)
            labels_list.append(labels)

        # TODO[student]: Find this batch's longest input sequence; assign max_len.
        max_len = max(len(x) for x in input_ids_list)

        def pad_to_max(x_list, pad_value):
            """Right-pad the 1D tensors to max_len and stack them."""
            # TODO[student]: Preserve real values; append padding and return a stack.
            padded = []
            for x in x_list:
                pad_len = max_len - len(x)
                padding = torch.full((pad_len,), pad_value, dtype=torch.long)
                padded.append(torch.cat([x, padding]))
            return torch.stack(padded)

        # Provided: use a different padding value for each field.
        pad_id = tokenizer.pad_token_id
        batch_input_ids = pad_to_max(input_ids_list, pad_value=pad_id)
        batch_attention_mask = pad_to_max(attention_masks_list, pad_value=0)
        batch_labels = pad_to_max(labels_list, pad_value=-100)

        return {
            "input_ids": batch_input_ids,
            "attention_mask": batch_attention_mask,
            "labels": batch_labels,
        }

    return data_collator
