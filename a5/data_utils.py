import torch


def build_prompt(example, prompt_no_input, prompt_with_input):
    """Return {"prompt": formatted_template, "answer": example["output"]}.

    Choose the template according to whether input contains non-whitespace text.
    Keep the answer separate; an empty output at inference still needs a prompt.
    """
    instruction = example["instruction"]
    inp = example.get("input", "") or ""
    output = example["output"]

    # TODO[student]: Choose and format the template; return prompt and answer.
    raise NotImplementedError("Implement prompt construction for Alpaca examples.")


def tokenize_helper(batch, tokenizer, max_length):
    """Tokenize ONE prompt/answer example into unpadded SFT lists.

    Return equally sized input_ids, attention_mask, and labels lists. Supervise
    response tokens only. For an unusable example, return three empty lists.
    Follow the EOS/truncation and boundary convention in assignment.md, Step 1.2.
    """
    # TODO[student]: Tokenize, append EOS, truncate, and create response-only labels.
    raise NotImplementedError(
        "Implement tokenization, EOS, truncation, and response masking."
    )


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
        raise NotImplementedError("Compute max_len for this batch.")

        def pad_to_max(x_list, pad_value):
            """Right-pad the 1D tensors to max_len and stack them."""
            # TODO[student]: Preserve real values; append padding and return a stack.
            raise NotImplementedError("Implement right-padding and stacking.")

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
