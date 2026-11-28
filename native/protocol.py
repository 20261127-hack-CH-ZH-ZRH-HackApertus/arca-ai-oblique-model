"""One native multimodal prefill and six constrained token decisions per Galaxus image."""

import string

import torch
from PIL import Image
from torch.nn import functional as F

from contract import CLASSES
from .data import local_image


CODES = (string.ascii_uppercase + string.ascii_lowercase)[:sum(map(len, CLASSES.values()))]
OFFSETS = {}
offset = 0
for dimension, choices in CLASSES.items():
    OFFSETS[dimension] = slice(offset, offset + len(choices))
    offset += len(choices)

PROMPT = "Inspect the complete product image. Choose one indicated code for each field.\n" + "\n".join(
    field + " = " + ", ".join(f"{code} {label}" for code, label in zip(CODES[OFFSETS[field]], labels))
    for field, labels in CLASSES.items()
)


def conversation(image):
    return [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}]


def answer_ids(processor, output_size):
    tokenizer = processor.tokenizer
    rendered = processor.apply_chat_template(conversation(Image.new("RGB", (32, 32))),
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prefix = tokenizer.encode(rendered, add_special_tokens=False)
    ids = []
    for code in CODES:
        extended = tokenizer.encode(rendered + code, add_special_tokens=False)
        if (extended[:-1] != prefix or extended[-1] in tokenizer.all_special_ids
                or extended[-1] >= output_size or extended[-1] in ids):
            raise ValueError(f"answer code {code!r} is not a distinct ordinary one-token continuation")
        ids.append(extended[-1])
    return torch.tensor(ids, dtype=torch.long)


def composite(image):
    rgba = image.convert("RGBA")
    white = Image.new("RGBA", rgba.size, "white")
    white.alpha_composite(rgba)
    return white.convert("RGB")


def prepare_images(images, processor, max_pixels):
    if max_pixels < 16384:
        raise ValueError("max_pixels must be at least 16384")
    return processor.apply_chat_template(
        [conversation(composite(image)) for image in images], tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_tensors="pt", return_dict=True,
        processor_kwargs={"text_kwargs": {"padding": True},
                          "images_kwargs": {"size": {"min_pixels": 16384, "max_pixels": max_pixels}}})


def prepare_image(image, processor, max_pixels):
    return prepare_images([image], processor, max_pixels)


def read_rgb(row, dataset):
    with Image.open(local_image(dataset, row["image_path"])) as image:
        return image.convert("RGBA")


def image_states(images, model, processor, max_pixels):
    inputs = prepare_images(images, processor, max_pixels).to(model.device)
    mask = inputs.attention_mask
    last = torch.arange(mask.shape[1], device=mask.device).expand_as(mask).masked_fill(mask == 0, -1).amax(dim=1)
    hidden = model.model(**inputs, use_cache=False).last_hidden_state
    return hidden[torch.arange(mask.shape[0], device=mask.device), last]


def state(image, model, processor, max_pixels):
    return image_states([image], model, processor, max_pixels)


def decision_logits(model, hidden, token_ids):
    head = model.lm_head.weight
    return F.linear(hidden.to(device=head.device, dtype=head.dtype), head.index_select(0, token_ids.to(head.device)))


def predictions_from_logits(logits):
    choices = {d: logits[:, span].argmax(dim=-1).tolist() for d, span in OFFSETS.items()}
    return [{d: CLASSES[d][indices[i]] for d, indices in choices.items()} for i in range(len(logits))]


@torch.inference_mode()
def predict_images(images, model, processor, token_ids, max_pixels):
    hidden = image_states(images, model, processor, max_pixels)
    return predictions_from_logits(decision_logits(model, hidden, token_ids))


def predict_image(image, model, processor, token_ids, max_pixels):
    return predict_images([image], model, processor, token_ids, max_pixels)[0]
