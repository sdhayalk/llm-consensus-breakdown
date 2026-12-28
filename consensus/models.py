"""The eight models and how they are loaded. E1, E2 and the readout check all
load a model through load_model, so every experiment uses identical settings."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# (Hugging Face id, quantization, name used in the paper's tables), in table order.
# The four largest models run in 4-bit so that they fit on a 12 GB GPU.
MODELS = [
    ("Qwen/Qwen2.5-0.5B-Instruct",         "none", "Qwen2.5-0.5B"),
    ("Qwen/Qwen2.5-1.5B-Instruct",         "none", "Qwen2.5-1.5B"),
    ("Qwen/Qwen2.5-3B-Instruct",           "none", "Qwen2.5-3B"),
    ("Qwen/Qwen2.5-7B-Instruct",           "4bit", "Qwen2.5-7B"),
    ("google/gemma-3-4b-it",               "none", "gemma-3-4b"),
    ("google/gemma-2-9b-it",               "4bit", "gemma-2-9b"),
    ("meta-llama/Llama-3.1-8B-Instruct",   "4bit", "Llama-3.1-8B"),
    ("mistralai/Mistral-7B-Instruct-v0.3", "4bit", "Mistral-7B"),
]

FAMILY = {"Qwen": "Qwen", "gemma": "Gemma", "Llama": "Llama", "Mistral": "Mistral"}


def tag(model_id):
    """File tag of a model: the last part of its Hugging Face id."""
    return model_id.split("/")[-1]


TAGS = [tag(m) for m, _, _ in MODELS]
NAME = {tag(m): name for m, _, name in MODELS}
QUANT = {tag(m): q for m, q, _ in MODELS}


def family(t):
    return next(v for k, v in FAMILY.items() if t.startswith(k))


def load_model(name, quant="none"):
    """quant: 'none' -> bf16 weights; '4bit' -> bitsandbytes NF4 with bf16 compute."""
    tok = AutoTokenizer.from_pretrained(name)
    kw = {}
    if "gemma-2" in name.lower():
        kw["attn_implementation"] = "eager"   # Gemma-2's attention soft-capping is only exact in eager mode
    if quant == "4bit":
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_use_double_quant=True)
        mdl = AutoModelForCausalLM.from_pretrained(
            name, quantization_config=q, dtype=torch.bfloat16, device_map="cuda", **kw).eval()
    elif quant == "none":
        mdl = AutoModelForCausalLM.from_pretrained(
            name, dtype=torch.bfloat16, device_map="cuda", **kw).eval()
    else:
        raise ValueError(quant)
    return tok, mdl


def precision_label(quant):
    return {"none": "bf16", "4bit": "nf4-4bit"}[quant]
