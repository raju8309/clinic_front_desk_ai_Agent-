"""
train.py v2: LoRA fine-tune Qwen2.5-7B-Instruct on our clinic conversations (run on a RunPod GPU POD)
   Input : train.jsonl (clean conversations from make_data.py) + gold.jsonl (perfect bookings from make_gold.py)
   Output: clinic-lora/   (the small LoRA adapter, ~100 MB)
           clinic-merged/ (base + adapter merged = a normal model folder vLLM can serve)
   Optional: if HF_REPO is set, uploads clinic-merged to a PRIVATE Hugging Face repo.

   We only train on the ASSISTANT parts (what the agent says + its tool calls).
   Patient messages, tool results and the system prompt are context, not something to imitate.

Run on the pod:
   pip install -U transformers peft accelerate huggingface_hub
   python train.py                                   # train + merge
   read -s HF_TOKEN; export HF_TOKEN                 # paste a WRITE token (never in chat)
   HF_REPO=<your-hf-username>/clinic-qwen7b-ft python train.py --push-only
"""
import json
import os
import random
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

BASE = os.environ.get("BASE", "Qwen/Qwen2.5-7B-Instruct")
FILES = ["train.jsonl", "gold.jsonl"]
EPOCHS = float(os.environ.get("EPOCHS", "2"))
MAX_LEN = 4096
START, END = "<|im_start|>assistant\n", "<|im_end|>"


def load():
    """Read both files, turn tool-call arguments into dicts (Qwen's template expects dicts), split 90/10."""
    rows = []
    for name in FILES:
        for line in open(name):
            ex = json.loads(line)
            for m in ex["messages"]:
                for tc in m.get("tool_calls") or []:
                    if isinstance(tc["function"]["arguments"], str):
                        tc["function"]["arguments"] = json.loads(tc["function"]["arguments"] or "{}")
            rows.append(ex)
    random.seed(7)
    random.shuffle(rows)
    n_val = max(5, len(rows) // 10)
    return rows[n_val:], rows[:n_val]


def encode(tok, ex):
    """Render with Qwen's own chat template (same one vLLM uses), then label ONLY the assistant spans."""
    text = tok.apply_chat_template(ex["messages"], tools=ex["tools"], tokenize=False)
    enc = tok(text, return_offsets_mapping=True, truncation=True, max_length=MAX_LEN, add_special_tokens=False)
    spans, i = [], 0
    while (s := text.find(START, i)) != -1:
        e = text.find(END, s)
        spans.append((s + len(START), e + len(END)))
        i = e
    labels = [tid if any(a <= start < b for a, b in spans) else -100
              for tid, (start, _) in zip(enc["input_ids"], enc["offset_mapping"])]
    return {"input_ids": enc["input_ids"], "labels": labels}


def collate(batch, pad):
    n = max(len(b["input_ids"]) for b in batch)
    return {
        "input_ids": torch.tensor([b["input_ids"] + [pad] * (n - len(b["input_ids"])) for b in batch]),
        "labels": torch.tensor([b["labels"] + [-100] * (n - len(b["labels"])) for b in batch]),
        "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (n - len(b["input_ids"])) for b in batch]),
    }


def train():
    tok = AutoTokenizer.from_pretrained(BASE)
    train_rows, val_rows = load()
    train_set = [encode(tok, ex) for ex in train_rows]
    val_set = [encode(tok, ex) for ex in val_rows]
    print(f"examples: {len(train_set)} train / {len(val_set)} val | "
          f"longest {max(len(x['input_ids']) for x in train_set)} tokens")
    sample = train_set[0]
    print("---- what the model LEARNS from example 1 (assistant parts only) ----")
    print(tok.decode([t for t, l in zip(sample["input_ids"], sample["labels"]) if l != -100])[:800])
    print("----")

    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir="runs", num_train_epochs=EPOCHS, per_device_train_batch_size=1, gradient_accumulation_steps=8,
        learning_rate=1e-4, lr_scheduler_type="cosine", warmup_steps=2, logging_steps=5,
        eval_strategy="epoch", save_strategy="no", bf16=True, report_to=[], remove_unused_columns=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    trainer = Trainer(model=model, args=args, train_dataset=train_set, eval_dataset=val_set,
                      data_collator=lambda b: collate(b, tok.pad_token_id))
    trainer.train()

    model.save_pretrained("clinic-lora")
    print("saved adapter -> clinic-lora/ ; merging ...")
    merged = model.merge_and_unload()
    merged.save_pretrained("clinic-merged", safe_serialization=True)
    tok.save_pretrained("clinic-merged")
    print("DONE: merged model -> clinic-merged/")


def push():
    from huggingface_hub import HfApi
    repo = os.environ["HF_REPO"]
    api = HfApi()  # uses the HF_TOKEN env var
    api.create_repo(repo, private=True, exist_ok=True)
    api.upload_folder(folder_path="clinic-merged", repo_id=repo)
    print(f"PUSHED: https://huggingface.co/{repo} (private)")


if __name__ == "__main__":
    if "--push-only" in sys.argv:
        push()
    else:
        train()
