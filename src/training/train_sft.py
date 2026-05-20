

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Dict, List

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig, TrainingArguments)
from trl import SFTConfig, SFTTrainer

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Local model path. Overrides cfg["model"]["name"] so the script works fully
# offline against the on-disk checkpoint. Pass --model-path on the CLI to
# override at run time (e.g. for a fallback Qwen3-4B checkpoint).
# ---------------------------------------------------------------------------
LOCAL_MODEL_PATH = "/mnt/Data/User-data/numol/mol-grpo-optimizer/model"


# ---------------------------------------------------------------------------
def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_variants(jsonl_path: str) -> List[dict]:
    rows: List[dict] = []
    with open(jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    logger.info("Loaded %d SFT variants from %s", len(rows), jsonl_path)
    return rows


def format_example(row: dict, system_prompt: str, user_template: str) -> dict:
    """Build a chat-style prompt + answer for one SFT row."""
    user_msg = user_template.format(seed_smiles=row["seed_smiles"])
    assistant_msg = (
        f"<think>\n{row['cot_trace']}\n</think>\n"
        f"<answer>{row['variant_smiles']}</answer>"
    )
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ]
    }


def build_dataset(rows: List[dict], system_prompt: str,
                  user_template: str, tokenizer) -> Dataset:
    """Convert the JSONL rows into a HF Dataset with a `text` column."""
    formatted = [format_example(r, system_prompt, user_template) for r in rows]
    # Render to string using the tokenizer's chat template (Llama-3-style for
    # DeepSeek-R1-Distill-Llama-8B).
    texts = []
    for ex in formatted:
        try:
            text = tokenizer.apply_chat_template(
                ex["messages"], tokenize=False, add_generation_prompt=False,
            )
        except Exception:
            # Fallback to a simple format if chat template fails
            text = (
                f"<|system|>\n{ex['messages'][0]['content']}\n"
                f"<|user|>\n{ex['messages'][1]['content']}\n"
                f"<|assistant|>\n{ex['messages'][2]['content']}"
            )
        texts.append(text)
    return Dataset.from_dict({"text": texts})


# ---------------------------------------------------------------------------
def load_quantized_model(cfg: dict, model_path: str):
    """Load DeepSeek-R1-Distill-Llama-8B in 4-bit NF4 with double quantization
    from a local checkpoint directory."""
    model_cfg = cfg["model"]
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=model_cfg.get("load_in_4bit", True),
        bnb_4bit_quant_type=model_cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_use_double_quant=model_cfg.get("bnb_4bit_use_double_quant", True),
        bnb_4bit_compute_dtype=getattr(torch, model_cfg.get(
            "bnb_4bit_compute_dtype", "bfloat16")),
    )
    logger.info("Loading model from local path: %s", model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb_cfg,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,
    )
    model = prepare_model_for_kbit_training(model)
    return model


def attach_lora(model, lora_cfg: dict):
    config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"],
        target_modules=lora_cfg["target_modules"],
        bias=lora_cfg.get("bias", "none"),
        task_type=lora_cfg.get("task_type", "CAUSAL_LM"),
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


# ---------------------------------------------------------------------------
def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sft_config.yaml")
    ap.add_argument("--model-path", default=LOCAL_MODEL_PATH,
                    help="Local path to the DeepSeek-R1-Distill-Llama-8B "
                         "checkpoint. Overrides cfg['model']['name'].")
    ap.add_argument("--dry-run", action="store_true",
                    help="Build datasets and confirm config; don't train.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    logger.info("Loaded config: %s", args.config)
    logger.info("Using local model path: %s", args.model_path)

    if not os.path.isdir(args.model_path):
        raise FileNotFoundError(
            f"Model path does not exist or is not a directory: {args.model_path}"
        )

    # Load tokenizer first (we need its chat template for dataset prep)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Build dataset
    variants = load_variants(cfg["data"]["variants_path"])
    ds = build_dataset(
        variants,
        system_prompt=cfg["prompt"]["system"],
        user_template=cfg["prompt"]["user_template"],
        tokenizer=tokenizer,
    )
    logger.info("Built dataset with %d examples", len(ds))

    if args.dry_run:
        logger.info("Dry run — printing first 2 examples and exiting.")
        for i in range(min(2, len(ds))):
            print("===")
            print(ds[i]["text"][:1500])
        return

    # Load model
    logger.info("Loading model in 4-bit NF4 ...")
    model = load_quantized_model(cfg, args.model_path)
    model = attach_lora(model, cfg["lora"])

    # Configure SFT trainer
    tr = cfg["training"]
    sft_config = SFTConfig(
        output_dir=tr["output_dir"],
        num_train_epochs=tr["num_train_epochs"],
        per_device_train_batch_size=tr["per_device_train_batch_size"],
        gradient_accumulation_steps=tr["gradient_accumulation_steps"],
        learning_rate=tr["learning_rate"],
        lr_scheduler_type=tr["lr_scheduler_type"],
        warmup_ratio=tr["warmup_ratio"],
        max_seq_length=tr["max_seq_length"],
        logging_steps=tr["logging_steps"],
        save_strategy=tr["save_strategy"],
        save_total_limit=tr["save_total_limit"],
        bf16=tr.get("bf16", True),
        optim=tr.get("optim", "paged_adamw_8bit"),
        weight_decay=tr.get("weight_decay", 0.01),
        seed=tr.get("seed", 42),
        report_to=tr.get("report_to", "none"),
        dataset_text_field="text",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=ds,
        processing_class=tokenizer,
    )

    logger.info("Starting SFT training ...")
    trainer.train()

    final_out = os.path.join(tr["output_dir"], "final")
    os.makedirs(final_out, exist_ok=True)
    trainer.save_model(final_out)
    tokenizer.save_pretrained(final_out)
    logger.info("Saved final SFT adapter to %s", final_out)


if __name__ == "__main__":
    main()