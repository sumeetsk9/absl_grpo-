# """
# Stage 3 — Final Evaluation across four model conditions.

# Reference: FINAL_TECHNICAL_DOCUMENTATION_v3.md §18.

# Conditions:
#   * base          — Qwen3-8B, no fine-tuning
#   * sft_only      — SFT warm-start only
#   * plain_grpo    — SFT → plain GRPO
#   * abls_grpo     — SFT → GRPO with all augmentations

# For each condition:
#   * Load the model with the appropriate adapter (or no adapter for base).
#   * For each of 60 eval seeds, generate 16 completions at T=0.8, top_p=0.95.
#   * Score each completion against §18.2 metrics.
#   * Write summary + details + failure rows to results/evaluation/.

# CLI:
#     python -m src.evaluation.evaluate --config configs/eval_config.yaml
#     python -m src.evaluation.evaluate --config configs/eval_config.yaml \
#         --conditions base sft_only plain_grpo abls_grpo
# """

# from __future__ import annotations

# import argparse
# import json
# import logging
# import os
# import sys
# from typing import Dict, List, Optional, Set

# import numpy as np
# import pandas as pd
# import torch
# import yaml
# from peft import PeftModel
# from rdkit import Chem
# from tqdm import tqdm
# from transformers import (AutoModelForCausalLM, AutoTokenizer,
#                           BitsAndBytesConfig)

# _HERE = os.path.dirname(os.path.abspath(__file__))
# _ROOT = os.path.dirname(os.path.dirname(_HERE))
# if _ROOT not in sys.path:
#     sys.path.insert(0, _ROOT)

# from src.chemistry.fingerprints import tanimoto_smiles  # noqa: E402
# from src.chemistry.filters import qed_score  # noqa: E402
# from src.chemistry.scaffolds import murcko_scaffold_smiles  # noqa: E402
# from src.chemistry.smiles import extract_smiles, fast_canonicalize  # noqa: E402
# from src.evaluation.failure_analysis import write_failures  # noqa: E402
# from src.evaluation.metrics import EvalMetrics, EvalRow, compute_metrics  # noqa: E402

# logger = logging.getLogger(__name__)


# def load_yaml(path: str) -> dict:
#     with open(path, "r") as f:
#         return yaml.safe_load(f)


# def load_model_for_condition(model_name: str, adapter_path: Optional[str],
#                              device: torch.device):
#     """Load a 4-bit base, optionally attach a LoRA adapter."""
#     bnb_cfg = BitsAndBytesConfig(
#         load_in_4bit=True, bnb_4bit_quant_type="nf4",
#         bnb_4bit_use_double_quant=True,
#         bnb_4bit_compute_dtype=torch.bfloat16,
#     )
#     base = AutoModelForCausalLM.from_pretrained(
#         model_name, quantization_config=bnb_cfg, device_map={"": device},
#         trust_remote_code=True,
#     )
#     if adapter_path and os.path.exists(adapter_path):
#         logger.info("Attaching adapter: %s", adapter_path)
#         model = PeftModel.from_pretrained(base, adapter_path,
#                                           is_trainable=False)
#     else:
#         model = base
#     model.eval()
#     return model


# def build_prompt(tokenizer, system_prompt: str, user_template: str,
#                  seed_smiles: str) -> str:
#     msgs = [
#         {"role": "system", "content": system_prompt},
#         {"role": "user", "content": user_template.format(seed_smiles=seed_smiles)},
#     ]
#     try:
#         return tokenizer.apply_chat_template(
#             msgs, tokenize=False, add_generation_prompt=True)
#     except Exception:
#         return (f"<|system|>\n{msgs[0]['content']}\n"
#                 f"<|user|>\n{msgs[1]['content']}\n<|assistant|>\n")


# @torch.no_grad()
# def generate_for_seed(model, tokenizer, prompt: str, n: int,
#                       max_new_tokens: int, temperature: float, top_p: float,
#                       device: torch.device) -> List[str]:
#     """Return n decoded completion texts for one seed."""
#     enc = tokenizer(prompt, return_tensors="pt").to(device)
#     prompt_len = enc.input_ids.size(1)
#     out = model.generate(
#         input_ids=enc.input_ids.repeat(n, 1),
#         attention_mask=enc.attention_mask.repeat(n, 1),
#         do_sample=True, temperature=max(0.1, temperature), top_p=top_p,
#         max_new_tokens=max_new_tokens,
#         pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
#         eos_token_id=tokenizer.eos_token_id,
#     )
#     return [tokenizer.decode(out[i, prompt_len:].cpu(), skip_special_tokens=True)
#             for i in range(n)]


# def score_completion(seed_smiles: str, seed_qed: float, seed_canon: str,
#                      comp_text: str) -> EvalRow:
#     """Turn one decoded completion into an EvalRow."""
#     raw = extract_smiles(comp_text)
#     canon = fast_canonicalize(raw) if raw else None

#     if canon is None:
#         return EvalRow(
#             seed_smiles=seed_smiles, seed_qed=seed_qed,
#             completion_smiles=None, completion_qed=0.0, delta_qed=0.0,
#             tanimoto=None, in_band=False, valid=False, scaffold=None,
#         )

#     mol = Chem.MolFromSmiles(canon)
#     if mol is None:
#         return EvalRow(seed_smiles=seed_smiles, seed_qed=seed_qed,
#                        completion_smiles=None, completion_qed=0.0, delta_qed=0.0,
#                        tanimoto=None, in_band=False, valid=False, scaffold=None)
#     try:
#         Chem.SanitizeMol(mol)
#     except Exception:
#         return EvalRow(seed_smiles=seed_smiles, seed_qed=seed_qed,
#                        completion_smiles=None, completion_qed=0.0, delta_qed=0.0,
#                        tanimoto=None, in_band=False, valid=False, scaffold=None)
#     if len(Chem.GetMolFrags(mol)) != 1:
#         return EvalRow(seed_smiles=seed_smiles, seed_qed=seed_qed,
#                        completion_smiles=None, completion_qed=0.0, delta_qed=0.0,
#                        tanimoto=None, in_band=False, valid=False, scaffold=None)

#     if canon == seed_canon:
#         # Identity: count as valid but tanimoto=1.0 — failure analysis will
#         # tag this as 'identity' bucket.
#         return EvalRow(seed_smiles=seed_smiles, seed_qed=seed_qed,
#                        completion_smiles=canon,
#                        completion_qed=qed_score(mol),
#                        delta_qed=0.0, tanimoto=1.0, in_band=False, valid=True,
#                        scaffold=murcko_scaffold_smiles(canon))

#     qv = qed_score(mol)
#     t = tanimoto_smiles(seed_canon, canon) or 0.0
#     return EvalRow(
#         seed_smiles=seed_smiles, seed_qed=seed_qed,
#         completion_smiles=canon, completion_qed=qv,
#         delta_qed=qv - seed_qed, tanimoto=t,
#         in_band=(0.3 <= t <= 0.7), valid=True,
#         scaffold=murcko_scaffold_smiles(canon),
#     )


# def evaluate_condition(condition_key: str, condition_cfg: dict,
#                        eval_seeds: pd.DataFrame, eval_cfg: dict,
#                        train_scaffolds: Set[str],
#                        device: torch.device) -> tuple:
#     """Run one condition; returns (EvalMetrics, list[EvalRow])."""
#     logger.info("=== Evaluating condition: %s (%s) ===",
#                 condition_key, condition_cfg["label"])
#     tokenizer = AutoTokenizer.from_pretrained(condition_cfg["model_name"],
#                                               trust_remote_code=True)
#     if tokenizer.pad_token is None:
#         tokenizer.pad_token = tokenizer.eos_token
#     model = load_model_for_condition(
#         condition_cfg["model_name"], condition_cfg.get("adapter_path"), device)

#     rows: List[EvalRow] = []
#     e = eval_cfg["evaluation"]
#     for _, seed in tqdm(eval_seeds.iterrows(), total=len(eval_seeds),
#                         desc=condition_key):
#         prompt = build_prompt(tokenizer, eval_cfg["prompt"]["system"],
#                               eval_cfg["prompt"]["user_template"],
#                               seed["smiles"])
#         comps = generate_for_seed(
#             model, tokenizer, prompt,
#             n=e["completions_per_seed"],
#             max_new_tokens=e["max_new_tokens"],
#             temperature=e["temperature"], top_p=e["top_p"],
#             device=device,
#         )
#         seed_canon = fast_canonicalize(seed["smiles"]) or seed["smiles"]
#         seed_qed = float(seed.get("qed", qed_score(
#             Chem.MolFromSmiles(seed["smiles"]))))
#         for c in comps:
#             rows.append(score_completion(seed["smiles"], seed_qed,
#                                           seed_canon, c))

#     metrics = compute_metrics(rows, train_scaffolds)
#     del model
#     if torch.cuda.is_available():
#         torch.cuda.empty_cache()
#     return metrics, rows


# def main() -> None:
#     logging.basicConfig(level=logging.INFO,
#                         format="%(asctime)s %(levelname)s %(message)s")
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--config", default="configs/eval_config.yaml")
#     ap.add_argument("--conditions", nargs="*", default=None,
#                     help="Subset of conditions to run.")
#     args = ap.parse_args()

#     cfg = load_yaml(args.config)
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     eval_seeds = pd.read_csv(cfg["data"]["seeds_eval_path"]).head(
#         cfg["evaluation"]["num_seeds"])
#     logger.info("Eval seeds loaded: %d", len(eval_seeds))

#     # Train scaffold set (for novel-scaffold metric)
#     train_scaffolds: Set[str] = set()
#     train_path = cfg.get("data", {}).get(
#         "seeds_train_path", "data/processed/seeds_train.csv")
#     if os.path.exists(train_path):
#         train_df = pd.read_csv(train_path)
#         for s in train_df["smiles"]:
#             sc = murcko_scaffold_smiles(s)
#             if sc:
#                 train_scaffolds.add(sc)
#         logger.info("Loaded %d train scaffolds for novelty metric",
#                     len(train_scaffolds))

#     out_dir = cfg["output"]["results_dir"]
#     os.makedirs(out_dir, exist_ok=True)

#     conditions = args.conditions or list(cfg["conditions"].keys())
#     summary_records = []
#     all_details = []

#     for cond_key in conditions:
#         cond = cfg["conditions"][cond_key]
#         try:
#             metrics, rows = evaluate_condition(
#                 cond_key, cond, eval_seeds, cfg, train_scaffolds, device,
#             )
#         except Exception as e:
#             logger.error("Condition %s failed: %s", cond_key, e)
#             continue

#         # Write details
#         details_path = os.path.join(out_dir, f"details_{cond_key}.jsonl")
#         with open(details_path, "w") as f:
#             for r in rows:
#                 row_dict = {
#                     "seed_smiles": r.seed_smiles, "seed_qed": r.seed_qed,
#                     "completion_smiles": r.completion_smiles,
#                     "completion_qed": r.completion_qed,
#                     "delta_qed": r.delta_qed, "tanimoto": r.tanimoto,
#                     "in_band": r.in_band, "valid": r.valid,
#                     "scaffold": r.scaffold,
#                 }
#                 f.write(json.dumps(row_dict) + "\n")

#         # Write failure buckets
#         failures_path = os.path.join(out_dir, f"failures_{cond_key}.jsonl")
#         buckets = write_failures(rows, failures_path)

#         rec = {"condition": cond_key, "label": cond["label"]}
#         rec.update(metrics.as_dict())
#         rec["buckets"] = buckets
#         summary_records.append(rec)
#         all_details.extend(rows)

#         logger.info("%s: validity=%.3f Δq=%+.3f in_band=%.3f "
#                     "success=%.3f T̄=%.3f NSR=%.3f",
#                     cond_key, metrics.validity, metrics.mean_delta_qed,
#                     metrics.in_band_rate, metrics.success_rate,
#                     metrics.mean_tanimoto, metrics.novel_scaffold_rate)
#         logger.info("  bucket counts: %s", buckets)

#     # Final summary table
#     if summary_records:
#         summary_df = pd.DataFrame(summary_records)
#         # Drop the nested buckets column from CSV (keep in JSON only)
#         summary_csv = summary_df.drop(columns=["buckets"], errors="ignore")
#         os.makedirs(os.path.dirname(cfg["output"]["summary_path"]),
#                     exist_ok=True)
#         summary_csv.to_csv(cfg["output"]["summary_path"], index=False)
#         with open(cfg["output"]["summary_path"].replace(".csv", ".json"),
#                   "w") as f:
#             json.dump(summary_records, f, indent=2)
#         logger.info("Wrote summary -> %s", cfg["output"]["summary_path"])
#         print("\n=== EVALUATION SUMMARY ===")
#         print(summary_csv.to_string(index=False, float_format="%.3f"))


# if __name__ == "__main__":
#     main()




"""
Stage 3 — Final Evaluation across four model conditions.

Reference: FINAL_TECHNICAL_DOCUMENTATION_v3.md §18.

Conditions evaluated:
  base        — base model, no fine-tuning
  sft_only    — SFT checkpoint only
  plain_grpo  — SFT → plain GRPO (epoch_0 or later)
  abls_grpo   — SFT → GRPO with all augmentations

Usage
-----
# Evaluate one checkpoint (quickest):
python -m src.evaluation.evaluate \
    --model_path /mnt/Data/User-data/numol/mol-grpo-optimizer/checkpoints/grpo_plain/epoch_0 \
    --base_model_name <hf-model-id-or-local-path> \
    --label plain_grpo_ep1

# Evaluate the SFT checkpoint:
python -m src.evaluation.evaluate \
    --model_path /mnt/Data/User-data/numol/mol-grpo-optimizer/checkpoints/sft/final \
    --label sft_only

# Evaluate all four conditions from a config file:
python -m src.evaluation.evaluate --config configs/eval_config.yaml

Notes
-----
* Model-agnostic — does NOT assume Qwen.  Chat template is applied when
  the tokenizer supports it; plain text prompt used otherwise.
* GRPO checkpoints with a policy/ subdirectory are detected automatically.
  The adapter is loaded from <checkpoint>/policy/ when found.
* Generation is batched (all N completions in one forward pass) ~8x faster
  than a sequential loop.  Falls back to sequential on OOM.
* Thinking mode is auto-enabled only when the tokenizer accepts it.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import torch
import yaml
from peft import PeftModel
from rdkit import Chem
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.chemistry.scaffolds import (                          # noqa: E402
    compute_scaffold_set,
)
from src.data.filter_seeds import load_seeds                   # noqa: E402
from src.evaluation.failure_analysis import (                  # noqa: E402
    build_failure_report,
    print_failure_report,
    save_failure_report,
)
from src.evaluation.metrics import (                           # noqa: E402
    aggregate_metrics,
    format_metrics_table,
    METRICS_TABLE_HEADER,
    per_seed_metrics,
    score_completion,
)
from src.evaluation.plots import plot_all_evaluation           # noqa: E402

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

# ─────────────────────────────────────────────────────────────────────────────
# CHECKPOINT RESOLUTION
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_adapter_path(checkpoint_path: str) -> Optional[str]:
    """
    GRPO checkpoints may store the LoRA adapter under a policy/ subfolder.

    Search order:
      1. <checkpoint>/adapter_config.json          — direct adapter
      2. <checkpoint>/policy/adapter_config.json   — TRL/custom-loop layout
      3. None                                      — treat as full model

    Returns the directory that contains adapter_config.json, or None.
    """
    p = Path(checkpoint_path)
    if (p / "adapter_config.json").exists():
        logger.info("Adapter found at: %s", p)
        return str(p)
    if (p / "policy" / "adapter_config.json").exists():
        logger.info("Adapter found at: %s/policy", p)
        return str(p / "policy")
    logger.info("No adapter_config.json found in %s — treating as full-weight checkpoint", p)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_model_and_tokenizer(
    base_model_name: str,
    adapter_path: Optional[str] = None,
    load_in_4bit: bool = True,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load a causal-LM and attach an optional LoRA adapter.

    Parameters
    ----------
    base_model_name : str
        HF model id or local path.  For checkpoints that saved full weights
        (SFT, or full GRPO), pass the checkpoint path directly.
    adapter_path : str or None
        Directory containing adapter_config.json.  None = no adapter.
    load_in_4bit : bool
        4-bit NF4 QLoRA quantisation (reduces VRAM ~4×).
    """
    logger.info("Loading tokenizer : %s", base_model_name)
    tok = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token    = tok.eos_token
        tok.pad_token_id = tok.eos_token_id

    logger.info("Loading base model: %s  (4bit=%s)", base_model_name, load_in_4bit)
    if load_in_4bit:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            quantization_config=bnb,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )

    if adapter_path:
        logger.info("Attaching adapter : %s", adapter_path)
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)

    model.eval()
    return model, tok


# ─────────────────────────────────────────────────────────────────────────────
# PROMPT BUILDING  — model-agnostic
# ─────────────────────────────────────────────────────────────────────────────

_SYSTEM = (
    "You are a medicinal chemist. Given a seed SMILES, reason step by step "
    "about which structural changes will increase QED while keeping Tanimoto "
    "similarity between 0.3 and 0.7 to the seed. "
    "Output ONLY the optimized SMILES inside <answer> tags.\n"
    "Format: <think>your reasoning</think><answer>SMILES</answer>"
)

_SIMPLE = (
    "Output only a single valid SMILES string that is a drug-like variant "
    "of: {seed}\nSMILES:"
)

_FULL_USER = "Seed: {seed}\nOptimize:"


def _tokenizer_supports_thinking(tok) -> bool:
    """Return True only if apply_chat_template accepts enable_thinking=True."""
    try:
        tok.apply_chat_template(
            [{"role": "user", "content": "x"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        return True
    except (TypeError, Exception):
        return False


def _build_prompt(
    tok, seed_smiles: str, use_thinking: bool, simple: bool,
    system_prompt: Optional[str] = None, user_template: Optional[str] = None,
) -> str:
    """
    Construct the full input string for one seed.

    system_prompt : overrides default system message (config: prompt.system)
    user_template : overrides default user message   (config: prompt.user_template)
                    Must contain {seed_smiles} placeholder.

    Priority:
      1. Chat template with enable_thinking=True  (fine-tuned models)
      2. Chat template without thinking
      3. Plain text fallback (models without a chat template)
    """
    sys_msg  = (system_prompt or _SYSTEM).strip()
    user_msg = (user_template or _FULL_USER).format(seed_smiles=seed_smiles, seed=seed_smiles)
    if simple:
        messages = [{"role": "user", "content": _SIMPLE.format(seed=seed_smiles)}]
    else:
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user",   "content": user_msg},
        ]

    if use_thinking:
        try:
            return tok.apply_chat_template(
                messages, tokenize=False,
                add_generation_prompt=True, enable_thinking=True,
            )
        except (TypeError, Exception):
            pass

    try:
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
    except Exception:
        # Plain-text fallback for models without a chat template
        sys_part  = messages[0]["content"] if len(messages) == 2 else ""
        user_part = messages[-1]["content"]
        return f"{sys_part}\n\n{user_part}\n" if sys_part else f"{user_part}\n"


def _stop_ids(tok) -> List[int]:
    """Collect all valid EOS / end-of-turn token ids."""
    ids: Set[int] = set()
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    for t in ["<|im_end|>", "</s>", "<|endoftext|>", "<|eot_id|>"]:
        try:
            tid = tok.convert_tokens_to_ids(t)
            if tid and tid != tok.unk_token_id:
                ids.add(tid)
        except Exception:
            pass
    return list(ids) or [tok.eos_token_id]


# ─────────────────────────────────────────────────────────────────────────────
# BATCHED GENERATION
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def _generate(
    model, tok, prompt: str,
    n: int, max_new: int, temp: float, top_p: float,
) -> List[str]:
    """
    Generate n completions for one prompt in a single batched call.
    Falls back to sequential on OOM.
    """
    device  = next(model.parameters()).device
    sids    = _stop_ids(tok)
    pad_id  = tok.pad_token_id or tok.eos_token_id

    enc    = tok(prompt, return_tensors="pt", truncation=True,
                 max_length=512, padding=False)
    ids    = enc.input_ids.to(device)           # (1, P)
    mask   = enc.attention_mask.to(device)
    plen   = ids.shape[1]

    gen_kwargs = dict(
        do_sample=True,
        temperature=max(0.01, temp),
        top_p=top_p,
        max_new_tokens=max_new,
        pad_token_id=pad_id,
        eos_token_id=sids,
        repetition_penalty=1.1,
        use_cache=True,
    )

    def _decode(out, i):
        return tok.decode(out[i, plen:], skip_special_tokens=True)

    # Attempt batched
    try:
        out = model.generate(
            input_ids=ids.repeat(n, 1),
            attention_mask=mask.repeat(n, 1),
            **gen_kwargs,
        )
        return [_decode(out, i) for i in range(n)]
    except torch.cuda.OutOfMemoryError:
        logger.warning("Batch OOM — switching to sequential (n=%d)", n)
        gc.collect()
        torch.cuda.empty_cache()

    # Sequential fallback
    results = []
    for _ in range(n):
        try:
            out = model.generate(input_ids=ids, attention_mask=mask, **gen_kwargs)
            results.append(_decode(out, 0))
        except Exception as e:
            logger.warning("Generation error: %s", e)
            results.append("")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# CORE EVALUATION LOOP
# ─────────────────────────────────────────────────────────────────────────────

def run_evaluation(
    model,
    tokenizer,
    eval_seeds: List[Dict],
    n_completions: int = 16,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_new_tokens: int = 200,
    training_scaffolds: Optional[Set[str]] = None,
    label: str = "model",
    output_dir: str = "outputs/metrics",
    simple_prompt: bool = False,
    system_prompt: Optional[str] = None,
    user_template: Optional[str] = None,
) -> Tuple[Dict, List[Dict], Dict[str, List[Dict]]]:
    """
    Model-agnostic evaluation loop.

    system_prompt : overrides the default system message
    user_template : overrides the default user message ({seed_smiles} placeholder)

    Returns
    -------
    metrics       : dict with all 6 benchmark metrics + extras
    all_results   : flat list of per-completion scored dicts
    seed_results  : {seed_smiles: [result_dict, ...]}
    """
    use_thinking = _tokenizer_supports_thinking(tokenizer)
    logger.info("[%s] thinking=%s  simple_prompt=%s", label, use_thinking, simple_prompt)

    all_results:  List[Dict]            = []
    seed_results: Dict[str, List[Dict]] = {}

    for seed_record in tqdm(eval_seeds, desc=f"Evaluating [{label}]"):
        seed_smi = seed_record["smiles"]

        prompt = _build_prompt(
            tokenizer, seed_smi,
            use_thinking=use_thinking,
            simple=simple_prompt,
            system_prompt=system_prompt,
            user_template=user_template,
        )

        completions = _generate(
            model, tokenizer, prompt,
            n=n_completions,
            max_new=max_new_tokens,
            temp=temperature,
            top_p=top_p,
        )

        results = [
            score_completion(seed_smi, c, training_scaffolds)
            for c in completions
        ]
        seed_results[seed_smi] = results
        all_results.extend(results)

    # ── Aggregate ────────────────────────────────────────────────────────
    metrics = aggregate_metrics(all_results)
    metrics.update({"label": label, "n_seeds": len(eval_seeds),
                    "n_completions": n_completions})

    # ── Persist ──────────────────────────────────────────────────────────
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(output_dir) / f"raw_results_{label}.json", "w") as f:
        json.dump({
            "metrics":     metrics,
            "per_seed":    {s: v for s, v in per_seed_metrics(seed_results).items()},
            "all_results": all_results,
        }, f, indent=2, default=str)

    # ── Print ─────────────────────────────────────────────────────────────
    print(f"\n{'='*60}\nRESULTS: {label}\n{'='*60}")
    print(METRICS_TABLE_HEADER)
    print(format_metrics_table(metrics, label))
    print()

    return metrics, all_results, seed_results


# ─────────────────────────────────────────────────────────────────────────────
# FOUR-CONDITION BENCHMARK
# ─────────────────────────────────────────────────────────────────────────────

def run_all_conditions(
    conditions: List[Dict],
    eval_seeds: List[Dict],
    train_seeds: List[Dict],
    n_completions: int = 16,
    temperature: float = 0.8,
    max_new_tokens: int = 200,
    output_dir: str = "outputs/metrics",
    plots_dir:  str = "outputs/plots",
    load_in_4bit: bool = True,
    system_prompt: Optional[str] = None,
    user_template: Optional[str] = None,
) -> Dict[str, Dict]:
    """
    Run all conditions sequentially, freeing GPU memory between each.

    Each condition dict must have:
        label            : display name
        base_model       : HF id or local path (tokenizer + base weights)
        checkpoint_path  : (optional) checkpoint dir; adapter auto-resolved
        adapter_path     : (optional) explicit adapter dir override
        simple_prompt    : (optional) bool, default False
    """
    train_scaffolds = compute_scaffold_set([s["smiles"] for s in train_seeds])
    all_metrics:    Dict[str, Dict]       = {}
    all_results_by: Dict[str, List[Dict]] = {}

    for cond in conditions:
        label         = cond["label"]
        base_model    = cond["base_model"]
        simple_prompt = cond.get("simple_prompt", False)

        # Resolve adapter
        adapter_path = cond.get("adapter_path", None)
        ckpt = cond.get("checkpoint_path")
        if ckpt:
            resolved = _resolve_adapter_path(ckpt)
            if resolved:
                adapter_path = resolved
            else:
                # Full-weight checkpoint — load directly as base model
                base_model   = ckpt
                adapter_path = None

        logger.info("\n%s\nCondition: %s\nbase=%s  adapter=%s\n%s",
                    "="*60, label, base_model, adapter_path, "="*60)

        try:
            model, tok = load_model_and_tokenizer(
                base_model, adapter_path=adapter_path, load_in_4bit=load_in_4bit,
            )
        except Exception as e:
            logger.error("Load failed for %s: %s", label, e)
            continue

        metrics, all_results, _ = run_evaluation(
            model, tok, eval_seeds,
            n_completions=n_completions, temperature=temperature,
            max_new_tokens=max_new_tokens, training_scaffolds=train_scaffolds,
            label=label, output_dir=output_dir, simple_prompt=simple_prompt,
            system_prompt=system_prompt, user_template=user_template,
        )

        # Failure analysis
        report = build_failure_report(all_results, n_examples=5)
        print_failure_report(report)
        save_failure_report(report, f"{output_dir}/failure_report_{label}.json")

        all_metrics[label]    = metrics
        all_results_by[label] = all_results

        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── Consolidated output ───────────────────────────────────────────────
    if all_metrics:
        print(f"\n{'='*70}\nCONSOLIDATED BENCHMARK\n{'='*70}")
        print(METRICS_TABLE_HEADER)
        for lbl, m in all_metrics.items():
            print(format_metrics_table(m, lbl))

        # Markdown + JSON
        md = "\n".join(["## Benchmark Results\n", METRICS_TABLE_HEADER]
                       + [format_metrics_table(m, l) for l, m in all_metrics.items()])
        (Path(output_dir) / "benchmark_table.md").write_text(md)
        with open(Path(output_dir) / "benchmark_table.json", "w") as f:
            json.dump(all_metrics, f, indent=2, default=str)

        # Plots
        try:
            Path(plots_dir).mkdir(parents=True, exist_ok=True)
            plot_all_evaluation(all_metrics, all_results_by, plots_dir)
        except Exception as e:
            logger.warning("Plotting failed (non-fatal): %s", e)

    return all_metrics


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Evaluate molecular optimization model")

    # Config-file mode
    ap.add_argument("--config", default=None,
                    help="YAML config; runs all conditions defined inside")

    # Single-condition mode
    ap.add_argument("--model_path", default=None,
                    help="Path to checkpoint (full model or GRPO ckpt with policy/)")
    ap.add_argument("--base_model_name", default=None,
                    help="HF id or path for tokenizer + base weights. "
                         "Only needed when model_path holds an adapter only, "
                         "not the base weights.")
    ap.add_argument("--label",    default=None)
    ap.add_argument("--simple_prompt", action="store_true",
                    help="Minimal prompt (use for base model)")

    # Data
    ap.add_argument("--eval_seeds",  default="data/splits/eval_seeds.json")
    ap.add_argument("--train_seeds", default="data/splits/train_seeds.json")

    # Generation
    ap.add_argument("--n_completions", type=int,   default=16)
    ap.add_argument("--temperature",   type=float, default=0.8)
    ap.add_argument("--max_tokens",    type=int,   default=200)
    ap.add_argument("--no_4bit",       action="store_true")

    # Output
    ap.add_argument("--output_dir", default="outputs/metrics")
    ap.add_argument("--plots_dir",  default="outputs/plots")

    args = ap.parse_args()

    # ── Config-file path ──────────────────────────────────────────────────
    if args.config:
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        eval_seeds  = load_seeds(cfg["data"]["eval_seeds"])
        train_seeds = load_seeds(cfg["data"]["train_seeds"])
        ev = cfg.get("evaluation", {})
        out = cfg.get("output", {})
        conditions = [
            {
                "label":           c.get("label", k),
                "base_model":      c["base_model"],
                "checkpoint_path": c.get("checkpoint_path"),
                "adapter_path":    c.get("adapter_path"),
                "simple_prompt":   c.get("simple_prompt", False),
            }
            for k, c in cfg["conditions"].items()
        ]
        prompt_cfg = cfg.get("prompt", {})
        run_all_conditions(
            conditions, eval_seeds, train_seeds,
            n_completions  = ev.get("completions_per_seed", 16),
            temperature    = ev.get("temperature", 0.8),
            max_new_tokens = ev.get("max_new_tokens", 200),
            output_dir     = out.get("results_dir", args.output_dir),
            plots_dir      = out.get("plots_dir",   args.plots_dir),
            load_in_4bit   = not args.no_4bit,
            system_prompt  = prompt_cfg.get("system"),
            user_template  = prompt_cfg.get("user_template"),
        )
        return

    # ── Single-condition path ─────────────────────────────────────────────
    if not args.model_path:
        ap.error("Provide --model_path (single condition) or --config (all conditions)")

    ckpt         = args.model_path
    adapter_path = _resolve_adapter_path(ckpt)

    if adapter_path:
        base_name = args.base_model_name or ckpt
        if not args.base_model_name:
            logger.warning(
                "Adapter found but --base_model_name not set. "
                "Using --model_path as base model name. "
                "Pass --base_model_name <hf-id> if the checkpoint does not "
                "contain base weights."
            )
    else:
        base_name    = ckpt
        adapter_path = None

    label = args.label or Path(ckpt).name

    logger.info("base : %s", base_name)
    logger.info("adapter: %s", adapter_path)
    logger.info("label  : %s", label)

    model, tok = load_model_and_tokenizer(
        base_name, adapter_path=adapter_path, load_in_4bit=not args.no_4bit,
    )
    eval_seeds  = load_seeds(args.eval_seeds)
    train_seeds = load_seeds(args.train_seeds)
    train_scaffolds = compute_scaffold_set([s["smiles"] for s in train_seeds])

    metrics, all_results, _ = run_evaluation(
        model, tok, eval_seeds,
        n_completions       = args.n_completions,
        temperature         = args.temperature,
        max_new_tokens      = args.max_tokens,
        training_scaffolds  = train_scaffolds,
        label               = label,
        output_dir          = args.output_dir,
        simple_prompt       = args.simple_prompt,
    )

    report = build_failure_report(all_results, n_examples=5)
    print_failure_report(report)
    save_failure_report(report, f"{args.output_dir}/failure_report_{label}.json")

    try:
        plot_all_evaluation({label: metrics}, {label: all_results}, args.plots_dir)
    except Exception as e:
        logger.warning("Plotting skipped: %s", e)


if __name__ == "__main__":
    main()
