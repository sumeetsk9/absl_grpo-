# """
# Stage 2 — GRPO with Augmented Reward.

# Reference: FINAL_TECHNICAL_DOCUMENTATION_v3.md §6, §7, §11–§15.

# Full ABLS-Mol training loop with all augmentations:
#   * Group rollouts (G=8) per seed.
#   * Token-level loss normalization with asymmetric clipping (DAPO).
#   * Per-completion advantages from ABLS-Mol (bounded log-utility, asymmetric clip).
#   * Four-signal group acceptance.
#   * RePO reference guidance (self-bootstrapped best-of-group SFT).
#   * KL penalty against the (frozen) reference policy.
#   * Metadynamics anti-collapse memory.
#   * Adaptive per-seed temperature.
#   * Reward curriculum (phases 2 → 3 → 4).

# CLI:
#     python -m src.training.train_grpo --config configs/grpo_config.yaml
#     python -m src.training.train_grpo --config configs/grpo_config.yaml --plain
# """

# from __future__ import annotations
# import time 
# import argparse
# import logging
# import os
# import random
# import sys
# from dataclasses import dataclass
# from typing import Dict, List, Optional, Tuple

# import numpy as np
# import pandas as pd
# import torch
# import torch.nn.functional as Fn
# import yaml
# from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
# from rdkit import Chem
# from transformers import (AutoModelForCausalLM, AutoTokenizer,
#                           BitsAndBytesConfig)

# _HERE = os.path.dirname(os.path.abspath(__file__))
# _ROOT = os.path.dirname(os.path.dirname(_HERE))
# if _ROOT not in sys.path:
#     sys.path.insert(0, _ROOT)

# from src.chemistry.filters import qed_score  # noqa: E402
# from src.chemistry.rewards import (RepeatMemory, RewardWeights, full_reward,
#                                    plain_reward)  # noqa: E402
# from src.chemistry.scaffolds import murcko_scaffold_smiles  # noqa: E402
# from src.chemistry.smiles import (extract_smiles, fast_canonicalize)  # noqa: E402
# from src.training.callbacks import StepMetrics, WandbCallback  # noqa: E402
# from src.training.dynamic_sampling import (ABLSConfig, AdaptiveTemperatureManager,
#                                             accept_and_score,
#                                             plain_advantage)  # noqa: E402
# from src.training.reward_curriculum import (CurriculumConfig,
#                                             RewardCurriculum)  # noqa: E402

# logger = logging.getLogger(__name__)


# # ---------------------------------------------------------------------------
# # Local model path. Forces the base model (and tokenizer) to load from a
# # local checkpoint instead of fetching from the HF Hub. Mirrors the
# # LOCAL_MODEL_PATH used in src/training/train_sft.py.
# # ---------------------------------------------------------------------------
# LOCAL_MODEL_PATH = "/mnt/Data/User-data/numol/mol-grpo-optimizer/model"
# SFT_ADAPTER_PATH = "/mnt/Data/User-data/numol/mol-grpo-optimizer/checkpoints/sft/final"


# # ===========================================================================
# # Helpers
# # ===========================================================================
# def load_yaml(path: str) -> dict:
#     with open(path, "r") as f:
#         return yaml.safe_load(f)


# def set_seed(seed: int) -> None:
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed_all(seed)


# def build_prompt(tokenizer, system_prompt: str,
#                  user_template: str, seed_smiles: str) -> str:
#     msgs = [
#         {"role": "system", "content": system_prompt},
#         {"role": "user", "content": user_template.format(seed_smiles=seed_smiles)},
#     ]
#     try:
#         return tokenizer.apply_chat_template(
#             msgs, tokenize=False, add_generation_prompt=True,
#         )
#     except Exception:
#         return (f"<|system|>\n{msgs[0]['content']}\n"
#                 f"<|user|>\n{msgs[1]['content']}\n<|assistant|>\n")


# # ===========================================================================
# # Model loading
# # ===========================================================================
# def load_policy_and_ref(cfg: dict, device: torch.device):
#     """
#     Load a 4-bit quantized base, attach the SFT adapter (frozen reference)
#     and a fresh trainable LoRA adapter ("policy") for GRPO.
#     """
#     mcfg = cfg["model"]
#     bnb_cfg = BitsAndBytesConfig(
#         load_in_4bit=mcfg.get("load_in_4bit", True),
#         bnb_4bit_quant_type=mcfg.get("bnb_4bit_quant_type", "nf4"),
#         bnb_4bit_use_double_quant=mcfg.get("bnb_4bit_use_double_quant", True),
#         bnb_4bit_compute_dtype=getattr(torch, mcfg.get(
#             "bnb_4bit_compute_dtype", "bfloat16")),
#     )
#     logger.info("=" * 70)
#     logger.info("Base model source : %s", LOCAL_MODEL_PATH)
#     logger.info("SFT adapter source: %s", SFT_ADAPTER_PATH)
#     logger.info("Loading base model in 4-bit NF4 from LOCAL path ...")
#     logger.info("=" * 70)

#     if not os.path.isdir(LOCAL_MODEL_PATH):
#         raise FileNotFoundError(
#             f"Base model directory does not exist: {LOCAL_MODEL_PATH}. "
#             "Check the LOCAL_MODEL_PATH constant at the top of this file."
#         )

#     base = AutoModelForCausalLM.from_pretrained(
#         LOCAL_MODEL_PATH,
#         quantization_config=bnb_cfg,
#         device_map={"": device},
#         trust_remote_code=True,
#         local_files_only=True,
#     )
#     base = prepare_model_for_kbit_training(base)

#     sft_path = SFT_ADAPTER_PATH
#     lora_cfg = LoraConfig(
#         r=cfg["lora"]["r"],
#         lora_alpha=cfg["lora"]["alpha"],
#         lora_dropout=cfg["lora"]["dropout"],
#         target_modules=cfg["lora"]["target_modules"],
#         task_type="CAUSAL_LM",
#     )
#     if sft_path and os.path.exists(sft_path):
#         logger.info("Loading SFT weights as TRAINABLE policy from %s ...", sft_path)
#         model = PeftModel.from_pretrained(base, sft_path, adapter_name="policy",
#                                           is_trainable=True)
#         logger.info("Loading SFT weights again as FROZEN KL reference ...")
#         model.load_adapter(sft_path, adapter_name="sft")  # frozen by default
#         model.set_adapter("policy")
#     else:
#         logger.warning("No SFT adapter found at %s — starting GRPO from base.",
#                        sft_path)
#         model = get_peft_model(base, lora_cfg, adapter_name="policy")
#     model.print_trainable_parameters()
#     return model


# # ===========================================================================
# # Token-level log-prob computation
# # ===========================================================================
# def per_token_logps(model, input_ids: torch.Tensor, attention_mask: torch.Tensor,
#                     response_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
#     """Returns (logps_aligned_with_targets, response_mask_aligned)."""
#     outputs = model(input_ids=input_ids, attention_mask=attention_mask,
#                     use_cache=False)
#     logits = outputs.logits[:, :-1, :]
#     targets = input_ids[:, 1:]
#     log_probs = Fn.log_softmax(logits, dim=-1)
#     gathered = torch.gather(log_probs, 2, targets.unsqueeze(-1)).squeeze(-1)
#     rmask = response_mask[:, 1:].to(gathered.dtype)
#     return gathered * rmask, rmask


# # ===========================================================================
# # Sampling
# # ===========================================================================
# @dataclass
# class Rollout:
#     prompt_text: str
#     completion_text: str
#     completion_ids: torch.Tensor
#     raw_smiles: Optional[str]
#     canon_smiles: Optional[str]


# @torch.no_grad()
# def sample_group(model, tokenizer, prompt_text: str, G: int,
#                  *, max_new_tokens: int, temperature: float, top_p: float,
#                  device: torch.device) -> List[Rollout]:
#     enc = tokenizer(prompt_text, return_tensors="pt").to(device)
#     input_ids = enc.input_ids
#     attn_mask = enc.attention_mask
#     prompt_len = input_ids.size(1)

#     out = model.generate(
#         input_ids=input_ids.repeat(G, 1),
#         attention_mask=attn_mask.repeat(G, 1),
#         do_sample=True,
#         temperature=max(0.1, temperature),
#         top_p=top_p,
#         max_new_tokens=max_new_tokens,
#         pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
#         eos_token_id=tokenizer.eos_token_id,
#     )

#     rollouts: List[Rollout] = []
#     for i in range(G):
#         comp_ids = out[i, prompt_len:].detach().cpu()
#         comp_text = tokenizer.decode(comp_ids, skip_special_tokens=True)
#         raw = extract_smiles(comp_text)
#         canon = fast_canonicalize(raw) if raw else None
#         rollouts.append(Rollout(prompt_text=prompt_text,
#                                 completion_text=comp_text,
#                                 completion_ids=comp_ids,
#                                 raw_smiles=raw, canon_smiles=canon))
#     return rollouts


# # ===========================================================================
# # Reward computation for a group
# # ===========================================================================
# @dataclass
# class GroupRewards:
#     rewards: List[float]
#     valid: List[bool]
#     sims: List[Optional[float]]
#     delta_q: List[float]
#     qed_var: List[float]
#     in_band: List[bool]
#     canon: List[Optional[str]]
#     scaffolds: List[Optional[str]]


# def compute_group_rewards(seed_smiles: str, seed_qed: float,
#                           rollouts: List[Rollout],
#                           weights: RewardWeights,
#                           memory: Optional[RepeatMemory],
#                           phase: int,
#                           use_plain: bool = False) -> GroupRewards:
#     rewards, valids, sims, dqs, qvs, ibs, canons, scafs = (
#         [], [], [], [], [], [], [], [])
#     for r in rollouts:
#         smi = r.canon_smiles
#         if not smi:
#             rewards.append(weights.invalid_penalty)
#             valids.append(False); sims.append(None); dqs.append(0.0)
#             qvs.append(0.0); ibs.append(False); canons.append(None); scafs.append(None)
#             continue
#         if use_plain:
#             br = plain_reward(seed_smiles, smi, seed_qed=seed_qed, weights=weights)
#         else:
#             br = full_reward(seed_smiles, smi, seed_qed=seed_qed,
#                              weights=weights, memory=memory, phase=phase)
#         rewards.append(br.total)
#         valids.append(br.valid)
#         sims.append(br.similarity if br.valid else None)
#         dqs.append(br.delta_qed)
#         qvs.append(br.qed_variant)
#         ibs.append(br.in_band)
#         canons.append(smi if br.valid else None)
#         scaf = murcko_scaffold_smiles(smi) if br.valid else None
#         scafs.append(scaf)
#         if memory is not None and br.valid:
#             memory.add(smi, scaf)
#     return GroupRewards(rewards=rewards, valid=valids, sims=sims, delta_q=dqs,
#                         qed_var=qvs, in_band=ibs, canon=canons, scaffolds=scafs)


# # ===========================================================================
# # Batched tensor construction
# # ===========================================================================
# def build_batch(tokenizer, prompt_ids: torch.Tensor,
#                 completions: List[torch.Tensor], device: torch.device):
#     G = len(completions)
#     pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
#     prompt_len = prompt_ids.size(0)
#     max_resp = max(c.size(0) for c in completions)
#     T = prompt_len + max_resp
#     input_ids = torch.full((G, T), pad_id, dtype=torch.long, device=device)
#     attn_mask = torch.zeros((G, T), dtype=torch.long, device=device)
#     response_mask = torch.zeros((G, T), dtype=torch.long, device=device)
#     p = prompt_ids.to(device)
#     for i, c in enumerate(completions):
#         L = c.size(0)
#         input_ids[i, :prompt_len] = p
#         input_ids[i, prompt_len:prompt_len + L] = c.to(device)
#         attn_mask[i, :prompt_len + L] = 1
#         response_mask[i, prompt_len:prompt_len + L] = 1
#     return input_ids, attn_mask, response_mask, prompt_len


# # ===========================================================================
# # GRPO surrogate (token-level, asymmetric clipping)
# # ===========================================================================
# def grpo_surrogate(model, tokenizer, prompt_ids: torch.Tensor,
#                    completions: List[torch.Tensor], old_logps: torch.Tensor,
#                    advantages: torch.Tensor, *, eps_low: float, eps_high: float,
#                    device: torch.device) -> Tuple[torch.Tensor, Dict[str, float]]:
#     input_ids, attn_mask, rmask, _ = build_batch(tokenizer, prompt_ids,
#                                                   completions, device)
#     new_logps, rmask_aligned = per_token_logps(model, input_ids, attn_mask, rmask)
#     A = advantages.to(device).unsqueeze(-1)
#     ratio = torch.exp(new_logps - old_logps.to(device))
#     clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
#     per_tok = torch.minimum(ratio * A, clipped * A)
#     lengths = rmask_aligned.sum(dim=1).clamp(min=1.0)
#     per_seq = (per_tok * rmask_aligned).sum(dim=1) / lengths
#     loss = -per_seq.mean()
#     info = {
#         "mean_ratio": float(ratio.detach().mean().item()),
#         "clip_frac": float((ratio.detach() != clipped.detach()).float().mean().item()),
#     }
#     return loss, info


# # ===========================================================================
# # KL to reference (toggling adapter)
# # ===========================================================================
# def compute_kl_to_ref(model, tokenizer, prompt_ids: torch.Tensor,
#                      completions: List[torch.Tensor],
#                      device: torch.device) -> torch.Tensor:
#     input_ids, attn_mask, rmask, _ = build_batch(tokenizer, prompt_ids,
#                                                   completions, device)
#     new_logps, rmask_aligned = per_token_logps(model, input_ids, attn_mask, rmask)
#     try:
#         if hasattr(model, "set_adapter") and "sft" in getattr(model, "peft_config", {}):
#             model.set_adapter("sft")
#             with torch.no_grad():
#                 ref_logps, _ = per_token_logps(model, input_ids, attn_mask, rmask)
#             model.set_adapter("policy")
#         elif hasattr(model, "disable_adapter_layers"):
#             with torch.no_grad():
#                 model.disable_adapter_layers()
#                 ref_logps, _ = per_token_logps(model, input_ids, attn_mask, rmask)
#                 model.enable_adapter_layers()
#         else:
#             return torch.zeros((), device=device)
#     except Exception as e:
#         logger.warning("KL ref compute failed: %s", e)
#         return torch.zeros((), device=device)
#     lengths = rmask_aligned.sum(dim=1).clamp(min=1.0)
#     kl = ((new_logps - ref_logps) * rmask_aligned).sum(dim=1) / lengths
#     return kl.mean()


# # ===========================================================================
# # RePO reference guidance loss (§12)
# # ===========================================================================
# def repo_reference_loss(model, tokenizer, prompt_ids: torch.Tensor,
#                         best_completion: torch.Tensor,
#                         device: torch.device) -> torch.Tensor:
#     input_ids, attn_mask, rmask, _ = build_batch(
#         tokenizer, prompt_ids, [best_completion], device)
#     new_logps, rmask_aligned = per_token_logps(model, input_ids, attn_mask, rmask)
#     length = rmask_aligned.sum().clamp(min=1.0)
#     return -(new_logps * rmask_aligned).sum() / length


# # ===========================================================================
# # Top-level training loop
# # ===========================================================================
# def run_grpo(cfg: dict, plain_mode: bool = False) -> None:
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     set_seed(cfg["grpo"].get("seed", 42))

#     logger.info("Loading tokenizer from LOCAL path: %s", LOCAL_MODEL_PATH)
#     tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH,
#                                               trust_remote_code=True,
#                                               local_files_only=True)
#     if tokenizer.pad_token is None:
#         tokenizer.pad_token = tokenizer.eos_token

#     seeds_df = pd.read_csv(cfg["data"]["seeds_train_path"])
#     seeds_list = seeds_df.to_dict(orient="records")
#     logger.info("Training seeds loaded: %d", len(seeds_list))

#     model = load_policy_and_ref(cfg, device)
#     model.train()

#     trainable = [p for p in model.parameters() if p.requires_grad]
#     optim = torch.optim.AdamW(trainable, lr=cfg["grpo"]["learning_rate"])

#     # ---- Reward weights ----
#     weights = RewardWeights(
#         w_base=cfg["reward"]["w_base"], w_delta_q=cfg["reward"]["w_delta_q"],
#         w_band=cfg["reward"]["w_band"], w_sim=cfg["reward"]["w_sim"],
#         w_sa=cfg["reward"]["w_sa"], w_len=cfg["reward"]["w_len"],
#         w_rt=cfg["reward"]["w_rt"], w_pains=cfg["reward"]["w_pains"],
#         w_charge=cfg["reward"]["w_charge"], w_ring=cfg["reward"]["w_ring"],
#         w_edit=cfg["reward"]["w_edit"], w_repeat=cfg["reward"]["w_repeat"],
#         alpha_low=(cfg["reward"]["sym_sim"]["alpha"] if plain_mode
#                    else cfg["reward"]["asym_sim"]["alpha_low"]),
#         alpha_high=(cfg["reward"]["sym_sim"]["alpha"] if plain_mode
#                     else cfg["reward"]["asym_sim"]["alpha_high"]),
#         alpha_sym=cfg["reward"]["sym_sim"]["alpha"],
#         lambda_smiles=cfg["reward"]["metadynamics"]["lambda_smiles"],
#         lambda_scaffold=cfg["reward"]["metadynamics"]["lambda_scaffold"],
#         invalid_penalty=cfg["reward"]["hard_gate"]["invalid"],
#         identity_penalty=cfg["reward"]["hard_gate"]["identity"],
#     )
#     memory = (None if plain_mode
#               else RepeatMemory(window=cfg["reward"]["metadynamics"]["memory_window"]))

#     # ---- ABLS-Mol config ----
#     abls_cfg = ABLSConfig(
#         r_min=cfg["abls_mol"]["r_min"], u_min=cfg["abls_mol"]["u_min"],
#         u_max=cfg["abls_mol"]["u_max"], epsilon=cfg["abls_mol"]["epsilon"],
#         sigma_min_sq=cfg["abls_mol"]["sigma_min_sq"],
#         sigma_max_sq=cfg["abls_mol"]["sigma_max_sq"],
#         d_chem_min=cfg["abls_mol"]["d_chem_min"],
#         n_valid_min=cfg["abls_mol"]["n_valid_min"],
#         n_unique_min=cfg["abls_mol"]["n_unique_min"],
#         a_max_neg=cfg["abls_mol"]["a_max_neg"],
#         a_max_pos=cfg["abls_mol"]["a_max_pos"],
#         memory_window=cfg["abls_mol"]["memory_window"],
#         temperature_resample_delta=cfg["abls_mol"]["temperature_resample_delta"],
#         temperature_min=cfg["abls_mol"]["temperature_min"],
#         temperature_max=cfg["abls_mol"]["temperature_max"],
#         rolling_window_size=cfg["abls_mol"]["rolling_window_size"],
#         temp_low_valid=cfg["abls_mol"]["temp_rule"]["low_valid"],
#         temp_high_far=cfg["abls_mol"]["temp_rule"]["high_far_drift"],
#         temp_high_copy=cfg["abls_mol"]["temp_rule"]["high_copy"],
#         temp_in_band=cfg["abls_mol"]["temp_rule"]["productive_in_band"],
#         temp_default=cfg["abls_mol"]["temp_rule"]["default"],
#     )
#     temp_mgr = AdaptiveTemperatureManager(abls_cfg)

#     curriculum = (None if plain_mode
#                   else RewardCurriculum(CurriculumConfig(
#                       phase_2_steps=cfg["curriculum"]["phase_2_steps"],
#                       phase_3_steps=cfg["curriculum"]["phase_3_steps"],
#                       soft_in_band_threshold=cfg["curriculum"]["soft_in_band_threshold"],
#                       soft_delta_q_threshold=cfg["curriculum"]["soft_delta_q_threshold"],
#                       soft_window=cfg["curriculum"]["soft_window"])))

#     wandb_cb = WandbCallback(
#         project=cfg["wandb"]["project"],
#         run_name=cfg["wandb"]["run_name"] + ("-plain" if plain_mode else ""),
#         config=cfg,
#     )

#     # ---- Hyperparameters ----
#     G = cfg["grpo"]["group_size"]
#     max_new = cfg["grpo"]["max_new_tokens"]
#     base_temp = cfg["grpo"]["temperature"]
#     top_p = cfg["grpo"]["top_p"]
#     beta_kl = cfg["grpo"]["beta_kl"]
#     eps_low = cfg["grpo"]["eps_low"]
#     eps_high = cfg["grpo"]["eps_high"]
#     grad_accum = cfg["grpo"]["gradient_accumulation_steps"]
#     epochs = cfg["grpo"]["num_train_epochs"]

#     out_dir = cfg["grpo"]["output_dir"] + ("_plain" if plain_mode else "")
#     os.makedirs(out_dir, exist_ok=True)

#     global_step = 0
#     optim.zero_grad(set_to_none=True)

#     total_steps = epochs * len(seeds_list)
#     effective_updates = total_steps // grad_accum
#     start_time = time.time()
#     logger.info("=" * 70)
#     logger.info("GRPO training plan")
#     logger.info("  Epochs            : %d", epochs)
#     logger.info("  Seeds per epoch   : %d", len(seeds_list))
#     logger.info("  Group size G      : %d", G)
#     logger.info("  Total steps       : %d", total_steps)
#     logger.info("  Grad accumulation : %d  (-> %d optimizer updates)",
#                 grad_accum, effective_updates)
#     logger.info("  Mode              : %s",
#                 "plain GRPO" if plain_mode else "ABLS-Mol GRPO")
#     logger.info("=" * 70)

#     for epoch in range(epochs):
#         if memory is not None:
#             memory.reset()
#         order = list(range(len(seeds_list)))
#         random.shuffle(order)

#         for j, idx in enumerate(order):
#             row = seeds_list[idx]
#             seed_smi = row["smiles"]
#             seed_q = float(row.get("qed",
#                                    qed_score(Chem.MolFromSmiles(seed_smi))))

#             # Phase & temperature
#             phase = 4 if plain_mode else curriculum.current_phase()
#             T = base_temp if plain_mode else temp_mgr.temperature(seed_smi)

#             prompt_text = build_prompt(tokenizer, cfg["prompt"]["system"],
#                                        cfg["prompt"]["user_template"], seed_smi)

#             # ---- Rollout ----
#             rollouts = sample_group(model, tokenizer, prompt_text, G,
#                                     max_new_tokens=max_new, temperature=T,
#                                     top_p=top_p, device=device)
#             gr = compute_group_rewards(seed_smi, seed_q, rollouts, weights,
#                                        memory, phase=phase, use_plain=plain_mode)
#             temp_mgr.update(seed_smi, valid_flags=gr.valid, sims=gr.sims)

#             # ---- Group acceptance ----
#             if plain_mode:
#                 adv, accepted = plain_advantage(gr.rewards,
#                                                 variance_threshold=0.05)
#                 reject_reason = "ok" if accepted else "low_variance"
#                 sigma_blv_sq = float(np.var(np.asarray(gr.rewards)))
#                 d_chem = 0.0
#                 n_unique = len({c for c in gr.canon if c})
#                 n_valid = sum(gr.valid)
#             else:
#                 gs = accept_and_score(gr.rewards, gr.canon, gr.valid, abls_cfg)
#                 accepted = gs.accept
#                 adv = gs.advantages
#                 reject_reason = gs.reason
#                 sigma_blv_sq = gs.sigma_blv_sq
#                 d_chem = gs.d_chem
#                 n_unique = gs.n_unique
#                 n_valid = gs.n_valid
#                 # High-variance resampling at lower temperature (§11.4)
#                 if (not accepted) and gs.needs_resample:
#                     T_res = max(abls_cfg.temperature_min,
#                                 T + abls_cfg.temperature_resample_delta)
#                     rollouts = sample_group(model, tokenizer, prompt_text, G,
#                                             max_new_tokens=max_new,
#                                             temperature=T_res, top_p=top_p,
#                                             device=device)
#                     gr = compute_group_rewards(seed_smi, seed_q, rollouts,
#                                                weights, memory, phase=phase)
#                     gs = accept_and_score(gr.rewards, gr.canon, gr.valid, abls_cfg)
#                     accepted = gs.accept
#                     adv = gs.advantages
#                     reject_reason = gs.reason + "-resampled"

#             # ---- Step-level metrics ----
#             valid_rate = sum(gr.valid) / max(1, len(gr.valid))
#             valid_sims = [s for s, v in zip(gr.sims, gr.valid) if v and s is not None]
#             in_band_rate = (sum(0.3 <= s <= 0.7 for s in valid_sims)
#                             / max(1, len(valid_sims)) if valid_sims else 0.0)
#             copy_rate = (sum(s > 0.7 for s in valid_sims)
#                          / max(1, len(valid_sims)) if valid_sims else 0.0)
#             far_drift_rate = (sum(s < 0.3 for s in valid_sims)
#                               / max(1, len(valid_sims)) if valid_sims else 0.0)
#             mean_t = float(np.mean(valid_sims)) if valid_sims else 0.0
#             valid_dq = [d for d, v in zip(gr.delta_q, gr.valid) if v]
#             mean_dq = float(np.mean(valid_dq)) if valid_dq else 0.0
#             valid_qv = [q for q, v in zip(gr.qed_var, gr.valid) if v]
#             mean_q = float(np.mean(valid_qv)) if valid_qv else 0.0

#             if curriculum is not None:
#                 curriculum.update(in_band_rate=in_band_rate, mean_delta_q=mean_dq)
#                 curriculum.step()

#             # ---- Loss ----
#             loss_grpo_val = 0.0
#             loss_repo_val = 0.0
#             kl_val = 0.0
#             mean_adv = 0.0
#             if accepted:
#                 enc = tokenizer(prompt_text, return_tensors="pt")
#                 prompt_ids = enc.input_ids.squeeze(0)
#                 completions = [r.completion_ids for r in rollouts]

#                 # old log-probs (frozen reference for the importance ratio)
#                 with torch.no_grad():
#                     iid, am, rm, _ = build_batch(tokenizer, prompt_ids,
#                                                   completions, device)
#                     old_logps, _ = per_token_logps(model, iid, am, rm)

#                 adv_t = torch.tensor(adv, dtype=torch.float32, device=device)
#                 mean_adv = float(adv_t.mean().item())
#                 loss_grpo, info = grpo_surrogate(
#                     model, tokenizer, prompt_ids, completions, old_logps,
#                     adv_t, eps_low=eps_low, eps_high=eps_high, device=device)
#                 kl = compute_kl_to_ref(model, tokenizer, prompt_ids,
#                                        completions, device)
#                 loss = loss_grpo + beta_kl * kl

#                 if (cfg.get("repo", {}).get("enabled", False)
#                         and not plain_mode):
#                     best_i = int(np.argmax(gr.rewards))
#                     best_comp = rollouts[best_i].completion_ids
#                     loss_repo = repo_reference_loss(model, tokenizer,
#                                                      prompt_ids, best_comp,
#                                                      device)
#                     loss = loss + cfg["repo"]["lambda_ref"] * loss_repo
#                     loss_repo_val = float(loss_repo.detach().item())

#                 (loss / grad_accum).backward()
#                 loss_grpo_val = float(loss_grpo.detach().item())
#                 kl_val = float(kl.detach().item())

#                 if (global_step + 1) % grad_accum == 0:
#                     torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
#                     optim.step()
#                     optim.zero_grad(set_to_none=True)

#             # ---- Repeat-rate metrics ----
#             smiles_repeat = 0.0
#             scaf_repeat = 0.0
#             if memory is not None and gr.canon:
#                 vc = [c for c in gr.canon if c]
#                 if vc:
#                     smiles_repeat = (sum(c in memory.smiles for c in vc)
#                                      / len(vc))
#                 vs = [s for s in gr.scaffolds if s]
#                 if vs:
#                     scaf_repeat = (sum(s in memory.scaffolds for s in vs)
#                                    / len(vs))

#             # ---- Logging ----
#             wandb_cb.log(StepMetrics(
#                 step=global_step, phase=phase,
#                 mean_reward=float(np.mean(gr.rewards)),
#                 max_reward=float(np.max(gr.rewards)),
#                 min_reward=float(np.min(gr.rewards)),
#                 mean_advantage=mean_adv,
#                 validity_rate=valid_rate, in_band_rate=in_band_rate,
#                 copy_rate=copy_rate, far_drift_rate=far_drift_rate,
#                 mean_tanimoto=mean_t, mean_delta_q=mean_dq, mean_qed=mean_q,
#                 group_accepted=bool(accepted),
#                 group_reject_reason=str(reject_reason),
#                 sigma_blv_sq=float(sigma_blv_sq), d_chem=float(d_chem),
#                 n_valid=int(n_valid), n_unique=int(n_unique),
#                 smiles_repeat_rate=smiles_repeat,
#                 scaffold_repeat_rate=scaf_repeat,
#                 kl_divergence=kl_val, loss_grpo=loss_grpo_val,
#                 loss_repo=loss_repo_val,
#                 loss_total=loss_grpo_val + beta_kl * kl_val + loss_repo_val,
#                 temperature=T,
#             ))

#             if global_step % 10 == 0:
#                 elapsed = time.time() - start_time
#                 steps_done = global_step + 1
#                 pct = 100.0 * steps_done / total_steps
#                 eta_sec = (elapsed / steps_done) * (total_steps - steps_done)
#                 eta_h, rem = divmod(int(eta_sec), 3600)
#                 eta_m, eta_s = divmod(rem, 60)
#                 logger.info(
#                     "ep=%d/%d step=%d/%d (%.1f%%) ETA=%dh%02dm%02ds "
#                     "phase=%d acc=%s reason=%s "
#                     "valid=%.2f in_band=%.2f Δq=%+.3f T̄=%.3f T=%.2f "
#                     "loss=%.4f kl=%.4f",
#                     epoch + 1, epochs, steps_done, total_steps, pct,
#                     eta_h, eta_m, eta_s,
#                     phase, accepted, reject_reason,
#                     valid_rate, in_band_rate, mean_dq, mean_t, T,
#                     loss_grpo_val, kl_val,
#                 )
#             global_step += 1

#         # End-of-epoch checkpoint
#         save_dir = os.path.join(out_dir, f"epoch_{epoch}")
#         os.makedirs(save_dir, exist_ok=True)
#         try:
#             model.save_pretrained(save_dir, selected_adapters=["policy"])
#         except Exception:
#             model.save_pretrained(save_dir)
#         tokenizer.save_pretrained(save_dir)
#         logger.info("Saved checkpoint -> %s", save_dir)

#     # Final save
#     final_dir = os.path.join(out_dir, "final")
#     os.makedirs(final_dir, exist_ok=True)
#     try:
#         model.save_pretrained(final_dir, selected_adapters=["policy"])
#     except Exception:
#         model.save_pretrained(final_dir)
#     tokenizer.save_pretrained(final_dir)
#     logger.info("Saved final adapter -> %s", final_dir)
#     logger.info("Group reject reason histogram: %s", wandb_cb.summary())
#     wandb_cb.finish()


# # ===========================================================================
# # CLI
# # ===========================================================================
# def main() -> None:
#     logging.basicConfig(level=logging.INFO,
#                         format="%(asctime)s %(levelname)s %(message)s")
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--config", default="configs/grpo_config.yaml")
#     ap.add_argument("--plain", action="store_true",
#                     help="Run the plain-GRPO baseline (no ABLS-Mol, "
#                          "no metadynamics, no RePO, symmetric penalty).")
#     args = ap.parse_args()

#     cfg = load_yaml(args.config)
#     run_grpo(cfg, plain_mode=args.plain)


# if __name__ == "__main__":
#     main()





import os
import sys
import json
import yaml
import math
import time
import argparse
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque

import torch
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.filter_seeds import load_seeds
from src.chemistry.rewards import compute_reward, DEFAULT_WEIGHTS
from src.chemistry.smiles import make_prompt, make_system_prompt, extract_smiles_from_completion
from src.chemistry.fingerprints import tanimoto_from_smiles
from src.evaluation.metrics import score_completion


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class GRPOConfig:
    # Model
    model_name_or_path: str   = "outputs/checkpoints/sft"  # SFT checkpoint
    load_in_4bit:       bool  = True
    lora_r:             int   = 16
    lora_alpha:         int   = 32
    lora_dropout:       float = 0.05

    # Data
    train_seeds_path:   str   = "data/splits/train_seeds.json"
    eval_seeds_path:    str   = "data/splits/eval_seeds.json"

    # GRPO core
    group_size:         int   = 8      # G ≥ 4 as required
    num_epochs:         int   = 2
    learning_rate:      float = 5e-6
    kl_coef:            float = 0.02   # β
    clip_eps_low:       float = 0.20   # ε_low (standard)
    clip_eps_high:      float = 0.28   # ε_high (DAPO asymmetric)
    max_grad_norm:      float = 1.0

    # Generation
    temperature:        float = 0.8
    top_p:              float = 0.95
    max_new_tokens:     int   = 512
    enable_thinking:    bool  = True

    # DAPO
    use_dapo_sampling:  bool  = True
    min_group_variance: float = 0.05   # discard groups with lower variance

    # RePO
    use_repo:           bool  = True
    lambda_ref:         float = 0.3    # weight for reference guidance loss

    # Reward curriculum
    phase2_steps:       int   = 50     # steps on validity+sim only
    phase3_steps:       int   = 150    # steps adding QED at half weight

    # Reward weights (override defaults)
    reward_weights:     Dict  = field(default_factory=lambda: {})

    # Batch
    per_device_batch_size: int  = 1
    gradient_accumulation:  int = 8

    # Output & logging
    output_dir:         str   = "outputs/checkpoints/grpo"
    logging_steps:      int   = 5
    save_steps:         int   = 50
    eval_steps:         int   = 50
    wandb_project:      str   = "mol-grpo-optimizer"
    wandb_run_name:     str   = "grpo-qwen3-8b"

    @classmethod
    def from_yaml(cls, path: str) -> "GRPOConfig":
        with open(path) as f:
            d = yaml.safe_load(f)
        return cls(**{k: v for k, v in d.items() if hasattr(cls, k)})


# ─────────────────────────────────────────────────────────────────────────────
# REWARD CURRICULUM
# ─────────────────────────────────────────────────────────────────────────────

class RewardCurriculum:
    """
    Staged reward curriculum:
      Phase 2 (steps 0 → phase2_steps):    validity + similarity only
      Phase 3 (steps phase2_steps → phase3_steps): add QED at half weight
      Phase 4 (steps phase3_steps → end):  full reward

    Also supports soft transition based on observed metrics:
      Phase 2→3: when mean in_band_rate > 0.50 over 20-step window
      Phase 3→4: when mean delta_qed > 0.05 over 20-step window
    """
    def __init__(self, config: GRPOConfig):
        self.config        = config
        self.step          = 0
        self.phase         = 2
        self._inband_buf   = deque(maxlen=20)
        self._dqed_buf     = deque(maxlen=20)

    def current_phase(self) -> int:
        return self.phase

    def update(self, step: int, metrics: Dict):
        """Update curriculum based on current step and recent metrics."""
        self.step = step
        if metrics.get("in_band_rate") is not None:
            self._inband_buf.append(metrics["in_band_rate"])
        if metrics.get("mean_delta_qed") is not None:
            self._dqed_buf.append(metrics["mean_delta_qed"])

        # Hard step-based transitions as fallback
        if self.phase == 2 and step >= self.config.phase2_steps:
            self.phase = 3
            print(f"\n[Curriculum] → Phase 3 at step {step} (QED added at half-weight)")

        if self.phase == 3 and step >= self.config.phase3_steps:
            self.phase = 4
            print(f"\n[Curriculum] → Phase 4 at step {step} (full reward)")

        # Soft metric-based transitions (earlier if model is ready)
        if self.phase == 2 and len(self._inband_buf) == 20:
            if np.mean(self._inband_buf) > 0.50:
                self.phase = 3
                print(f"\n[Curriculum] → Phase 3 at step {step} (in_band_rate>{0.50:.2f} over 20 steps)")

        if self.phase == 3 and len(self._dqed_buf) == 20:
            if np.mean(self._dqed_buf) > 0.05:
                self.phase = 4
                print(f"\n[Curriculum] → Phase 4 at step {step} (mean_delta_qed>{0.05:.3f} over 20 steps)")


# ─────────────────────────────────────────────────────────────────────────────
# GRPO CORE MATH
# ─────────────────────────────────────────────────────────────────────────────

def compute_group_advantages(rewards: List[float], eps: float = 1e-8) -> List[float]:
    """
    GRPO group-relative advantage normalisation.
    A_i = (r_i - μ_G) / (σ_G + ε)
    Returns list of advantages, or zeros if σ_G ≈ 0 (caught by DAPO filter upstream).
    """
    r     = np.array(rewards, dtype=float)
    mu    = r.mean()
    sigma = r.std()
    if sigma < eps:
        return [0.0] * len(rewards)
    return ((r - mu) / (sigma + eps)).tolist()


def clipped_surrogate_loss(
    log_probs_new:  torch.Tensor,   # (G, T) current policy log-probs
    log_probs_old:  torch.Tensor,   # (G, T) rollout policy log-probs
    advantages:     torch.Tensor,   # (G,)   group-relative advantages
    eps_low:  float = 0.20,
    eps_high: float = 0.28,
) -> torch.Tensor:
    """
    DAPO asymmetric clipped PPO surrogate (token-level, length-normalised).

    For each completion i and token t:
        ρ_{i,t} = exp(log_π_new - log_π_old)
        ℓ_{clip} = min(ρ * A, clip(ρ, 1-ε_low, 1+ε_high) * A)

    Returns scalar loss (mean over all valid tokens).
    """
    # ρ ratio (G, T)
    rho = torch.exp(log_probs_new - log_probs_old.detach())

    # (G,1) advantage broadcast to (G,T)
    A = advantages.unsqueeze(1)

    # Asymmetric clip: different upper/lower bounds
    rho_clipped = torch.clamp(rho, 1.0 - eps_low, 1.0 + eps_high)

    # Clipped surrogate
    surr1 = rho * A
    surr2 = rho_clipped * A
    loss_per_token = -torch.min(surr1, surr2)  # (G, T)

    # Token-level length normalisation (mean over tokens per completion)
    loss_per_seq = loss_per_token.mean(dim=1)   # (G,)
    return loss_per_seq.mean()


def kl_penalty(
    log_probs_new: torch.Tensor,
    log_probs_ref: torch.Tensor,
) -> torch.Tensor:
    """
    Estimated per-token KL: KL(π_θ || π_ref) ≈ mean_t[log π_θ - log π_ref]
    """
    return (log_probs_new - log_probs_ref.detach()).mean()


def repo_reference_loss(
    model,
    tokenizer,
    prompt_ids:    torch.Tensor,  # (1, P)
    think_ids:     torch.Tensor,  # (1, K) — <think> block from best completion
    answer_ids:    torch.Tensor,  # (1, A) — <answer> block from best completion
    device,
) -> torch.Tensor:
    """
    RePO reference guidance loss:
    ℒ_ref = -log π_θ(answer | prompt, think_block)

    Conditions on the reasoning trace from the best-in-group completion
    and trains the answer token sequence in a supervised manner.
    """
    # Concatenate [prompt | think | answer]
    context_ids = torch.cat([prompt_ids, think_ids], dim=1)
    labels_ids  = answer_ids

    # Forward through model
    full_ids = torch.cat([context_ids, labels_ids], dim=1).to(device)
    labels   = torch.full_like(full_ids, -100)
    labels[:, context_ids.shape[1]:] = labels_ids  # only supervise answer tokens

    outputs = model(input_ids=full_ids, labels=labels)
    return outputs.loss


# ─────────────────────────────────────────────────────────────────────────────
# DAPO DYNAMIC SAMPLING
# ─────────────────────────────────────────────────────────────────────────────

def has_sufficient_variance(rewards: List[float], threshold: float = 0.05) -> bool:
    """DAPO: return True if group reward variance > threshold."""
    return np.std(rewards) > threshold


# ─────────────────────────────────────────────────────────────────────────────
# GENERATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def generate_completions(
    model,
    tokenizer,
    seed_smiles: str,
    group_size: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    enable_thinking: bool,
    device,
) -> Tuple[List[str], torch.Tensor]:
    """
    Sample G completions for one seed.
    Returns (text_completions, input_ids).
    """
    system = make_system_prompt()
    prompt = make_prompt(seed_smiles)
    messages = [
        {"role": "system", "content": system},
        {"role": "user",   "content": prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    inputs  = tokenizer(text, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]
    completions = []

    with torch.no_grad():
        for _ in range(group_size):
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=tokenizer.eos_token_id,
            )
            gen_ids  = out[0][input_ids.shape[1]:]
            gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            completions.append(gen_text)

    return completions, input_ids


def get_completion_log_probs(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    completions: List[str],
    device,
) -> torch.Tensor:
    """
    Compute per-token log-probs for each completion under the model.
    Returns tensor of shape (G, max_len) — padded with 0.
    """
    log_probs_list = []

    for comp in completions:
        comp_ids = tokenizer(comp, return_tensors="pt",
                             add_special_tokens=False)["input_ids"].to(device)
        full_ids = torch.cat([input_ids, comp_ids], dim=1)

        with torch.no_grad():
            out     = model(full_ids)
            logits  = out.logits[:, input_ids.shape[1]-1:-1, :]  # (1,T,V)
            lp      = F.log_softmax(logits, dim=-1)
            tok_lp  = lp[0, torch.arange(comp_ids.shape[1]), comp_ids[0]]  # (T,)
        log_probs_list.append(tok_lp)

    # Pad to same length
    max_len = max(lp.shape[0] for lp in log_probs_list)
    padded  = torch.zeros(len(completions), max_len, device=device)
    for i, lp in enumerate(log_probs_list):
        padded[i, :lp.shape[0]] = lp

    return padded


# ─────────────────────────────────────────────────────────────────────────────
# W&B LOGGER
# ─────────────────────────────────────────────────────────────────────────────

class GRPOLogger:
    def __init__(self, config: GRPOConfig):
        self.config = config
        self.step   = 0
        self._logs  = []

        try:
            import wandb
            self.wandb = wandb
            wandb.init(
                project=config.wandb_project,
                name=config.wandb_run_name,
                config=config.__dict__,
            )
            self.use_wandb = True
        except Exception:
            self.use_wandb = False
            print("W&B not available, logging to JSON only")

    def log(self, metrics: Dict, step: Optional[int] = None):
        if step is not None:
            self.step = step
        entry = {"step": self.step, **metrics}
        self._logs.append(entry)

        if self.use_wandb:
            self.wandb.log(metrics, step=self.step)

        if self.step % self.config.logging_steps == 0:
            parts = [f"step={self.step}"]
            for k, v in metrics.items():
                if isinstance(v, float):
                    parts.append(f"{k}={v:.4f}")
                elif v is not None:
                    parts.append(f"{k}={v}")
            print("  " + " | ".join(parts))

    def save_logs(self, path: str = "outputs/metrics/training_logs.json"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self._logs, f, indent=2)
        print(f"Training logs saved → {path}")

    def finish(self):
        self.save_logs()
        if self.use_wandb:
            self.wandb.finish()


# ─────────────────────────────────────────────────────────────────────────────
# GRPO TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────

def train_grpo(config: GRPOConfig):
    """
    Full GRPO training loop with all augmentations.
    Uses TRL GRPOTrainer as primary path, with a custom loop fallback.
    """
    # Try TRL GRPOTrainer first (most well-tested)
    try:
        from trl import GRPOTrainer, GRPOConfig as TRLGRPOConfig
        print("✓ Using TRL GRPOTrainer")
        _train_grpo_trl(config)
        return
    except ImportError:
        pass

    # Fallback: custom loop
    print("TRL not available — using custom GRPO loop")
    _train_grpo_custom(config)


# ─── TRL path ────────────────────────────────────────────────────────────────

def _build_trl_reward_fn(config: GRPOConfig, curriculum: RewardCurriculum):
    """Build a reward function compatible with TRL GRPOTrainer."""

    def reward_fn(completions: List[str], prompts: List[str], **kwargs) -> List[float]:
        """
        TRL GRPOTrainer calls reward_fn(completions, prompts).
        Extract seed SMILES from prompt, compute reward for each completion.
        """
        rewards = []
        for prompt, completion in zip(prompts, completions):
            # Extract seed SMILES from "Seed: {SMILES}\nOptimize:" format
            seed_smi = None
            for line in prompt.split("\n"):
                if line.startswith("Seed:"):
                    seed_smi = line.replace("Seed:", "").strip()
                    break
            if seed_smi is None:
                rewards.append(-1.0)
                continue
            r = compute_reward(
                seed_smi, completion,
                weights=config.reward_weights or DEFAULT_WEIGHTS,
                phase=curriculum.current_phase(),
            )
            rewards.append(float(r))
        return rewards

    return reward_fn


def _train_grpo_trl(config: GRPOConfig):
    from trl import GRPOTrainer, GRPOConfig as TRLGRPOConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, TaskType
    from datasets import Dataset

    logger     = GRPOLogger(config)
    curriculum = RewardCurriculum(config)

    # Load model + tokenizer
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    print(f"Loading model from {config.model_name_or_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name_or_path, trust_remote_code=True, padding_side="left"
    )
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name_or_path,
        quantization_config=bnb_cfg,
        device_map="auto",
        trust_remote_code=True,
    )

    lora_cfg = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_cfg)

    # Prepare dataset: prompts only (TRL generates completions internally)
    train_seeds = load_seeds(config.train_seeds_path)
    system      = make_system_prompt()

    def make_messages(seed_smi: str):
        messages = [
            {"role": "system", "content": system},
            {"role": "user",   "content": make_prompt(seed_smi)},
        ]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=config.enable_thinking,
        )

    prompts_text = [make_messages(s["smiles"]) for s in train_seeds] * config.num_epochs
    dataset      = Dataset.from_list([{"prompt": p} for p in prompts_text])

    reward_fn = _build_trl_reward_fn(config, curriculum)

    grpo_cfg = TRLGRPOConfig(
        output_dir=config.output_dir,
        num_generations=config.group_size,
        temperature=config.temperature,
        max_new_tokens=config.max_new_tokens,
        top_p=config.top_p,
        kl_coef=config.kl_coef,
        cliprange=config.clip_eps_low,
        per_device_train_batch_size=config.per_device_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation,
        learning_rate=config.learning_rate,
        max_grad_norm=config.max_grad_norm,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        report_to="wandb",
        run_name=config.wandb_run_name,
        bf16=True,
    )

    # Curriculum callback
    class CurriculumCallback:
        def on_step_end(self, args, state, control, **kwargs):
            metrics = {
                "in_band_rate":   None,
                "mean_delta_qed": None,
            }
            curriculum.update(state.global_step, metrics)
            logger.log({"phase": curriculum.current_phase()}, step=state.global_step)

    from transformers import TrainerCallback
    class WrapCallback(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            curriculum.update(state.global_step, {})
            logger.log({"phase": curriculum.current_phase()}, step=state.global_step)

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[reward_fn],
        args=grpo_cfg,
        train_dataset=dataset,
        callbacks=[WrapCallback()],
    )

    print(f"\nStarting GRPO training (TRL)...")
    trainer.train()
    model.save_pretrained(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)
    logger.finish()
    print(f"\n✓ GRPO checkpoint saved → {config.output_dir}")


# ─── Custom loop fallback ─────────────────────────────────────────────────────

def _train_grpo_custom(config: GRPOConfig):
    """
    Custom GRPO training loop with full RePO, DAPO, and curriculum support.
    Fallback when TRL is unavailable.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, TaskType
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger     = GRPOLogger(config)
    curriculum = RewardCurriculum(config)

    # Load model & tokenizer
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name_or_path, trust_remote_code=True, padding_side="left"
    )
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name_or_path,
        quantization_config=bnb_cfg,
        device_map="auto",
        trust_remote_code=True,
    )
    # Freeze reference copy (for KL)
    ref_model = AutoModelForCausalLM.from_pretrained(
        config.model_name_or_path,
        quantization_config=bnb_cfg,
        device_map="auto",
        trust_remote_code=True,
    )
    for p in ref_model.parameters():
        p.requires_grad = False

    lora_cfg = LoraConfig(
        r=config.lora_r, lora_alpha=config.lora_alpha,
        target_modules=["q_proj","k_proj","v_proj","o_proj",
                        "gate_proj","up_proj","down_proj"],
        lora_dropout=config.lora_dropout, bias="none", task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_cfg)

    train_seeds = load_seeds(config.train_seeds_path)
    optimizer   = AdamW([p for p in model.parameters() if p.requires_grad],
                        lr=config.learning_rate)
    total_steps = len(train_seeds) * config.num_epochs
    scheduler   = CosineAnnealingLR(optimizer, T_max=total_steps)

    global_step     = 0
    accum_loss      = 0.0
    accum_steps     = 0

    os.makedirs(config.output_dir, exist_ok=True)

    print(f"\nStarting custom GRPO training: {config.num_epochs} epochs × {len(train_seeds)} seeds")

    for epoch in range(config.num_epochs):
        np.random.shuffle(train_seeds)

        for seed_record in train_seeds:
            seed_smi = seed_record["smiles"]
            model.eval()

            # ── DAPO: sample until non-zero variance ──────────────────────
            max_resample = 5
            completions, rewards = None, None

            for attempt in range(max_resample):
                comps, input_ids = generate_completions(
                    model, tokenizer, seed_smi,
                    config.group_size, config.temperature,
                    config.top_p, config.max_new_tokens,
                    config.enable_thinking, device,
                )
                rws = [
                    compute_reward(seed_smi, c,
                                   weights=config.reward_weights or DEFAULT_WEIGHTS,
                                   phase=curriculum.current_phase())
                    for c in comps
                ]

                if (not config.use_dapo_sampling or
                        has_sufficient_variance(rws, config.min_group_variance)):
                    completions, rewards = comps, rws
                    break

            if completions is None:
                continue

            # ── Compute advantages ────────────────────────────────────────
            advantages = compute_group_advantages(rewards)
            adv_tensor = torch.tensor(advantages, dtype=torch.float32, device=device)

            # ── Get log-probs under current & reference policies ──────────
            model.eval()
            lp_old = get_completion_log_probs(model,     tokenizer, input_ids, completions, device)
            lp_ref = get_completion_log_probs(ref_model, tokenizer, input_ids, completions, device)

            # ── Policy update (train mode) ────────────────────────────────
            model.train()
            lp_new = get_completion_log_probs(model, tokenizer, input_ids, completions, device)

            # Clipped surrogate
            loss_clip = clipped_surrogate_loss(
                lp_new, lp_old, adv_tensor,
                config.clip_eps_low, config.clip_eps_high,
            )

            # KL penalty
            loss_kl = config.kl_coef * kl_penalty(lp_new, lp_ref)

            total_loss = loss_clip + loss_kl

            # ── RePO reference guidance ───────────────────────────────────
            if config.use_repo:
                best_idx = int(np.argmax(rewards))
                best_comp = completions[best_idx]
                # Split into think/answer parts
                import re
                think_match  = re.search(r'<think>(.*?)</think>', best_comp, re.DOTALL)
                answer_match = re.search(r'<answer>(.*?)</answer>', best_comp, re.DOTALL)
                if think_match and answer_match:
                    think_text  = f"<think>{think_match.group(1)}</think>"
                    answer_text = f"<answer>{answer_match.group(1)}</answer>"
                    think_ids  = tokenizer(think_text,  return_tensors="pt",
                                           add_special_tokens=False)["input_ids"].to(device)
                    answer_ids = tokenizer(answer_text, return_tensors="pt",
                                           add_special_tokens=False)["input_ids"].to(device)
                    loss_repo = repo_reference_loss(
                        model, tokenizer, input_ids.to(device),
                        think_ids, answer_ids, device,
                    )
                    total_loss = total_loss + config.lambda_ref * loss_repo

            # ── Gradient accumulation & update ───────────────────────────
            (total_loss / config.gradient_accumulation).backward()
            accum_loss  += total_loss.item()
            accum_steps += 1

            if accum_steps % config.gradient_accumulation == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    config.max_grad_norm,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            global_step += 1

            # ── Compute step metrics ──────────────────────────────────────
            valid_results = [score_completion(seed_smi, c) for c in completions]
            valid_mask    = [r["valid"] for r in valid_results]
            n_valid       = sum(valid_mask)
            in_band_rate  = sum(r.get("in_band", False) for r in valid_results if r["valid"]) / max(n_valid, 1)
            mean_dqed     = (sum(r.get("delta_qed", 0) for r in valid_results if r["valid"]) / max(n_valid, 1))
            mean_tan      = (sum(r.get("sim", 0) for r in valid_results if r["valid"]) / max(n_valid, 1))
            kl_val        = kl_penalty(lp_new.detach(), lp_ref.detach()).item()
            group_var     = float(np.std(rewards))

            step_metrics = {
                "reward_mean":   float(np.mean(rewards)),
                "reward_std":    group_var,
                "kl":            kl_val,
                "validity_rate": n_valid / config.group_size,
                "in_band_rate":  in_band_rate,
                "mean_delta_qed":mean_dqed,
                "mean_tanimoto": mean_tan,
                "group_variance":group_var,
                "loss":          accum_loss / max(accum_steps, 1),
                "phase":         curriculum.current_phase(),
                "epoch":         epoch,
            }
            curriculum.update(global_step, step_metrics)
            logger.log(step_metrics, step=global_step)

            # ── Checkpoint ────────────────────────────────────────────────
            if global_step % config.save_steps == 0:
                ckpt = Path(config.output_dir) / f"checkpoint-{global_step}"
                model.save_pretrained(str(ckpt))
                tokenizer.save_pretrained(str(ckpt))
                print(f"  Checkpoint saved → {ckpt}")

    # Final save
    model.save_pretrained(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)
    logger.finish()
    print(f"\n✓ GRPO training complete. Checkpoint → {config.output_dir}")


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/grpo_config.yaml")
    args = parser.parse_args()

    if Path(args.config).exists():
        config = GRPOConfig.from_yaml(args.config)
    else:
        print(f"Config not found: {args.config}, using defaults")
        config = GRPOConfig()

    train_grpo(config)