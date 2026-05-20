

import json
import argparse
from pathlib import Path
from typing import List, Optional, Dict
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.chemistry.smiles import (
    make_prompt, make_system_prompt,
    extract_smiles_from_completion, canonicalize,
)
from src.chemistry.rewards import compute_reward
from src.evaluation.metrics import score_completion
from src.chemistry.filters import get_full_profile
from src.chemistry.rtrl import explain_rtrl
from rdkit import Chem
from rdkit.Chem import QED


def load_model(model_path: str, load_in_4bit: bool = True):
    """Load model and tokenizer from checkpoint path."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    print(f"Loading model from {model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True
    )

    if load_in_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_cfg,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    model.eval()
    return model, tokenizer


def run_inference(
    model,
    tokenizer,
    seed_smiles: str,
    n_completions: int = 8,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_new_tokens: int = 512,
    verbose: bool = True,
) -> List[Dict]:
    """
    Run inference on one seed. Returns list of scored result dicts.
    """
    import torch

    device = next(model.parameters()).device
    system = make_system_prompt()
    prompt = make_prompt(seed_smiles)

    messages = [
        {"role": "system", "content": system},
        {"role": "user",   "content": prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=True,
    )
    inputs   = tokenizer(text, return_tensors="pt").to(device)
    seed_mol = Chem.MolFromSmiles(seed_smiles)
    seed_qed = QED.qed(seed_mol) if seed_mol else None

    results = []
    for i in range(n_completions):
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids  = out[0][inputs["input_ids"].shape[1]:]
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)

        result = score_completion(seed_smiles, gen_text)
        result["raw_completion"] = gen_text
        result["completion_idx"] = i
        results.append(result)

        if verbose:
            gen_smi = result.get("gen_smiles", "INVALID")
            valid   = "✓" if result["valid"] else "✗"
            sim_str = f"sim={result['sim']:.3f}" if result.get("sim") else "sim=N/A"
            dq_str  = f"ΔQED={result['delta_qed']:+.4f}" if result.get("delta_qed") is not None else ""
            ok      = "✓ SUCCESS" if result.get("success") else ""
            print(f"  [{i+1:2d}] {valid} {gen_smi:<50} {sim_str}  {dq_str}  {ok}")

    # Summary
    if verbose:
        n_valid   = sum(r["valid"] for r in results)
        n_success = sum(r.get("success", False) for r in results)
        in_band   = sum(r.get("in_band", False) for r in results if r["valid"])
        print(f"\n  Summary: {n_valid}/{n_completions} valid  |  "
              f"{in_band}/{n_valid} in-band  |  {n_success}/{n_completions} success")
        if seed_qed:
            print(f"  Seed QED: {seed_qed:.4f}")
            dqeds = [r["delta_qed"] for r in results if r.get("delta_qed") is not None]
            if dqeds:
                print(f"  Mean ΔQED (valid): {sum(dqeds)/len(dqeds):+.4f}")

    return results


def print_best(results: List[Dict], seed_smiles: str, n: int = 3):
    """Print the top-n results by reward."""
    from src.chemistry.rewards import compute_reward
    from rdkit import Chem

    scored = []
    for r in results:
        if r.get("valid") and r.get("success"):
            raw = r.get("raw_completion", "")
            rw  = compute_reward(seed_smiles, raw, phase=4, return_breakdown=False)
            scored.append((rw, r))
    scored.sort(key=lambda x: -x[0])

    print(f"\n  Top-{min(n, len(scored))} successful variants:")
    for rank, (reward, r) in enumerate(scored[:n], 1):
        gen_smi = r.get("gen_smiles", "N/A")
        # RTRL explanation
        seed_mol = Chem.MolFromSmiles(seed_smiles)
        gen_mol  = Chem.MolFromSmiles(gen_smi) if gen_smi != "N/A" else None
        rtrl_str = ""
        if seed_mol and gen_mol:
            from src.chemistry.rtrl import compute_rtrl_consistency
            score, _ = compute_rtrl_consistency(seed_mol, gen_mol)
            rtrl_str = f"  RTRL={score:.2f}"
        print(f"  #{rank}  Reward={reward:+.4f}  ΔQED={r['delta_qed']:+.4f}  "
              f"Sim={r['sim']:.3f}{rtrl_str}")
        print(f"       {gen_smi}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Molecular optimization inference")
    parser.add_argument("--model_path",  required=True)
    parser.add_argument("--seed",        default=None,  help="Single seed SMILES")
    parser.add_argument("--seeds_file",  default=None,  help="JSON file with seed list")
    parser.add_argument("--n",           type=int, default=8, help="Completions per seed")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max_tokens",  type=int, default=512)
    parser.add_argument("--output",      default=None)
    parser.add_argument("--no_4bit",     action="store_true")
    args = parser.parse_args()

    model, tokenizer = load_model(args.model_path, load_in_4bit=not args.no_4bit)

    # Collect seeds
    seeds = []
    if args.seed:
        seeds = [args.seed]
    elif args.seeds_file:
        from src.data.filter_seeds import load_seeds
        seeds = [s["smiles"] for s in load_seeds(args.seeds_file)]
    else:
        # Default demo seed
        seeds = ["CC1=CC=CC=C1Nc1ncnc2ccccc12"]
        print("No seed provided, using demo: CC1=CC=CC=C1Nc1ncnc2ccccc12")

    all_output = []
    for smi in tqdm(seeds, desc="Running inference"):
        print(f"\n{'='*60}")
        print(f"Seed: {smi}")
        mol = Chem.MolFromSmiles(smi)
        if mol:
            print(f"Seed QED: {QED.qed(mol):.4f}")
        print()
        results = run_inference(
            model, tokenizer, smi,
            n_completions=args.n,
            temperature=args.temperature,
            max_new_tokens=args.max_tokens,
            verbose=True,
        )
        print_best(results, smi)
        all_output.append({"seed": smi, "results": results})

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
           
            clean = []
            for item in all_output:
                clean.append({
                    "seed": item["seed"],
                    "results": [
                        {k: v for k, v in r.items() if k != "raw_completion"}
                        for r in item["results"]
                    ]
                })
            json.dump(clean, f, indent=2, default=str)
        print(f"\nResults saved → {args.output}")