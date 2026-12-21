"""Sequence-level training with student tokens and strict sparse-target diagnostics."""
import argparse
import json
import math
from pathlib import Path
import torch
from torch.nn import functional as F


def encode(row, tokenizer, limit):
    instruction, answer = row["instruction"], row["output"]
    if not all(isinstance(v, str) and v.strip() for v in (instruction, answer)):
        raise ValueError("Missing prompt or supervision")
    prefix = tokenizer.encode(f"Question: {instruction}\nAnswer:\n", add_special_tokens=False)
    target = tokenizer.encode(answer, add_special_tokens=False)
    if not prefix or not target or tokenizer.eos_token_id is None:
        raise ValueError("Missing token supervision or EOS")
    target = list(target) + [tokenizer.eos_token_id]
    if len(prefix) + len(target) > limit:
        raise ValueError("Example exceeds context limit. Review it before training.")
    return list(prefix) + target, [-100] * len(prefix) + target


def collate(examples, pad):
    width = max(len(x) for x, _ in examples)
    inputs, masks, labels = [], [], []
    for ids, y in examples:
        if len(ids) != len(y) or all(v == -100 for v in y[1:]):
            raise ValueError("Unaligned or missing supervised tokens")
        extra = width - len(ids)
        inputs.append(ids + [pad] * extra)
        masks.append([1] * len(ids) + [0] * extra)
        labels.append(y + [-100] * extra)
    return {k: torch.tensor(v, dtype=torch.long) for k, v in
            zip(("input_ids", "attention_mask", "labels"), (inputs, masks, labels))}


def checked_loss(logits, labels):
    if logits.shape[:-1] != labels.shape or labels.ndim != 2:
        raise ValueError("Mismatched sequence lengths")
    targets = labels[:, 1:].contiguous()
    if not (targets != -100).any(dim=1).all():
        raise ValueError("Missing supervised targets")
    # A causal model predicts token t from the logit at t - 1.
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                           targets.reshape(-1), ignore_index=-100)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite supervision loss")
    return loss


def audit_sparse(teacher, student, teacher_ids, student_ids, steps):
    """Diagnostic only. Passing this check never enables historical KL training."""
    if teacher.get_vocab() != student.get_vocab() or teacher.all_special_ids != student.all_special_ids:
        raise ValueError("Incompatible token IDs")
    if not teacher_ids or teacher_ids != student_ids or len(steps) != len(teacher_ids):
        raise ValueError("Missing or misaligned token positions")
    allowed = set(student.get_vocab().values())
    for step in steps:
        ids, probs = step["top_k_indices"], step["top_k_probs"]
        if not ids or len(ids) != len(probs) or len(set(ids)) != len(ids):
            raise ValueError("Missing or duplicate sparse labels")
        if any(type(i) is not int or i not in allowed for i in ids):
            raise ValueError("Invalid token ID")
        if any(not math.isfinite(p) or p < 0 or p > 1 for p in probs) or not 0 < sum(probs) <= 1.00001:
            raise ValueError("Invalid probability mass")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", type=Path)
    ap.add_argument("student", type=Path, help="Local student model directory")
    ap.add_argument("output", type=Path)
    ap.add_argument("--limit", type=int, default=512)
    args = ap.parse_args()
    if args.output.exists() or not args.student.is_dir():
        ap.error("Use a local checkpoint and a fresh output path")
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(args.student, local_files_only=True)
    rows = json.loads(args.pairs.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty JSON list of instruction/output pairs")
    encoded = [encode(row, tokenizer, args.limit) for row in rows]
    model = AutoModelForCausalLM.from_pretrained(args.student, local_files_only=True)
    model.to("cuda" if torch.cuda.is_available() else "cpu").train()
    optim = torch.optim.AdamW(model.parameters(), lr=1e-5)
    for example in encoded:
        batch = {k: v.to(model.device) for k, v in collate([example], tokenizer.eos_token_id).items()}
        labels = batch.pop("labels")
        optim.zero_grad(set_to_none=True)
        loss = checked_loss(model(**batch, use_cache=False).logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
    args.output.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
