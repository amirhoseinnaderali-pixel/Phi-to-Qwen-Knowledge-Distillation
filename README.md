# Phi-4 to Qwen2.5 · sequence-level distillation

## Evidence and scope

The [historical notebook](qwen2-5-5-b-distillation-phi-4-reasonning.ipynb) stores Phi-4 top-50 probabilities and uses the teacher IDs as indices in a Qwen distribution. It provides no verified vocabulary mapping or positional alignment. Renormalising a truncated distribution changes its meaning. Skipping invalid steps can also hide missing supervision. Two guards disable the original generation and training cells while preserving saved outputs for inspection. No quality-retention or speedup figure is established here.

## Training from text

Use a UTF-8 JSON list of teacher responses with nonempty `instruction` and `output` strings. Keep the source model revision and decoding settings with the dataset. The new baseline uses the student tokenizer for both fields, masks prompt and padding tokens and computes shifted cross-entropy over the response and EOS. It ignores all teacher token IDs.

```bash
python -m pip install torch transformers
python -m unittest -v test_distill
python distill.py --help
```

For a new one-epoch full-parameter training run, supply a local model, approved teacher outputs and an unused destination. This step requires enough memory for gradients and AdamW state.

```bash
python distill.py pairs.json ./student-checkpoint ./sequence-run --limit 512
```

The default limit rejects oversized examples before optimisation. No model is downloaded by the trainer. The sparse-target diagnostic checks ID and special-token compatibility, positions and probability mass. A successful diagnostic alone does not establish equivalent tokenisation. Token-level KL training remains disabled.

## Evaluation plan

Freeze a disjoint task set and compare the base student, adapted student and teacher with identical decoding and evaluation rules. Report failures alongside task counts. The CPU tests cover loss alignment and numerical safeguards only.

## 📚 References

- [Knowledge Distillation (Hinton et al., 2015)](https://arxiv.org/abs/1503.02531)
- [DeepSpeed Documentation](https://www.deepspeed.ai/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)

## 📝 License

This project is provided as-is for educational and research purposes.
