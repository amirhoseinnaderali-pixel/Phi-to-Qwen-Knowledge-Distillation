import unittest
import torch
from distill import audit_sparse, collate, encode, checked_loss


class Tokens:
    eos_token_id = 2
    all_special_ids = [2]

    def get_vocab(self):
        return {"a": 0, "b": 1, "eos": 2}

    def encode(self, text, add_special_tokens):
        return [0] if text.startswith("Question") else [1] * len(text)


class TestDistillation(unittest.TestCase):
    def test_mask_shift_and_gradient(self):
        tok = Tokens()
        data = [encode(dict(instruction="Q", output=x), tok, 8) for x in ("a", "aa")]
        batch = collate(data, 2)
        self.assertEqual(batch["labels"][0].tolist(), [-100, 1, 2, -100])
        self.assertEqual(batch["attention_mask"][0].tolist(), [1, 1, 1, 0])
        x = torch.zeros((2, 4, 3), requires_grad=True)
        loss = checked_loss(x, batch["labels"])
        loss.backward()
        self.assertLess(x.grad[0, 0, 1].item(), 0)
        self.assertEqual(x.grad[0, 2:].abs().sum().item(), 0)

    def test_missing_and_nonfinite(self):
        x = torch.ones(1, 3, 3)
        for labels in (torch.tensor([[0, 1]]), torch.full((1, 3), -100)):
            with self.assertRaises(ValueError):
                checked_loss(x, labels)
        with self.assertRaises(FloatingPointError):
            checked_loss(x * float("nan"), torch.tensor([[0, 1, 2]]))
        with self.assertRaises(ValueError):
            encode(dict(instruction="Q", output=" "), Tokens(), 8)

    def test_sparse_rejection(self):
        t = Tokens()
        s = Tokens()
        step = dict(top_k_indices=[1], top_k_probs=[.6])
        audit_sparse(t, s, [1], [1], [step])
        for ids, probs in [([], []), ([7], [.3]), ([0], [float("nan")]),
                           ([1], [-.1]), ([0], [0]), ([0, 0], [.4, .4])]:
            with self.assertRaises(ValueError):
                audit_sparse(t, s, [1], [1], [dict(top_k_indices=ids, top_k_probs=probs)])
        with self.assertRaises(ValueError):
            audit_sparse(t, s, [0], [1], [step])
        s.get_vocab = lambda: {"b": 0, "a": 1, "eos": 2}
        with self.assertRaises(ValueError):
            audit_sparse(t, s, [1], [1], [step])
