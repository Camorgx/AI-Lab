import unittest
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import train


class TransformerRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(2023)
        cls.model = train.Transformer().eval()

    @torch.no_grad()
    def test_prefix_logits_do_not_depend_on_suffix(self):
        prefix = train.val_data[:32]
        first = torch.cat((prefix, train.val_data[32:256]))
        second = torch.cat((prefix, train.val_data[1200:1424]))
        full, _ = self.model(torch.stack((first, second)))
        cropped, _ = self.model(prefix.unsqueeze(0))
        torch.testing.assert_close(full[0, :32], full[1, :32])
        torch.testing.assert_close(full[0, :32], cropped[0])

    @torch.no_grad()
    def test_heads_match_individual_masked_attention(self):
        heads = self.model.layers[0].self_attention.heads
        x = torch.randn(2, 13, train.n_embd)
        padding = torch.zeros(2, 13, 13, dtype=torch.bool)
        padding[0, :, 9:] = True
        padding[1, :, 7:] = True
        blocked = torch.ones(13, 13, dtype=torch.bool).triu(1) | padding
        expected = []
        for start in range(0, train.n_embd, heads.head_size):
            span = slice(start, start + heads.head_size)
            q = x @ heads.Query.weight[span].T
            k = x @ heads.Key.weight[span].T
            v = x @ heads.Value.weight[span].T
            scores = (q @ k.transpose(-1, -2)) / heads.head_size ** 0.5
            expected.append(scores.masked_fill(blocked, -torch.inf).softmax(-1) @ v)
        torch.testing.assert_close(heads(x, padding), torch.cat(expected, dim=-1))

    def test_generation_uses_only_the_latest_real_characters(self):
        prefix = train.val_data[:train.block_size - 1].tolist()
        contexts = []
        hook = self.model.register_forward_pre_hook(
            lambda model, args: contexts.append(args[0][0].tolist())
        )
        try:
            result = self.model.generate(prefix.copy(), max_new_tokens=4)
        finally:
            hook.remove()
        self.assertEqual(result[:len(prefix)], prefix)
        self.assertEqual(len(result), len(prefix) + 4)
        for step, context in enumerate(contexts):
            end = len(prefix) + step
            self.assertEqual(context, result[max(0, end - train.block_size):end])

    def test_temperature_and_paired_sampling_streams(self):
        prefix = train.encode("To be")
        seeds = [2023, 2024]
        batch = self.model.sample_continuations(prefix, 12, 0.8, [random.Random(s) for s in seeds])
        separate = [self.model.sample_continuations(prefix, 12, 0.8, [random.Random(s)])[0] for s in seeds]
        self.assertEqual(batch, separate)
        with self.assertRaises(ValueError):
            self.model.sample_continuations(prefix, 1, 0.0, [random])

    def test_resume_preserves_optimizer_and_batch_stream(self):
        with TemporaryDirectory() as temp, patch.multiple(
            train, device="cpu", eval_iters=2, eval_interval=2, batch_size=2
        ):
            root = Path(temp)
            model = train.Transformer(width=128)
            train.train(model, steps=4, destination=root, checkpoints=[2, 4])
            restored = train.Transformer(width=128)
            train.train(restored, steps=4, destination=root / "resumed", checkpoints=[4],
                        resume=root / "step_2.pt")
            expected = torch.load(root / "step_4.pt", weights_only=True)
            actual = torch.load(root / "resumed" / "step_4.pt", weights_only=True)
            self.assertEqual(actual["history"], expected["history"])
            torch.testing.assert_close(actual["batch_rng"], expected["batch_rng"])
            for name in expected["model"]:
                torch.testing.assert_close(actual["model"][name], expected["model"][name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
