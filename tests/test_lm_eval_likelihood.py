"""Weight-free CPU regression tests for causal likelihood accounting."""
import math
import unittest
from types import SimpleNamespace

import torch
from lm_eval.api.instance import Instance

from utils.lm_eval_harness import DDDModelAdapter, OriginalModelAdapter


class TinyTokenizer:
    pad_token = "<pad>"
    pad_token_id = 0
    eos_token = "<eos>"
    eos_token_id = 1
    bos_token_id = 2

    def encode(self, text, add_special_tokens=False):
        return [int(token) for token in text.split()]


class TinyCausalModel(torch.nn.Module):
    """A position-independent, non-uniform bigram predictor or uniform control."""
    def __init__(self, tokenizer, max_length, uniform=False):
        super().__init__()
        self.tokenizer = tokenizer
        self.device = torch.device("cpu")
        self.max_length = max_length
        self.uniform = uniform
        self.sequences = []

    def forward(self, input_ids, attention_mask):
        assert 1 <= input_ids.shape[1] <= self.max_length
        self.sequences.extend(
            row[mask.bool()].tolist()
            for row, mask in zip(input_ids, attention_mask)
        )
        logits = torch.zeros(*input_ids.shape, 16)
        if not self.uniform:
            logits.scatter_(-1, ((input_ids + 1) % 16).unsqueeze(-1), 2.0)
        return SimpleNamespace(logits=logits)


def request(*args):
    request_type = "loglikelihood_rolling" if len(args) == 1 else "loglikelihood"
    return Instance(request_type=request_type, doc={}, arguments=args, idx=0)


def bigram_logprobs(context, targets):
    """Independent analytical oracle: one favored token among 16."""
    if not targets:
        return 0.0, True
    greedy = [target == (previous + 1) % 16
              for previous, target in zip([context] + targets[:-1], targets)]
    log_normalizer = math.log(15 + math.exp(2))
    return 2 * sum(greedy) - len(targets) * log_normalizer, all(greedy)


class LikelihoodTests(unittest.TestCase):
    def adapters(self, length, batch_size, uniform=False, bos=2):
        for adapter_cls in (DDDModelAdapter, OriginalModelAdapter):
            tokenizer = TinyTokenizer()
            tokenizer.bos_token_id = bos
            model = TinyCausalModel(tokenizer, length, uniform)
            kwargs = dict(max_length=length, batch_size=batch_size, device="cpu")
            if adapter_cls is DDDModelAdapter:
                adapter = adapter_cls(model, **kwargs)
            else:
                adapter = adapter_cls(model, tokenizer, **kwargs)
            yield adapter, model

    def test_rolling_counts_every_token_once(self):
        for width in (1, 2, 4, 5, 8):
            lengths = range(0, 3 * width + 2)
            texts = [" ".join(str(3 + i % 11) for i in range(n)) for n in lengths]
            for batch_size in (1, 3):
                for adapter, model in self.adapters(width, batch_size, uniform=True):
                    with self.subTest(width=width, batch_size=batch_size,
                                      adapter=type(adapter).__name__):
                        actual = adapter.loglikelihood_rolling(
                            [request(text) for text in texts], disable_tqdm=True
                        )
                        self.assertEqual(len(actual), len(texts))
                        for n, score in zip(lengths, actual):
                            self.assertAlmostEqual(score, -n * math.log(16), places=4)
                        self.assertEqual(len(model.sequences),
                                         sum(math.ceil(n / width) for n in lengths))

    def test_rolling_preserves_boundary_context_and_alignment(self):
        tokens = [3, 4, 6, 7, 8, 5, 6, 3, 4, 5]
        for bos in (2, None):
            for width, expected_inputs in [
                (4, [[bos or 1, 3, 4, 6], [7, 8, 5, 6], [5, 6, 3, 4]]),
                (5, [[bos or 1, 3, 4, 6, 7], [8, 5, 6, 3, 4]]),
            ]:
                for adapter, model in self.adapters(width, 3, bos=bos):
                    with self.subTest(width=width, bos=bos, adapter=type(adapter).__name__):
                        actual = adapter.loglikelihood_rolling(
                            [request(" ".join(map(str, tokens))), request("3 4"), request("")],
                            disable_tqdm=True,
                        )
                        self.assertAlmostEqual(actual[0], bigram_logprobs(bos or 1, tokens)[0],
                                               places=4)
                        self.assertAlmostEqual(actual[1], bigram_logprobs(bos or 1, [3, 4])[0],
                                               places=5)
                        self.assertEqual(actual[2], 0.0)
                        self.assertEqual(model.sequences, expected_inputs + [[bos or 1, 3]])

    def test_conditional_likelihood_and_greedy_flags(self):
        for bos in (2, None):
            prefix = bos or 1
            for batch_size in (1, 3):
                for adapter, model in self.adapters(4, batch_size, bos=bos):
                    cases = [
                        ("", "3", prefix, [3]),
                        ("", "3 4", prefix, [3, 4]),
                        ("", str(prefix), prefix, []),
                        ("", f"{prefix} 3", prefix, [3]),
                        ("3 4", "5 6", 4, [5, 6]),
                        ("3 7", "9", 7, [9]),
                        ("3 4", "", 4, []),
                        ("", "", prefix, []),
                        ("", "3 4 5 6", prefix, [3, 4, 5, 6]),
                        ("11 10 9 8 7", "8 9 10 11", 7, [8, 9, 10, 11]),
                    ]
                    with self.subTest(bos=bos, batch_size=batch_size,
                                      adapter=type(adapter).__name__):
                        actual = adapter.loglikelihood(
                            [request(ctx, cont) for ctx, cont, _, _ in cases],
                            disable_tqdm=True,
                        )
                        self.assertEqual(len(actual), len(cases))
                        for (score, greedy), (_, _, ctx, targets) in zip(actual, cases):
                            expected_score, expected_greedy = bigram_logprobs(ctx, targets)
                            self.assertAlmostEqual(score, expected_score, places=5)
                            self.assertEqual(greedy, expected_greedy)
                        self.assertEqual(model.sequences[-2:], [[prefix, 3, 4, 5],
                                                               [7, 8, 9, 10]])
                        self.assertEqual(adapter.loglikelihood([], disable_tqdm=True), [])
                        with self.assertRaisesRegex(ValueError, "Continuation exceeds"):
                            adapter.loglikelihood([request("3", "4 5 6 7 8")],
                                                  disable_tqdm=True)


if __name__ == "__main__":
    unittest.main()
