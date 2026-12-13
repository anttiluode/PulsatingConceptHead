"""A tiny random Qwen3 with a toy tokenizer, so every code path can run without the real model."""

import zlib


class ToyTokenizer:
    eos_token_id = 0

    def __init__(self, vocab=4000):
        self.vocab = vocab

    def encode(self, text, add_special_tokens=False):
        out = []
        for i, piece in enumerate(text.replace("\n", " \n ").split(" ")):
            if piece:
                word = (" " if i else "") + piece
                out.append(1 + zlib.crc32(word.encode()) % (self.vocab - 1))
        return out

    def decode(self, ids, skip_special_tokens=True):
        return "".join(f" t{int(i)}" for i in ids)


def tiny_qwen(vocab=4000, hidden=64, layers=24, seed=0):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from harvest import Qwen
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=hidden // 4, tie_word_embeddings=False)
    return Qwen(Qwen3ForCausalLM(cfg), ToyTokenizer(vocab))
