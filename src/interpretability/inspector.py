import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from pathlib import Path
from src.inference.model_loader import ModelLoader


class Inspector:
    def __init__(
        self,
        model_dir: Path
    ):
        self.model_loader = ModelLoader()
        self.model = self.model_loader.load_model(
            model_dir=model_dir
        )
        self.tokenizer = self.model_loader.load_tokenizer(
            model_dir=model_dir
        )
        self.config = self.model_loader.load_config(
            model_dir=model_dir
        )
        

    def get_embeddings(
        self
    ):
        tok_emb = self.model.tok_emb.weight
        pos_emb = self.model.pos_emb.weight
        return tok_emb, pos_emb

    def get_input_embeddings(
        self,
        prompt: str
    ):
        tokens = self.tokenizer.encode(prompt)
        x = torch.tensor([tokens], dtype=torch.long)
        B, T = x.shape
        positions = torch.arange(T, device=x.device)
        with torch.no_grad():
            tok_emb = self.model.tok_emb(x)
            pos_emb = self.model.pos_emb(positions)
            emb = tok_emb + pos_emb
        return emb

    def get_qkv(
        self,
        prompt: str,
        head_idx: int = 0
    ):
        self.model.eval()
        with torch.no_grad():
            emb = self.get_input_embeddings(
                prompt
            )
            block = self.model.blocks[0]
            head = block.attention.heads[head_idx]
            x = block.ln1(emb)
            q = head.query(x)
            k = head.key(x)
            v = head.value(x)
        return x, q, k, v

    def get_attention_params(
        self,
        prompt: str,
        head_idx: int = 0
    ):
        x, q, k, v = self.get_qkv(
            prompt,
            head_idx
        )
        B, T, C = x.shape
        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(k.shape[-1])
        mask = torch.tril(
            torch.ones(T, T, device=x.device)
        )
        masked_scores = scores.masked_fill(
            mask == 0,
            float("-inf")
        )
        weights = F.softmax(masked_scores, dim=-1)
        out = weights @ v
        return {
            "scores": scores,
            "masked_scores": masked_scores,
            "weights": weights,
            "output": out
        }

    def inspect_block(
        self,
        prompt: str,
        block_idx: int = 0
    ):
        activations = {}
        block = self.model.blocks[block_idx]
        ffn = block.ffn
        linear1 = ffn.network[0]
        activation = ffn.network[1]
        linear2 = ffn.network[2]

        def capture(name):
            def hook(module, inputs, output):
                activations[name] = (
                    output.detach().cpu().clone()
                )
            return hook

        def capture_input(name):
            def hook(module, inputs):
                activations[name] = (
                    inputs[0].detach().cpu().clone()
                )
            return hook

        handles = [
            ffn.register_forward_pre_hook(
                capture_input("ffn_input")
            ),
            block.register_forward_pre_hook(
                capture_input("block_input")
            ),
            linear1.register_forward_hook(
                capture("pre_activation")
            ),
            block.attention.register_forward_hook(
                capture("attention_output")
            ),
            activation.register_forward_hook(
                capture("post_activation")
            ),
            block.ln2.register_forward_pre_hook(
                capture_input("attention_residual")
            ),
            linear2.register_forward_hook(
                capture("projection_output")
            ),
            block.register_forward_hook(
                capture("ffn_residual")
            ),
            ffn.register_forward_hook(
                capture("ffn_output")
            )
        ]
        tokens = self.tokenizer.encode(prompt)
        device = next(self.model.parameters()).device

        x = torch.tensor(
            [tokens],
            dtype=torch.long,
            device=device
        )

        self.model.eval()

        try:
            with torch.no_grad():
                self.model(x)
        finally:
            for handle in handles:
                handle.remove()
        return activations