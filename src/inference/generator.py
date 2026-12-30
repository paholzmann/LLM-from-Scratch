import torch
import torch.nn.functional as F
from pathlib import Path

from src.inference.model_loader import ModelLoader

model_dir = Path("artifacts/gpt-test")

class Generator:
    def __init__(
        self,
        model_dir
    ):
        self.model_loader = ModelLoader()
        self.model = self.model_loader.load_model(
            model_dir
        )
        self.tokenizer = self.model_loader.load_tokenizer(
            model_dir
        )
        self.config = self.model_loader.load_config(
            model_dir
        )

    def top_k_filter(
        self,
        logits,
        top_k
    ):

        values, indices = torch.topk(
            logits,
            k=top_k,
            dim=-1
        )

        filtered_logits = torch.full_like(
            logits,
            float("-inf")
        )

        filtered_logits.scatter_(
            dim=1,
            index=indices,
            src=values
        )

        return filtered_logits


    def top_p_filter(
        self,
        logits,
        top_p
    ):
        sorted_logits, sorted_indices = torch.sort(
            logits,
            descending=True,
            dim=-1
        )

        sorted_probs = F.softmax(
            sorted_logits,
            dim=-1
        )

        cumulative_probs = torch.cumsum(
            sorted_probs,
            dim=-1
        )

        remove = torch.zeros_like(
            sorted_logits,
            dtype=torch.bool
        )

        remove[:, 1:] = (
            cumulative_probs[:, :-1] >= top_p
        )

        sorted_logits = sorted_logits.masked_fill(
            remove,
            float("-inf")
        )

        filtered_logits = torch.full_like(
            logits,
            float("-inf")
        )

        filtered_logits.scatter_(
            dim=1,
            index=sorted_indices,
            src=sorted_logits
        )

        return filtered_logits

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int =200,
        temperature: float = 1.0,
        top_k: int = None,
        top_p: float = 1.0
    ):
        tokens = self.tokenizer.encode(prompt)
        x = torch.tensor(
            [tokens],
            dtype=torch.long,
            device=next(self.model.parameters()).device
        )
        if temperature < 0:
            raise ValueError("Invalid temperature")
        if not 0 < top_p <= 1:
            raise ValueError("Invalid top_p")

        self.model.eval()

        for _ in range(max_new_tokens):
            x_cond = x[:, -self.config["context_size"]:]
            logits, _ = self.model(x_cond)
            logits = logits[:, -1, :]
            if temperature == 0:
                next_token = torch.argmax(
                    logits,
                    dim=-1,
                    keepdim=True
                )
            else:
                logits = logits / temperature
                if top_k is not None:
                    logits = self.top_k_filter(
                        logits,
                        top_k
                    )
                if top_p < 1.0:
                    logits = self.top_p_filter(
                        logits,
                        top_p
                    )
                probs = F.softmax(
                    logits,
                    dim=-1
                )

                next_token = torch.multinomial(
                    probs,
                    num_samples=1
                )

            x = torch.cat(
                [x, next_token],
                dim=1
            )

        return self.tokenizer.decode(
            x[0].tolist()
        )
    
generator = Generator(
    model_dir
)

text = generator.generate(
    prompt="Once upon a time",
    max_new_tokens=500,
    temperature=0.7,
    top_k=10,
    top_p=0.9
)
print(text)