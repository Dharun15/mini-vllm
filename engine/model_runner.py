import torch
from transformers import AutoModelForCausalLM
from threading import Thread
from transformers import TextIteratorStreamer

from config import (
    MODEL_NAME,
    DEVICE,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_TEMPERATURE,
)

from engine.tokenizer import Tokenizer


class ModelRunner:

    def __init__(self):

        self.device = torch.device(DEVICE)

        self.tokenizer = Tokenizer()

        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        )

        self.model.to(self.device)
        self.model.eval()

    ####################################################
    # Existing HuggingFace generate()
    ####################################################

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
    ):

        inputs = self.tokenizer.batch_encode([prompt])

        inputs = {
            k: v.to(self.device)
            for k, v in inputs.items()
        }

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
        )

        return self.tokenizer.batch_decode(outputs)[0]

    ####################################################
    # Wrapper around model.forward()
    ####################################################

    @torch.no_grad()
    def forward(
        self,
        input_ids,
        attention_mask=None,
        past_key_values=None,
        use_cache=False,
    ):

        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )

    ####################################################
    # Sampling
    ####################################################

    def sample_next_token(
        self,
        logits,
        temperature,
    ):

        if temperature <= 0:

            return torch.argmax(
                logits,
                dim=-1,
                keepdim=True,
            )

        probs = torch.softmax(
            logits / temperature,
            dim=-1,
        )

        return torch.multinomial(
            probs,
            num_samples=1,
        )

    ####################################################
    # Our own autoregressive decoder
    ####################################################

    @torch.no_grad()
    def custom_generate(
        self,
        prompt,
        max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
        temperature=DEFAULT_TEMPERATURE,
    ):

        tokenizer = self.tokenizer.get_hf_tokenizer()

        encoded = tokenizer(
            prompt,
            return_tensors="pt",
        )

        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        generated = input_ids.clone()

        eos = tokenizer.eos_token_id

        # -------------------------------
        # First forward pass
        # Computes KV cache for prompt
        # -------------------------------

        outputs = self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        )

        past_key_values = outputs.past_key_values

        logits = outputs.logits[:, -1, :]

        next_token = self.sample_next_token(
            logits,
            temperature,
        )

        generated = torch.cat(
            [generated, next_token],
            dim=1,
        )

        if next_token.item() == eos:
            return tokenizer.decode(
                generated[0],
                skip_special_tokens=True,
            )

        # -------------------------------
        # Remaining decoding steps
        # Only feed ONE token each step
        # -------------------------------

        for _ in range(max_new_tokens - 1):

            outputs = self.forward(
                input_ids=next_token,
                past_key_values=past_key_values,
                use_cache=True,
            )

            past_key_values = outputs.past_key_values

            logits = outputs.logits[:, -1, :]

            next_token = self.sample_next_token(
                logits,
                temperature,
            )

            generated = torch.cat(
                [generated, next_token],
                dim=1,
            )

            if next_token.item() == eos:
                break

        return tokenizer.decode(
            generated[0],
            skip_special_tokens=True,
        )

    @torch.no_grad()
    def stream_generate(
        self,
        prompt,
        max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
        temperature=DEFAULT_TEMPERATURE,
    ):

        tokenizer = self.tokenizer.get_hf_tokenizer()

        encoded = tokenizer(
            prompt,
            return_tensors="pt",
        )

        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        eos = tokenizer.eos_token_id

        # -----------------------------------------
        # First forward pass (build KV cache)
        # -----------------------------------------

        outputs = self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        )

        past_key_values = outputs.past_key_values

        logits = outputs.logits[:, -1, :]

        next_token = self.sample_next_token(
            logits,
            temperature,
        )

        if next_token.item() == eos:
            return

        # Stream first generated token
        yield tokenizer.decode(
            next_token[0],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        # -----------------------------------------
        # Remaining decoding
        # -----------------------------------------

        for _ in range(max_new_tokens - 1):

            outputs = self.forward(
                input_ids=next_token,
                past_key_values=past_key_values,
                use_cache=True,
            )

            past_key_values = outputs.past_key_values

            logits = outputs.logits[:, -1, :]

            next_token = self.sample_next_token(
                logits,
                temperature,
            )

            if next_token.item() == eos:
                break

            yield tokenizer.decode(
                next_token[0],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        
    ####################################################
    # Helpers
    ####################################################

    def get_model(self):
        return self.model

    def get_tokenizer(self):
        return self.tokenizer

    def get_device(self):
        return self.device