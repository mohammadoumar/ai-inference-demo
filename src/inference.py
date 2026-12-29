
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class InferenceEngine:

    def __init__(self, config):
        self.config = config

        self.tokenizer = None
        self.model = None

    def load_model(self):

        print(f"Loading model: {self.config.model_name}")
        print(f"Device: {self.config.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name
        )

        dtype = (
            torch.float16
            if self.config.device == "cuda"
            else torch.float32
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            dtype=dtype
        )

        self.model.to(self.config.device)
        self.model.eval()

        print("Model loaded successfully.")

    def generate(self, prompt):

        if self.model is None:
            raise RuntimeError("Model has not been loaded.")

        messages = [
            {
                "role": "user",
                "content": prompt
            }
        ]

        formatted_prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt"
        ).to(self.config.device)

        with torch.inference_mode():

            output = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=self.config.do_sample,
                pad_token_id=self.tokenizer.eos_token_id
            )

        input_length = inputs["input_ids"].shape[1]

        generated_tokens = output[0][input_length:]

        response = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        )

        return response
