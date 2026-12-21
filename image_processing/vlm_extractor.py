import json
import os
from typing import Dict
from PIL import Image, ImageOps

EXTRACTION_PROMPT = """
Look at this image and extract ONLY the measured weight (in kg) if a weighing scale reading or handwritten weight is visible.
- Ignore printed scale capacity/specification labels like "0-10kg", "10-50kg", "d=5g", or "d=10g".
- If no weight is visible in the image, return null.

Return ONLY valid JSON in this exact format:
{"weight_kg": null}
"""


class VLMFormExtractor:
    def __init__(self, cfg: Dict):
        self.backend = cfg.get("backend", "qwen").lower()
        self.max_new_tokens = cfg.get("max_new_tokens", 64)

        if self.backend == "qwen":
            import torch
            from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

            model_id = cfg.get("qwen_model", "Qwen/Qwen2.5-VL-7B-Instruct")
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            )
        elif self.backend == "gemini":
            from google import genai

            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise EnvironmentError("Set GEMINI_API_KEY environment variable before using gemini backend.")
            self.client = genai.Client(api_key=api_key)
            self.gemini_model = cfg.get("gemini_model", "gemini-2.5-flash")
        else:
            raise ValueError(f"Unsupported VLM backend: {self.backend}")

    def extract(self, image_path: str) -> Dict:
        with Image.open(image_path) as img:
            image = ImageOps.exif_transpose(img).convert("RGB")

        if self.backend == "qwen":
            raw_output = self._run_qwen(image)
        else:
            raw_output = self._run_gemini(image)

        return self._parse_json(raw_output)

    def _run_qwen(self, image: Image.Image) -> str:
        import torch

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": EXTRACTION_PROMPT},
                ],
            }
        ]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)

        generated = output_ids[:, inputs.input_ids.shape[1]:]
        return self.processor.batch_decode(generated, skip_special_tokens=True)[0].strip()

    def _run_gemini(self, image: Image.Image) -> str:
        from google.genai import types

        response = self.client.models.generate_content(
            model=self.gemini_model,
            contents=[image, EXTRACTION_PROMPT],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        return response.text.strip()

    @staticmethod
    def _parse_json(raw_output: str) -> Dict:
        text = raw_output.strip()
        if text.startswith("```"):
            parts = text.split("```")
            text = parts[1].replace("json", "", 1).strip() if len(parts) > 1 else text

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"weight_kg": None}