from dataclasses import dataclass
from typing import Dict, List, Optional
import cv2
import numpy as np
from PIL import Image
from paddleocr import PaddleOCR


@dataclass
class TextBoxResult:
    text: str
    confidence: float
    bbox: List[List[float]]
    fallback_text: Optional[str] = None
    used_fallback: bool = False


class OCREngine:
    def __init__(self, cfg: Dict):
        self.conf_threshold = cfg.get("confidence_threshold", 0.85)
        self.enable_fallback = cfg.get("enable_fallback", True)
        self.use_gpu = cfg.get("use_gpu", False)

        self.primary = PaddleOCR(
            use_textline_orientation=True,
            lang=cfg.get("lang", "en"),
            device="gpu" if self.use_gpu else "cpu",
        )

        self.trocr_processor = None
        self.trocr_model = None
        if self.enable_fallback:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
            model_name = cfg.get("fallback_model", "microsoft/trocr-base-printed")
            self.trocr_processor = TrOCRProcessor.from_pretrained(model_name)
            self.trocr_model = VisionEncoderDecoderModel.from_pretrained(model_name)
            if self.use_gpu:
                self.trocr_model = self.trocr_model.to("cuda")

    def extract(self, image: np.ndarray) -> List[TextBoxResult]:
        raw_results = self.primary.predict(image)
        if not raw_results:
            return []

        outputs: List[TextBoxResult] = []
        for page in raw_results:
            texts = page.get("rec_texts", []) if isinstance(page, dict) else getattr(page, "rec_texts", [])
            scores = page.get("rec_scores", []) if isinstance(page, dict) else getattr(page, "rec_scores", [])
            polys = page.get("rec_polys", []) if isinstance(page, dict) else getattr(page, "rec_polys", [])

            for text, conf, poly in zip(texts, scores, polys):
                clean_text = str(text).strip()
                if not clean_text or (len(clean_text) <= 2 and float(conf) < 0.50):
                    continue

                
            

                if self.enable_fallback and res.confidence < self.conf_threshold:
                    crop = self._crop_box(image, bbox)
                    if crop is not None and crop.size > 0:
                        res.fallback_text = self._run_trocr(crop)
                        res.used_fallback = True

                outputs.append(res)

        return outputs

    @staticmethod
    def _crop_box(image: np.ndarray, bbox: List[List[float]]) -> Optional[np.ndarray]:
        pts = np.array(bbox, dtype=np.int32)
        x_min, y_min = np.min(pts, axis=0)
        x_max, y_max = np.max(pts, axis=0)
        h, w = image.shape[:2]
        x_min, y_min = max(0, x_min - 2), max(0, y_min - 2)
        x_max, y_max = min(w, x_max + 2), min(h, y_max + 2)
        if x_max <= x_min or y_max <= y_min:
            return None
        return image[y_min:y_max, x_min:x_max]

    def _run_trocr(self, crop_bgr: np.ndarray) -> str:
        pil_img = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        pixel_values = self.trocr_processor(images=pil_img, return_tensors="pt").pixel_values
        if self.use_gpu:
            pixel_values = pixel_values.to("cuda")
        generated_ids = self.trocr_model.generate(pixel_values, max_new_tokens=64)
        return self.trocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()