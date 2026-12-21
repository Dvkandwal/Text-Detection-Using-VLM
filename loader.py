import json
from pathlib import Path
from typing import List, Optional, Set
import cv2
import numpy as np
from PIL import Image, ImageOps


class BatchLoader:
    def __init__(self, input_dir: str, extensions: List[str], checkpoint_file: str):
        self.input_dir = Path(input_dir)
        self.extensions = {ext.lower() for ext in extensions}
        self.checkpoint_file = Path(checkpoint_file)
        self.processed: Set[str] = self._load_checkpoint()

    def _load_checkpoint(self) -> Set[str]:
        if self.checkpoint_file.exists():
            with open(self.checkpoint_file, "r", encoding="utf-8") as f:
                return set(json.load(f))
        return set()

    def mark_processed(self, filename: str) -> None:
        self.processed.add(filename)
        self.checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.checkpoint_file, "w", encoding="utf-8") as f:
            json.dump(sorted(self.processed), f, indent=2)

    def get_pending_images(self) -> List[Path]:
        if not self.input_dir.exists():
            return []
        all_files = sorted(
            p for p in self.input_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in self.extensions
        )
        return [p for p in all_files if p.name not in self.processed]

    @staticmethod
    def load_image(image_path: Path) -> Optional[np.ndarray]:
        """Safely loads an image, applies EXIF orientation, and returns BGR numpy array."""
        try:
            with Image.open(image_path) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        except Exception:
            return None