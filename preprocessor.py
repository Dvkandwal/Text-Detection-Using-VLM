from typing import Dict, Tuple
import cv2
import numpy as np


class AdaptivePreprocessor:
    def __init__(self, cfg: Dict):
        self.min_width = cfg.get("min_width", 600)
        self.max_width = cfg.get("max_width", 2000)
        self.blur_threshold = cfg.get("blur_threshold", 80.0)
        self.low_contrast_std = cfg.get("low_contrast_std", 40.0)
        self.enable_deskew = cfg.get("enable_deskew", True)

    def process(self, image: np.ndarray) -> Tuple[np.ndarray, Dict[str, bool]]:
        """Returns (processed_image, applied_steps_metadata)."""
        steps = {"resized": False, "clahe": False, "sharpened": False, "deskewed": False}
        img = image.copy()

        # 1. Smart Resizing
        h, w = img.shape[:2]
        if w < self.min_width:
            scale = self.min_width / w
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            steps["resized"] = True
        elif w > self.max_width:
            scale = self.max_width / w
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            steps["resized"] = True

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 2. Contrast Enhancement (CLAHE) only if image has low contrast
        if np.std(gray) < self.low_contrast_std:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l_chan = clahe.apply(l_chan)
            img = cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
            steps["clahe"] = True

        # 3. Mild Sharpening only if image is slightly blurred
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        if blur_score < self.blur_threshold:
            gaussian = cv2.GaussianBlur(img, (0, 0), 2.0)
            img = cv2.addWeighted(img, 1.5, gaussian, -0.5, 0)
            steps["sharpened"] = True

        # 4. Deskewing (small angle correction)
        if self.enable_deskew:
            img, did_deskew = self._deskew(img)
            steps["deskewed"] = did_deskew

        return img, steps

    @staticmethod
    def _deskew(image: np.ndarray) -> Tuple[np.ndarray, bool]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 100, minLineLength=100, maxLineGap=10)
        if lines is None:
            return image, False

        angles = []
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            if -15.0 < angle < 15.0:
                angles.append(angle)

        if not angles:
            return image, False

        median_angle = float(np.median(angles))
        if abs(median_angle) < 0.5:
            return image, False

        h, w = image.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), median_angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return rotated, True