import cv2
import numpy as np
import os

class CNNEdgeDetector:
    def __init__(self, onnx_path: str):
        if not os.path.exists(onnx_path):
            print(f"WARNING: CNN model not found at {onnx_path}. Falling back to Canny.")
            self.net = None
        else:
            self.net = cv2.dnn.readNetFromONNX(onnx_path)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        if self.net is None:
            return self._fallback_canny(image)

        # Grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
        
        # Convert to float32 blob (1, 1, H, W)
        inp = cv2.dnn.blobFromImage(gray, scalefactor=1.0/255.0, size=(gray.shape[1], gray.shape[0]),
                                    mean=(0,), swapRB=False, crop=False)
        self.net.setInput(inp)
        out = self.net.forward()

        # Output is (1, 1, H, W)
        out = out[0, 0]
        # Normalize to 0-1
        out = cv2.normalize(out, None, 0.0, 1.0, cv2.NORM_MINMAX)
        # Binarize
        edges = (out > 0.5).astype(np.float32)
        return edges

    def _fallback_canny(self, image: np.ndarray, sigma: float = 0.33) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
        median = float(np.median(gray))
        low_threshold = int(max(0, (1.0 - sigma) * median))
        high_threshold = int(min(255, (1.0 + sigma) * median))
        edges = cv2.Canny(gray, low_threshold, high_threshold)
        return edges.astype(np.float32) / 255.0

