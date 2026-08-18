import cv2
import torch
import numpy as np

class NetraPreprocessor:
    def __init__(self, target_size=(640, 640), device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.target_w, self.target_h = target_size
        self.device = torch.device(device)

    def process(self, bgr_image: np.ndarray) -> tuple[torch.Tensor, float, tuple[int, int]]:
        """
        Letterbox resize + color convert + GPU tensor transfer.
        Returns: (preprocessed_tensor, scale_ratio, (pad_w, pad_h))
        """
        h, w = bgr_image.shape[:2]
        
        # Calculate scaling ratio (maintain aspect ratio)
        scale = min(self.target_w / w, self.target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        # Resize
        resized = cv2.resize(bgr_image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Letterbox padding
        pad_w = (self.target_w - new_w) // 2
        pad_h = (self.target_h - new_h) // 2
        
        padded = cv2.copyMakeBorder(
            resized, 
            pad_h, self.target_h - new_h - pad_h,
            pad_w, self.target_w - new_w - pad_w,
            cv2.BORDER_CONSTANT, 
            value=(114, 114, 114)
        )
        
        # BGR -> RGB
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        
        # NumPy to GPU Tensor
        tensor = torch.from_numpy(rgb).to(self.device, non_blocking=True)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).float() / 255.0
        
        return tensor, scale, (pad_w, pad_h)
    