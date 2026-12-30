"""Task 1: Grounding DINO boxes -> SAM masks (run on a GPU)."""
import argparse, os
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor,
                          SamModel, SamProcessor)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="experiments/split.csv")
    p.add_argument("--out", default="results/sam")
    p.add_argument("--thresh", type=float, default=0.3)
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dino_id, sam_id = "IDEA-Research/grounding-dino-tiny", "facebook/sam-vit-huge"
    dp = AutoProcessor.from_pretrained(dino_id)
    dino = AutoModelForZeroShotObjectDetection.from_pretrained(dino_id).to(dev).eval()
    sp = SamProcessor.from_pretrained(sam_id)
    sam = SamModel.from_pretrained(sam_id).to(dev).eval()
    os.makedirs(f"{a.out}/overlays", exist_ok=True)
    for path in pd.read_csv(a.split).path:
        img = Image.open(path).convert("RGB")
        mask = np.zeros((img.height, img.width), bool)
        x = dp(images=img, text="egg.", return_tensors="pt").to(dev)
        with torch.no_grad():
            out = dino(**x)
        boxes = dp.post_process_grounded_object_detection(
            out, x.input_ids, target_sizes=[(img.height, img.width)])[0]
        boxes = boxes["boxes"][boxes["scores"] > a.thresh].cpu().tolist()
        if boxes:
            y = sp(img, input_boxes=[boxes], return_tensors="pt").to(dev)
            with torch.no_grad():
                s = sam(**y, multimask_output=False)
            m = sp.image_processor.post_process_masks(
                s.pred_masks.cpu(), y["original_sizes"].cpu(),
                y["reshaped_input_sizes"].cpu())[0]
            mask = m[:, 0].numpy().any(0)
        name = os.path.splitext(os.path.basename(path))[0]
        cv2.imwrite(f"{a.out}/{name}.png", mask.astype(np.uint8) * 255)
        over = cv2.imread(path)
        over[mask] = (0.4 * over[mask] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
        cv2.imwrite(f"{a.out}/overlays/{name}.jpg", over)
        print(name, len(boxes))


if __name__ == "__main__":
    main()
