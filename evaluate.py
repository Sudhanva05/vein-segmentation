import os
import torch
import cv2
import numpy as np
from tqdm import tqdm
from torchvision import transforms
from PIL import Image
from model import UNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CKPT_PATHS = [
    
    "ckpt_high_perf_bs8_s42.pth"
]

VAL_IMG_DIR = "dataset/val/images"
VAL_MASK_DIR = "dataset/val/masks"

INFER_SIZE = (512, 512)
THRESH = 0.5   # fixed threshold for fair evaluation


# -------------------------
# Load models (ensemble)
# -------------------------
def load_models():
    models = []
    for ckpt in CKPT_PATHS:
        model = UNet().to(DEVICE)
        state = torch.load(ckpt, map_location=DEVICE)
        model.load_state_dict(state)
        model.eval()
        models.append(model)
        print(f"Loaded {ckpt}")
    return models


# -------------------------
# Preprocessing
# -------------------------
transform = transforms.Compose([
    transforms.Resize(INFER_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


@torch.no_grad()
def predict(models, img_tensor):
    logits_sum = 0
    for model in models:
        logits, _ = model(img_tensor)
        logits_sum += logits
    logits_avg = logits_sum / len(models)
    probs = torch.sigmoid(logits_avg)
    return probs


# -------------------------
# Metric computation
# -------------------------
def compute_metrics(pred, gt):
    pred = pred.astype(np.uint8)
    gt = gt.astype(np.uint8)

    TP = np.logical_and(pred == 1, gt == 1).sum()
    FP = np.logical_and(pred == 1, gt == 0).sum()
    FN = np.logical_and(pred == 0, gt == 1).sum()
    TN = np.logical_and(pred == 0, gt == 0).sum()

    dice = (2 * TP) / (2 * TP + FP + FN + 1e-8)
    iou = TP / (TP + FP + FN + 1e-8)
    precision = TP / (TP + FP + 1e-8)
    recall = TP / (TP + FN + 1e-8)
    acc = (TP + TN) / (TP + TN + FP + FN + 1e-8)

    return dice, iou, precision, recall, acc


# -------------------------
# Main Evaluation Loop
# -------------------------
def main():
    models = load_models()

    all_dice = []
    all_iou = []
    all_prec = []
    all_rec = []
    all_acc = []

    for fname in tqdm(os.listdir(VAL_IMG_DIR)):
        if not fname.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        img_path = os.path.join(VAL_IMG_DIR, fname)
        mask_path = os.path.join(VAL_MASK_DIR, fname)

        if not os.path.exists(mask_path):
            continue

        # Load image
        img = Image.open(img_path).convert("RGB")
        img_tensor = transform(img).unsqueeze(0).to(DEVICE)

        # Predict
        probs = predict(models, img_tensor)
        pred_small = probs[0, 0].cpu().numpy()

        # Resize back to original mask size
        gt_mask = np.array(Image.open(mask_path))
        if gt_mask.ndim == 3:
            gt_mask = gt_mask[..., 0]

        pred_resized = cv2.resize(pred_small, (gt_mask.shape[1], gt_mask.shape[0]))
        pred_bin = (pred_resized > THRESH).astype(np.uint8)
        gt_bin = (gt_mask > 127).astype(np.uint8)

        dice, iou, prec, rec, acc = compute_metrics(pred_bin, gt_bin)

        all_dice.append(dice)
        all_iou.append(iou)
        all_prec.append(prec)
        all_rec.append(rec)
        all_acc.append(acc)

    print("\n===== FINAL RESULTS =====")
    print(f"Dice:      {np.mean(all_dice):.4f}")
    print(f"IoU:       {np.mean(all_iou):.4f}")
    print(f"Precision: {np.mean(all_prec):.4f}")
    print(f"Recall:    {np.mean(all_rec):.4f}")
    print(f"Accuracy:  {np.mean(all_acc):.4f}")


if __name__ == "__main__":
    main()
