import os
import mlflow
import mlflow.pytorch
import torch
import pickle
import pandas as pd
from torchvision import transforms
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score

# -----------------------------
# Config
# -----------------------------
MODEL_NAME = "Garbage_Classifier"
MODEL_STAGE = "Staging"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Dataset สำหรับ test images
# -----------------------------
class GarbageDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.iloc[idx]['image_path']
        label = self.df.iloc[idx]['label_encoded']
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label, img_path

# -----------------------------
# Load model & label encoder
# -----------------------------
print(f"Loading model '{MODEL_NAME}' from stage '{MODEL_STAGE}'...")
model = mlflow.pytorch.load_model(f"models:/{MODEL_NAME}/{MODEL_STAGE}")
model.to(DEVICE)
model.eval()

with open("data/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

# -----------------------------
# Load test CSV
# -----------------------------
df_test = pd.read_csv("processed_data/test_processed.csv")

# -----------------------------
# Transform & DataLoader
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

test_dataset = GarbageDataset(df_test, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# -----------------------------
# Evaluate
# -----------------------------
y_true, y_pred, img_paths = [], [], []

with torch.no_grad():
    for images, labels, paths in test_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)
        outputs = model(images)
        preds = torch.argmax(outputs, dim=1)
        
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())
        img_paths.extend(paths)

accuracy = accuracy_score(y_true, y_pred)
print(f"Test Accuracy: {accuracy*100:.2f}%")

# -----------------------------
# Show sample prediction
# -----------------------------
if len(df_test) > 0:
    sample_img_path = img_paths[0]
    sample_true = y_true[0]
    sample_pred = y_pred[0]
    print("-" * 30)
    print(f"Sample image: {sample_img_path}")
    print(f"True label: {sample_true}")
    print(f"Predicted label: {sample_pred}")
    print("-" * 30)

# -----------------------------
# Save predictions safely
# -----------------------------
pred_labels = []
true_labels = []

for t, p in zip(y_true, y_pred):
    # ตรวจสอบก่อนว่า label อยู่ใน encoder หรือไม่
    if t < len(le.classes_):
        true_labels.append(le.inverse_transform([t])[0])
    else:
        true_labels.append(f"unknown_{t}")
    if p < len(le.classes_):
        pred_labels.append(le.inverse_transform([p])[0])
    else:
        pred_labels.append(f"unknown_{p}")

df_results = pd.DataFrame({
    "image_path": img_paths,
    "true_label": true_labels,
    "predicted_label": pred_labels
})

os.makedirs("processed_data", exist_ok=True)
results_csv = "processed_data/test_predictions.csv"
df_results.to_csv(results_csv, index=False, encoding="utf-8")
print(f"Predictions saved to {results_csv}")
