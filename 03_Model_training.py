import os
import json
import pickle
import mlflow
import mlflow.pytorch
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
from PIL import Image

# -----------------------------
# Dataset class for images
# -----------------------------
class ImageDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform or transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        label = row["label_encoded"]
        if self.transform:
            image = self.transform(image)
        return {"image": image, "label": torch.tensor(label, dtype=torch.long)}

# -----------------------------
# Load Garbage dataset
# -----------------------------
def load_garbage_dataset(base_path="data/garbage_classification"):
    data = []
    for class_name in sorted(os.listdir(base_path)):
        class_dir = os.path.join(base_path, class_name)
        if not os.path.isdir(class_dir):
            continue
        for file_name in os.listdir(class_dir):
            file_path = os.path.join(class_dir, file_name)
            if file_path.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                data.append({"class_name": class_name, "image_path": file_path})
    df = pd.DataFrame(data)
    return df

# -----------------------------
# Preprocess and split
# -----------------------------
def preprocess_garbage_data(base_path="data/garbage_classification", test_size=0.2, random_state=42, subset_size=None):
    df = load_garbage_dataset(base_path)
    if subset_size is not None and len(df) > subset_size:
        df = df.sample(n=subset_size, random_state=random_state)
    le = LabelEncoder()
    df["label_encoded"] = le.fit_transform(df["class_name"])
    df_train, df_test = train_test_split(df, test_size=test_size, stratify=df["label_encoded"], random_state=random_state)
    return df_train, df_test, le

# -----------------------------
# Training function (updated)
# -----------------------------
def train_garbage_cnn(epochs=5, batch_size=16, learning_rate=1e-3):
    mlflow.set_experiment("Garbage Classification - CPU Training")

    df_train, df_test, le = preprocess_garbage_data(subset_size=15150)

    # Save LabelEncoder
    os.makedirs("data", exist_ok=True)
    encoder_path = "data/label_encoder.pkl"
    with open(encoder_path, "wb") as f:
        pickle.dump(le, f)

    # Transforms
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Datasets and loaders
    train_dataset = ImageDataset(df_train, transform=transform)
    test_dataset  = ImageDataset(df_test, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size)

    # Model
    num_classes = df_train["label_encoded"].nunique()
    model = models.resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    # -----------------------------
    # MLflow logging
    # -----------------------------
    with mlflow.start_run():
        mlflow.set_tag("ml.step", "training")
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("batch_size", batch_size)
        mlflow.log_param("learning_rate", learning_rate)
        mlflow.log_param("num_classes", num_classes)
        mlflow.log_artifact(encoder_path)

        for epoch in range(epochs):
            model.train()
            total_loss = 0
            y_true_train, y_pred_train = [], []

            for batch in train_loader:
                images = batch["image"].to(device)
                labels = batch["label"].to(device)

                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

                preds = torch.argmax(outputs, dim=1)
                y_true_train.extend(labels.cpu().numpy())
                y_pred_train.extend(preds.cpu().numpy())

            # Compute metrics
            train_acc = accuracy_score(y_true_train, y_pred_train)
            train_f1 = f1_score(y_true_train, y_pred_train, average="weighted")

            # Log metrics
            mlflow.log_metric("train_loss", total_loss / len(train_loader), step=epoch)
            mlflow.log_metric("train_accuracy", train_acc, step=epoch)
            mlflow.log_metric("train_f1_score", train_f1, step=epoch)

            print(f"Epoch {epoch+1}/{epochs}: loss={total_loss/len(train_loader):.4f}, acc={train_acc:.4f}, f1={train_f1:.4f}")

        # -----------------------------
        # Evaluate on test set
        # -----------------------------
        model.eval()
        y_true_test, y_pred_test = [], []
        with torch.no_grad():
            for batch in test_loader:
                images = batch["image"].to(device)
                labels = batch["label"].to(device)
                outputs = model(images)
                preds = torch.argmax(outputs, dim=1)
                y_true_test.extend(labels.cpu().numpy())
                y_pred_test.extend(preds.cpu().numpy())

        test_acc = accuracy_score(y_true_test, y_pred_test)
        test_f1 = f1_score(y_true_test, y_pred_test, average="weighted")
        print(f"Test Accuracy: {test_acc:.4f}, F1-score: {test_f1:.4f}")

        # Log final test metrics
        mlflow.log_metric("test_accuracy", test_acc)
        mlflow.log_metric("test_f1_score", test_f1)

        # Save model
        os.makedirs("models", exist_ok=True)
        model_path = os.path.join("models", "garbage_cnn.pth")
        torch.save(model.state_dict(), model_path)
        mlflow.pytorch.log_model(model, "model")

        # Save schema JSON
        os.makedirs("processed_data", exist_ok=True)
        schema = {
            "num_train_images": len(df_train),
            "num_test_images": len(df_test),
            "num_classes": num_classes,
            "class_distribution": df_train["class_name"].value_counts().to_dict(),
            "batch_size": batch_size,
            "image_size": [128, 128]
        }
        schema_path = "processed_data/data_schema.json"
        with open(schema_path, "w", encoding="utf-8") as f:
            json.dump(schema, f, indent=4)
        mlflow.log_artifact(schema_path)

        # -----------------------------
        # Register model if meets threshold
        # -----------------------------
        ACCURACY_THRESHOLD = 0.85
        if test_acc >= ACCURACY_THRESHOLD:
            print(f"Test accuracy {test_acc:.4f} ≥ {ACCURACY_THRESHOLD}, registering model...")
            model_uri = f"runs:/{mlflow.active_run().info.run_id}/model"
            registered_model = mlflow.register_model(model_uri, "Garbage_Classifier")
            print(f"Registered model: {registered_model.name}, version {registered_model.version}")
        else:
            print(f"Test accuracy {test_acc:.4f} < {ACCURACY_THRESHOLD}, not registering.")

if __name__ == "__main__":
    train_garbage_cnn(epochs=10, batch_size=32, learning_rate=1e-4) 
