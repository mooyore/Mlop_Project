import os
import json
import pickle
import mlflow
import pandas as pd
from PIL import Image
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

def load_garbage_dataset(base_path="data/garbage_classification"):
    """โหลดภาพทั้งหมดเป็น DataFrame"""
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

def analyze_image_quality(df, column="image_path"):
    """ตรวจสอบภาพเสีย และขนาดเฉลี่ย"""
    widths, heights, corrupted = [], [], []
    for path in df[column]:
        try:
            with Image.open(path) as img:
                w, h = img.size
                widths.append(w)
                heights.append(h)
        except Exception:
            corrupted.append(path)
    mean_w = sum(widths) / len(widths) if widths else 0
    mean_h = sum(heights) / len(heights) if heights else 0
    return len(corrupted), mean_w, mean_h  # คืนค่าแค่จำนวน corrupted

def preprocess_garbage_data(base_path="data/garbage_classification", test_size=0.2, random_state=42, subset_size=None):
    """Preprocess Garbage Classification dataset"""
    mlflow.set_experiment("Garbage Classification - Data Preprocessing")

    

    with mlflow.start_run():
        mlflow.set_tag("ml.step", "data_preprocessing")

        # --- โหลด dataset ---
        df = load_garbage_dataset(base_path)

        # ถ้ามีการกำหนด subset_size จะสุ่มแค่บางส่วนของ dataset
        if subset_size is not None and len(df) > subset_size:
            df = df.sample(n=subset_size, random_state=random_state)

        mlflow.log_metric("num_total_images", len(df))

        # --- แบ่ง train/test ---
        df_train, df_test = train_test_split(
            df, test_size=test_size, random_state=random_state, stratify=df["class_name"]
        )
        mlflow.log_metric("num_train_images", len(df_train))
        mlflow.log_metric("num_test_images", len(df_test))

        # --- ตรวจ missing values ---
        missing_train = df_train.isnull().sum().to_dict()
        missing_test = df_test.isnull().sum().to_dict()
        mlflow.log_params({f"train_missing_{k}": int(v) for k, v in missing_train.items()})
        mlflow.log_params({f"test_missing_{k}": int(v) for k, v in missing_test.items()})

        # --- Encode labels ---
        le = LabelEncoder()
        df_train["label_encoded"] = le.fit_transform(df_train["class_name"])
        df_test["label_encoded"] = le.transform(df_test["class_name"])

        # --- Save LabelEncoder ---
        encoder_path = "label_encoder.pkl"
        with open(encoder_path, "wb") as f:
            pickle.dump(le, f)
        mlflow.log_artifact(encoder_path)

        # --- ตรวจภาพเสีย และขนาด ---
        num_corrupted_train, mean_w, mean_h = analyze_image_quality(df_train)
        mlflow.log_metric("num_corrupted_train", num_corrupted_train)
        mlflow.log_metric("mean_width", mean_w)
        mlflow.log_metric("mean_height", mean_h)

        # --- Save processed CSV ---
        processed_dir = "processed_data"
        os.makedirs(processed_dir, exist_ok=True)
        train_csv = os.path.join(processed_dir, "train_processed.csv")
        test_csv = os.path.join(processed_dir, "test_processed.csv")

        df_train.to_csv(train_csv, index=False)
        df_test.to_csv(test_csv, index=False)
        mlflow.log_artifacts(processed_dir, artifact_path="processed_data")

        # --- Schema JSON ---
        schema_info = {
            "num_train_images": len(df_train),
            "num_test_images": len(df_test),
            "num_classes": df_train["class_name"].nunique(),
            "class_distribution": df_train["class_name"].value_counts().to_dict(),
            "missing_train": missing_train,
            "missing_test": missing_test,
            "avg_image_width": float(mean_w),
            "avg_image_height": float(mean_h),
            "num_corrupted_train": num_corrupted_train,
        }
        schema_path = os.path.join(processed_dir, "data_schema.json")
        with open(schema_path, "w", encoding="utf-8") as f:
            json.dump(schema_info, f, indent=4, ensure_ascii=False)
        mlflow.log_artifact(schema_path)

        # --- สรุปผล ---
        print("Preprocessing finished")
        print(f"Train: {len(df_train)}, Test: {len(df_test)}, Classes: {df_train['class_name'].nunique()}")
        print(f"Corrupted train images: {num_corrupted_train}")
        print(f"Avg image size: {mean_w:.1f} x {mean_h:.1f}")
        print(f"Processed files saved in: {processed_dir}")

if __name__ == "__main__":
    preprocess_garbage_data()
