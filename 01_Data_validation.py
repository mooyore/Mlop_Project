import os
import json
import mlflow
import pandas as pd
from PIL import Image

def load_image_dataset(base_path="data/garbage_classification"):
    """โหลดข้อมูลภาพทั้งหมดเป็น DataFrame"""
    data = []
    for class_name in sorted(os.listdir(base_path)):
        class_dir = os.path.join(base_path, class_name)
        if not os.path.isdir(class_dir):
            continue
        for file_name in os.listdir(class_dir):
            file_path = os.path.join(class_dir, file_name)
            if file_path.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                data.append({"class": class_name, "image_path": file_path})
    df = pd.DataFrame(data)
    return df

def analyze_image_quality(df, column="image_path"):
    """ตรวจสอบขนาดและคุณภาพของภาพ"""
    image_sizes = []
    corrupted = []
    for path in df[column]:
        try:
            with Image.open(path) as img:
                image_sizes.append(img.size)
        except Exception:
            corrupted.append(path)
    df["width"] = [w for w, h in image_sizes] + [None] * len(corrupted)
    df["height"] = [h for w, h in image_sizes] + [None] * len(corrupted)
    return corrupted, df["width"].mean(), df["height"].mean()

def save_schema(schema_info, filename="garbage_schema.json"):
    """บันทึก JSON schema และ log artifact ไปที่ MLflow"""
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(schema_info, f, indent=4, ensure_ascii=False)
    mlflow.log_artifact(filename)
    return filename

def validate_garbage_dataset():
    """ฟังก์ชันหลักสำหรับตรวจสอบ dataset รูปภาพขยะ"""
    mlflow.set_experiment("Garbage Classification - Data Validation")

    with mlflow.start_run():
        mlflow.set_tag("ml.step", "data_validation")

        # โหลด dataset
        df = load_image_dataset()
        mlflow.log_metric("num_total_images", len(df))

        # ตรวจ missing values
        missing = df.isnull().sum().to_dict()
        mlflow.log_params({f"missing_{k}": int(v) for k, v in missing.items()})

        # ตรวจจำนวนคลาสและสัดส่วน
        num_classes = df["class"].nunique()
        class_counts = df["class"].value_counts().to_dict()
        mlflow.log_metric("num_classes", num_classes)

        # ตรวจขนาดภาพและไฟล์เสีย
        corrupted, mean_w, mean_h = analyze_image_quality(df)
        mlflow.log_metric("num_corrupted_images", len(corrupted))
        mlflow.log_metric("mean_width", float(mean_w))
        mlflow.log_metric("mean_height", float(mean_h))

        # สร้าง schema summary
        schema_info = {
            "num_total_images": len(df),
            "num_classes": num_classes,
            "class_distribution": class_counts,
            "missing_values": missing,
            "num_corrupted_images": len(corrupted),
            "avg_image_width": float(mean_w),
            "avg_image_height": float(mean_h)
        }
        schema_path = save_schema(schema_info)

        # สรุปผล
        print(f"Validation finished")
        print(f"Total images: {len(df)}, Classes: {num_classes}")
        print(f"Mean size: {mean_w:.1f} x {mean_h:.1f}")
        print(f"Schema saved to: {schema_path}")

if __name__ == "__main__":
    validate_garbage_dataset()
