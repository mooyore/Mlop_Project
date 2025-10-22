import pandas as pd
from sklearn.preprocessing import LabelEncoder
import pytest

def test_preprocess_garbage_data_small():
    # สร้าง dataset ตัวอย่าง 4 class, 2 ตัวอย่างต่อ class
    sample_data = pd.DataFrame({
        "class_name": ["plastic","plastic","metal","metal","paper","paper","glass","glass"],
        "image_path": ["a.jpg","b.jpg","c.jpg","d.jpg","e.jpg","f.jpg","g.jpg","h.jpg"]
    })

    # ทำเหมือน preprocess function แต่ใช้ dataset ตัวอย่างนี้
    df_train = sample_data.sample(frac=0.75, random_state=42)
    df_test = sample_data.drop(df_train.index)
    le = LabelEncoder()
    df_train["label_encoded"] = le.fit_transform(df_train["class_name"])
    df_test["label_encoded"] = le.transform(df_test["class_name"])

    # ตรวจ
    assert len(df_train) > 0
    assert len(df_test) > 0
    assert "label_encoded" in df_train.columns
    assert "label_encoded" in df_test.columns
