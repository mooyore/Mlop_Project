from fastapi import FastAPI, UploadFile, File, HTTPException
import uvicorn
import mlflow.pytorch
from PIL import Image
from torchvision import transforms
import torch
import pickle
import io
import os

# -----------------------------
# 1. FastAPI app
# -----------------------------
app = FastAPI(title="Garbage Classifier API")

# -----------------------------
# 2. Load Garbage_Classifier (Global Scope)
# -----------------------------
MODEL_NAME = "Garbage_Classifier"
MODEL_STAGE = "Staging"
print(f"[INFO] Loading model '{MODEL_NAME}' from stage '{MODEL_STAGE}'...")

# กำหนดตัวแปรไว้ด้านนอก try-except เพื่อให้สามารถเรียกใช้ได้ทั่วถึง
model = None
le = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {device}")


try:
    # Load Model
    model_uri = f"models:/{MODEL_NAME}/{MODEL_STAGE}"
    model = mlflow.pytorch.load_model(model_uri)
    model.to(device)
    model.eval()
    print("Model loaded successfully from MLflow Registry.")

    # Load LabelEncoder
    label_encoder_path = os.path.join("data", "label_encoder.pkl")
    if not os.path.exists(label_encoder_path):
        raise FileNotFoundError(f"Label encoder not found at: {label_encoder_path}")

    with open(label_encoder_path, "rb") as f:
        le = pickle.load(f)
    print(f"LabelEncoder loaded. Total classes: {len(le.classes_)}")

except Exception as e:
    # หากเกิดข้อผิดพลาดในการโหลดโมเดล/le ให้พิมพ์ข้อความชัดเจนและหยุดการทำงาน
    print(f"--- FATAL ERROR DURING SETUP ---")
    print(f"Error: {e}")
    # ในการรันจริง คุณอาจต้องเลือกที่จะ raise e เพื่อให้ uvicorn ไม่รัน
    # แต่เราจะให้ uvicorn รันและจัดการ error ที่ endpoint แทน
    pass

# -----------------------------
# 3. Transforms
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -----------------------------
# 4. Prediction endpoint
# -----------------------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # ตรวจสอบว่าโมเดลและ LabelEncoder โหลดสำเร็จหรือไม่
    if model is None or le is None:
         raise HTTPException(
            status_code=503, # 503 Service Unavailable
            detail="Model or LabelEncoder failed to load during API startup. Check server logs."
        )

    try:
        # 1. อ่านไฟล์รูป
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # 2. Transform และทำ batch 1
        image = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(image)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, pred_idx = torch.max(probabilities, 1)
            
            # 3. แปลงผลลัพธ์
            # .cpu().numpy() จะได้ NumPy array
            # [0] จะได้ค่า NumPy ที่ต้องการ
            # **ใช้ str() เพื่อแปลง NumPy value เป็น Python string/int อย่างชัดเจน**
            label = le.inverse_transform(pred_idx.cpu().numpy())[0]
            
        return {
            "filename": file.filename,
            "predicted_label": str(label), # แก้ไข: แปลงเป็น Python str
            "confidence": round(float(confidence.item()), 4) # แก้ไข: แปลงเป็น Python float
        }

    except FileNotFoundError:
        # ข้อผิดพลาดจากการประมวลผลไฟล์ (เช่น ไฟล์เสียหาย)
        raise HTTPException(
            status_code=400, # 400 Bad Request
            detail="The file provided could not be processed (e.g., corrupted or invalid format)."
        )
    except Exception as e:
        # ข้อผิดพลาดอื่นๆ ที่ไม่คาดคิด (เช่น ข้อผิดพลาดทางคณิตศาสตร์, ปัญหาหน่วยความจำ)
        print(f"[ERROR] Prediction failed for file {file.filename}: {e}") # Log error to server console
        raise HTTPException(
            status_code=500, # 500 Internal Server Error
            detail=f"An unexpected server error occurred during prediction. (Detail: {type(e).__name__})"
        )

# -----------------------------
# 5. Run server
# -----------------------------
if __name__ == "__main__":
    print("Starting API server on http://127.0.0.1:8000 ...")
    uvicorn.run(app, host="0.0.0.0", port=8000)