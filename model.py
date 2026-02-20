from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

from model import model

app = FastAPI()

# Allow frontend (GitHub Pages) to access backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class InputText(BaseModel):
    text: str

@app.get("/")
def home():
    return {"message": "API is running"}

@app.post("/predict")
def predict(data: InputText):
    results = model.predict_next_word(data.text, top_k=3)

    return {
        "predictions": [word for word, _ in results]
    }
