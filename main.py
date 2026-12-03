import os
import random
import threading
from pathlib import Path
from typing import List, Optional

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

# Hugging Face Model Hub repository, e.g. username/korean-emotion-bert
MODEL_REPO_ID = os.getenv("MODEL_REPO_ID", "").strip()
LOCAL_MODEL_DIR = os.getenv("LOCAL_MODEL_DIR", str(BASE_DIR / "best_model"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Must match the label_to_id mapping used when training the model.
LABELS = [
    "기쁨", "슬픔", "싫어함(상태)", "욕망", "분노",
    "두려움", "미움(상대방)", "사랑", "수치심", "중립"
]

RESPONSES = {
    "기쁨": [
        "좋은 일이 있었나 봐요. 어떤 일이 있었는지 더 들려줄래요?",
        "기쁜 마음이 느껴져요. 오늘 가장 기억에 남는 순간은 무엇인가요?"
    ],
    "슬픔": [
        "마음이 무거웠겠어요. 무슨 일이 있었는지 편하게 이야기해 주세요.",
        "속상한 일이 있었군요. 어떤 점이 가장 마음에 걸리나요?"
    ],
    "싫어함(상태)": [
        "상황이 꽤 불편했나 봐요. 무엇 때문에 그렇게 느꼈나요?",
        "마음에 들지 않는 일이 있었군요. 조금 더 이야기해 줄래요?"
    ],
    "욕망": [
        "꼭 이루고 싶은 일이 있나 봐요. 어떤 목표를 생각하고 있나요?",
        "기대하는 일이 있군요. 무엇을 가장 바라고 있나요?"
    ],
    "분노": [
        "화가 날 만한 일이 있었나 봐요. 어떤 일이 있었는지 들려줄래요?",
        "많이 답답했겠어요. 어떤 부분이 가장 화가 났나요?"
    ],
    "두려움": [
        "걱정되는 일이 있군요. 무엇이 가장 신경 쓰이나요?",
        "불안한 마음이 들 수 있어요. 어떤 상황인지 이야기해 줄래요?"
    ],
    "미움(상대방)": [
        "누군가의 행동 때문에 마음이 상했나 봐요. 어떤 일이 있었나요?",
        "상대방의 어떤 점이 가장 불편하게 느껴졌나요?"
    ],
    "사랑": [
        "소중하게 생각하는 사람이 있나 봐요. 어떤 점이 특별한가요?",
        "아끼는 마음이 느껴져요. 조금 더 이야기해 줄래요?"
    ],
    "수치심": [
        "그 일 때문에 마음이 불편한가 봐요. 어떤 점이 가장 마음에 걸리나요?",
        "스스로에게 아쉬움이 남는 일이 있었나요?"
    ],
    "중립": [
        "그렇군요. 그 내용에 대해 조금 더 이야기해 줄래요?",
        "이해했어요. 조금 더 자세히 알려주세요."
    ],
}

tokenizer = None
model = None
model_error: Optional[str] = None
inference_lock = threading.Lock()

def load_model():
    global tokenizer, model, model_error
    try:
        source = MODEL_REPO_ID if MODEL_REPO_ID else LOCAL_MODEL_DIR
        if not MODEL_REPO_ID and not Path(source).is_dir():
            raise RuntimeError(
                "모델을 찾을 수 없습니다. MODEL_REPO_ID 환경변수에 "
                "Hugging Face 모델 저장소 ID를 설정하거나 best_model 폴더를 "
                "프로젝트 루트에 넣어 주세요."
            )

        tokenizer = AutoTokenizer.from_pretrained(source)
        model = AutoModelForSequenceClassification.from_pretrained(source)

        if model.config.num_labels != len(LABELS):
            raise RuntimeError(
                f"모델 클래스 수({model.config.num_labels})와 "
                f"서비스 라벨 수({len(LABELS)})가 다릅니다."
            )

        # 모델 설정의 라벨명이 실제 프로젝트 순서와 충돌하는지 검사
        config_labels = getattr(model.config, "id2label", {}) or {}
        configured = []
        for i in range(len(LABELS)):
            value = config_labels.get(i, config_labels.get(str(i)))
            if value and not str(value).startswith("LABEL_"):
                configured.append(str(value))
        if configured and configured != LABELS:
            raise RuntimeError(
                "모델 config.json의 id2label 순서가 서비스 LABELS와 다릅니다. "
                f"모델 설정: {configured}, 서비스 설정: {LABELS}"
            )

        model.to(DEVICE)
        model.eval()
        model_error = None
        print(f"Model loaded from {source} on {DEVICE}")
    except Exception as exc:
        model = None
        tokenizer = None
        model_error = str(exc)
        print(f"MODEL LOAD ERROR: {model_error}")

app = FastAPI(
    title="Korean Emotion Chatbot API",
    version="1.0.0",
    description="KLUE-BERT 기반 한국어 감정 분류 및 응답 API"
)

@app.on_event("startup")
def startup_event():
    load_model()

class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)

class EmotionResult(BaseModel):
    emotion: str
    confidence: float

class AnalyzeResponse(BaseModel):
    emotion: str
    confidence: float
    top3: List[EmotionResult]
    reply: str
    disclaimer: str

@app.get("/api/health")
def health():
    return {
        "status": "ok" if model is not None else "model_unavailable",
        "device": str(DEVICE),
        "model_loaded": model is not None,
        "error": model_error
    }

@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze(request: AnalyzeRequest):
    if model is None or tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail=f"모델을 사용할 수 없습니다: {model_error}"
        )

    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="문장을 입력해 주세요.")

    try:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding=True
        )
        inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

        # 모델 동시 추론을 직렬화해 메모리 부담을 줄임
        with inference_lock, torch.inference_mode():
            logits = model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1)[0]

        values, indices = torch.topk(probabilities, k=3)
        top3 = [
            {
                "emotion": LABELS[int(index)],
                "confidence": float(value)
            }
            for value, index in zip(values.cpu(), indices.cpu())
        ]

        emotion = top3[0]["emotion"]
        confidence = top3[0]["confidence"]

        if confidence < 0.40:
            reply = (
                "문장에서 뚜렷한 감정을 확신하기 어려워요. "
                "AI의 분석이 실제 마음과 다를 수 있으니, "
                "어떤 기분인지 직접 이야기해 주셔도 좋아요."
            )
        else:
            reply = random.choice(RESPONSES.get(emotion, RESPONSES["중립"]))

        return AnalyzeResponse(
            emotion=emotion,
            confidence=confidence,
            top3=top3,
            reply=reply,
            disclaimer="감정 분석은 AI의 추정이며 실제 감정을 확정하거나 진단하지 않습니다."
        )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"분석 중 오류가 발생했습니다: {exc}")

@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
