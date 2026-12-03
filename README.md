---
title: Emotion AI Korean Chatbot
emoji: 💬
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Emotion AI — Korean Emotion Chatbot

FastAPI + HTML/JavaScript + KLUE-BERT 기반 감정 분석 챗봇.

## 1. 모델 준비

학습한 `best_model` 폴더를 Hugging Face Hub의 **Model repository**에 업로드합니다.
저장소는 공개(Public)로 설정하면 별도 토큰 없이 읽을 수 있습니다.

예시 모델 저장소 ID: `your-username/korean-emotion-bert`

## 2. Hugging Face Space 배포

1. Hugging Face에서 새 Space를 생성합니다.
2. SDK는 **Docker**를 선택합니다.
3. 이 프로젝트 파일들을 Space 저장소에 업로드합니다.
4. Space의 Settings → Variables and secrets → Variables에서 다음 변수를 설정합니다.

`MODEL_REPO_ID=your-username/korean-emotion-bert`

5. Space가 빌드된 뒤 공개 URL로 접속합니다.

비공개 모델 저장소를 쓴다면 Space의 Secrets에 `HF_TOKEN`을 추가해야 합니다.
공개 저장소를 권장하며 토큰을 코드에 직접 입력하지 마세요.

## 3. 로컬 실행

```bash
pip install -r requirements.txt
# best_model 폴더를 프로젝트 루트에 두거나 MODEL_REPO_ID 환경변수를 설정
uvicorn main:app --host 0.0.0.0 --port 8000
```

브라우저에서 `http://localhost:8000` 접속.

## API

- `GET /api/health`: 서버 및 모델 상태
- `POST /api/analyze`: 감정 분석

요청:
```json
{"text":"오늘 친구와 다퉈서 속상해."}
```

응답에는 최상위 감정, 확률, 상위 3개 감정, 규칙 기반 답변이 포함됩니다.

## 중요 사항

- `main.py`의 `LABELS` 순서는 학습 시 사용한 `label_to_id` 순서와 반드시 같아야 합니다.
- 서비스는 감정을 진단하지 않으며, 모델 출력은 추정치입니다.
- 테스트/시연 목적의 기본 템플릿입니다. 공개 서비스 전에는 요청 제한, 모니터링, 개인정보 처리방침, 악용 방지 및 모델 성능 검토를 추가하세요.
