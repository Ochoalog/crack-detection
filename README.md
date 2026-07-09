# Crack Detection

Aplicacao em Python para detectar trincas e fissuras em paredes usando um modelo YOLO de segmentacao.

## Estrutura

- `src/crack_detection_yolo.py`: interface Streamlit para upload e visualizacao.
- `src/api.py`: API FastAPI para integracao com outros sistemas.
- `src/inference.py`: inferencia compartilhada entre interface web e API.

## Instalar dependencias

```bash
pip install -r requirements.txt
```

## Executar Streamlit

```bash
streamlit run src/crack_detection_yolo.py
```

## Executar FastAPI

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

## Testar a API

```bash
curl -X POST "http://127.0.0.1:8000/predict?confidence=0.25" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@dataset/images/test/1694.rf.854805ccd238760272d921299248f09c.jpg"
```