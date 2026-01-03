# AI Roadmap Labs

Небольшие практические лабораторные по AI/LLM: окружение, PyTorch, embeddings, RAG и т.д.

## Требования
- Windows + Python
- VS Code с расширениями: Python, Jupyter

## Установка и активация окружения (venv)
Создать venv (один раз):
```powershell
python -m venv .venv


.\.venv\Scripts\Activate.ps1


python -m pip install -U pip
python -m pip install -r requirements.txt


python -m pip install ipykernel jupyter numpy matplotlib torch torchvision torchaudio
python -m pip freeze > requirements.txt

## Запуск

python .\src\hello_torch.py
