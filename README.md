# Private RAG Assistant

Ask questions about your own documents using a local LLM, with cited answers.
Documents are processed on your own computer.

## Requirements
- Docker Desktop
- [Ollama](https://ollama.com/download)

## Setup
```powershell
ollama pull llama3.2
ollama pull nomic-embed-text
$env:ADMIN_PASSWORD="choose-something-long"
docker compose up --build
```
Open http://localhost:8501, enter the admin password and upload your documents.

## Limitations
- One shared admin password, with no limit on guesses
- A believable false document uploaded by an admin will be trusted
- Small models can miss answers or be sensitive to wording
- Scanned PDFs are not read