import shutil
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .schemas import ChatRequest, Document, HealthResponse, SearchRequest, SearchResponse
from .service import RAGService


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rag = RAGService()
    yield


app = FastAPI(title="Multimodal RAG API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def rag(request: Request) -> RAGService:
    return request.app.state.rag


@app.get("/health", response_model=HealthResponse)
async def health(request: Request):
    index = rag(request).index
    return HealthResponse(status="ok", documents=len(index.documents), chunks=len(index.chunks))


@app.get("/v1/documents", response_model=list[Document])
async def list_documents(request: Request):
    return [Document.model_validate(value) for value in rag(request).index.documents.values()]


@app.post("/v1/documents", response_model=list[Document], status_code=201)
async def upload_documents(request: Request, files: list[UploadFile] = File(...)):
    service, uploaded = rag(request), []
    for file in files:
        name = Path(file.filename or "upload").name
        destination = service.upload_dir / name
        with destination.open("wb") as handle:
            shutil.copyfileobj(file.file, handle)
        try:
            uploaded.append(
                service.ingest_path(
                    destination, name, file.content_type or "application/octet-stream"
                )
            )
        except ValueError as exc:
            destination.unlink(missing_ok=True)
            raise HTTPException(status_code=415, detail=str(exc)) from exc
    return uploaded


@app.post("/v1/search", response_model=SearchResponse)
async def search(request: Request, body: SearchRequest):
    return rag(request).search(body)


@app.post("/v1/chat/stream")
async def chat_stream(request: Request, body: ChatRequest):
    result = rag(request).search(body)
    return StreamingResponse(
        rag(request).stream_answer(body.query, result.results),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/v1/chat")
async def chat(request: Request, body: ChatRequest):
    result = rag(request).search(body)
    return {
        "answer": await rag(request).answer(body.query, result.results),
        "sources": result.results,
        "latency_ms": result.latency_ms,
    }


def run() -> None:
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)
