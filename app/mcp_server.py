"""MCP bridge for exposing this RAG service to desktop and agent clients over stdio."""

import os

import httpx
from mcp.server.fastmcp import FastMCP

API_URL = os.getenv("RAG_API_URL", "http://localhost:8000").rstrip("/")
mcp = FastMCP("Multimodal Knowledge Base")


async def _request(method: str, path: str, **kwargs):
    async with httpx.AsyncClient(timeout=45) as client:
        response = await client.request(method, f"{API_URL}{path}", **kwargs)
        response.raise_for_status()
        return response.json()


@mcp.tool()
async def search_knowledge_base(query: str, top_k: int = 5, modality: str | None = None) -> dict:
    """Search text, tables, and images in the indexed knowledge base, returning grounded chunks."""
    body = {"query": query, "top_k": top_k}
    if modality:
        body["modalities"] = [modality]
    return await _request("POST", "/v1/search", json=body)


@mcp.tool()
async def ask_knowledge_base(question: str, top_k: int = 5) -> dict:
    """Answer a question from the knowledge base and return its source citations."""
    return await _request(
        "POST", "/v1/chat", json={"query": question, "top_k": top_k, "stream": False}
    )


@mcp.tool()
async def list_documents() -> list[dict]:
    """List all documents currently indexed by the RAG service."""
    return await _request("GET", "/v1/documents")


@mcp.tool()
async def service_health() -> dict:
    """Check whether the linked RAG API is available and return index counts."""
    return await _request("GET", "/health")


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
