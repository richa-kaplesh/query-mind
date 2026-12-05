import logging
import os

from mcp.server.mcpserver import MCPServer

from querymind_client import QueryMindClient, QueryMindError, format_answer

logging.getLogger("httpx").setLevel(logging.WARNING)

client = QueryMindClient(os.environ.get("QUERYMIND_API_URL", "http://localhost:8000"))

server = MCPServer(
    name="querymind",
    instructions=(
        "QueryMind answers questions about one uploaded PDF or CSV file with cited sources. "
        "Call upload_document with a local file path first, then ask_question. "
        "Answers come only from the uploaded file."
    ),
)


@server.tool()
async def upload_document(file_path: str) -> str:
    """Upload a local .pdf or .csv file to QueryMind and wait until it is indexed. Replaces any file uploaded before."""
    try:
        state = await client.upload(file_path)
    except QueryMindError as e:
        return f"Upload failed: {e}"
    if state["status"] == "ready":
        return f"{state['filename']} is ready. You can ask questions about it now."
    if state["status"] == "timeout":
        return f"{state['filename']} is still processing. Check again with document_status."
    return f"{state['filename'] or 'The file'} could not be processed (status: {state['status']})."


@server.tool()
async def ask_question(question: str) -> str:
    """Ask a question about the uploaded document. Returns QueryMind's answer with numbered sources (page, section, snippet)."""
    try:
        return format_answer(await client.ask(question))
    except QueryMindError as e:
        return str(e)


@server.tool()
async def document_status() -> str:
    """Show which document is loaded and whether it is ready for questions."""
    try:
        state = await client.status()
    except QueryMindError as e:
        return str(e)
    if not state["filename"]:
        return "No document uploaded yet."
    return f"{state['filename']}: {state['status']}"


@server.tool()
async def reset_session() -> str:
    """Remove the uploaded document and clear the conversation."""
    try:
        result = await client.reset()
    except QueryMindError as e:
        return str(e)
    return f"Session reset. Removed {result.get('cleared', 0)} document(s)."


if __name__ == "__main__":
    server.run()
