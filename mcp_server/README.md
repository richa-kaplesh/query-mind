# QueryMind MCP server

Lets any MCP client (Claude Desktop, Claude Code, Cursor, VS Code) use QueryMind as a tool: upload a PDF or CSV, then ask questions and get answers with numbered sources.

It is a thin client over the QueryMind HTTP API (`/session`, `/upload`, `/documents/status`, `/query/stream`, `/reset`). It does not import backend code, so it has its own small virtual environment: `mcp` 2.x needs newer `pydantic` and `starlette` than the backend's FastAPI version allows.

## Tools

| Tool | What it does |
|---|---|
| `upload_document(file_path)` | Uploads a local `.pdf` or `.csv`, waits until it is indexed |
| `ask_question(question)` | Runs the full QueryMind pipeline (agent, retrieval, reviewer) and returns the answer with sources |
| `document_status()` | Which file is loaded and whether it is ready |
| `reset_session()` | Removes the file and clears the conversation |

The server keeps one QueryMind session per MCP connection. If the session expires (30 minutes idle by default), the next call says so and the file has to be uploaded again.

## Setup

```powershell
cd mcp_server
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`QUERYMIND_API_URL` picks the backend (default `http://localhost:8000`). Use `https://query-mind.onrender.com` for the deployed one.

## Connect to Claude Desktop

Add this to `claude_desktop_config.json` (Settings → Developer → Edit config) and restart Claude Desktop:

```json
{
  "mcpServers": {
    "querymind": {
      "command": "D:\\query-mind\\mcp_server\\.venv\\Scripts\\python.exe",
      "args": ["D:\\query-mind\\mcp_server\\server.py"],
      "env": { "QUERYMIND_API_URL": "http://localhost:8000" }
    }
  }
}
```

## Connect to Claude Code

```powershell
claude mcp add querymind -e QUERYMIND_API_URL=http://localhost:8000 -- D:\query-mind\mcp_server\.venv\Scripts\python.exe D:\query-mind\mcp_server\server.py
```

## Tests

```powershell
.venv\Scripts\python.exe -m pytest tests -v
```

The tests use a fake QueryMind API (`httpx.MockTransport`), so they need no backend and no API keys.
