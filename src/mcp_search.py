"""The tool loop's searches, made through Citera's own MCP server instead of a direct function call.

With TOOL_LOOP_VIA_MCP on, run_tool_loop (src/tools.py) doesn't call the retriever itself. It starts
`python -m src.mcp_server` as a child process, takes the search tool's definition from the server's tool
list, and sends every search over stdio. The agent then uses the same server that Claude Desktop or an
IDE would, so a change to the tool (its input screen, its limits) reaches every client at once.

Choices worth knowing:

- One session per process. Starting the server loads the embedding model and the index, which takes
  seconds, so it starts on the first search and is reused, not started for every question.
- top_k is set by this client and hidden from the model, so a search costs what the measured direct
  path costs. The model only chooses the query.
- The child process gets no model or caller keys, since it never calls a model.
- A tool error (an empty query, the input screen) goes back to the model as the tool result, like any
  other result it can act on. A broken connection raises McpSearchError instead of quietly falling back
  to direct search, which would hide a broken setup.

The client is async and the tool loop is not, so the session lives on its own event loop in a daemon
thread and each search is handed to that loop. mcp is in requirements-dev.txt and not in the production
image, so nothing here is imported unless the flag is on.
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import os
import sys
import threading
from collections.abc import Callable, Coroutine, Mapping
from typing import Any

from src.config import PROJECT_ROOT, RETRIEVAL_FINAL_K

logger = logging.getLogger(__name__)

SEARCH_TOOL = "search_docs"

# arguments this client sets and the model never sees
PINNED_ARGS: dict[str, Any] = {"top_k": RETRIEVAL_FINAL_K}

# the server never calls a model or checks a caller, so it gets none of these
WITHHELD_ENV: tuple[str, ...] = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "LANGCHAIN_API_KEY",
    "LANGSMITH_API_KEY",
    "API_KEYS",
    "APP_PASSWORD",
)

# the first search loads the embedding model and the index in the child, so it gets more time
STARTUP_TIMEOUT_SECONDS = 120.0
SEARCH_TIMEOUT_SECONDS = 120.0


class McpSearchError(RuntimeError):
    """The MCP server couldn't be reached or stopped answering. Not raised for a tool error."""


def server_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment for the server process: the caller's, with the keys in WITHHELD_ENV blanked.

    Blanked, not removed. The server loads .env at startup, and load_dotenv only fills in variables that
    are missing, so a removed key would come straight back from the file. DOTENV_OVERRIDE is forced off for
    the same reason.
    """
    env = dict(os.environ if environ is None else environ)
    for name in WITHHELD_ENV:
        env[name] = ""
    env["DOTENV_OVERRIDE"] = "false"
    return env


def stdio_server() -> Any:
    """How to start the server: this interpreter, from the project root, over stdio."""
    from mcp.client.stdio import StdioServerParameters

    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.mcp_server"],
        cwd=str(PROJECT_ROOT),
        env=server_env(),
    )


def tool_spec(tool: Any) -> dict[str, Any]:
    """The server's definition of a tool, in the shape bind_tools takes, with the pinned arguments taken out."""
    schema = dict(tool.input_schema or {})
    schema["properties"] = {
        k: v for k, v in (schema.get("properties") or {}).items() if k not in PINNED_ARGS
    }
    schema["required"] = [r for r in schema.get("required") or [] if r not in PINNED_ARGS]
    return {"name": tool.name, "description": tool.description or "", "input_schema": schema}


def passages_to_chunks(passages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The server's passages, renamed to the keys the rest of Citera uses for a chunk."""
    return [
        {
            "id": p.get("id") or f"{p.get('document')}#{p.get('page')}#{p.get('rank')}",
            "source_document": p.get("document", "unknown"),
            "page_number": p.get("page", "?"),
            "text": p.get("text", ""),
            "rrf_score": p.get("score", 0.0),
        }
        for p in passages
    ]


def _error_text(result: Any) -> str:
    parts = [getattr(c, "text", "") for c in result.content or []]
    return " ".join(p for p in parts if p) or "the search failed"


class McpSearch:
    """One MCP session, used from synchronous code.

    `server` is anything mcp.client.Client accepts. None means the real server over stdio; tests pass the
    in-process server object.
    """

    def __init__(self, server: Any = None) -> None:
        self._server = server
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stop: asyncio.Event | None = None
        self._ready = threading.Event()
        self._client: Any = None
        self._startup_error: BaseException | None = None
        self.tool_spec: dict[str, Any] = {}
        self.broken = False

    def start(self) -> McpSearch:
        self._thread = threading.Thread(target=self._run, name="mcp-search", daemon=True)
        self._thread.start()
        if not self._ready.wait(STARTUP_TIMEOUT_SECONDS):
            self.close()
            raise McpSearchError(f"the MCP server did not start within {STARTUP_TIMEOUT_SECONDS:.0f} s")
        if self._startup_error is not None:
            self.close()
            raise McpSearchError(f"could not start the MCP server: {self._startup_error}") from self._startup_error

        tools = self._call(lambda c: c.list_tools()).tools
        tool = next((t for t in tools if t.name == SEARCH_TOOL), None)
        if tool is None:
            self.close()
            raise McpSearchError(f"the MCP server has no {SEARCH_TOOL} tool")
        self.tool_spec = tool_spec(tool)
        return self

    def _run(self) -> None:
        asyncio.run(self._hold_session())

    async def _hold_session(self) -> None:
        # the session is opened and closed inside this one task, which the mcp client requires
        from mcp.client import Client

        self._loop = asyncio.get_running_loop()
        self._stop = asyncio.Event()
        try:
            async with Client(self._server if self._server is not None else stdio_server()) as client:
                self._client = client
                self._ready.set()
                await self._stop.wait()
        except BaseException as exc:  # noqa: BLE001 - handed to the thread that called start()
            self._startup_error = exc
            self.broken = True
            logger.warning("MCP session ended: %s", exc)
        finally:
            self._client = None
            self._ready.set()

    def _call(self, request: Callable[[Any], Coroutine[Any, Any, Any]]) -> Any:
        """Run request(client) on the session's loop and wait for it."""
        client, loop = self._client, self._loop
        if loop is None or client is None:
            self.broken = True
            raise McpSearchError("the MCP session is not open")
        future = asyncio.run_coroutine_threadsafe(request(client), loop)
        try:
            return future.result(SEARCH_TIMEOUT_SECONDS)
        except Exception as exc:
            future.cancel()
            self.broken = True
            raise McpSearchError(f"the MCP call failed: {exc}") from exc

    def search(self, query: str) -> tuple[list[dict[str, Any]], str | None]:
        """Search through the server. Returns (chunks, None), or ([], message) when the tool refused the query."""
        result = self._call(lambda c: c.call_tool(SEARCH_TOOL, {"query": query, **PINNED_ARGS}))
        if result.is_error:
            return [], _error_text(result)
        passages = (result.structured_content or {}).get("result") or []
        return passages_to_chunks(passages), None

    def close(self) -> None:
        if self._loop is not None and self._stop is not None and not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(self._stop.set)
            except RuntimeError:
                pass  # the loop already stopped
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=10)


_shared: McpSearch | None = None
_shared_lock = threading.Lock()


def shared_search() -> McpSearch:
    """The process's session, started on first use and started again if it broke."""
    global _shared
    with _shared_lock:
        if _shared is not None and _shared.broken:
            _shared.close()
            _shared = None
        if _shared is None:
            _shared = McpSearch().start()
            atexit.register(_shared.close)
        return _shared
