#!/usr/bin/env python3
"""MCP server for OpenBrain - exposes thought capture and search tools to AI clients."""

import sys
import asyncio
from pathlib import Path
from datetime import datetime
import yaml

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

# NOTE: brain_db and brain_embeddings are imported lazily inside get_db()/get_embedder()
# to avoid slow import-time side effects (sentence_transformers takes ~5s to import).
# This lets the MCP stdio handshake complete instantly.


def load_config():
    """Load configuration from config.yaml."""
    config_path = Path(__file__).parent / "config.yaml"
    if not config_path.exists():
        print("Error: config.yaml not found", file=sys.stderr)
        sys.exit(1)

    with open(config_path) as f:
        return yaml.safe_load(f)


# Load config (lightweight, no heavy imports)
config = load_config()

# Lazy-initialized globals — heavy model loading is deferred to first tool call
# so the MCP stdio transport can start immediately and not timeout.
db_path = Path(__file__).parent / config['database']['path']
db = None
embedder = None


def get_db():
    """Lazy-initialize database connection."""
    global db
    if db is None:
        from brain_db import BrainDatabase
        db = BrainDatabase(str(db_path))
        db.init_database()
    return db


def get_embedder():
    """Lazy-initialize embedding model (takes ~3-5s, must not block MCP startup)."""
    global embedder
    if embedder is None:
        from brain_embeddings import EmbeddingGenerator
        print("Loading embedding model...", file=sys.stderr)
        embedder = EmbeddingGenerator(
            model_name=config['embeddings']['model'],
            device=config['embeddings']['device']
        )
        embedder.model  # Trigger actual weight loading
        print("Model loaded successfully!", file=sys.stderr)
    return embedder

# Create MCP server
server = Server(config['mcp']['server_name'])


@server.list_tools()
async def list_tools() -> list[Tool]:
    """List available MCP tools."""
    return [
        Tool(
            name="search_brain",
            description="Semantic search across captured thoughts using natural language queries",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language search query"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of results (default: 10)",
                        "default": 10
                    },
                    "threshold": {
                        "type": "number",
                        "description": "Minimum similarity threshold 0-1, overrides config default (default: 0.3)",
                        "default": 0.3
                    }
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="list_recent_thoughts",
            description="Browse recent thoughts in reverse chronological order",
            inputSchema={
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": "Number of thoughts to retrieve (default: 20)",
                        "default": 20
                    },
                    "offset": {
                        "type": "integer",
                        "description": "Number of thoughts to skip (default: 0)",
                        "default": 0
                    }
                }
            }
        ),
        Tool(
            name="add_thought",
            description="Capture a new thought directly from Claude",
            inputSchema={
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "The thought content to capture"
                    },
                    "tags": {
                        "type": "string",
                        "description": "Optional comma-separated tags"
                    }
                },
                "required": ["content"]
            }
        ),
        Tool(
            name="brain_stats",
            description="Get statistics about the thought database",
            inputSchema={
                "type": "object",
                "properties": {}
            }
        )
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    """Handle tool calls from MCP clients."""
    try:
        if name == "search_brain":
            return await search_brain(arguments)
        elif name == "list_recent_thoughts":
            return await list_recent_thoughts(arguments)
        elif name == "add_thought":
            return await add_thought(arguments)
        elif name == "brain_stats":
            return await brain_stats(arguments)
        else:
            return [TextContent(type="text", text=f"Unknown tool: {name}")]
    except Exception as e:
        error_msg = f"Error executing {name}: {str(e)}"
        print(error_msg, file=sys.stderr)
        return [TextContent(type="text", text=error_msg)]


async def search_brain(arguments: dict) -> list[TextContent]:
    """Search for thoughts semantically."""
    query = arguments.get("query")
    limit = arguments.get("limit", config['search']['default_limit'])

    if not query:
        return [TextContent(type="text", text="Error: query is required")]

    # Generate query embedding
    query_embedding = get_embedder().generate_embedding(query)

    # Search database
    threshold = arguments.get("threshold", config['search']['similarity_threshold'])
    results = get_db().semantic_search(query_embedding, limit=limit, threshold=threshold)

    if not results:
        return [TextContent(
            type="text",
            text=f"No thoughts found matching '{query}' (threshold: {threshold})"
        )]

    # Format results
    output = f"Found {len(results)} matching thoughts:\n\n"
    for i, result in enumerate(results, 1):
        ts = datetime.fromisoformat(result['timestamp'])
        date_str = ts.strftime('%Y-%m-%d %H:%M')
        similarity_pct = result['similarity'] * 100

        output += f"{i}. [{result['id']}] {similarity_pct:.1f}% similarity - {date_str}\n"
        output += f"   {result['content']}\n"
        if result['tags']:
            output += f"   Tags: {result['tags']}\n"
        output += "\n"

    return [TextContent(type="text", text=output)]


async def list_recent_thoughts(arguments: dict) -> list[TextContent]:
    """List recent thoughts."""
    limit = arguments.get("limit", 20)
    offset = arguments.get("offset", 0)

    thoughts = get_db().list_recent(limit=limit, offset=offset)

    if not thoughts:
        return [TextContent(
            type="text",
            text="No thoughts found. Add some with the add_thought tool!"
        )]

    # Format results
    output = f"Recent thoughts ({len(thoughts)}):\n\n"
    for i, thought in enumerate(thoughts, 1 + offset):
        ts = datetime.fromisoformat(thought['timestamp'])
        date_str = ts.strftime('%Y-%m-%d %H:%M')

        output += f"{i}. [{thought['id']}] {date_str}\n"
        output += f"   {thought['content']}\n"
        if thought['tags']:
            output += f"   Tags: {thought['tags']}\n"
        output += "\n"

    return [TextContent(type="text", text=output)]


async def add_thought(arguments: dict) -> list[TextContent]:
    """Add a new thought."""
    content = arguments.get("content")
    tags = arguments.get("tags")

    if not content:
        return [TextContent(type="text", text="Error: content is required")]

    # Generate embedding
    embedding = get_embedder().generate_embedding(content)

    # Store in database
    thought_id = get_db().insert_thought(content, embedding, tags=tags)

    output = f"✓ Thought captured successfully! (ID: {thought_id})\n"
    output += f"Content: {content}\n"
    if tags:
        output += f"Tags: {tags}\n"

    return [TextContent(type="text", text=output)]


async def brain_stats(arguments: dict) -> list[TextContent]:
    """Get brain statistics."""
    stats = get_db().get_stats()

    output = "OpenBrain Statistics:\n\n"
    output += f"Total thoughts: {stats['total_thoughts']}\n"

    if stats['total_thoughts'] > 0:
        oldest = datetime.fromisoformat(stats['oldest_thought'])
        newest = datetime.fromisoformat(stats['newest_thought'])

        output += f"Oldest thought: {oldest.strftime('%Y-%m-%d %H:%M')}\n"
        output += f"Newest thought: {newest.strftime('%Y-%m-%d %H:%M')}\n"
        output += f"Unique tags: {stats['unique_tags']}\n"

        days = (newest - oldest).days
        if days > 0:
            output += f"Date range: {days} days\n"
            avg_per_day = stats['total_thoughts'] / days
            output += f"Average per day: {avg_per_day:.1f}\n"

    return [TextContent(type="text", text=output)]


async def main():
    """Run the MCP server.

    Starts the stdio transport immediately — heavy model loading is deferred
    to the first tool call so Claude Code doesn't timeout during handshake.
    """
    print("Starting OpenBrain MCP server...", file=sys.stderr)
    print(f"Database: {db_path}", file=sys.stderr)
    print(f"Model: {config['embeddings']['model']} (will load on first use)", file=sys.stderr)

    async with stdio_server() as (read_stream, write_stream):
        print("MCP server ready!", file=sys.stderr)
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
