# Local OpenBrain

A fully local personal knowledge system with semantic search, inspired by [Nate Jones's OpenBrain](https://promptkit.natebjones.com/20260224_uq1_guide_main). Unlike the cloud-based original, this version runs entirely on your machine with no external API costs.

## Features

- **Local-first**: Everything runs on your machine, no cloud dependencies
- **Semantic search**: Find thoughts by meaning, not just keywords
- **MCP integration**: Accessible from Claude Code, Claude Desktop, and other MCP clients
- **Fast**: ~50-100ms to capture a thought, instant search
- **Private**: Your data never leaves your computer
- **Zero cost**: No API fees, completely free to run

## Architecture

- **Storage**: SQLite + sqlite-vec (single-file vector database)
- **Embeddings**: sentence-transformers with all-MiniLM-L6-v2 (384-dim, 22M params)
- **Capture**: CLI command (`brain add "thought"`)
- **Retrieval**: Local MCP server exposing tools to AI clients
- **Language**: Python 3.10+

## Installation

### 1. Install Dependencies

```bash
cd /home/miles/workspace/openbrain

# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**Note**: First run will download ~90MB embedding model from HuggingFace (cached for future use).

### 2. Initialize Database

```bash
# Activate virtual environment first
source venv/bin/activate

# Initialize database
./venv/bin/python3 brain_cli.py init
```

This creates the SQLite database at `data/brain.db`.

### 3. Configure MCP Client

To use OpenBrain from Claude Code, create or edit `~/.config/claude/mcp_settings.json`:

```json
{
  "mcpServers": {
    "openbrain": {
      "command": "/home/miles/workspace/openbrain/venv/bin/python3",
      "args": ["/home/miles/workspace/openbrain/brain_mcp_server.py"],
      "env": {}
    }
  }
}
```

Then restart Claude Code to load the MCP server.

## Usage

### CLI Commands

**Add a thought:**
```bash
./venv/bin/python3 brain_cli.py add "Interesting idea about local AI systems"
./venv/bin/python3 brain_cli.py add "Another thought" --tags ai,programming
```

**List recent thoughts:**
```bash
./venv/bin/python3 brain_cli.py list
./venv/bin/python3 brain_cli.py list --limit 10
```

**Search semantically:**
```bash
./venv/bin/python3 brain_cli.py search "artificial intelligence"
```

**View statistics:**
```bash
./venv/bin/python3 brain_cli.py stats
```

### Optional: Easier CLI Access

**Option 1: Use the wrapper script directly**
```bash
cd /home/miles/workspace/openbrain
./brain add "My thought"
./brain search "query"
```

**Option 2: Create Shell Alias**

Add to your `~/.bashrc` or `~/.zshrc`:

```bash
alias brain='/home/miles/workspace/openbrain/brain'
```

Then you can use from anywhere:
```bash
brain add "My thought"
brain search "query"
```

### MCP Tools (from Claude)

Once the MCP server is configured, you can use these tools in conversation with Claude:

**Search your brain:**
> "What have I thought about AI?"

Claude will use the `search_brain` tool to find relevant thoughts.

**Browse recent thoughts:**
> "Show me my recent thoughts"

**Capture from Claude:**
> "Remember this: [your thought]"

**Get statistics:**
> "How many thoughts do I have in my brain?"

## MCP Tools Reference

| Tool | Description | Parameters |
|------|-------------|------------|
| `search_brain` | Semantic search across thoughts | `query` (string), `limit` (int, default 10) |
| `list_recent_thoughts` | Browse recent thoughts | `limit` (int, default 20), `offset` (int) |
| `add_thought` | Capture a new thought | `content` (string), `tags` (string, optional) |
| `brain_stats` | Get database statistics | None |

## Configuration

Edit `config.yaml` to customize:

```yaml
database:
  path: "data/brain.db"  # Database location

embeddings:
  model: "sentence-transformers/all-MiniLM-L6-v2"  # Embedding model
  device: "cpu"  # Use "cuda" if you have GPU

search:
  default_limit: 10  # Default number of search results
  similarity_threshold: 0.7  # Minimum similarity score (0-1)

mcp:
  server_name: "local-openbrain"
  version: "1.0.0"
```

## Performance

- **Capture latency**: 50-100ms (embedding + database insert)
- **Search latency**: 10-20ms for 1000 thoughts
- **Model size**: 90MB (one-time download)
- **Database growth**: ~2KB per thought (varies with content length)

## Troubleshooting

### sqlite-vec Installation Issues

If you get errors about loading extensions, your Python may not support SQLite extensions.

**Solution 1**: Use system Python instead of pyenv/conda
```bash
/usr/bin/python3 -m pip install -r requirements.txt
```

**Solution 2** (macOS): Use Homebrew Python
```bash
brew install python
/opt/homebrew/bin/python3 -m pip install -r requirements.txt
```

### MCP Server Not Appearing

1. Verify `mcp_settings.json` path is correct
2. Check the `args` path points to your `brain_mcp_server.py`
3. Restart Claude Code completely
4. Check stderr logs for errors

### Model Download Fails

If the HuggingFace download fails:
```bash
# Manually download model
python3 -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
```

## Future Enhancements

Ideas for extending the system:

- [ ] Local LLM for metadata extraction (via Ollama)
- [ ] File watcher for auto-capturing from notes directory
- [ ] Export/import functionality (JSON, Markdown)
- [ ] Web UI for browsing thoughts
- [ ] Full-text search in addition to semantic search
- [ ] Automatic tagging suggestions
- [ ] Thought threading and connections

## Technical Details

### Database Schema

**thoughts table:**
- `id` (INTEGER PRIMARY KEY)
- `content` (TEXT) - The thought text
- `timestamp` (TEXT) - ISO 8601 timestamp
- `tags` (TEXT) - Comma-separated tags
- `metadata` (TEXT) - JSON blob for extensibility

**vec_thoughts virtual table:**
- `thought_id` (INTEGER PRIMARY KEY)
- `embedding` (FLOAT[384]) - Vector embedding

### Vector Search

Uses sqlite-vec with cosine distance for similarity:
```sql
SELECT *, 1 - vec_distance_cosine(embedding, ?) as similarity
FROM vec_thoughts
WHERE similarity >= threshold
ORDER BY similarity DESC
```

## References

- Original guide: https://promptkit.natebjones.com/20260224_uq1_guide_main
- MCP Python SDK: https://github.com/modelcontextprotocol/python-sdk
- sqlite-vec: https://alexgarcia.xyz/sqlite-vec/python.html
- sentence-transformers: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2

## License

MIT License - feel free to modify and extend for your own use.
