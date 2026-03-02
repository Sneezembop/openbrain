"""Database layer for OpenBrain using SQLite with sqlite-vec for vector search."""

import sqlite3
import json
import struct
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

try:
    import sqlite_vec
except ImportError:
    raise ImportError(
        "sqlite-vec is required. Install with: pip install sqlite-vec"
    )


class BrainDatabase:
    """Manages SQLite database with vector search capabilities."""

    def __init__(self, db_path: str):
        """Initialize database connection.

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn: Optional[sqlite3.Connection] = None

    def connect(self):
        """Establish database connection and load sqlite-vec extension."""
        if self.conn is None:
            self.conn = sqlite3.connect(str(self.db_path))
            self.conn.enable_load_extension(True)
            sqlite_vec.load(self.conn)
            self.conn.enable_load_extension(False)

    def close(self):
        """Close database connection."""
        if self.conn:
            self.conn.close()
            self.conn = None

    def init_database(self):
        """Initialize database schema with thoughts table and vector index."""
        self.connect()

        # Create thoughts table
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS thoughts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                tags TEXT,
                metadata TEXT
            )
        """)

        # Create virtual table for vector embeddings
        # Using vec0 virtual table for vector similarity search
        self.conn.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS vec_thoughts USING vec0(
                thought_id INTEGER PRIMARY KEY,
                embedding FLOAT[384]
            )
        """)

        self.conn.commit()

    def serialize_embedding(self, embedding: np.ndarray) -> bytes:
        """Convert numpy array to bytes for storage.

        Args:
            embedding: Numpy array of floats

        Returns:
            Serialized embedding as bytes
        """
        return struct.pack(f'{len(embedding)}f', *embedding.tolist())

    def deserialize_embedding(self, data: bytes) -> np.ndarray:
        """Convert bytes back to numpy array.

        Args:
            data: Serialized embedding bytes

        Returns:
            Numpy array of floats
        """
        count = len(data) // 4
        return np.array(struct.unpack(f'{count}f', data))

    def insert_thought(
        self,
        content: str,
        embedding: np.ndarray,
        tags: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> int:
        """Insert a new thought with its embedding.

        Args:
            content: The thought text
            embedding: 384-dimensional embedding vector
            tags: Optional comma-separated tags
            metadata: Optional metadata dictionary

        Returns:
            ID of inserted thought
        """
        self.connect()

        timestamp = datetime.now().isoformat()
        metadata_json = json.dumps(metadata) if metadata else None

        # Insert thought
        cursor = self.conn.execute(
            "INSERT INTO thoughts (content, timestamp, tags, metadata) VALUES (?, ?, ?, ?)",
            (content, timestamp, tags, metadata_json)
        )
        thought_id = cursor.lastrowid

        # Insert embedding
        embedding_bytes = self.serialize_embedding(embedding)
        self.conn.execute(
            "INSERT INTO vec_thoughts (thought_id, embedding) VALUES (?, ?)",
            (thought_id, embedding_bytes)
        )

        self.conn.commit()
        return thought_id

    def semantic_search(
        self,
        query_embedding: np.ndarray,
        limit: int = 10,
        threshold: float = 0.7
    ) -> List[Dict[str, Any]]:
        """Search for similar thoughts using vector similarity.

        Args:
            query_embedding: 384-dimensional query vector
            limit: Maximum number of results
            threshold: Minimum similarity threshold (0-1)

        Returns:
            List of thought dictionaries with similarity scores
        """
        self.connect()

        query_bytes = self.serialize_embedding(query_embedding)

        # Perform vector similarity search
        # Using cosine distance via vec_distance_cosine
        cursor = self.conn.execute("""
            SELECT
                t.id,
                t.content,
                t.timestamp,
                t.tags,
                t.metadata,
                1 - vec_distance_cosine(v.embedding, ?) as similarity
            FROM vec_thoughts v
            JOIN thoughts t ON t.id = v.thought_id
            WHERE similarity >= ?
            ORDER BY similarity DESC
            LIMIT ?
        """, (query_bytes, threshold, limit))

        results = []
        for row in cursor.fetchall():
            results.append({
                'id': row[0],
                'content': row[1],
                'timestamp': row[2],
                'tags': row[3],
                'metadata': json.loads(row[4]) if row[4] else None,
                'similarity': row[5]
            })

        return results

    def list_recent(self, limit: int = 20, offset: int = 0) -> List[Dict[str, Any]]:
        """List recent thoughts in reverse chronological order.

        Args:
            limit: Maximum number of results
            offset: Number of results to skip

        Returns:
            List of thought dictionaries
        """
        self.connect()

        cursor = self.conn.execute("""
            SELECT id, content, timestamp, tags, metadata
            FROM thoughts
            ORDER BY timestamp DESC
            LIMIT ? OFFSET ?
        """, (limit, offset))

        results = []
        for row in cursor.fetchall():
            results.append({
                'id': row[0],
                'content': row[1],
                'timestamp': row[2],
                'tags': row[3],
                'metadata': json.loads(row[4]) if row[4] else None
            })

        return results

    def get_stats(self) -> Dict[str, Any]:
        """Get database statistics.

        Returns:
            Dictionary with statistics about stored thoughts
        """
        self.connect()

        # Total count
        cursor = self.conn.execute("SELECT COUNT(*) FROM thoughts")
        total = cursor.fetchone()[0]

        if total == 0:
            return {
                'total_thoughts': 0,
                'oldest_thought': None,
                'newest_thought': None,
                'unique_tags': 0
            }

        # Date range
        cursor = self.conn.execute(
            "SELECT MIN(timestamp), MAX(timestamp) FROM thoughts"
        )
        oldest, newest = cursor.fetchone()

        # Unique tags
        cursor = self.conn.execute("SELECT tags FROM thoughts WHERE tags IS NOT NULL")
        all_tags = set()
        for (tags,) in cursor.fetchall():
            if tags:
                all_tags.update(t.strip() for t in tags.split(','))

        return {
            'total_thoughts': total,
            'oldest_thought': oldest,
            'newest_thought': newest,
            'unique_tags': len(all_tags)
        }

    def get_thought_by_id(self, thought_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve a specific thought by ID.

        Args:
            thought_id: Thought ID to retrieve

        Returns:
            Thought dictionary or None if not found
        """
        self.connect()

        cursor = self.conn.execute(
            "SELECT id, content, timestamp, tags, metadata FROM thoughts WHERE id = ?",
            (thought_id,)
        )

        row = cursor.fetchone()
        if row:
            return {
                'id': row[0],
                'content': row[1],
                'timestamp': row[2],
                'tags': row[3],
                'metadata': json.loads(row[4]) if row[4] else None
            }
        return None
