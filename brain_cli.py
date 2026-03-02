#!/usr/bin/env python3
"""Command-line interface for OpenBrain thought capture and retrieval."""

import sys
from pathlib import Path
from datetime import datetime
import yaml
import click

from brain_db import BrainDatabase
from brain_embeddings import EmbeddingGenerator


def load_config():
    """Load configuration from config.yaml."""
    config_path = Path(__file__).parent / "config.yaml"
    if not config_path.exists():
        click.echo("Error: config.yaml not found", err=True)
        sys.exit(1)

    with open(config_path) as f:
        return yaml.safe_load(f)


# Global instances (lazy-loaded)
_db = None
_embedder = None


def get_db():
    """Get or create database instance."""
    global _db
    if _db is None:
        config = load_config()
        db_path = Path(__file__).parent / config['database']['path']
        _db = BrainDatabase(str(db_path))
    return _db


def get_embedder():
    """Get or create embedding generator instance."""
    global _embedder
    if _embedder is None:
        config = load_config()
        _embedder = EmbeddingGenerator(
            model_name=config['embeddings']['model'],
            device=config['embeddings']['device']
        )
    return _embedder


@click.group()
def cli():
    """OpenBrain - Your local personal knowledge system."""
    pass


@cli.command()
def init():
    """Initialize the OpenBrain database."""
    try:
        db = get_db()
        db.init_database()
        click.echo("✓ Database initialized successfully!")
        click.echo(f"  Location: {db.db_path}")
    except Exception as e:
        click.echo(f"✗ Error initializing database: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.argument('content')
@click.option('--tags', '-t', help='Comma-separated tags')
def add(content, tags):
    """Add a new thought to your brain.

    Example: brain add "Interesting idea about local AI systems"
    """
    try:
        db = get_db()
        embedder = get_embedder()

        # Generate embedding
        click.echo("Generating embedding...")
        embedding = embedder.generate_embedding(content)

        # Store in database
        thought_id = db.insert_thought(content, embedding, tags=tags)

        click.echo(f"✓ Thought captured! (ID: {thought_id})")
        if tags:
            click.echo(f"  Tags: {tags}")

    except Exception as e:
        click.echo(f"✗ Error adding thought: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option('--limit', '-l', default=20, help='Number of thoughts to show')
def list(limit):
    """List recent thoughts."""
    try:
        db = get_db()
        thoughts = db.list_recent(limit=limit)

        if not thoughts:
            click.echo("No thoughts found. Add some with: brain add \"your thought\"")
            return

        click.echo(f"\nRecent thoughts ({len(thoughts)}):\n")
        for thought in thoughts:
            # Parse timestamp
            ts = datetime.fromisoformat(thought['timestamp'])
            date_str = ts.strftime('%Y-%m-%d %H:%M')

            # Format thought
            click.echo(f"[{thought['id']}] {date_str}")
            click.echo(f"  {thought['content']}")
            if thought['tags']:
                click.echo(f"  Tags: {thought['tags']}")
            click.echo()

    except Exception as e:
        click.echo(f"✗ Error listing thoughts: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.argument('query')
@click.option('--limit', '-l', default=10, help='Number of results')
@click.option('--threshold', '-t', default=None, type=float, help='Similarity threshold (0-1), overrides config default')
def search(query, limit, threshold):
    """Search for thoughts semantically.

    Example: brain search "artificial intelligence"
    """
    try:
        db = get_db()
        embedder = get_embedder()
        config = load_config()

        # Generate query embedding
        click.echo("Searching...")
        query_embedding = embedder.generate_embedding(query)

        # Search
        if threshold is None:
            threshold = config['search']['similarity_threshold']
        results = db.semantic_search(query_embedding, limit=limit, threshold=threshold)

        if not results:
            click.echo(f"No thoughts found matching '{query}'")
            click.echo(f"(threshold: {threshold})")
            return

        click.echo(f"\nFound {len(results)} matching thoughts:\n")
        for result in results:
            # Parse timestamp
            ts = datetime.fromisoformat(result['timestamp'])
            date_str = ts.strftime('%Y-%m-%d %H:%M')

            # Format result with similarity score
            similarity_pct = result['similarity'] * 100
            click.echo(f"[{result['id']}] {similarity_pct:.1f}% - {date_str}")
            click.echo(f"  {result['content']}")
            if result['tags']:
                click.echo(f"  Tags: {result['tags']}")
            click.echo()

    except Exception as e:
        click.echo(f"✗ Error searching: {e}", err=True)
        sys.exit(1)


@cli.command()
def stats():
    """Show statistics about your brain."""
    try:
        db = get_db()
        stats = db.get_stats()

        click.echo("\nOpenBrain Statistics:\n")
        click.echo(f"  Total thoughts: {stats['total_thoughts']}")

        if stats['total_thoughts'] > 0:
            # Parse dates
            oldest = datetime.fromisoformat(stats['oldest_thought'])
            newest = datetime.fromisoformat(stats['newest_thought'])

            click.echo(f"  Oldest thought: {oldest.strftime('%Y-%m-%d %H:%M')}")
            click.echo(f"  Newest thought: {newest.strftime('%Y-%m-%d %H:%M')}")
            click.echo(f"  Unique tags: {stats['unique_tags']}")

            # Calculate date range
            days = (newest - oldest).days
            if days > 0:
                click.echo(f"  Date range: {days} days")
                avg_per_day = stats['total_thoughts'] / days
                click.echo(f"  Avg per day: {avg_per_day:.1f}")
        click.echo()

    except Exception as e:
        click.echo(f"✗ Error getting stats: {e}", err=True)
        sys.exit(1)


if __name__ == '__main__':
    cli()
