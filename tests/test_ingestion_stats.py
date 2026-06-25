"""
Unit tests for IngestionStats dataclass.
"""

import pytest
from datetime import datetime, timedelta
from src.rag_assistant.models import IngestionStats


def test_ingestion_stats_valid():
    """Test creating a valid IngestionStats instance."""
    start = datetime.now()
    end = start + timedelta(seconds=10)
    
    stats = IngestionStats(
        total_files=10,
        processed_files=8,
        total_chunks=100,
        total_embeddings=100,
        failed_files=["file1.py", "file2.py"],
        start_time=start,
        end_time=end,
        status="completed"
    )
    
    assert stats.total_files == 10
    assert stats.processed_files == 8
    assert stats.total_chunks == 100
    assert stats.total_embeddings == 100
    assert len(stats.failed_files) == 2
    assert stats.status == "completed"


def test_ingestion_stats_in_progress():
    """Test creating an in-progress IngestionStats instance."""
    start = datetime.now()
    
    stats = IngestionStats(
        total_files=10,
        processed_files=5,
        total_chunks=50,
        total_embeddings=50,
        failed_files=[],
        start_time=start,
        end_time=None,
        status="in_progress"
    )
    
    assert stats.status == "in_progress"
    assert stats.end_time is None


def test_ingestion_stats_invalid_total_files():
    """Test that total_files must be >= processed_files."""
    start = datetime.now()
    
    with pytest.raises(ValueError, match="total_files.*must be >= processed_files"):
        IngestionStats(
            total_files=5,
            processed_files=10,  # More than total_files
            total_chunks=100,
            total_embeddings=100,
            failed_files=[],
            start_time=start,
            end_time=None,
            status="in_progress"
        )


def test_ingestion_stats_invalid_total_chunks():
    """Test that total_chunks must be >= 0."""
    start = datetime.now()
    
    with pytest.raises(ValueError, match="total_chunks must be >= 0"):
        IngestionStats(
            total_files=10,
            processed_files=8,
            total_chunks=-1,  # Negative value
            total_embeddings=100,
            failed_files=[],
            start_time=start,
            end_time=None,
            status="completed"
        )


def test_ingestion_stats_invalid_total_embeddings():
    """Test that total_embeddings must be >= 0."""
    start = datetime.now()
    
    with pytest.raises(ValueError, match="total_embeddings must be >= 0"):
        IngestionStats(
            total_files=10,
            processed_files=8,
            total_chunks=100,
            total_embeddings=-5,  # Negative value
            failed_files=[],
            start_time=start,
            end_time=None,
            status="completed"
        )


def test_ingestion_stats_invalid_status():
    """Test that status must be one of the allowed values."""
    start = datetime.now()
    
    with pytest.raises(ValueError, match="status must be one of"):
        IngestionStats(
            total_files=10,
            processed_files=8,
            total_chunks=100,
            total_embeddings=100,
            failed_files=[],
            start_time=start,
            end_time=None,
            status="invalid_status"  # Invalid status
        )


def test_ingestion_stats_invalid_end_time():
    """Test that end_time must be after start_time."""
    start = datetime.now()
    end = start - timedelta(seconds=10)  # End before start
    
    with pytest.raises(ValueError, match="end_time.*must be after start_time"):
        IngestionStats(
            total_files=10,
            processed_files=8,
            total_chunks=100,
            total_embeddings=100,
            failed_files=[],
            start_time=start,
            end_time=end,
            status="completed"
        )


def test_ingestion_stats_all_statuses():
    """Test all valid status values."""
    start = datetime.now()
    
    for status in ["in_progress", "completed", "failed"]:
        stats = IngestionStats(
            total_files=10,
            processed_files=8,
            total_chunks=100,
            total_embeddings=100,
            failed_files=[],
            start_time=start,
            end_time=None,
            status=status
        )
        assert stats.status == status


def test_ingestion_stats_empty_failed_files():
    """Test IngestionStats with empty failed_files list."""
    start = datetime.now()
    
    stats = IngestionStats(
        total_files=10,
        processed_files=10,
        total_chunks=100,
        total_embeddings=100,
        failed_files=[],
        start_time=start,
        end_time=datetime.now(),
        status="completed"
    )
    
    assert len(stats.failed_files) == 0


def test_ingestion_stats_equal_total_and_processed():
    """Test IngestionStats where total_files equals processed_files."""
    start = datetime.now()
    
    stats = IngestionStats(
        total_files=10,
        processed_files=10,
        total_chunks=100,
        total_embeddings=100,
        failed_files=[],
        start_time=start,
        end_time=datetime.now(),
        status="completed"
    )
    
    assert stats.total_files == stats.processed_files
