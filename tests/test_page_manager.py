"""
Tests for Phase 1: PageManager.
Run with: python -m pytest tests/test_page_manager.py -v
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from storage.page_manager import PageManager, PAGE_SIZE, NO_FREE_PAGE


def temp_db_path():
    fd, path = tempfile.mkstemp(suffix=".mdb")
    os.close(fd)
    os.remove(path)  # PageManager should create it fresh
    return path


def test_new_file_creates_header():
    path = temp_db_path()
    try:
        pm = PageManager(path)
        stats = pm.stats()
        assert stats["page_size"] == PAGE_SIZE
        assert stats["num_pages"] == 1  # just the header page
        assert stats["free_list_head"] == NO_FREE_PAGE
        pm.close()
    finally:
        os.remove(path)


def test_allocate_grows_file():
    path = temp_db_path()
    try:
        pm = PageManager(path)
        p1 = pm.allocate_page()
        p2 = pm.allocate_page()
        assert p1 == 1
        assert p2 == 2
        assert pm.stats()["num_pages"] == 3
        pm.close()
    finally:
        os.remove(path)


def test_write_and_read_page():
    path = temp_db_path()
    try:
        pm = PageManager(path)
        pid = pm.allocate_page()
        payload = b"hello mini-db-engine"
        pm.write_page(pid, payload)
        result = pm.read_page(pid)
        assert result[: len(payload)] == payload
        pm.close()
    finally:
        os.remove(path)


def test_free_and_reuse_page():
    path = temp_db_path()
    try:
        pm = PageManager(path)
        p1 = pm.allocate_page()
        p2 = pm.allocate_page()
        pm.free_page(p1)
        # Next allocation should reuse p1, not grow the file
        p3 = pm.allocate_page()
        assert p3 == p1
        assert pm.stats()["num_pages"] == 3  # unchanged, no growth
        pm.close()
    finally:
        os.remove(path)


def test_persistence_across_reopen():
    path = temp_db_path()
    try:
        pm = PageManager(path)
        pid = pm.allocate_page()
        pm.write_page(pid, b"durable data")
        pm.close()

        # Reopen and confirm data survived
        pm2 = PageManager(path)
        data = pm2.read_page(pid)
        assert data[: len(b"durable data")] == b"durable data"
        assert pm2.stats()["num_pages"] == 2
        pm2.close()
    finally:
        os.remove(path)


def test_reject_oversized_write():
    path = temp_db_path()
    try:
        pm = PageManager(path)
        pid = pm.allocate_page()
        try:
            pm.write_page(pid, b"x" * (PAGE_SIZE + 1))
            assert False, "should have raised ValueError"
        except ValueError:
            pass
        pm.close()
    finally:
        os.remove(path)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
