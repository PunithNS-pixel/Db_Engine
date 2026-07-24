"""
Phase 1: Page-Based Storage Manager
------------------------------------
This is the lowest layer of the engine. Instead of storing data as loose
bytes in a file, we chop the file into fixed-size PAGES (like how an OS
manages memory/disk in fixed-size blocks). Every other layer (B+ Tree,
WAL, transactions) reads and writes in units of pages, never raw bytes.

Why fixed-size pages?
- Predictable disk I/O: reading page N is always a seek + fixed-size read.
- Mirrors how real DBs (Postgres, SQLite) and OS virtual memory work.
- Makes free-space tracking simple: a page is either used or free.

File layout on disk:
    [ Page 0: Header page ]
    [ Page 1: data/index/etc ]
    [ Page 2: ... ]
    ...

Header page (page 0) stores:
    - magic number (sanity check this is our file format)
    - page_size
    - num_pages allocated so far
    - free_list_head (page ID of first free page, forms a linked list of
      free pages using the first 8 bytes of each free page as "next free")
"""

import os
import struct
import threading

PAGE_SIZE = 4096  # bytes per page (common OS page size)
MAGIC = b"MDBE"   # "Mini DB Engine"

# Header page layout (all little-endian):
#   4s  magic
#   I   page_size
#   Q   num_pages
#   Q   free_list_head  (0xFFFFFFFFFFFFFFFF means "no free pages")
HEADER_FORMAT = "<4sIQQ"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
NO_FREE_PAGE = 0xFFFFFFFFFFFFFFFF

# Free page layout: first 8 bytes store "next free page id"
FREE_PAGE_NEXT_FORMAT = "<Q"


class PageManager:
    """
    Manages allocation, reading, and writing of fixed-size pages backed
    by a single file on disk. Thread-safe via a single lock (coarse-grained
    for now — Phase 4 introduces finer-grained concurrency control).
    """

    def __init__(self, filepath: str):
        self.filepath = filepath
        self._lock = threading.RLock()
        is_new = not os.path.exists(filepath)

        # 'r+b' requires file to exist; create it first if not.
        if is_new:
            open(filepath, "wb").close()

        self._file = open(filepath, "r+b")

        if is_new or os.path.getsize(filepath) == 0:
            self._init_new_file()
        else:
            self._read_header()

    # ---------- Header handling ----------

    def _init_new_file(self):
        """Set up a brand-new database file with just the header page."""
        self.page_size = PAGE_SIZE
        self.num_pages = 1  # page 0 is the header page itself
        self.free_list_head = NO_FREE_PAGE
        self._write_header()
        self._file.flush()
        os.fsync(self._file.fileno())

    def _write_header(self):
        header = struct.pack(
            HEADER_FORMAT, MAGIC, self.page_size, self.num_pages, self.free_list_head
        )
        header = header.ljust(PAGE_SIZE, b"\x00")  # pad to full page
        self._file.seek(0)
        self._file.write(header)

    def _read_header(self):
        self._file.seek(0)
        raw = self._file.read(HEADER_SIZE)
        magic, page_size, num_pages, free_list_head = struct.unpack(HEADER_FORMAT, raw)
        if magic != MAGIC:
            raise ValueError(f"{self.filepath} is not a valid mini-db-engine file")
        self.page_size = page_size
        self.num_pages = num_pages
        self.free_list_head = free_list_head

    # ---------- Core page operations ----------

    def allocate_page(self) -> int:
        """
        Return a page ID ready to be written to. Reuses a freed page if
        one is available (from the free list), otherwise grows the file.
        """
        with self._lock:
            if self.free_list_head != NO_FREE_PAGE:
                # Pop the head of the free list
                page_id = self.free_list_head
                raw = self._read_raw_page(page_id)
                (next_free,) = struct.unpack(FREE_PAGE_NEXT_FORMAT, raw[:8])
                self.free_list_head = next_free
                self._write_header()
                return page_id

            # No free pages: grow the file by one page
            page_id = self.num_pages
            self.num_pages += 1
            self._write_header()
            # Ensure the page exists on disk (write zeros)
            self._write_raw_page(page_id, b"\x00" * self.page_size)
            return page_id

    def free_page(self, page_id: int):
        """Return a page to the free list so it can be reused later."""
        with self._lock:
            if page_id == 0:
                raise ValueError("Cannot free the header page (page 0)")
            next_free_bytes = struct.pack(FREE_PAGE_NEXT_FORMAT, self.free_list_head)
            padded = next_free_bytes.ljust(self.page_size, b"\x00")
            self._write_raw_page(page_id, padded)
            self.free_list_head = page_id
            self._write_header()

    def read_page(self, page_id: int) -> bytes:
        """Read the raw bytes of a page (exactly page_size bytes)."""
        with self._lock:
            if page_id >= self.num_pages:
                raise IndexError(f"Page {page_id} does not exist")
            return self._read_raw_page(page_id)

    def write_page(self, page_id: int, data: bytes):
        """Write raw bytes to a page. data must be <= page_size bytes."""
        with self._lock:
            if page_id >= self.num_pages:
                raise IndexError(f"Page {page_id} does not exist")
            if len(data) > self.page_size:
                raise ValueError(
                    f"data length {len(data)} exceeds page size {self.page_size}"
                )
            padded = data.ljust(self.page_size, b"\x00")
            self._write_raw_page(page_id, padded)

    def flush(self):
        """Force OS to persist all writes to physical disk (durability)."""
        with self._lock:
            self._file.flush()
            os.fsync(self._file.fileno())

    def close(self):
        with self._lock:
            self.flush()
            self._file.close()

    # ---------- Internal raw I/O (no locking, no validation) ----------

    def _read_raw_page(self, page_id: int) -> bytes:
        self._file.seek(page_id * self.page_size)
        data = self._file.read(self.page_size)
        if len(data) < self.page_size:
            data = data.ljust(self.page_size, b"\x00")
        return data

    def _write_raw_page(self, page_id: int, data: bytes):
        self._file.seek(page_id * self.page_size)
        self._file.write(data)

    # ---------- Introspection helpers ----------

    def stats(self) -> dict:
        with self._lock:
            return {
                "page_size": self.page_size,
                "num_pages": self.num_pages,
                "free_list_head": self.free_list_head,
            }
