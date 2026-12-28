# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Security

- A name in the database file can no longer run as SQL. A double quote inside the name of a table or vector column, or
  in a `vec_rebuild_hnsw` argument, is an error, also for an existing table. The integrity check binds the table name.
- A wrong index size in the database file no longer ends the process when it is searched.
- `vec_rebuild_hnsw` only runs when called directly; SQLite refuses it inside views and triggers.
- Lock-only bump to `serde_json` 1.0.157 (RUSTSEC-2026-0649, -0650, -0659).

### Fixed

- A column declared `INTEGER PRIMARY KEY` is a key. Looking a row up by it, or by its rowid, read the whole table. A
  second row with the same key is refused, also by `INSERT OR REPLACE`, which only replaces the row with its rowid.
  **Existing tables** accept duplicates, and look keys up as before, until `vec_rebuild_hnsw` adds the index on the key.
- Such a key compares as a number, as in ordinary tables, also in existing tables. It compared as text: `id < '9'` found
  107, `id = 7.0` found nothing, and neither did a join to a TEXT column. `CREATE TABLE ... AS SELECT` now stores
  integers.
- `DROP TABLE docs` no longer deletes other tables called `docs_chunks`, `docs_rowids`, `docs_auxiliary` and so on. Those
  are names of the storage of old versions, and it did not check whether the table has such storage.
- `ALTER TABLE ... RENAME TO` renames the tables behind a vec0 table too. They kept the old name, so that the renamed
  table could not be read or written. A table that an older version renamed works again when it is renamed back. A new
  name with a double quote is refused: such a table could not be renamed back or dropped.
- Deleting a row, or changing its vector, reads the links of the index once instead of twice.
- Searches of an index find rows that they missed. When a row had too many links the index kept the closest ones only,
  which cut groups of similar vectors off: on 20,000 embeddings of real names, a search found 90 to 95% of the 10 nearest
  rows, and for some queries none. It now finds 99%. **Run `vec_rebuild_hnsw` on existing indexes:** the links they lost
  do not come back by themselves.
- Deleting rows, or changing their vectors, could cut others off from searches. The rows around one that goes are now
  linked to each other. This makes a delete two to three times as slow.
- Many identical vectors could cut other rows off from searches. With a very small `M`, such as 2, they still can. Adding
  a row to thousands of identical ones takes longer than before.
- An `INSERT` that failed in a transaction, on a table with several indexes, could take links from other rows.
- A write that fails says so and changes nothing. `UPDATE` and `DELETE` reported success when the index could not be
  changed, or when they were interrupted, and an `INSERT` inside a transaction could leave the row without its place in
  the index.
- Deleting or changing the row where searches of an index start no longer empties all searches of it. The number of rows
  that the index keeps is correct, and links to deleted rows are gone.
- `INSERT OR REPLACE` takes the old vector out of the index. It stayed there, and the row was found for it.
- Setting a vector to NULL stores NULL and takes the row out of the index. The old vector stayed in both.
- `UPDATE` only works on the vectors that the statement sets. It added every vector of the row to its index again. On
  SQLite before 3.37 it still reads and writes all columns, but leaves the index alone for a vector that is the same.
- Text that is not valid UTF-8 keeps its bytes. It read as an empty text, and an `UPDATE` of another column stored that.
- `vec_rebuild_hnsw` repairs an index in any state, also one with missing tables or settings. It takes the settings from
  the definition of the table, and keeps the parameters of an earlier rebuild.
- An interrupted `vec_rebuild_hnsw` left a transaction open, and what was written after it was lost when the program
  closed the database. An interrupt or a lock has its own error code.
- A search uses the vector column it names. It always used the first one, and gave wrong rows or an error.
- The cosine distance and `vec_normalize` are right for very large and very small values (from about 1e19, below about
  1e-19). The distance came out as 0, 1 or 2, and normalizing gave zeros or an error.
- An index with `index_quantization=int8` returns distances on the scale of the vectors. L2 and L1 distances were 127
  times too large, and cosine distances 16129 times. Values outside -1 to 1 are still cut off in such an index, except
  with the cosine distance.
- A cosine index on an `int8` column uses the cosine distance. It used another one, both to order rows and in the
  result. Run `vec_rebuild_hnsw` on such an index: its links were made with the other distance.
- `k` can be larger than 2147483647. The search returned fewer rows, or one. A negative `k` means no limit; it returned
  at most `ef_search` rows. Such a search reads the whole index, so it takes longer on a large table.
- A row can have the rowid -1 in a table with an index. It was not found when it was alone, and could be found twice.
- A query of the wrong length is an error ("Dimension mismatch") in every search, also in an empty index. A damaged
  vector in the database has an error of its own, "Stored vector is damaged". Both were "Vector parsing error".
- An index with settings for another type or number of dimensions than its column is an error.
- `PRAGMA integrity_check` finds damaged vectors and indexes, in all vector columns, and goes on with the next table. It
  only looked at the layout of an old version, so it found nothing.
- The index of a table in an attached database, or of a temporary table, is in the database of that table. It was
  created in `main`: two tables with the same name shared one index, dropping one removed the index of the other, and
  the file had no index when it was opened by itself. An index that is still in `main` is not used; run
  `vec_rebuild_hnsw` on the table, and drop the old `<table>_<column>_hnsw_*` tables in `main` if no table there uses
  them.
- `vec_rebuild_hnsw` works on tables in attached databases, on the one in `main` when several have the name.
- `DROP TABLE` reports an error when it cannot remove the tables behind it. It left them there.
- A damaged database file gives an error. An index vector of the wrong length, or an index with impossible settings,
  ended the process or searched without end. A panic in the table code is an error too, instead of ending the process.
- Exact search on an `int8` column without an index ended the process, also with valid data. It read every column as
  `float`; `bit` columns got wrong distances, and now use the Hamming distance.
- Exact search with a query of the wrong length, or over a stored vector of the wrong length, is an error. It returned no
  rows, or left the row out. Reading such a vector is an error too, instead of returning part of it.
- `vec_rebuild_hnsw` changes nothing when it fails. It could lose the vectors, and left the index empty. It always failed
  on a table with a NULL vector, and while another statement on the connection was reading.
- A NULL vector reads back as NULL. It read as `[]`, and then no other column of its row could be updated.
- A vector with a NaN or infinite value is stored, but not added to an index, so searches of the index do not return it.
  It could end the process, and it hid other rows. Exact search ranks it last; with the cosine distance it could rank
  first. Run `vec_rebuild_hnsw` on an index that has such vectors.
- `ef_construction=0` works like 1. It ended the process at the third insert.
- A malformed vector column (`float[ 3]`) in a table definition is an error. It ended the process.
- A quoted column name (`"vec" float[3] hnsw()`) works with an HNSW index. It gave a syntax error.

### Changed
- `HnswParams::simple_prune` is gone. Nothing read it.
- `INSERT` of a rowid that exists is an error ("UNIQUE constraint failed"), as for other tables. It replaced the row. Use
  `INSERT OR REPLACE` for that. `INSERT OR IGNORE`, `OR ABORT`, `OR FAIL` and `OR ROLLBACK` do what they say.
- `vec_distance_l2`, `vec_distance_l1` and `vec_distance_cosine` return Infinity when a vector holds a NaN or infinite
  value. L2 and L1 returned NULL for NaN; cosine returned 0, a perfect match. An index or stored generated column that
  uses one of these functions on such a vector needs `REINDEX` or a rewrite of the row.
- `vec_add`, `vec_sub`, `vec_normalize`, `vec_slice`, `vec_quantize_int8` and `vec_quantize_binary` give an error for a
  blob whose length is not a multiple of 4. They ignored the extra bytes.
- `CREATE VIRTUAL TABLE` refuses definitions that never worked: `M` below 2 or above 1073741823, 0 dimensions or more
  than 2147483647, `distance=hamming` on a `float` or `int8` column (it used L2), and `hnsw()` on a `bit` column. Tables
  that have them still open.
- `CREATE VIRTUAL TABLE` fails when index tables with the same names already exist, as it does for the other tables
  behind it. It tried to use them.
- Rust API: functions on an index take an `IndexTables` instead of a table and a column name. Unused parts are gone,
  among them `hnsw::rebuild`; use the SQL function `vec_rebuild_hnsw`.
- **Supply chain (cargo-vet):** imports the Actix, Ariel OS, Bytecode Alliance, Embark, Fermyon, Google, ISRG, Mozilla and Zcash audit sets and trusts reputable publishers (evidence in each entry's notes); exemptions 123 -> 25, each with a notes line.

## [0.4.0] - 2026-01-30

### Added
- StmtHandleGuard for RAII-based statement reset in shared-cache mode
- Non-vector column support with proper type preservation and cleanup

### Changed
- **Major Architecture Refactor**: Unified storage architecture for improved maintainability
- **Performance Optimization**: Zero-copy vectors and search caching in HNSW
- **FFI Optimization**: Small batch path + skip redundant resets for improved performance
- **HNSW Prune Optimization**: Use stored edge distances for 2x speedup

### Fixed
- Improved error messaging across the codebase
- Fixed shadow table column indexing for tables with non-vector columns first
- Fixed multithread stress test: enable HNSW index

### Performance Improvements
- 2x speedup in HNSW pruning operations
- Reduced FFI barrier overhead with smart batching
- Zero-copy vector handling eliminates unnecessary allocations

## [0.1.0] - 2026-01-19

### Added
- **KNN Query Support**: Full implementation of MATCH operator for k-nearest neighbor queries
  - Queries like `WHERE vector MATCH vec_f32('[...]') AND k = 10` now work
  - HNSW search when index available
  - Automatic brute force fallback for small datasets or when HNSW not built

- **Transaction Support**: Implemented TransactionVTab trait
  - begin(), sync(), commit(), rollback() hooks
  - Full ACID guarantees through shadow table persistence
  - Proper cleanup on transaction boundaries

- **C Compatibility**: Full compatibility with original C sqlite-vec implementation
  - Successfully read C-created databases (verified with 24,902 vectors)
  - Shadow table schemas match C version exactly
  - HNSW metadata format compatible
  - Can query HNSW graph structure from C databases

- **Brute Force Fallback**: Automatic graceful degradation
  - Scans all vectors from shadow tables when HNSW not available
  - Perfect for small datasets (< 1000 vectors)
  - Seamless experience for users

- **Index Management**:
  - vec_rebuild_hnsw() function to rebuild HNSW indexes
  - Support for updating M and ef_construction parameters
  - PRAGMA integrity_check support for validating indexes

- **Comprehensive Testing**:
  - 109+ tests covering all core functionality
  - Unit tests (79)
  - Integration tests (21)
  - KNN query tests
  - Rebuild function tests (4)
  - Shadow table tests (2)
  - C compatibility tests (2)
  - Scale tests (10K and 100K vectors)

- **Examples**:
  - basic_usage.rs - Demonstrates CRUD operations, shadow tables, HNSW stats
  - similarity_search.rs - Shows HNSW vs brute force with recall measurement

### Changed
- Updated README with production-ready status
- Improved documentation with Rust API examples
- Applied cargo fmt formatting across codebase

### Fixed
- MATCH operator registration now works in both create() and connect()
- Fixed k column index calculation for hidden columns
- Resolved clippy warnings throughout codebase

### Technical Details
- Shadow table-based persistence (scales to millions of vectors)
- Page-cache based HNSW design (minimal memory footprint)
- SIMD-optimized distance calculations using simsimd
- Chunk-based vector storage with validity bitmaps
- Transaction hooks for proper ACID semantics

### Performance Characteristics
- Insert rate: ~100-200 vectors/sec with HNSW indexing (768D)
- Query latency: ~2-5ms for k=10 on 100K vectors (768D)
- Recall: >95% at k=10 with default HNSW parameters
- Memory: Minimal (only metadata ~64 bytes per index in memory)

### Known Limitations
- Partition keys not yet implemented
- Metadata filtering in KNN queries not yet implemented
- Tested up to 768D vectors
- HNSW is approximate (does not guarantee exact KNN results)

## [0.0.1] - 2026-01-15

### Added
- Initial implementation
- Basic shadow table structure
- HNSW index building
- SQL scalar functions (vec_f32, vec_distance_l2, etc.)
- Virtual table infrastructure
- Basic CRUD operations

[Unreleased]: https://github.com/brianmacy/sqlite-vec-hnsw/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/brianmacy/sqlite-vec-hnsw/releases/tag/v0.4.0
[0.1.0]: https://github.com/brianmacy/sqlite-vec-hnsw/releases/tag/v0.1.0
[0.0.1]: https://github.com/brianmacy/sqlite-vec-hnsw/releases/tag/v0.0.1
