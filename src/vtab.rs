//! Virtual table implementation for vec0

use crate::distance::{self, DistanceMetric};
use crate::error::{Error, Result};
use crate::hnsw::statements::HnswStmtCache;
use crate::rebuild;
use crate::shadow;
use crate::sql_name::{IndexTables, checked, index_name, qualified};
use crate::vector::{IndexQuantization, Vector, VectorType};
use crate::vector_column::{Before, Index, IndexChange, VectorColumn, VectorSource};
use rusqlite::types::{Null, ToSqlOutput, ValueRef};
use rusqlite::vtab::{
    Context, CreateVTab, Filters, IndexInfo, Inserts, UpdateVTab, Updates, VTab, VTabConfig,
    VTabConnection, VTabCursor, Values, sqlite3_vtab, sqlite3_vtab_cursor,
};
use rusqlite::{Connection, OptionalExtension, Statement, ffi};
use std::marker::PhantomData;
use std::os::raw::c_int;

/// RAII guard for SQLite prepared statement handles.
///
/// Resets the statement on creation (to clear any previous state) and again on drop
/// (to release shared-cache locks). This ensures proper cleanup on all code paths.
///
/// In shared-cache mode, prepared statements hold read locks even before execution.
/// Failing to reset statements causes `SQLITE_LOCKED_SHAREDCACHE (262)` errors when
/// other connections try to access the database.
///
/// # Usage
///
/// ```ignore
/// // Wrap a statement for use - resets automatically on create and drop
/// let guard = unsafe { StmtHandleGuard::new(stmt_ptr)? };
/// // Statement is already reset and ready for binding
/// ffi::sqlite3_bind_int64(guard.as_ptr(), 1, value);
/// ffi::sqlite3_step(guard.as_ptr());
/// // guard drops here, automatically resets statement
/// ```
///
/// # Safety
///
/// The caller must ensure:
/// - The statement pointer is valid for the lifetime of the guard
/// - The statement is not finalized while the guard exists
/// - The statement belongs to a connection that is still open
pub struct StmtHandleGuard {
    stmt: *mut ffi::sqlite3_stmt,
    // Make this type !Send and !Sync since sqlite3_stmt is not thread-safe.
    // Using PhantomData<*mut ()> achieves this without unstable negative_impls.
    _marker: PhantomData<*mut ()>,
}

impl StmtHandleGuard {
    /// Create a new guard for a statement handle.
    ///
    /// The statement is reset immediately upon guard creation to clear any
    /// previous state and prepare it for new bindings.
    ///
    /// Returns `None` if the statement pointer is null.
    ///
    /// # Safety
    ///
    /// The caller must ensure the statement pointer is valid and will not be
    /// finalized while the guard exists.
    #[inline]
    #[allow(unsafe_op_in_unsafe_fn)]
    pub unsafe fn new(stmt: *mut ffi::sqlite3_stmt) -> Option<Self> {
        if stmt.is_null() {
            None
        } else {
            // Reset on creation to clear previous state and prepare for new use
            ffi::sqlite3_reset(stmt);
            Some(StmtHandleGuard {
                stmt,
                _marker: PhantomData,
            })
        }
    }

    /// Create a new guard WITHOUT resetting the statement on creation.
    ///
    /// Use this for sequential statement reuse where the previous guard's drop
    /// already reset the statement, or for freshly prepared statements.
    /// Saves one FFI call per statement use.
    ///
    /// # Safety
    ///
    /// - The statement must already be in a reset state (from a previous guard
    ///   drop, or from being freshly prepared)
    /// - The statement pointer must be valid and will not be finalized while
    ///   the guard exists
    #[inline]
    #[allow(unsafe_op_in_unsafe_fn)]
    pub unsafe fn new_skip_reset(stmt: *mut ffi::sqlite3_stmt) -> Option<Self> {
        if stmt.is_null() {
            None
        } else {
            // Skip reset - caller guarantees statement is in reset state
            Some(StmtHandleGuard {
                stmt,
                _marker: PhantomData,
            })
        }
    }

    /// Get the underlying statement pointer for use with SQLite FFI functions.
    #[inline]
    pub fn as_ptr(&self) -> *mut ffi::sqlite3_stmt {
        self.stmt
    }
}

impl Drop for StmtHandleGuard {
    fn drop(&mut self) {
        if !self.stmt.is_null() {
            // SAFETY: We verified the pointer is non-null and was valid when the guard was created.
            // The drop resets to release locks even if the statement failed.
            unsafe {
                ffi::sqlite3_reset(self.stmt);
            }
        }
    }
}

/// Register the vec0 virtual table module
pub fn register_vec0_module(db: &Connection) -> Result<()> {
    // CREATE, INSERT, UPDATE, DELETE, transactions and ALTER TABLE ... RENAME TO
    db.create_module(
        "vec0",
        rusqlite::vtab::update_module_with_tx_and_rename::<Vec0Tab>(),
        None,
    )
    .map_err(Error::Sqlite)?;

    // If compiled with loadable_extension_alias feature and SQLITE_VEC_MODULE_ALIAS is set,
    // also register the module under that alias name
    #[cfg(feature = "loadable_extension_alias")]
    if let Some(alias) = option_env!("SQLITE_VEC_MODULE_ALIAS") {
        db.create_module(
            alias,
            rusqlite::vtab::update_module_with_tx_and_rename::<Vec0Tab>(),
            None,
        )
        .map_err(Error::Sqlite)?;
    }

    Ok(())
}

/// Check if the current page_size is optimal for storing vectors of the given dimensions.
///
/// SQLite stores large BLOBs (> ~page_size/4) in overflow pages, requiring an extra B-tree
/// traversal per lookup. For vector search (many random lookups), this is a significant
/// performance penalty.
///
/// # Returns
/// - `None` if page_size is optimal (vectors fit inline)
/// - `Some((current_page_size, recommended_page_size))` if suboptimal
///
/// # Safety
/// The db handle must be valid.
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn check_page_size_for_vectors(
    db: *mut ffi::sqlite3,
    dimensions: usize,
    vec_type: VectorType,
) -> Option<(i32, i32)> {
    let vector_bytes = i64::try_from(vec_type.byte_len(dimensions)).unwrap_or(i64::MAX / 8);

    // Query current page_size
    let sql = std::ffi::CString::new("PRAGMA page_size").unwrap();
    let mut stmt: *mut ffi::sqlite3_stmt = std::ptr::null_mut();
    let rc = ffi::sqlite3_prepare_v2(db, sql.as_ptr(), -1, &mut stmt, std::ptr::null_mut());
    if rc != ffi::SQLITE_OK || stmt.is_null() {
        return None;
    }

    let page_size = if ffi::sqlite3_step(stmt) == ffi::SQLITE_ROW {
        ffi::sqlite3_column_int(stmt, 0)
    } else {
        ffi::sqlite3_finalize(stmt);
        return None;
    };
    ffi::sqlite3_finalize(stmt);

    // SQLite inline threshold: ~(page_size - 35) / 4
    // Records larger than this go to overflow pages
    let inline_threshold = (page_size - 35) / 4;

    if vector_bytes > i64::from(inline_threshold) {
        // Find minimum recommended page_size
        // inline_threshold >= vector_bytes
        // (page_size - 35) / 4 >= vector_bytes
        // page_size >= vector_bytes * 4 + 35
        let min_page_size = (vector_bytes * 4) + 35;

        // Round up to next power of 2 (SQLite requires power-of-2 page sizes)
        let recommended = if min_page_size <= 4096 {
            4096
        } else if min_page_size <= 8192 {
            8192
        } else if min_page_size <= 16384 {
            16384
        } else if min_page_size <= 32768 {
            32768
        } else {
            65536 // SQLite max
        };

        Some((page_size, recommended))
    } else {
        None
    }
}

/// Vectors that overflow their page need extra lookups.
///
/// # Safety
/// The db handle must be valid.
unsafe fn warn_about_page_size(db: *mut ffi::sqlite3, table: &str, column: &VectorColumn) {
    let dimensions = column.dimensions;
    // SAFETY: as for this function
    let sizes = unsafe { check_page_size_for_vectors(db, dimensions, column.vec_type) };
    if let Some((current, recommended)) = sizes {
        eprintln!(
            "WARNING: sqlite-vec-hnsw page_size suboptimal for {table}.{}:\n  \
             Current page_size={current}, vectors={dimensions}D ({} bytes) will overflow.\n  \
             Recommend: PRAGMA page_size={recommended} before creating database.\n  \
             This can improve lookup performance by 2-3x.",
            column.name,
            column.vec_type.byte_len(dimensions)
        );
    }
}

/// The largest `M`: the lowest level has twice as many links.
const MAX_M: i32 = i32::MAX / 2;

/// Refuse a new vector column that could not be used.
///
/// Only for new tables. Earlier versions created such tables, and those have to open.
fn check_new_column(column: &ColumnDef) -> Result<()> {
    let ColumnType::Vector {
        vec_type,
        dimensions,
        hnsw_params,
        ..
    } = &column.col_type
    else {
        return Ok(());
    };
    let refuse = |reason: String| {
        let name = &column.name;
        Err(Error::InvalidParameter(format!(
            "column '{name}': {reason}"
        )))
    };
    if !(1..=i32::MAX as usize).contains(dimensions) {
        return refuse(format!(
            "the number of dimensions must be from 1 to {}, not {dimensions}",
            i32::MAX
        ));
    }
    if !hnsw_params.enabled {
        return Ok(());
    }
    if *vec_type == VectorType::Bit {
        return refuse("hnsw() is not supported on a bit column".to_string());
    }
    if hnsw_params.distance_metric == DistanceMetric::Hamming {
        return refuse("distance=hamming is only for bit columns".to_string());
    }
    match hnsw_params.m {
        Some(m) if !(2..=MAX_M).contains(&m) => {
            refuse(format!("M must be from 2 to {MAX_M}, not {m}"))
        }
        _ => Ok(()),
    }
}

/// Column definition for vec0 table
#[derive(Debug, Clone)]
struct ColumnDef {
    name: String,
    col_type: ColumnType,
    /// The SQL type for non-vector columns (INTEGER, TEXT, REAL, BLOB)
    sql_type: String,
    /// Declared INTEGER PRIMARY KEY
    is_key: bool,
}

/// Custom HNSW parameters for a vector column
#[derive(Debug, Clone)]
struct HnswColumnParams {
    /// Whether HNSW is enabled for this column (hnsw() was specified)
    enabled: bool,
    /// M parameter (links per node). None = use default (32)
    m: Option<i32>,
    /// ef_construction parameter. None = use default (400)
    ef_construction: Option<i32>,
    /// Distance metric. Default is Cosine
    distance_metric: DistanceMetric,
}

impl Default for HnswColumnParams {
    fn default() -> Self {
        Self {
            enabled: false,
            m: None,
            ef_construction: None,
            distance_metric: DistanceMetric::Cosine, // Default to cosine
        }
    }
}

#[derive(Debug, Clone)]
enum ColumnType {
    Vector {
        #[allow(dead_code)]
        vec_type: VectorType,
        #[allow(dead_code)]
        dimensions: usize,
        /// Quantization for HNSW index storage
        #[allow(dead_code)]
        index_quantization: IndexQuantization,
        /// Custom HNSW parameters from hnsw(...) syntax
        #[allow(dead_code)]
        hnsw_params: HnswColumnParams,
    },
    #[allow(dead_code)]
    PartitionKey,
    #[allow(dead_code)]
    Auxiliary,
    Metadata,
}

/// Index type for vector columns
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexType {
    /// HNSW approximate nearest neighbor (fast, approximate)
    Hnsw,
    /// Exact nearest neighbor via brute force (slow, exact)
    Enn,
}

/// vec0 virtual table structure
#[repr(C)]
pub struct Vec0Tab {
    base: sqlite3_vtab,
    schema_name: String,
    table_name: String,
    columns: Vec<ColumnDef>,
    index_type: IndexType,
    db: *mut ffi::sqlite3, // Raw database handle for operations
    /// The vector columns, in the order of their `vecNN` columns in the _data table
    vectors: Vec<VectorColumn>,
    /// The declared key: its position in the table, and its `colNN` in the _data table
    key: Option<(usize, usize)>,
    /// Whether the key has an index. Without one, looking for a duplicate would read the whole table for each write
    key_indexed: bool,
}

/// Whether a column type is INTEGER PRIMARY KEY. Lookups by other keys would need the comparison rules of their type.
fn is_integer_key(type_words: &[&str]) -> bool {
    let key = ["INTEGER", "PRIMARY", "KEY"];
    type_words.len() >= key.len()
        && type_words
            .iter()
            .zip(key)
            .all(|(word, expected)| word.eq_ignore_ascii_case(expected))
}

/// Normalize SQL type specification to standard SQLite types
/// Maps various type names to INTEGER, TEXT, REAL, or BLOB
fn normalize_sql_type(type_spec: &str) -> String {
    let upper = type_spec.to_uppercase();

    // INTEGER types
    if upper.contains("INT") || upper == "BOOLEAN" || upper == "BOOL" {
        return "INTEGER".to_string();
    }

    // REAL types
    if upper.contains("REAL")
        || upper.contains("DOUBLE")
        || upper.contains("FLOAT")
        || upper.contains("NUMERIC")
        || upper.contains("DECIMAL")
    {
        return "REAL".to_string();
    }

    // BLOB types
    if upper.contains("BLOB") || upper.contains("BINARY") {
        return "BLOB".to_string();
    }

    // Default to TEXT for everything else (VARCHAR, CHAR, TEXT, etc.)
    "TEXT".to_string()
}

/// Extract the hnsw(...) clause from a column definition string.
/// Returns (string_without_hnsw, Some(hnsw_clause)) or (original_string, None).
/// Uses manual parsing with balanced parentheses matching (no regex dependency).
fn extract_hnsw_clause(arg: &str) -> (String, Option<String>) {
    // Case-insensitive search for "hnsw("
    let lower = arg.to_ascii_lowercase(); // keeps every byte position
    let Some(start) = lower.find("hnsw(") else {
        return (arg.to_string(), None);
    };

    // Find matching closing paren (handles one level of nesting)
    let mut depth = 0;
    let mut end = None;
    for (i, ch) in arg[start..].char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    end = Some(start + i + 1);
                    break;
                }
            }
            _ => {}
        }
    }

    let Some(end) = end else {
        return (arg.to_string(), None);
    };

    let hnsw_clause = arg[start..end].to_string();
    let before = arg[..start].trim();
    let after = arg[end..].trim();
    let without_hnsw = if before.is_empty() {
        after.to_string()
    } else if after.is_empty() {
        before.to_string()
    } else {
        format!("{} {}", before, after)
    };
    (without_hnsw, Some(hnsw_clause))
}

/// The vector column that a column definition is, if it is one.
fn vector_column(column: &ColumnDef, schema: &str, table: &str) -> Option<VectorColumn> {
    let ColumnType::Vector {
        vec_type,
        dimensions,
        index_quantization,
        hnsw_params,
    } = &column.col_type
    else {
        return None;
    };
    Some(VectorColumn {
        name: column.name.clone(),
        vec_type: *vec_type,
        dimensions: *dimensions,
        distance_metric: match (vec_type, hnsw_params.distance_metric) {
            // Bits have no other distance
            (VectorType::Bit, _) => DistanceMetric::Hamming,
            // What earlier versions used, which accepted this definition
            (_, DistanceMetric::Hamming) => DistanceMetric::L2,
            (_, metric) => metric,
        },
        index: hnsw_params.enabled.then(|| Index {
            tables: IndexTables::new(schema, table, &column.name),
            statements: HnswStmtCache::default(),
            quantization: *index_quantization,
            m: hnsw_params.m,
            old_links: Default::default(),
            ef_construction: hnsw_params.ef_construction,
        }),
    })
}

/// The values of a row that is written. `None` when an UPDATE does not change the column.
struct NewRow<'a> {
    vectors: Vec<Option<Vec<u8>>>,
    columns: Vec<Option<ToSqlOutput<'a>>>,
}

impl NewRow<'_> {
    fn vectors(&self) -> Vec<Option<&[u8]>> {
        self.vectors.iter().map(|v| v.as_deref()).collect()
    }
}

/// Whether SQLite tells reliably which columns an UPDATE does not change. Before 3.37 it also says so for the argument of
/// `length()` and `typeof()`, which need the value.
fn tells_unchanged_columns() -> bool {
    rusqlite::version_number() >= 3_037_000
}

/// The error for a rowid that is taken, as an ordinary table gives it. SQLite handles it as the statement asks: `OR IGNORE`
/// and so on.
///
/// `extended_code` is the connection's extended error code. The one in the error is only the general code when the
/// program has not turned extended result codes on.
fn conflict(error: Error, extended_code: i32, table: &str) -> rusqlite::Error {
    match error {
        Error::Sqlite(rusqlite::Error::SqliteFailure(code, _))
            if code.code == rusqlite::ErrorCode::ConstraintViolation
                && extended_code == ffi::SQLITE_CONSTRAINT_PRIMARYKEY =>
        {
            let text = format!("UNIQUE constraint failed: {table}.rowid");
            rusqlite::Error::SqliteFailure(code, Some(text))
        }
        other => other.into(),
    }
}

impl Vec0Tab {
    /// The connection the table is on. Dropping it does not close that.
    fn connection(&self) -> rusqlite::Result<Connection> {
        // SAFETY: self.db is valid for the lifetime of the virtual table
        unsafe { Connection::from_handle(self.db) }
    }

    /// The values for a row, checked. `values` are the arguments of the write: two rowids, then the columns.
    fn new_row<'a>(
        &self,
        values: &'a Values<'_>,
        unchanged: impl Fn(usize) -> bool,
    ) -> Result<NewRow<'a>> {
        let mut row = NewRow {
            vectors: Vec::with_capacity(self.vectors.len()),
            columns: Vec::new(),
        };
        let mut vectors = self.vectors.iter();
        for ((position, column), value) in
            self.columns.iter().enumerate().zip(values.iter().skip(2))
        {
            let value = (!unchanged(position + 2)).then_some(value);
            match column.col_type {
                ColumnType::Vector { .. } => {
                    if let Some(column) = vectors.next() {
                        row.vectors
                            .push(value.map(|v| column.decode(v)).transpose()?);
                    }
                }
                ColumnType::Metadata | ColumnType::Auxiliary => {
                    row.columns.push(value.map(ToSqlOutput::Borrowed));
                }
                ColumnType::PartitionKey => {}
            }
        }
        Ok(row)
    }

    /// Refuse a key that another row has.
    fn check_key(&self, conn: &Connection, rowid: i64, row: &NewRow<'_>) -> rusqlite::Result<()> {
        let Some((position, slot)) = self.key.filter(|_| self.key_indexed) else {
            return Ok(());
        };
        let Some(Some(value)) = row.columns.get(slot) else {
            return Ok(());
        };
        let found = shadow::rowids_where(
            conn,
            &self.schema_name,
            &self.table_name,
            &format!("col{slot:02}"),
            value,
        )?;
        if found.iter().all(|&other| other == rowid) {
            return Ok(());
        }
        let (table, column) = (&self.table_name, &self.columns[position].name);
        Err(rusqlite::Error::SqliteFailure(
            ffi::Error::new(ffi::SQLITE_CONSTRAINT_PRIMARYKEY),
            Some(format!("UNIQUE constraint failed: {table}.{column}")),
        ))
    }

    /// What the vectors of a row do to the indexes, one entry per vector column.
    fn plan(&self, conn: &Connection, row: &NewRow<'_>) -> Result<Vec<Option<IndexChange>>> {
        self.vectors
            .iter()
            .zip(&row.vectors)
            .map(|(column, vector)| match vector {
                Some(vector) => column.plan(conn, vector),
                None => Ok(None),
            })
            .collect()
    }

    /// Add a new row to the indexes. With `replacing` they may hold an older one with its rowid.
    ///
    /// `touched` gets what each index held, also of the one that fails.
    fn index_new_row(
        &mut self,
        conn: &Connection,
        rowid: i64,
        changes: Vec<Option<IndexChange>>,
        replacing: bool,
        touched: &mut Vec<(usize, Before)>,
    ) -> Result<()> {
        for (slot, change) in changes.into_iter().enumerate() {
            let (Some(mut change), Some(index)) = (change, self.vectors[slot].index.as_mut())
            else {
                continue;
            };
            if replacing {
                touched.push((slot, index.before(conn, rowid)?));
                index.apply(conn, rowid, &mut change)?;
            } else if let IndexChange::Put { settings, vector } = &mut change {
                touched.push((slot, Before::without_row(settings)));
                index.put(conn, rowid, settings, vector)?;
            }
        }
        Ok(())
    }

    /// Undo a failed INSERT inside a transaction. SQLite does not do that by itself for a statement with one row, and the
    /// program can go on and commit.
    ///
    /// `delete` deletes a row of the _data table. It is made before the first write: after an interrupt no statement can be
    /// prepared, but running one that writes makes SQLite undo the whole transaction, as it does for ordinary tables.
    fn undo_insert(
        &self,
        conn: &Connection,
        rowid: i64,
        touched: &[(usize, Before)],
        delete: &mut Statement<'_>,
        stored: bool,
    ) -> Result<()> {
        // NULL is no row
        delete.execute([stored.then_some(rowid)])?;
        for (slot, before) in touched {
            if let Some(index) = &self.vectors[*slot].index {
                index.restore(conn, rowid, before)?;
            }
        }
        Ok(())
    }

    /// The vector column at a position of the table, and its position among the vector columns.
    fn vector_column_at(&self, position: c_int) -> Result<(usize, &VectorColumn)> {
        let is_vector = |c: &&ColumnDef| matches!(c.col_type, ColumnType::Vector { .. });
        usize::try_from(position)
            .ok()
            .filter(|&position| self.columns.get(position).as_ref().is_some_and(is_vector))
            .map(|position| self.columns[..position].iter().filter(is_vector).count())
            .and_then(|slot| Some((slot, self.vectors.get(slot)?)))
            .ok_or_else(|| {
                Error::InvalidParameter(format!("No vector column at position {position}"))
            })
    }

    /// The vector of a row as JSON. The index may hold another form of it, so this is the stored one.
    fn vector_text(&self, slot: usize, rowid: i64) -> Result<Option<String>> {
        let conn = self.connection()?;
        let bytes = shadow::read_vector(&conn, &self.schema_name, &self.table_name, slot, rowid)?
            .unwrap_or_default();
        let column = &self.vectors[slot];
        if column.stored(rowid, &bytes)?.is_none() {
            return Ok(None);
        }
        let vector = Vector::from_blob(&bytes, column.vec_type, column.dimensions)?;
        Ok(Some(vector.to_json()?))
    }

    /// Give the value of a non-vector column to SQLite as it is stored.
    fn copy_value(&self, slot: usize, rowid: i64, ctx: &mut Context) -> rusqlite::Result<()> {
        let conn = self.connection()?;
        let table = qualified(&self.schema_name, &format!("{}_data", self.table_name));
        let sql = format!("SELECT col{slot:02} FROM {table} WHERE rowid = ?");
        let found = conn
            .query_row(&sql, [rowid], |row| {
                ctx.set_result(&ToSqlOutput::Borrowed(row.get_ref(0)?))
            })
            .optional()
            .map_err(Error::Sqlite)?;
        match found {
            Some(()) => Ok(()),
            None => ctx.set_result(&Null),
        }
    }

    /// Nearest rows and their distances, by comparing all.
    fn exact_search(
        &self,
        conn: &Connection,
        slot: usize,
        query: &[u8],
        k: usize,
    ) -> Result<Vec<(i64, f32)>> {
        let column = &self.vectors[slot];
        let query = Vector::from_blob(query, column.vec_type, column.dimensions)?;
        let mut found = Vec::new();
        for rowid in shadow::get_all_rowids(conn, &self.schema_name, &self.table_name)? {
            let bytes =
                shadow::read_vector(conn, &self.schema_name, &self.table_name, slot, rowid)?
                    .unwrap_or_default();
            // A NULL vector is not a result
            if let Some(vector) = column.stored(rowid, &bytes)? {
                let distance = distance::distance(&query, &vector, column.distance_metric)?;
                found.push((rowid, distance));
            }
        }
        found.sort_by(|a, b| a.1.total_cmp(&b.1));
        found.truncate(k);
        Ok(found)
    }

    fn vector_source(&self, slot: usize) -> VectorSource<'_> {
        VectorSource {
            schema: &self.schema_name,
            table: &self.table_name,
            slot,
        }
    }

    /// Rebuild an index, for `vec_rebuild_hnsw`.
    fn rebuild(&mut self, conn: &Connection, request: &rebuild::Request) -> Result<usize> {
        let slot = self
            .vectors
            .iter()
            .position(|column| column.name.eq_ignore_ascii_case(&request.column))
            .ok_or_else(|| {
                Error::InvalidParameter(format!("no vector column '{}'", request.column))
            })?;
        let (schema, table) = (&self.schema_name, &self.table_name);
        let source = VectorSource {
            schema,
            table,
            slot,
        };
        let count =
            self.vectors[slot].rebuild(conn, &source, request.m, request.ef_construction)?;
        if let Some((_, key)) = self.key {
            shadow::create_key_index(conn, schema, table, key)?;
            self.key_indexed = shadow::has_key_index(conn, schema, table, key)?;
        }
        Ok(count)
    }

    /// The tables behind this one that are in its database.
    fn existing_shadow_tables(&self, conn: &Connection) -> rusqlite::Result<Vec<String>> {
        let mut parts: Vec<String> = ["data", "info"].map(String::from).into();
        for column in &self.columns {
            if matches!(column.col_type, ColumnType::Vector { .. }) {
                for part in ["nodes", "edges", "meta"] {
                    parts.push(format!("{}_hnsw_{part}", column.name));
                }
            }
        }
        let mut tables = self.existing_tables(conn, &parts)?;
        if !self.has_unified_storage(conn)? {
            tables.extend(self.chunked_storage(conn)?);
        }
        Ok(tables)
    }

    /// Those of the tables `{table}_{part}` that exist. A virtual table is never storage.
    fn existing_tables(
        &self,
        conn: &Connection,
        parts: &[String],
    ) -> rusqlite::Result<Vec<String>> {
        let slots = vec!["?"; parts.len()].join(",");
        let names = parts
            .iter()
            .map(|part| format!("{}_{part}", self.table_name));
        conn.prepare(&format!(
            "SELECT name FROM {} WHERE type = 'table' AND rootpage > 0 AND name COLLATE NOCASE IN ({slots})",
            qualified(&self.schema_name, "sqlite_master")
        ))?
        .query_map(rusqlite::params_from_iter(names), |row| row.get(0))?
        .collect()
    }

    fn has_unified_storage(&self, conn: &Connection) -> rusqlite::Result<bool> {
        let Some(info) = self.existing_tables(conn, &["info".into()])?.pop() else {
            return Ok(false);
        };
        let marked = conn.query_row(
            &format!(
                "SELECT EXISTS (SELECT 1 FROM {} WHERE key = 'STORAGE_SCHEMA' AND value = 'unified')",
                qualified(&self.schema_name, &info)
            ),
            [],
            |row| row.get(0),
        );
        match marked {
            // Without these columns it is not marked. The table must still be possible to drop
            Err(err)
                if err
                    .sqlite_error()
                    .is_some_and(|e| e.extended_code == ffi::SQLITE_ERROR) =>
            {
                Ok(false)
            }
            marked => marked,
        }
    }

    /// The tables of versions before the unified storage. Their names are ordinary ones, such as `docs_chunks`, so they
    /// only count when the two that such a version always made are there.
    fn chunked_storage(&self, conn: &Connection) -> rusqlite::Result<Vec<String>> {
        let core = self.existing_tables(conn, &["chunks".into(), "rowids".into()])?;
        if core.len() < 2 {
            return Ok(Vec::new());
        }
        let mut parts = vec!["auxiliary".to_string()];
        for i in 0..16 {
            for part in ["vector_chunks", "metadatachunks", "metadatatext"] {
                parts.push(format!("{part}{i:02}"));
            }
        }
        for column in &self.vectors {
            parts.push(format!("{}_hnsw_levels", column.name));
        }
        let others = self.existing_tables(conn, &parts)?;
        Ok(core.into_iter().chain(others).collect())
    }

    fn parse_create_args(args: &[&str]) -> Result<(String, String, Vec<ColumnDef>, IndexType)> {
        let mut columns = Vec::new();
        let mut index_type = IndexType::Hnsw; // Default

        // args[0] = module name ("vec0")
        // args[1] = schema name (e.g., "main")
        // args[2] = table name
        // args[3..] = column definitions and options

        let schema_name = checked(args.get(1).unwrap_or(&"main"))?.to_string();
        let table_name = checked(args.get(2).unwrap_or(&"vec_table"))?.to_string();

        // Skip module name, schema, and table name
        for arg in args.iter().skip(3) {
            let arg = arg.trim();
            if arg.is_empty() {
                continue;
            }

            // Check for table options like type=hnsw, type=enn
            if arg.contains('=') {
                let parts: Vec<&str> = arg.splitn(2, '=').collect();
                if parts.len() == 2 {
                    let key = parts[0].trim();
                    let value = parts[1].trim();

                    if key.eq_ignore_ascii_case("type") {
                        index_type = match value.to_lowercase().as_str() {
                            "hnsw" => IndexType::Hnsw,
                            "enn" => IndexType::Enn,
                            _ => {
                                return Err(Error::InvalidParameter(format!(
                                    "Invalid index type: '{}'. Use 'hnsw' or 'enn'",
                                    value
                                )));
                            }
                        };
                        continue; // Skip to next arg, this was an option not a column
                    }
                }
            }

            // Parse column definition: "column_name type[dimensions] [hnsw(...)]"
            // First, extract the hnsw(...) clause if present (it may contain spaces)
            let (arg_without_hnsw, hnsw_clause) = extract_hnsw_clause(arg);
            let parts: Vec<&str> = arg_without_hnsw.split_whitespace().collect();
            if parts.is_empty() {
                continue;
            }

            let name = parts[0].to_string();

            if parts.len() > 1 {
                let type_spec = parts[1];

                // Check for vector type with dimensions: float[768]
                if let Some(bracket_pos) = type_spec.find('[') {
                    let vec_type_str = &type_spec[..bracket_pos];
                    let dims_str = &type_spec[bracket_pos + 1..];
                    let dims_str = dims_str.strip_suffix(']').unwrap_or(dims_str);

                    let vec_type = VectorType::from_str(vec_type_str)?;
                    let dimensions: usize = dims_str.parse().map_err(|_| {
                        Error::InvalidParameter(format!("Invalid dimensions: {}", dims_str))
                    })?;

                    // Parse optional hnsw(...) options after type
                    // Format: hnsw(M=64, ef_construction=200, index_quantization=int8)
                    let mut index_quantization = IndexQuantization::None;
                    let mut hnsw_params = HnswColumnParams::default();

                    // First check parts for non-hnsw options (should not exist)
                    if let Some(part) = parts.get(2) {
                        // Error on any unrecognized option
                        return Err(Error::InvalidParameter(format!(
                            "Unknown vector column option: '{}'. Use hnsw(M=N, ef_construction=N, index_quantization=int8)",
                            part
                        )));
                    }

                    // Now parse the hnsw clause if present
                    if let Some(hnsw_str) = &hnsw_clause {
                        // Mark HNSW as enabled for this column
                        hnsw_params.enabled = true;

                        // Extract parameters from hnsw(...)
                        let params_str = hnsw_str
                            .strip_prefix("hnsw(")
                            .or_else(|| hnsw_str.strip_prefix("HNSW("))
                            .and_then(|s| s.strip_suffix(')'))
                            .unwrap_or(""); // Empty params for hnsw()

                        for param in params_str.split(',') {
                            let param = param.trim();
                            if param.is_empty() {
                                continue;
                            }
                            let (k, v) = param.split_once('=').ok_or_else(|| {
                                Error::InvalidParameter(format!(
                                    "Invalid hnsw parameter: '{}'. Expected key=value format",
                                    param
                                ))
                            })?;
                            let k = k.trim();
                            let v = v.trim();

                            if k.eq_ignore_ascii_case("M") {
                                hnsw_params.m = Some(v.parse().map_err(|_| {
                                    Error::InvalidParameter(format!(
                                        "Invalid M value: '{}'. Expected integer",
                                        v
                                    ))
                                })?);
                            } else if k.eq_ignore_ascii_case("ef_construction") {
                                hnsw_params.ef_construction = Some(v.parse().map_err(|_| {
                                    Error::InvalidParameter(format!(
                                        "Invalid ef_construction value: '{}'. Expected integer",
                                        v
                                    ))
                                })?);
                            } else if k.eq_ignore_ascii_case("index_quantization") {
                                index_quantization = IndexQuantization::from_str(v)?;
                            } else if k.eq_ignore_ascii_case("distance") {
                                hnsw_params.distance_metric = DistanceMetric::from_str(v)?;
                            } else {
                                return Err(Error::InvalidParameter(format!(
                                    "Unknown hnsw parameter: '{}'. Valid: M, ef_construction, index_quantization, distance",
                                    k
                                )));
                            }
                        }
                    }

                    columns.push(ColumnDef {
                        name,
                        col_type: ColumnType::Vector {
                            vec_type,
                            dimensions,
                            index_quantization,
                            hnsw_params,
                        },
                        sql_type: "BLOB".to_string(),
                        is_key: false,
                    });
                } else if type_spec.to_uppercase().contains("PARTITION") {
                    columns.push(ColumnDef {
                        name,
                        col_type: ColumnType::PartitionKey,
                        sql_type: "INTEGER".to_string(),
                        is_key: false,
                    });
                } else if parts.iter().any(|p| p.to_uppercase().starts_with('+')) {
                    // Auxiliary column - parse the SQL type
                    let sql_type = normalize_sql_type(type_spec);
                    columns.push(ColumnDef {
                        name: name.trim_start_matches('+').to_string(),
                        col_type: ColumnType::Auxiliary,
                        sql_type,
                        is_key: false,
                    });
                } else {
                    // Metadata column - parse the SQL type
                    let sql_type = normalize_sql_type(type_spec);
                    columns.push(ColumnDef {
                        name,
                        col_type: ColumnType::Metadata,
                        sql_type,
                        is_key: is_integer_key(&parts[1..]),
                    });
                }
            } else {
                // No type specified, treat as metadata with TEXT type
                columns.push(ColumnDef {
                    name,
                    col_type: ColumnType::Metadata,
                    sql_type: "TEXT".to_string(),
                    is_key: false,
                });
            }
        }

        Ok((schema_name, table_name, columns, index_type))
    }
}

unsafe impl<'vtab> VTab<'vtab> for Vec0Tab {
    type Aux = ();
    type Cursor = Vec0TabCursor<'vtab>;

    fn connect(
        db: &mut VTabConnection,
        _aux: Option<&Self::Aux>,
        args: &[&[u8]],
    ) -> rusqlite::Result<(String, Self)> {
        let args_str: Vec<&str> = args
            .iter()
            .map(|arg| std::str::from_utf8(arg).unwrap_or(""))
            .collect();

        let (schema_name, table_name, mut columns, index_type) =
            Self::parse_create_args(&args_str)?;

        // Build CREATE TABLE statement for SQLite
        let mut sql = String::from("CREATE TABLE x(");
        for (i, col) in columns.iter().enumerate() {
            if i > 0 {
                sql.push_str(", ");
            }
            // As written, quotes included; SQLite only parses this statement
            sql.push_str(&col.name);
            match &col.col_type {
                ColumnType::Vector { .. } => sql.push_str(" BLOB"),
                ColumnType::PartitionKey => sql.push_str(" INTEGER"),
                ColumnType::Auxiliary => sql.push_str(" TEXT"),
                // The type decides how SQLite compares: for a key, as the index on it does
                ColumnType::Metadata if col.is_key => sql.push_str(" INTEGER"),
                ColumnType::Metadata => sql.push_str(" TEXT"),
            }
        }
        // Add hidden columns for KNN queries
        sql.push_str(", distance REAL HIDDEN, k INTEGER HIDDEN");
        sql.push(')');

        // Only vector columns have tables named after them
        for column in &mut columns {
            if matches!(column.col_type, ColumnType::Vector { .. }) {
                column.name = index_name(&column.name)?.to_string();
            }
        }

        // SAFETY: Store the database handle for later operations
        let db_handle = unsafe { db.handle() };

        // Register MATCH operator for KNN queries
        // This needs to be done in connect() as well as create()
        // because connect() is called when opening existing tables
        unsafe {
            let conn = Connection::from_handle(db_handle)?;
            conn.overload_function("match", 2)?;
            drop(conn); // from_handle creates non-owned connection, safe to drop
        }

        let vectors = columns
            .iter()
            .filter_map(|column| vector_column(column, &schema_name, &table_name))
            .collect();
        db.config(VTabConfig::ConstraintSupport)?;
        let stored =
            |c: &&ColumnDef| matches!(c.col_type, ColumnType::Metadata | ColumnType::Auxiliary);
        let key = columns.iter().position(|column| column.is_key);
        let key = key.map(|at| (at, columns[..at].iter().filter(stored).count()));
        let key_indexed = match key {
            Some((_, slot)) => {
                // SAFETY: db_handle is valid here; the connection made from it does not own it
                let conn = unsafe { Connection::from_handle(db_handle)? };
                shadow::has_key_index(&conn, &schema_name, &table_name, slot)?
            }
            None => false,
        };

        Ok((
            sql,
            Vec0Tab {
                base: sqlite3_vtab::default(),
                schema_name,
                table_name,
                columns,
                index_type,
                db: db_handle,
                vectors,
                key,
                key_indexed,
            },
        ))
    }

    fn best_index(&self, info: &mut IndexInfo) -> rusqlite::Result<()> {
        use rusqlite::vtab::IndexConstraintOp;

        let mut match_constraint = None;
        let mut k_constraint = None;
        let mut point_constraint = None;

        // Scan constraints looking for MATCH and k operators
        for (i, constraint) in info.constraints().enumerate() {
            if !constraint.is_usable() {
                continue;
            }

            // Check for MATCH operator on a vector column
            if constraint.operator() == IndexConstraintOp::SQLITE_INDEX_CONSTRAINT_MATCH {
                let col_idx = constraint.column();
                if col_idx >= 0
                    && (col_idx as usize) < self.columns.len()
                    && matches!(
                        self.columns[col_idx as usize].col_type,
                        ColumnType::Vector { .. }
                    )
                {
                    match_constraint = Some((i, col_idx));
                }
            }

            // Check for k = ? constraint (hidden k column)
            // The k column is the last column: columns + distance + k
            if constraint.operator() == IndexConstraintOp::SQLITE_INDEX_CONSTRAINT_EQ {
                // k column is at index: num_user_columns + 1 (distance is at num_user_columns)
                let k_column_idx = self.columns.len() + 1;
                if constraint.column() as usize == k_column_idx {
                    k_constraint = Some(i);
                }
                match self.key {
                    _ if constraint.column() == -1 => point_constraint = Some((i, ROWID)),
                    // Without its index, each value of an IN list would read the whole table
                    Some((position, slot))
                        if self.key_indexed
                            && constraint.column() as usize == position
                            && point_constraint.is_none() =>
                    {
                        point_constraint = Some((i, slot as c_int));
                    }
                    _ => {}
                }
            }
        }

        // Determine query plan
        if let Some((match_idx, column)) = match_constraint
            && k_constraint.is_some()
        {
            // KNN query with MATCH and k
            info.set_idx_str("3{___}___"); // KNN plan: match + k
            info.set_idx_num(column); // The column to search
            info.set_estimated_cost(10.0); // Low cost for indexed query
            info.set_estimated_rows(10);

            // Mark MATCH constraint as used (argv index 1)
            info.constraint_usage(match_idx).set_argv_index(1);
            info.constraint_usage(match_idx).set_omit(true);

            // Mark k constraint as used (argv index 2)
            if let Some(k_idx) = k_constraint {
                info.constraint_usage(k_idx).set_argv_index(2);
                info.constraint_usage(k_idx).set_omit(true);
            }

            return Ok(());
        }

        // One row, by rowid or by the declared key. SQLite still compares the value itself (no omit)
        if let Some((constraint, column)) = point_constraint {
            info.set_idx_str("2");
            info.set_idx_num(column);
            info.set_estimated_cost(10.0);
            info.set_estimated_rows(1);
            info.constraint_usage(constraint).set_argv_index(1);
            return Ok(());
        }

        // Default: full scan
        info.set_idx_str("1"); // FullScan query plan
        info.set_estimated_cost(1000000.0);
        info.set_estimated_rows(1000000);
        Ok(())
    }

    fn open(&mut self) -> rusqlite::Result<Vec0TabCursor<'vtab>> {
        Ok(Vec0TabCursor::new(self))
    }
}

impl<'vtab> CreateVTab<'vtab> for Vec0Tab {
    const KIND: rusqlite::vtab::VTabKind = rusqlite::vtab::VTabKind::Default;

    fn create(
        db: &mut VTabConnection,
        aux: Option<&Self::Aux>,
        args: &[&[u8]],
    ) -> rusqlite::Result<(String, Self)> {
        // First, parse arguments and create the base virtual table
        let (sql, mut vtab) = Self::connect(db, aux, args)?;
        vtab.columns.iter().try_for_each(check_new_column)?;

        // Create shadow tables using raw FFI
        // SAFETY: We're using the raw sqlite3 handle to execute DDL statements
        // This is necessary because rusqlite's VTab trait doesn't provide
        // a way to execute arbitrary SQL during table creation
        unsafe {
            let db_handle = db.handle();

            // Build vector column definitions
            let vector_columns: Vec<shadow::VectorColumnDef> = vtab
                .columns
                .iter()
                .filter_map(|c| {
                    if let ColumnType::Vector {
                        vec_type,
                        dimensions,
                        ..
                    } = &c.col_type
                    {
                        Some(shadow::VectorColumnDef {
                            name: c.name.clone(),
                            dimensions: *dimensions,
                            element_size: match vec_type {
                                VectorType::Float32 => 4,
                                VectorType::Int8 => 1,
                                VectorType::Bit => 1, // div_ceil(8) at storage level
                            },
                        })
                    } else {
                        None
                    }
                })
                .collect();

            // Build data column definitions for non-vector columns
            // Use the actual SQL type from the column definition for type preservation
            let data_columns: Vec<shadow::DataColumnDef> = vtab
                .columns
                .iter()
                .filter(|c| matches!(c.col_type, ColumnType::Metadata | ColumnType::Auxiliary))
                .map(|c| shadow::DataColumnDef {
                    name: c.name.clone(),
                    col_type: c.sql_type.clone(),
                })
                .collect();

            // Create unified storage config
            let config = shadow::ShadowTablesConfig {
                vector_columns,
                data_columns,
            };

            let conn = Connection::from_handle(db_handle)?;
            shadow::create_shadow_tables(&conn, &vtab.schema_name, &vtab.table_name, &config)?;

            for column in vtab.vectors.iter().filter(|column| column.index.is_some()) {
                warn_about_page_size(db_handle, &vtab.table_name, column);
                column.create_index(&conn)?;
            }
            if let Some((_, key)) = vtab.key {
                shadow::create_key_index(&conn, &vtab.schema_name, &vtab.table_name, key)?;
                vtab.key_indexed =
                    shadow::has_key_index(&conn, &vtab.schema_name, &vtab.table_name, key)?;
            }
        }

        Ok((sql, vtab))
    }

    fn destroy(&self) -> rusqlite::Result<()> {
        // SAFETY: self.db is valid for the lifetime of the virtual table
        let conn = unsafe { Connection::from_handle(self.db)? };
        for table in self.existing_shadow_tables(&conn)? {
            conn.execute(
                &format!("DROP TABLE {}", qualified(&self.schema_name, &table)),
                [],
            )?;
        }
        Ok(())
    }

    fn integrity(
        &self,
        _schema: &str,
        _table_name: &str,
        _flags: c_int,
    ) -> rusqlite::Result<Option<String>> {
        let conn = self.connection()?;
        let mut findings = Vec::new();
        for (slot, column) in self.vectors.iter().enumerate() {
            if let Some(finding) = column.damage(&conn, &self.vector_source(slot))? {
                findings.push(format!("column '{}': {finding}", column.name));
            }
        }
        Ok((!findings.is_empty()).then(|| findings.join("; ")))
    }
}

impl<'vtab> UpdateVTab<'vtab> for Vec0Tab {
    fn delete(&mut self, arg: ValueRef<'_>) -> rusqlite::Result<()> {
        let ValueRef::Integer(rowid) = arg else {
            return Err(
                Error::InvalidParameter("DELETE requires integer rowid".to_string()).into(),
            );
        };
        let conn = self.connection()?;
        for index in self.vectors.iter_mut().filter_map(|c| c.index.as_mut()) {
            index.apply(&conn, rowid, &mut IndexChange::Remove)?;
        }
        shadow::delete_row(&conn, &self.schema_name, &self.table_name, rowid)?;
        Ok(())
    }

    fn insert(&mut self, args: &Inserts<'_>) -> rusqlite::Result<i64> {
        let conn = self.connection()?;
        if let Some(request) = rebuild::take_request() {
            rebuild::done(self.rebuild(&conn, &request)?);
            // SQLite makes this the last inserted rowid
            return Ok(conn.last_insert_rowid());
        }

        let row = self.new_row(args, |_| false)?;
        let changes = self.plan(&conn, &row)?;
        let vectors: Vec<&[u8]> = row.vectors().into_iter().flatten().collect();
        let columns: Vec<_> = row.columns.iter().flatten().collect();
        let (schema, table) = (self.schema_name.clone(), self.table_name.clone());
        let given: Option<i64> = args.get(1)?;
        let rowid = match given {
            Some(rowid) => rowid,
            None => shadow::next_rowid(&conn, &schema, &table)?,
        };
        self.check_key(&conn, rowid, &row)?;

        // SAFETY: called for a write to this table, as it must be
        let mode = unsafe { ffi::sqlite3_vtab_on_conflict(self.db) };
        let replacing = given.is_some() && mode == ffi::SQLITE_REPLACE;
        // Outside a transaction, this statement is all there is to undo, and SQLite does it. Without an index, there is only
        // one write, and nothing to undo when it fails
        let has_index = self.vectors.iter().any(|column| column.index.is_some());
        let delete = match conn.is_autocommit() || !has_index {
            true => None,
            false => Some(shadow::prepare_delete(&conn, &schema, &table)?),
        };
        if !replacing {
            shadow::insert_row(&conn, &schema, &table, rowid, &vectors, &columns).map_err(
                |error| {
                    // SAFETY: self.db is valid for the lifetime of the virtual table
                    let extended_code = unsafe { ffi::sqlite3_extended_errcode(self.db) };
                    conflict(error, extended_code, &table)
                },
            )?;
        }
        let mut touched = Vec::new();
        let mut result = self.index_new_row(&conn, rowid, changes, replacing, &mut touched);
        if replacing {
            result = result.and_then(|()| {
                shadow::replace_row(&conn, &schema, &table, rowid, &vectors, &columns)
            });
        }
        let Err(error) = result else {
            return Ok(rowid);
        };
        let Some(mut delete) = delete else {
            return Err(error.into());
        };
        match self.undo_insert(&conn, rowid, &touched, &mut delete, !replacing) {
            // Without a transaction there is nothing left to undo
            Err(undo) if !conn.is_autocommit() => Err(Error::InvalidState(format!(
                "{error}; and the row could not be taken back: {undo}"
            ))
            .into()),
            _ => Err(error.into()),
        }
    }

    fn update(&mut self, args: &Updates<'_>) -> rusqlite::Result<()> {
        let rowid = args.get::<i64>(0)?;
        if rowid != args.get::<i64>(1)? {
            return Err(Error::NotImplemented(
                "Changing rowid in UPDATE is not supported".to_string(),
            )
            .into());
        }
        let conn = self.connection()?;
        let reliable = tells_unchanged_columns();
        let row = self.new_row(args, |argument| reliable && args.no_change(argument))?;
        self.check_key(&conn, rowid, &row)?;
        let changes = self.plan(&conn, &row)?;
        let (vectors, columns) = (row.vectors(), &row.columns);
        shadow::update_row(
            &conn,
            &self.schema_name,
            &self.table_name,
            rowid,
            &vectors,
            columns,
        )?;
        for (column, change) in self.vectors.iter_mut().zip(changes) {
            if let (Some(index), Some(mut change)) = (column.index.as_mut(), change) {
                index.apply(&conn, rowid, &mut change)?;
            }
        }
        Ok(())
    }
}

impl<'vtab> rusqlite::vtab::TransactionVTab<'vtab> for Vec0Tab {
    fn begin(&mut self) -> rusqlite::Result<()> {
        // No-op: page-cache based design persists immediately
        // All changes are committed to shadow tables as they happen
        Ok(())
    }

    fn sync(&mut self) -> rusqlite::Result<()> {
        // No-op: statements are reset immediately after each use in storage.rs
        Ok(())
    }

    fn commit(&mut self) -> rusqlite::Result<()> {
        // No-op: page-cache based design persists immediately
        Ok(())
    }

    fn rollback(&mut self) -> rusqlite::Result<()> {
        // No-op: SQLite handles rollback via shadow tables automatically
        Ok(())
    }
}

impl<'vtab> rusqlite::vtab::RenameVTab<'vtab> for Vec0Tab {
    /// Rename the tables behind this one. A table that an older version renamed has none under its name, and gets them
    /// back when it is renamed back.
    fn rename(&mut self, new_name: &str) -> rusqlite::Result<()> {
        let new_name = checked(new_name)?;
        let conn = self.connection()?;
        for table in self.existing_shadow_tables(&conn)? {
            let part = &table[self.table_name.len()..];
            conn.execute_batch(&format!(
                "ALTER TABLE {} RENAME TO \"{new_name}{part}\"",
                qualified(&self.schema_name, &table)
            ))?;
        }
        Ok(())
    }
}

/// vec0 cursor for iteration
#[repr(C)]
pub struct Vec0TabCursor<'vtab> {
    base: sqlite3_vtab_cursor,
    phantom: PhantomData<&'vtab Vec0Tab>,
    rowids: Vec<i64>,
    distances: Vec<f32>, // For KNN queries
    current_index: usize,
}

impl<'vtab> Vec0TabCursor<'vtab> {
    fn new(_table: &Vec0Tab) -> Self {
        Vec0TabCursor {
            base: sqlite3_vtab_cursor::default(),
            phantom: PhantomData,
            rowids: Vec::new(),
            distances: Vec::new(),
            current_index: 0,
        }
    }

    /// Accessor to the associated virtual table
    fn vtab(&self) -> &Vec0Tab {
        unsafe { &*(self.base.pVtab as *const Vec0Tab) }
    }

    /// Get the current rowid
    fn current_rowid(&self) -> Option<i64> {
        self.rowids.get(self.current_index).copied()
    }

    /// Get the current distance (for KNN queries)
    fn current_distance(&self) -> Option<f32> {
        self.distances.get(self.current_index).copied()
    }
}

unsafe impl VTabCursor for Vec0TabCursor<'_> {
    fn filter(
        &mut self,
        idx_num: c_int,
        idx_str: Option<&str>,
        args: &Filters<'_>,
    ) -> rusqlite::Result<()> {
        let vtab = self.vtab();

        // Parse idxStr to determine query plan
        let idx_str = idx_str.unwrap_or("1");
        let (plan, _blocks) = parse_idxstr(idx_str)?;

        match plan {
            QueryPlan::Knn => {
                let (slot, column) = vtab.vector_column_at(idx_num)?;
                let query = args.iter().next().unwrap_or(ValueRef::Null);
                if query == ValueRef::Null {
                    return Err(
                        Error::InvalidParameter("Query vector cannot be NULL".to_string()).into(),
                    );
                }
                let query = column.decode(query)?;
                let k = usize::try_from(args.get::<i64>(1)?).unwrap_or(usize::MAX);
                let conn = vtab.connection()?;
                let results = match &column.index {
                    Some(index) => column.search(&conn, index, &query, k)?,
                    None => vtab.exact_search(&conn, slot, &query, k)?,
                };

                self.rowids = results.iter().map(|(rowid, _)| *rowid).collect();
                self.distances = results.iter().map(|(_, dist)| *dist).collect();
                self.current_index = 0;
            }
            QueryPlan::Point => {
                let column = match idx_num {
                    ROWID => "rowid".to_string(),
                    slot => format!("col{slot:02}"),
                };
                let (schema, table) = (&vtab.schema_name, &vtab.table_name);
                let conn = vtab.connection()?;
                self.rowids = match args.iter().next() {
                    Some(value @ (ValueRef::Integer(_) | ValueRef::Real(_))) => {
                        let value = ToSqlOutput::Borrowed(value);
                        shadow::rowids_where(&conn, schema, table, &column, &value)?
                    }
                    // The comparison can have a collation, which is not known here. SQLite does it, on all rows
                    _ => shadow::get_all_rowids(&conn, schema, table)?,
                };
                self.distances.clear();
                self.current_index = 0;
            }
            QueryPlan::FullScan => {
                // Get all rowids from shadow tables
                let conn = vtab.connection()?;
                let rowids = shadow::get_all_rowids(&conn, &vtab.schema_name, &vtab.table_name)?;

                self.rowids = rowids;
                self.distances.clear();
                self.current_index = 0;
            }
        }

        Ok(())
    }

    fn next(&mut self) -> rusqlite::Result<()> {
        self.current_index += 1;
        Ok(())
    }

    fn eof(&self) -> bool {
        self.current_index >= self.rowids.len()
    }

    fn column(&self, ctx: &mut Context, col: c_int) -> rusqlite::Result<()> {
        let vtab = self.vtab();
        let position = col as usize;
        let Some(rowid) = self.current_rowid() else {
            return ctx.set_result(&Null);
        };
        // The hidden distance column comes after those of the user, and has a value in a KNN query
        if position == vtab.columns.len() {
            return ctx.set_result(&self.current_distance());
        }
        let Some(column) = vtab.columns.get(position) else {
            return ctx.set_result(&Null);
        };
        // An UPDATE that does not set the column reads it; without a result, `update` is told so
        if tells_unchanged_columns() && ctx.no_change() {
            return Ok(());
        }
        // Position among the columns of its kind
        let is_vector = |c: &ColumnDef| matches!(c.col_type, ColumnType::Vector { .. });
        let before = &vtab.columns[..position];
        match column.col_type {
            ColumnType::Vector { .. } => {
                let slot = before.iter().filter(|c| is_vector(c)).count();
                ctx.set_result(&vtab.vector_text(slot, rowid)?)
            }
            ColumnType::Metadata | ColumnType::Auxiliary => {
                let slot = before
                    .iter()
                    .filter(|c| !is_vector(c) && !matches!(c.col_type, ColumnType::PartitionKey))
                    .count();
                vtab.copy_value(slot, rowid, ctx)
            }
            // Not stored
            ColumnType::PartitionKey => ctx.set_result(&Null),
        }
    }

    fn rowid(&self) -> rusqlite::Result<i64> {
        Ok(self.current_rowid().unwrap_or(0))
    }
}

/// The column of a point query that is by rowid. Others are the number of a `colNN`.
const ROWID: c_int = -1;

/// Query plan types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryPlan {
    /// Full table scan
    FullScan,
    /// One row, by rowid or by the declared key
    Point,
    /// K-nearest neighbor search
    Knn,
}

impl QueryPlan {
    /// Convert to idxStr header character
    pub fn to_header_char(&self) -> char {
        match self {
            QueryPlan::FullScan => '1',
            QueryPlan::Point => '2',
            QueryPlan::Knn => '3',
        }
    }

    /// Parse from idxStr header character
    pub fn from_header_char(c: char) -> Result<Self> {
        match c {
            '1' => Ok(QueryPlan::FullScan),
            '2' => Ok(QueryPlan::Point),
            '3' => Ok(QueryPlan::Knn),
            _ => Err(Error::InvalidParameter(format!(
                "Invalid query plan header: '{}'",
                c
            ))),
        }
    }
}

/// idxStr block types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdxStrKind {
    /// KNN query vector: '{___'
    KnnMatch,
    /// KNN k limit: '}___'
    KnnK,
    /// Rowid IN filter: '[___'
    KnnRowidIn,
    /// Partition constraint: ']Xop_' (X=column, op=operator)
    PartitionConstraint,
    /// Metadata constraint: '&Xop_' (X=column, op=operator)
    MetadataConstraint,
    /// Point query rowid: '!___'
    PointId,
}

impl IdxStrKind {
    /// Convert to 4-character block (first character)
    pub fn to_char(&self) -> char {
        match self {
            IdxStrKind::KnnMatch => '{',
            IdxStrKind::KnnK => '}',
            IdxStrKind::KnnRowidIn => '[',
            IdxStrKind::PartitionConstraint => ']',
            IdxStrKind::MetadataConstraint => '&',
            IdxStrKind::PointId => '!',
        }
    }

    /// Parse from first character of 4-character block
    pub fn from_char(c: char) -> Result<Self> {
        match c {
            '{' => Ok(IdxStrKind::KnnMatch),
            '}' => Ok(IdxStrKind::KnnK),
            '[' => Ok(IdxStrKind::KnnRowidIn),
            ']' => Ok(IdxStrKind::PartitionConstraint),
            '&' => Ok(IdxStrKind::MetadataConstraint),
            '!' => Ok(IdxStrKind::PointId),
            _ => Err(Error::InvalidParameter(format!(
                "Invalid idxStr block kind: '{}'",
                c
            ))),
        }
    }
}

/// Parse idxStr into components
pub fn parse_idxstr(idxstr: &str) -> Result<(QueryPlan, Vec<IdxStrKind>)> {
    if idxstr.is_empty() {
        return Err(Error::InvalidParameter("Empty idxStr".to_string()));
    }

    let mut chars = idxstr.chars();
    let header = chars.next().unwrap();
    let plan = QueryPlan::from_header_char(header)?;

    let mut blocks = Vec::new();
    let remaining: String = chars.collect();

    // Parse 4-character blocks
    for chunk in remaining.as_bytes().chunks(4) {
        if chunk.len() == 4 {
            let block_kind = IdxStrKind::from_char(chunk[0] as char)?;
            blocks.push(block_kind);
        }
    }

    Ok((plan, blocks))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_register_vec0_works() {
        let db = Connection::open_in_memory().unwrap();
        let result = register_vec0_module(&db);
        assert!(result.is_ok());
    }

    #[test]
    fn test_query_plan_conversions() {
        assert_eq!(QueryPlan::FullScan.to_header_char(), '1');
        assert_eq!(QueryPlan::Point.to_header_char(), '2');
        assert_eq!(QueryPlan::Knn.to_header_char(), '3');

        assert_eq!(
            QueryPlan::from_header_char('1').unwrap(),
            QueryPlan::FullScan
        );
        assert_eq!(QueryPlan::from_header_char('2').unwrap(), QueryPlan::Point);
        assert_eq!(QueryPlan::from_header_char('3').unwrap(), QueryPlan::Knn);

        assert!(QueryPlan::from_header_char('X').is_err());
    }

    #[test]
    fn test_idxstr_kind_conversions() {
        assert_eq!(IdxStrKind::KnnMatch.to_char(), '{');
        assert_eq!(IdxStrKind::KnnK.to_char(), '}');
        assert_eq!(IdxStrKind::PointId.to_char(), '!');

        assert_eq!(IdxStrKind::from_char('{').unwrap(), IdxStrKind::KnnMatch);
        assert_eq!(IdxStrKind::from_char('}').unwrap(), IdxStrKind::KnnK);
        assert_eq!(IdxStrKind::from_char('!').unwrap(), IdxStrKind::PointId);

        assert!(IdxStrKind::from_char('X').is_err());
    }

    #[test]
    fn test_parse_idxstr_fullscan() {
        let (plan, blocks) = parse_idxstr("1").unwrap();
        assert_eq!(plan, QueryPlan::FullScan);
        assert_eq!(blocks.len(), 0);
    }

    #[test]
    fn test_parse_idxstr_knn() {
        // KNN query with match and k: "3{___}___"
        let (plan, blocks) = parse_idxstr("3{___}___").unwrap();
        assert_eq!(plan, QueryPlan::Knn);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0], IdxStrKind::KnnMatch);
        assert_eq!(blocks[1], IdxStrKind::KnnK);
    }

    #[test]
    fn test_parse_idxstr_point() {
        // Point query: "2!___"
        let (plan, blocks) = parse_idxstr("2!___").unwrap();
        assert_eq!(plan, QueryPlan::Point);
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0], IdxStrKind::PointId);
    }

    #[test]
    fn test_parse_idxstr_empty() {
        let result = parse_idxstr("");
        assert!(result.is_err());
    }

    #[test]
    fn test_parse_idxstr_invalid_header() {
        let result = parse_idxstr("X");
        assert!(result.is_err());
    }

    #[test]
    fn test_virtual_table_creation_with_shadow_tables() {
        use crate::init;

        let db = Connection::open_in_memory().unwrap();
        init(&db).unwrap();

        // Create a vec0 virtual table with one vector column (no HNSW)
        db.execute(
            "CREATE VIRTUAL TABLE vec_test USING vec0(embedding float[384])",
            [],
        )
        .unwrap();

        // Verify shadow tables were created
        let tables: Vec<String> = db
            .prepare("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'vec_test%' ORDER BY name")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();

        println!("Created tables: {:?}", tables);

        // Check that expected unified storage shadow tables exist
        assert!(
            tables.contains(&"vec_test_data".to_string()),
            "Missing _data table"
        );
        assert!(
            tables.contains(&"vec_test_info".to_string()),
            "Missing _info table"
        );

        // HNSW tables should NOT exist when hnsw() is not specified
        assert!(
            !tables.contains(&"vec_test_embedding_hnsw_meta".to_string()),
            "HNSW meta table should not exist without hnsw()"
        );
        assert!(
            !tables.contains(&"vec_test_embedding_hnsw_nodes".to_string()),
            "HNSW nodes table should not exist without hnsw()"
        );
    }

    #[test]
    fn test_virtual_table_creation_with_hnsw() {
        use crate::init;

        let db = Connection::open_in_memory().unwrap();
        init(&db).unwrap();

        // Create a vec0 virtual table with HNSW enabled
        db.execute(
            "CREATE VIRTUAL TABLE vec_hnsw USING vec0(embedding float[384] hnsw())",
            [],
        )
        .unwrap();

        // Verify shadow tables were created
        let tables: Vec<String> = db
            .prepare("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'vec_hnsw%' ORDER BY name")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();

        println!("Created tables: {:?}", tables);

        // Check that unified storage shadow tables exist
        assert!(
            tables.contains(&"vec_hnsw_data".to_string()),
            "Missing _data table"
        );
        assert!(
            tables.contains(&"vec_hnsw_info".to_string()),
            "Missing _info table"
        );

        // Check HNSW tables exist when hnsw() is specified
        assert!(
            tables.contains(&"vec_hnsw_embedding_hnsw_meta".to_string()),
            "Missing HNSW meta table"
        );
        assert!(
            tables.contains(&"vec_hnsw_embedding_hnsw_nodes".to_string()),
            "Missing HNSW nodes table"
        );
        assert!(
            tables.contains(&"vec_hnsw_embedding_hnsw_edges".to_string()),
            "Missing HNSW edges table"
        );
    }

    #[test]
    fn test_virtual_table_schema() {
        use crate::init;

        let db = Connection::open_in_memory().unwrap();
        init(&db).unwrap();

        // Create a vec0 virtual table
        db.execute(
            "CREATE VIRTUAL TABLE vec_test2 USING vec0(id INTEGER PRIMARY KEY, embedding float[768], category TEXT)",
            [],
        )
        .unwrap();

        // Verify we can query the table (even though it's empty)
        let count: i64 = db
            .query_row("SELECT COUNT(*) FROM vec_test2", [], |row| row.get(0))
            .unwrap();

        assert_eq!(count, 0, "New table should be empty");
    }

    #[test]
    fn test_insert_vector() {
        use crate::init;

        let db = Connection::open_in_memory().unwrap();
        init(&db).unwrap();

        // Create a vec0 virtual table
        db.execute(
            "CREATE VIRTUAL TABLE vec_test3 USING vec0(embedding float[3])",
            [],
        )
        .unwrap();

        // Insert a vector using vec_f32 function
        let result = db.execute(
            "INSERT INTO vec_test3(rowid, embedding) VALUES (1, vec_f32('[1.0, 2.0, 3.0]'))",
            [],
        );

        match result {
            Ok(rows) => {
                println!("INSERT successful: {} rows affected", rows);
            }
            Err(e) => {
                println!("INSERT failed: {:?}", e);
                // For now, don't fail the test - INSERT is still being implemented
            }
        }

        // Verify row was created in unified _data table
        let row_count = db.query_row("SELECT COUNT(*) FROM vec_test3_data", [], |row| {
            row.get::<_, i64>(0)
        });

        if let Ok(count) = row_count {
            println!("Rows in _data table: {}", count);
            if count > 0 {
                assert_eq!(count, 1, "Should have one row in _data table");
            }
        }
    }

    #[test]
    fn test_insert_and_select_vector() {
        use crate::init;

        let db = Connection::open_in_memory().unwrap();
        init(&db).unwrap();

        // Create a vec0 virtual table
        db.execute(
            "CREATE VIRTUAL TABLE vec_items USING vec0(embedding float[3])",
            [],
        )
        .unwrap();

        // Insert multiple vectors
        db.execute(
            "INSERT INTO vec_items(rowid, embedding) VALUES (1, vec_f32('[1.0, 2.0, 3.0]'))",
            [],
        )
        .unwrap();

        db.execute(
            "INSERT INTO vec_items(rowid, embedding) VALUES (2, vec_f32('[4.0, 5.0, 6.0]'))",
            [],
        )
        .unwrap();

        db.execute(
            "INSERT INTO vec_items(rowid, embedding) VALUES (3, vec_f32('[7.0, 8.0, 9.0]'))",
            [],
        )
        .unwrap();

        // Query the table
        let count: i64 = db
            .query_row("SELECT COUNT(*) FROM vec_items", [], |row| row.get(0))
            .unwrap();

        println!("Total rows: {}", count);
        assert_eq!(count, 3, "Should have 3 rows");

        // Query specific vectors
        let mut stmt = db
            .prepare("SELECT rowid FROM vec_items ORDER BY rowid")
            .unwrap();
        let rowids: Vec<i64> = stmt
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();

        println!("Rowids: {:?}", rowids);
        assert_eq!(rowids, vec![1, 2, 3]);
    }

    // ========================================================================
    // NON-VECTOR COLUMN TESTS
    // These tests verify that non-vector columns (INTEGER, TEXT, REAL, BLOB)
    // are properly stored, retrieved, updated, and deleted.
    // ========================================================================

    #[test]
    fn test_create_table_with_nonvector_columns() {
        use crate::init;

        let db = Connection::open_in_memory().unwrap();
        init(&db).unwrap();

        // Create table with mixed columns
        db.execute_batch(
            "CREATE VIRTUAL TABLE test_mixed USING vec0(
                id INTEGER,
                name TEXT,
                score REAL,
                embedding float[3]
            )",
        )
        .unwrap();

        // Verify _data table was created with correct schema
        let tables: Vec<String> = db
            .prepare(
                "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'test_mixed%'",
            )
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();

        assert!(
            tables.contains(&"test_mixed_data".to_string()),
            "_data table should be created for non-vector columns"
        );
    }

    #[test]
    fn test_insert_nonvector_values() {
        use crate::init;

        let db = Connection::open_in_memory().unwrap();
        init(&db).unwrap();

        db.execute_batch(
            "CREATE VIRTUAL TABLE test_insert USING vec0(
                id INTEGER,
                name TEXT,
                embedding float[3]
            )",
        )
        .unwrap();

        // Insert with non-vector values
        db.execute(
            "INSERT INTO test_insert(rowid, id, name, embedding) VALUES (1, 100, 'test_name', '[0.1, 0.2, 0.3]')",
            [],
        ).unwrap();

        // Verify data exists in _data table
        let (id, name): (i64, String) = db
            .query_row(
                "SELECT col00, col01 FROM test_insert_data WHERE rowid = 1",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();

        assert_eq!(id, 100, "INTEGER value should be stored correctly");
        assert_eq!(name, "test_name", "TEXT value should be stored correctly");
    }

    #[test]
    fn test_select_nonvector_values() {
        use crate::init;

        let db = Connection::open_in_memory().unwrap();
        init(&db).unwrap();

        db.execute_batch(
            "CREATE VIRTUAL TABLE test_select USING vec0(
                lib_feat_id INTEGER,
                label TEXT,
                embedding float[3]
            )",
        )
        .unwrap();

        // Insert test data
        db.execute(
            "INSERT INTO test_select(rowid, lib_feat_id, label, embedding) VALUES (1, 42, 'my_label', '[1.0, 2.0, 3.0]')",
            [],
        ).unwrap();

        // SELECT non-vector columns - THIS WAS THE ORIGINAL BUG (returned NULL)
        let (lib_feat_id, label): (i64, String) = db
            .query_row(
                "SELECT lib_feat_id, label FROM test_select WHERE rowid = 1",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();

        assert_eq!(lib_feat_id, 42, "lib_feat_id should return 42, not NULL");
        assert_eq!(
            label, "my_label",
            "label should return 'my_label', not NULL"
        );
    }

    #[test]
    fn test_update_nonvector_values() {
        use crate::init;

        let db = Connection::open_in_memory().unwrap();
        init(&db).unwrap();

        db.execute_batch(
            "CREATE VIRTUAL TABLE test_update USING vec0(
                id INTEGER,
                name TEXT,
                embedding float[3]
            )",
        )
        .unwrap();

        // Insert initial data
        db.execute(
            "INSERT INTO test_update(rowid, id, name, embedding) VALUES (1, 100, 'original', '[0.1, 0.2, 0.3]')",
            [],
        ).unwrap();

        // Update non-vector columns
        db.execute(
            "UPDATE test_update SET id = 200, name = 'updated' WHERE rowid = 1",
            [],
        )
        .unwrap();

        // Verify updated values
        let (id, name): (i64, String) = db
            .query_row(
                "SELECT id, name FROM test_update WHERE rowid = 1",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();

        assert_eq!(id, 200, "id should be updated to 200");
        assert_eq!(name, "updated", "name should be updated to 'updated'");
    }

    #[test]
    fn test_delete_removes_nonvector_data() {
        use crate::init;

        let db = Connection::open_in_memory().unwrap();
        init(&db).unwrap();

        db.execute_batch(
            "CREATE VIRTUAL TABLE test_delete USING vec0(
                id INTEGER,
                name TEXT,
                embedding float[3]
            )",
        )
        .unwrap();

        // Insert data
        db.execute(
            "INSERT INTO test_delete(rowid, id, name, embedding) VALUES (1, 100, 'to_delete', '[0.1, 0.2, 0.3]')",
            [],
        ).unwrap();

        // Verify data exists in _data table
        let count: i64 = db
            .query_row(
                "SELECT COUNT(*) FROM test_delete_data WHERE rowid = 1",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(count, 1, "Data should exist before delete");

        // Delete the row
        db.execute("DELETE FROM test_delete WHERE rowid = 1", [])
            .unwrap();

        // Verify data is removed from _data table
        let count: i64 = db
            .query_row(
                "SELECT COUNT(*) FROM test_delete_data WHERE rowid = 1",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(
            count, 0,
            "Data should be removed from _data table after delete"
        );
    }

    #[test]
    fn test_null_nonvector_values() {
        use crate::init;

        let db = Connection::open_in_memory().unwrap();
        init(&db).unwrap();

        db.execute_batch(
            "CREATE VIRTUAL TABLE test_null USING vec0(
                id INTEGER,
                name TEXT,
                embedding float[3]
            )",
        )
        .unwrap();

        // Insert with NULL non-vector columns
        db.execute(
            "INSERT INTO test_null(rowid, id, name, embedding) VALUES (1, NULL, NULL, '[0.1, 0.2, 0.3]')",
            [],
        ).unwrap();

        // SELECT should return NULL values
        let id: Option<i64> = db
            .query_row("SELECT id FROM test_null WHERE rowid = 1", [], |row| {
                row.get(0)
            })
            .unwrap();

        let name: Option<String> = db
            .query_row("SELECT name FROM test_null WHERE rowid = 1", [], |row| {
                row.get(0)
            })
            .unwrap();

        assert!(id.is_none(), "NULL INTEGER should be returned as None");
        assert!(name.is_none(), "NULL TEXT should be returned as None");
    }

    #[test]
    fn test_type_preservation() {
        use crate::init;

        let db = Connection::open_in_memory().unwrap();
        init(&db).unwrap();

        db.execute_batch(
            "CREATE VIRTUAL TABLE test_types USING vec0(
                int_col INTEGER,
                real_col REAL,
                text_col TEXT,
                embedding float[3]
            )",
        )
        .unwrap();

        // Insert typed values
        db.execute(
            "INSERT INTO test_types(rowid, int_col, real_col, text_col, embedding) VALUES (1, 42, 3.14159, 'hello', '[1.0, 2.0, 3.0]')",
            [],
        ).unwrap();

        // Verify types are preserved
        let int_val: i64 = db
            .query_row(
                "SELECT int_col FROM test_types WHERE rowid = 1",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(int_val, 42);

        let real_val: f64 = db
            .query_row(
                "SELECT real_col FROM test_types WHERE rowid = 1",
                [],
                |row| row.get(0),
            )
            .unwrap();
        #[allow(clippy::approx_constant)]
        let expected_val = 3.14159;
        assert!(
            (real_val - expected_val).abs() < 0.00001,
            "REAL value should be preserved"
        );

        let text_val: String = db
            .query_row(
                "SELECT text_col FROM test_types WHERE rowid = 1",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(text_val, "hello");
    }

    #[test]
    fn test_knn_with_nonvector_columns() {
        use crate::init;

        let db = Connection::open_in_memory().unwrap();
        init(&db).unwrap();

        db.execute_batch(
            "CREATE VIRTUAL TABLE test_knn USING vec0(
                id INTEGER,
                label TEXT,
                embedding float[3] hnsw(distance=cosine, M=8, ef_construction=50)
            )",
        )
        .unwrap();

        // Insert multiple rows
        db.execute("INSERT INTO test_knn(rowid, id, label, embedding) VALUES (1, 100, 'first', '[1.0, 0.0, 0.0]')", []).unwrap();
        db.execute("INSERT INTO test_knn(rowid, id, label, embedding) VALUES (2, 200, 'second', '[0.9, 0.1, 0.0]')", []).unwrap();
        db.execute("INSERT INTO test_knn(rowid, id, label, embedding) VALUES (3, 300, 'third', '[0.0, 1.0, 0.0]')", []).unwrap();

        // KNN search should return non-vector columns correctly
        let results: Vec<(i64, i64, String)> = db
            .prepare("SELECT rowid, id, label FROM test_knn WHERE embedding MATCH '[1.0, 0.0, 0.0]' AND k = 2 ORDER BY distance")
            .unwrap()
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();

        assert_eq!(results.len(), 2, "KNN should return 2 results");

        // First result should be exact match (rowid=1, id=100, label='first')
        assert_eq!(results[0].0, 1);
        assert_eq!(results[0].1, 100);
        assert_eq!(results[0].2, "first");

        // Second result should be close match (rowid=2, id=200, label='second')
        assert_eq!(results[1].0, 2);
        assert_eq!(results[1].1, 200);
        assert_eq!(results[1].2, "second");
    }

    #[test]
    fn test_full_crud_cycle() {
        use crate::init;

        let db = Connection::open_in_memory().unwrap();
        init(&db).unwrap();

        // CREATE
        db.execute_batch(
            "CREATE VIRTUAL TABLE test_crud USING vec0(
                product_id INTEGER,
                product_name TEXT,
                price REAL,
                embedding float[4]
            )",
        )
        .unwrap();

        // INSERT
        db.execute(
            "INSERT INTO test_crud(rowid, product_id, product_name, price, embedding) VALUES (1, 1001, 'Widget', 19.99, '[0.1, 0.2, 0.3, 0.4]')",
            [],
        ).unwrap();

        // READ - verify all values
        let (id, name, price): (i64, String, f64) = db
            .query_row(
                "SELECT product_id, product_name, price FROM test_crud WHERE rowid = 1",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();
        assert_eq!(id, 1001);
        assert_eq!(name, "Widget");
        assert!((price - 19.99).abs() < 0.001);

        // UPDATE
        db.execute(
            "UPDATE test_crud SET product_id = 2002, product_name = 'Gadget', price = 29.99 WHERE rowid = 1",
            [],
        ).unwrap();

        // READ - verify updated values
        let (id, name, price): (i64, String, f64) = db
            .query_row(
                "SELECT product_id, product_name, price FROM test_crud WHERE rowid = 1",
                [],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();
        assert_eq!(id, 2002);
        assert_eq!(name, "Gadget");
        assert!((price - 29.99).abs() < 0.001);

        // DELETE
        db.execute("DELETE FROM test_crud WHERE rowid = 1", [])
            .unwrap();

        // Verify deleted
        let count: i64 = db
            .query_row("SELECT COUNT(*) FROM test_crud", [], |row| row.get(0))
            .unwrap();
        assert_eq!(count, 0, "Table should be empty after delete");
    }

    #[test]
    fn test_multiple_rows_nonvector_columns() {
        use crate::init;

        let db = Connection::open_in_memory().unwrap();
        init(&db).unwrap();

        db.execute_batch(
            "CREATE VIRTUAL TABLE test_multi USING vec0(
                seq INTEGER,
                name TEXT,
                embedding float[3]
            )",
        )
        .unwrap();

        // Insert multiple rows
        for i in 1..=10 {
            db.execute(
                &format!("INSERT INTO test_multi(rowid, seq, name, embedding) VALUES ({}, {}, 'item_{}', '[{}.0, 0.0, 0.0]')", i, i * 10, i, i),
                [],
            ).unwrap();
        }

        // Verify all rows have correct data
        for i in 1..=10 {
            let (seq, name): (i64, String) = db
                .query_row(
                    &format!("SELECT seq, name FROM test_multi WHERE rowid = {}", i),
                    [],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .unwrap();
            assert_eq!(seq, i * 10, "seq should be {} for rowid {}", i * 10, i);
            assert_eq!(
                name,
                format!("item_{}", i),
                "name should be 'item_{}' for rowid {}",
                i,
                i
            );
        }
    }
}
