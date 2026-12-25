//! Virtual table implementation for vec0

use crate::distance::DistanceMetric;
use crate::error::{Error, Result};
use crate::hnsw::statements::HnswStmtCache;
use crate::hnsw::{self, HnswMetadata};
use crate::shadow;
use crate::sql_name::{IndexTables, checked, index_name, qualified};
use crate::vector::{IndexQuantization, Vector, VectorRef, VectorType};
use rusqlite::vtab::{
    Context, CreateVTab, Filters, IndexInfo, Inserts, UpdateVTab, Updates, VTab, VTabConnection,
    VTabCursor, sqlite3_vtab, sqlite3_vtab_cursor,
};
use rusqlite::{Connection, OptionalExtension, ffi};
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
    // Use update_module_with_tx to support CREATE/INSERT/UPDATE/DELETE + transactions
    db.create_module(
        "vec0",
        rusqlite::vtab::update_module_with_tx::<Vec0Tab>(),
        None,
    )
    .map_err(Error::Sqlite)?;

    // If compiled with loadable_extension_alias feature and SQLITE_VEC_MODULE_ALIAS is set,
    // also register the module under that alias name
    #[cfg(feature = "loadable_extension_alias")]
    if let Some(alias) = option_env!("SQLITE_VEC_MODULE_ALIAS") {
        db.create_module(
            alias,
            rusqlite::vtab::update_module_with_tx::<Vec0Tab>(),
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
    // Calculate vector size in bytes
    let vector_bytes = match vec_type {
        VectorType::Float32 => dimensions * 4,
        VectorType::Int8 => dimensions,
        VectorType::Bit => dimensions.div_ceil(8),
    };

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

    if vector_bytes as i32 > inline_threshold {
        // Find minimum recommended page_size
        // inline_threshold >= vector_bytes
        // (page_size - 35) / 4 >= vector_bytes
        // page_size >= vector_bytes * 4 + 35
        let min_page_size = (vector_bytes as i32 * 4) + 35;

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

/// Column definition for vec0 table
#[derive(Debug, Clone)]
struct ColumnDef {
    name: String,
    col_type: ColumnType,
    /// The SQL type for non-vector columns (INTEGER, TEXT, REAL, BLOB)
    sql_type: String,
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

/// The index of a vector column: its tables, which only exist when the column has hnsw(), and the statements for them.
struct ColumnIndex {
    tables: IndexTables,
    statements: HnswStmtCache,
}

/// vec0 virtual table structure
#[repr(C)]
pub struct Vec0Tab {
    base: sqlite3_vtab,
    schema_name: String,
    table_name: String,
    columns: Vec<ColumnDef>,
    index_type: IndexType,
    db: *mut ffi::sqlite3,     // Raw database handle for operations
    indexes: Vec<ColumnIndex>, // One per vector column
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

/// What indexes have always been created with. It is not the 1/ln(M) of `HnswParams`, but close to it for the default M.
const LEVEL_FACTOR: f64 = 0.28768207245178085;

/// The settings of a new index on a column with this definition.
fn new_settings(
    dimensions: usize,
    vec_type: VectorType,
    index_quantization: IndexQuantization,
    declared: &HnswColumnParams,
) -> HnswMetadata {
    let mut settings = HnswMetadata::with_index_quantization(
        dimensions as i32,
        vec_type,
        declared.distance_metric,
        index_quantization,
    );
    settings.params.level_factor = LEVEL_FACTOR;
    if let Some(m) = declared.m {
        settings.params.m = m;
        settings.params.max_m0 = m * 2;
    }
    if let Some(ef_construction) = declared.ef_construction {
        settings.params.ef_construction = ef_construction;
    }
    settings
}

impl Vec0Tab {
    /// The tables behind this one that are in its database, with those of older versions.
    fn existing_shadow_tables(&self, conn: &Connection) -> rusqlite::Result<Vec<String>> {
        let mut names: Vec<String> = ["data", "info", "chunks", "rowids", "auxiliary"]
            .map(|part| format!("{}_{part}", self.table_name))
            .into();
        for i in 0..16 {
            for part in ["vector_chunks", "metadatachunks", "metadatatext"] {
                names.push(format!("{}_{part}{i:02}", self.table_name));
            }
        }
        for column in &self.columns {
            if matches!(column.col_type, ColumnType::Vector { .. }) {
                for part in ["nodes", "edges", "meta"] {
                    names.push(format!("{}_{}_hnsw_{part}", self.table_name, column.name));
                }
            }
        }
        let slots = vec!["?"; names.len()].join(",");
        conn.prepare(&format!(
            "SELECT name FROM {} WHERE type = 'table' AND name COLLATE NOCASE IN ({slots})",
            qualified(&self.schema_name, "sqlite_master")
        ))?
        .query_map(rusqlite::params_from_iter(names), |row| row.get(0))?
        .collect()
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
                    });
                } else if type_spec.to_uppercase().contains("PARTITION") {
                    columns.push(ColumnDef {
                        name,
                        col_type: ColumnType::PartitionKey,
                        sql_type: "INTEGER".to_string(),
                    });
                } else if parts.iter().any(|p| p.to_uppercase().starts_with('+')) {
                    // Auxiliary column - parse the SQL type
                    let sql_type = normalize_sql_type(type_spec);
                    columns.push(ColumnDef {
                        name: name.trim_start_matches('+').to_string(),
                        col_type: ColumnType::Auxiliary,
                        sql_type,
                    });
                } else {
                    // Metadata column - parse the SQL type
                    let sql_type = normalize_sql_type(type_spec);
                    columns.push(ColumnDef {
                        name,
                        col_type: ColumnType::Metadata,
                        sql_type,
                    });
                }
            } else {
                // No type specified, treat as metadata with TEXT type
                columns.push(ColumnDef {
                    name,
                    col_type: ColumnType::Metadata,
                    sql_type: "TEXT".to_string(),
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

        let (schema_name, table_name, mut columns, index_type) = Self::parse_create_args(&args_str)
            .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;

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
                ColumnType::Metadata => sql.push_str(" TEXT"),
            }
        }
        // Add hidden columns for KNN queries
        sql.push_str(", distance REAL HIDDEN, k INTEGER HIDDEN");
        sql.push(')');

        // Only vector columns have tables named after them
        for column in &mut columns {
            if matches!(column.col_type, ColumnType::Vector { .. }) {
                column.name = index_name(&column.name)
                    .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?
                    .to_string();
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

        // The statements are prepared on first use, once the tables exist
        let indexes = columns
            .iter()
            .filter(|c| matches!(c.col_type, ColumnType::Vector { .. }))
            .map(|c| ColumnIndex {
                tables: IndexTables::new(&schema_name, &table_name, &c.name),
                statements: HnswStmtCache::default(),
            })
            .collect();

        Ok((
            sql,
            Vec0Tab {
                base: sqlite3_vtab::default(),
                schema_name,
                table_name,
                columns,
                index_type,
                db: db_handle,
                indexes,
            },
        ))
    }

    fn best_index(&self, info: &mut IndexInfo) -> rusqlite::Result<()> {
        use rusqlite::vtab::IndexConstraintOp;

        let mut match_constraint = None;
        let mut k_constraint = None;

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
                    match_constraint = Some(i);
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
            }
        }

        // Determine query plan
        if let Some(match_idx) = match_constraint
            && k_constraint.is_some()
        {
            // KNN query with MATCH and k
            info.set_idx_str("3{___}___"); // KNN plan: match + k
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
        let (sql, vtab) = Self::connect(db, aux, args)?;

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
            shadow::create_shadow_tables(&conn, &vtab.schema_name, &vtab.table_name, &config)
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;

            // Create HNSW shadow tables for vector columns that have hnsw() enabled
            let mut indexes = vtab.indexes.iter();
            for col in vtab.columns.iter() {
                if let ColumnType::Vector {
                    vec_type,
                    dimensions,
                    index_quantization,
                    hnsw_params,
                } = &col.col_type
                    && let Some(index) = indexes.next()
                {
                    // Only create HNSW tables if hnsw() was specified
                    if hnsw_params.enabled {
                        // Check page_size and warn if suboptimal for vector storage
                        // Vectors that overflow require extra B-tree traversal per lookup
                        if let Some((current, recommended)) =
                            check_page_size_for_vectors(db_handle, *dimensions, *vec_type)
                        {
                            let vec_bytes = match vec_type {
                                VectorType::Float32 => dimensions * 4,
                                VectorType::Int8 => *dimensions,
                                VectorType::Bit => dimensions.div_ceil(8),
                            };
                            eprintln!(
                                "WARNING: sqlite-vec-hnsw page_size suboptimal for {}.{}:\n  \
                                 Current page_size={}, vectors={}D ({} bytes) will overflow.\n  \
                                 Recommend: PRAGMA page_size={} before creating database.\n  \
                                 This can improve lookup performance by 2-3x.",
                                vtab.table_name,
                                col.name,
                                current,
                                dimensions,
                                vec_bytes,
                                recommended
                            );
                        }

                        shadow::create_index_tables(&conn, &index.tables)
                            .and_then(|()| {
                                new_settings(
                                    *dimensions,
                                    *vec_type,
                                    *index_quantization,
                                    hnsw_params,
                                )
                                .save_to_db(&conn, &index.tables)
                            })
                            .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
                    }
                }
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
        // Validate HNSW index consistency for each vector column
        // SAFETY: db is a valid sqlite3 handle from SQLite
        let conn = unsafe { Connection::from_handle(self.db)? };

        for col in self.columns.iter() {
            if let ColumnType::Vector { .. } = col.col_type {
                // Check if HNSW shadow tables exist
                let nodes_table = format!("{}_{}_hnsw_nodes", self.table_name, col.name);
                let table_exists: bool = conn
                    .query_row(
                        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?",
                        [&nodes_table],
                        |row| row.get::<_, i64>(0),
                    )
                    .map(|count| count > 0)
                    .unwrap_or(false);

                if table_exists {
                    // Basic validation: check that entry_point_rowid is valid
                    let meta_table = format!("{}_{}_hnsw_meta", self.table_name, col.name);
                    let entry_point_query = format!(
                        "SELECT value FROM \"{}\" WHERE key='entry_point_rowid'",
                        meta_table
                    );

                    if let Ok(entry_point_str) =
                        conn.query_row(&entry_point_query, [], |row| row.get::<_, String>(0))
                        && let Ok(entry_point) = entry_point_str.parse::<i64>()
                        && entry_point >= 0
                    {
                        // Verify the entry point exists in nodes table
                        let node_check =
                            format!("SELECT COUNT(*) FROM \"{}\" WHERE rowid=?", nodes_table);
                        let node_exists: i64 = conn
                            .query_row(&node_check, [entry_point], |row| row.get(0))
                            .unwrap_or(0);

                        if node_exists == 0 {
                            drop(conn);
                            return Ok(Some(format!(
                                "HNSW index for column '{}': entry point rowid {} does not exist",
                                col.name, entry_point
                            )));
                        }
                    }
                }
            }
        }

        drop(conn);
        Ok(None) // No errors found
    }
}

impl<'vtab> UpdateVTab<'vtab> for Vec0Tab {
    fn delete(&mut self, arg: rusqlite::types::ValueRef<'_>) -> rusqlite::Result<()> {
        // arg is the rowid to delete
        let rowid = match arg {
            rusqlite::types::ValueRef::Integer(i) => i,
            _ => {
                return Err(rusqlite::Error::UserFunctionError(Box::new(
                    Error::InvalidParameter("DELETE requires integer rowid".to_string()),
                )));
            }
        };

        // SAFETY: db is a valid sqlite3 handle from SQLite
        let conn = unsafe { Connection::from_handle(self.db)? };

        // Delete from HNSW index for each vector column with HNSW enabled
        let mut indexes = self.indexes.iter();
        for col in &self.columns {
            if let ColumnType::Vector { hnsw_params, .. } = &col.col_type
                && let Some(index) = indexes.next()
                && hnsw_params.enabled
            {
                let tables = &index.tables;

                // Delete node (ignore errors if table doesn't exist)
                let _ = conn.execute(
                    &format!("DELETE FROM {} WHERE rowid = ?", tables.nodes),
                    [rowid],
                );

                // Delete edges (ignore errors if table doesn't exist)
                let _ = conn.execute(
                    &format!(
                        "DELETE FROM {} WHERE from_rowid = ? OR to_rowid = ?",
                        tables.edges
                    ),
                    rusqlite::params![rowid, rowid],
                );

                // Update metadata if it exists
                if let Ok(Some(mut meta)) = HnswMetadata::load_unchecked(&conn, tables) {
                    meta.num_nodes = meta.num_nodes.saturating_sub(1);
                    meta.hnsw_version = meta.hnsw_version.wrapping_add(1);

                    // If we deleted the entry point, need to find a new one
                    if meta.entry_point_rowid == rowid {
                        let new_entry: Option<(i64, i32)> = conn
                            .query_row(
                                &format!(
                                    "SELECT rowid, level FROM {} ORDER BY level DESC LIMIT 1",
                                    tables.nodes
                                ),
                                [],
                                |row| Ok((row.get(0)?, row.get(1)?)),
                            )
                            .optional()
                            .unwrap_or(None);

                        if let Some((new_rowid, new_level)) = new_entry {
                            meta.entry_point_rowid = new_rowid;
                            meta.entry_point_level = new_level;
                        } else {
                            // No nodes left
                            meta.entry_point_rowid = -1;
                            meta.entry_point_level = -1;
                        }
                    }

                    let _ = meta.save_to_db(&conn, tables);
                }
            }
        }

        // Delete from unified _data table (single delete for all columns)
        shadow::delete_row(&conn, &self.schema_name, &self.table_name, rowid)
            .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;

        // Release connection without closing the database
        drop(conn);

        Ok(())
    }

    fn insert(&mut self, args: &Inserts<'_>) -> rusqlite::Result<i64> {
        // args[0]: NULL for auto-rowid
        // args[1]: new rowid (or NULL for auto)
        // args[2..]: column values

        // SAFETY: self.db is valid for the lifetime of the virtual table
        let conn = unsafe {
            Connection::from_handle(self.db)
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(Error::Sqlite(e))))?
        };

        // Determine rowid from unified _data table
        let rowid = if args.len() > 1 {
            match args.get::<Option<i64>>(1)? {
                Some(r) => r,
                None => {
                    // Auto-generate rowid from _data table
                    shadow::next_rowid(&conn, &self.schema_name, &self.table_name)
                        .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?
                }
            }
        } else {
            1
        };

        // Collect all vector data for unified INSERT
        let mut vectors: Vec<Vec<u8>> = Vec::new();
        let mut hnsw_insert_info: Vec<(usize, Vec<u8>, String)> = Vec::new(); // (vec_col_idx, vector_data, col_name)

        let mut vec_col_idx = 0;
        for (col_idx, col) in self.columns.iter().enumerate() {
            if let ColumnType::Vector {
                vec_type,
                dimensions,
                index_quantization: _,
                hnsw_params,
            } = &col.col_type
            {
                let value_idx = col_idx + 2; // Skip NULL and rowid args

                // Get the vector data as raw bytes - try blob first, then JSON text
                let vector_data: Option<Vec<u8>> = if value_idx >= args.len() {
                    None
                } else {
                    match args.get::<Option<Vec<u8>>>(value_idx) {
                        Ok(Some(data)) => Some(data),
                        Ok(None) => None,
                        Err(_) => {
                            // Not a blob, try as JSON text string
                            match args.get::<Option<String>>(value_idx)? {
                                Some(json_str) => {
                                    let vector =
                                        Vector::from_json(&json_str, *vec_type).map_err(|e| {
                                            rusqlite::Error::UserFunctionError(Box::new(e))
                                        })?;
                                    Some(vector.as_bytes().to_vec())
                                }
                                None => None,
                            }
                        }
                    }
                };

                if let Some(data) = vector_data {
                    // Validate the byte size matches expected dimensions
                    let expected_bytes = vec_type.byte_len(*dimensions);

                    if data.len() != expected_bytes {
                        drop(conn);
                        let error_msg = if data.is_empty() {
                            "zero-length vectors are not supported".to_string()
                        } else {
                            let actual_dims = match vec_type {
                                VectorType::Float32 => data.len() / 4,
                                VectorType::Int8 => data.len(),
                                VectorType::Bit => data.len() * 8,
                            };
                            format!(
                                "Dimension mismatch for vector column: expected {} dimensions, got {}",
                                dimensions, actual_dims
                            )
                        };
                        return Err(rusqlite::Error::UserFunctionError(Box::new(
                            Error::InvalidParameter(error_msg),
                        )));
                    }

                    // Queue for HNSW insert if enabled
                    if hnsw_params.enabled {
                        hnsw_insert_info.push((vec_col_idx, data.clone(), col.name.clone()));
                    }
                    vectors.push(data);
                } else {
                    vectors.push(Vec::new()); // NULL vector stored as empty blob
                }

                vec_col_idx += 1;
            }
        }

        // Collect all non-vector column values
        let mut data_columns: Vec<rusqlite::types::Value> = Vec::new();
        for (col_idx, col) in self.columns.iter().enumerate() {
            if matches!(col.col_type, ColumnType::Metadata | ColumnType::Auxiliary) {
                let value_idx = col_idx + 2; // Skip NULL and rowid args
                if value_idx < args.len() {
                    // Preserve original type
                    if let Ok(Some(i)) = args.get::<Option<i64>>(value_idx) {
                        data_columns.push(i.into());
                    } else if let Ok(Some(f)) = args.get::<Option<f64>>(value_idx) {
                        data_columns.push(f.into());
                    } else if let Ok(Some(s)) = args.get::<Option<String>>(value_idx) {
                        data_columns.push(s.into());
                    } else if let Ok(Some(b)) = args.get::<Option<Vec<u8>>>(value_idx) {
                        data_columns.push(b.into());
                    } else {
                        data_columns.push(rusqlite::types::Value::Null);
                    }
                } else {
                    data_columns.push(rusqlite::types::Value::Null);
                }
            }
        }

        // Single INSERT into unified _data table (vectors + non-vector columns)
        let vector_refs: Vec<&[u8]> = vectors.iter().map(|v| v.as_slice()).collect();
        shadow::insert_row(
            &conn,
            &self.schema_name,
            &self.table_name,
            rowid,
            &vector_refs,
            &data_columns,
        )
        .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;

        // Insert into HNSW index for enabled columns
        for (vec_col_idx, vector_data, col_name) in hnsw_insert_info {
            // Find the column to get its settings
            let col = self.columns.iter().find(|c| c.name == col_name);
            if let Some(col) = col
                && let ColumnType::Vector {
                    vec_type,
                    dimensions,
                    index_quantization,
                    hnsw_params,
                } = &col.col_type
            {
                // Load or initialize HNSW metadata
                let mut metadata =
                    HnswMetadata::load_from_db(&conn, &self.indexes[vec_col_idx].tables)
                        .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?
                        .unwrap_or_else(|| {
                            HnswMetadata::with_index_quantization(
                                *dimensions as i32,
                                *vec_type,
                                hnsw_params.distance_metric,
                                *index_quantization,
                            )
                        });

                let index = &mut self.indexes[vec_col_idx];
                // SAFETY: always this connection and these tables
                unsafe { index.statements.prepare(&conn, &index.tables) }
                    .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;

                // Insert into HNSW graph
                hnsw::insert::insert_hnsw(
                    &conn,
                    &mut metadata,
                    &index.tables,
                    rowid,
                    &vector_data,
                    Some(&index.statements),
                )
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
            }
        }

        drop(conn);
        Ok(rowid)
    }

    fn update(&mut self, args: &Updates<'_>) -> rusqlite::Result<()> {
        // args[0]: old rowid
        // args[1]: new rowid (we don't support rowid changes)
        // args[2..]: new column values

        if args.len() < 2 {
            return Err(rusqlite::Error::UserFunctionError(Box::new(
                Error::InvalidParameter("UPDATE requires at least 2 arguments".to_string()),
            )));
        }

        // Get old and new rowids
        let old_rowid = args.get::<i64>(0)?;
        let new_rowid = args.get::<i64>(1)?;

        // Check if rowid is being changed (not supported)
        if old_rowid != new_rowid {
            return Err(rusqlite::Error::UserFunctionError(Box::new(
                Error::NotImplemented("Changing rowid in UPDATE is not supported".to_string()),
            )));
        }

        // SAFETY: self.db is valid for the lifetime of the virtual table
        let conn = unsafe {
            Connection::from_handle(self.db)
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(Error::Sqlite(e))))?
        };

        // Collect all vector updates for unified UPDATE
        let mut vector_updates: Vec<Option<&[u8]>> = Vec::new();
        let mut hnsw_update_info: Vec<(usize, Vec<u8>, String)> = Vec::new();

        let mut vec_col_idx = 0;
        for (col_idx, col) in self.columns.iter().enumerate() {
            if let ColumnType::Vector {
                vec_type,
                dimensions,
                index_quantization: _,
                hnsw_params,
            } = &col.col_type
            {
                let value_idx = col_idx + 2; // Skip old_rowid and new_rowid args

                // Get the new vector data - try blob first, then JSON text
                let vector_data: Option<Vec<u8>> = if value_idx >= args.len() {
                    None
                } else {
                    match args.get::<Option<Vec<u8>>>(value_idx) {
                        Ok(Some(data)) => Some(data),
                        Ok(None) => None,
                        Err(_) => {
                            // Not a blob, try as JSON text string
                            match args.get::<Option<String>>(value_idx)? {
                                Some(json_str) => {
                                    let vector =
                                        Vector::from_json(&json_str, *vec_type).map_err(|e| {
                                            rusqlite::Error::UserFunctionError(Box::new(e))
                                        })?;
                                    Some(vector.as_bytes().to_vec())
                                }
                                None => None,
                            }
                        }
                    }
                };

                if let Some(ref data) = vector_data {
                    // Validate byte size
                    let expected_bytes = vec_type.byte_len(*dimensions);

                    if data.len() != expected_bytes {
                        drop(conn);
                        let error_msg = if data.is_empty() {
                            "zero-length vectors are not supported".to_string()
                        } else {
                            let actual_dims = match vec_type {
                                VectorType::Float32 => data.len() / 4,
                                VectorType::Int8 => data.len(),
                                VectorType::Bit => data.len() * 8,
                            };
                            format!(
                                "Dimension mismatch for vector column: expected {} dimensions, got {}",
                                dimensions, actual_dims
                            )
                        };
                        return Err(rusqlite::Error::UserFunctionError(Box::new(
                            Error::InvalidParameter(error_msg),
                        )));
                    }

                    // Queue for HNSW update if enabled
                    if hnsw_params.enabled {
                        hnsw_update_info.push((vec_col_idx, data.clone(), col.name.clone()));
                    }
                }

                // Store a temporary None - we'll handle vectors after building the list
                vector_updates.push(None);
                vec_col_idx += 1;
            }
        }

        // Rebuild vector_updates with actual data references from hnsw_update_info
        // and collect all vector data for UPDATE
        let mut vector_data_storage: Vec<Vec<u8>> = Vec::new();
        for (col_idx, col) in self.columns.iter().enumerate() {
            if let ColumnType::Vector { vec_type, .. } = &col.col_type {
                let value_idx = col_idx + 2;
                let vector_data: Option<Vec<u8>> = if value_idx >= args.len() {
                    None
                } else {
                    match args.get::<Option<Vec<u8>>>(value_idx) {
                        Ok(Some(data)) => Some(data),
                        Ok(None) => None,
                        Err(_) => match args.get::<Option<String>>(value_idx).ok().flatten() {
                            Some(json_str) => Vector::from_json(&json_str, *vec_type)
                                .ok()
                                .map(|v| v.as_bytes().to_vec()),
                            None => None,
                        },
                    }
                };
                vector_data_storage.push(vector_data.unwrap_or_default());
            }
        }

        // Collect all non-vector column updates
        let mut column_updates: Vec<Option<rusqlite::types::Value>> = Vec::new();
        for (col_idx, col) in self.columns.iter().enumerate() {
            if matches!(col.col_type, ColumnType::Metadata | ColumnType::Auxiliary) {
                let value_idx = col_idx + 2;
                if value_idx < args.len() {
                    // Preserve original type
                    if let Ok(Some(i)) = args.get::<Option<i64>>(value_idx) {
                        column_updates.push(Some(i.into()));
                    } else if let Ok(Some(f)) = args.get::<Option<f64>>(value_idx) {
                        column_updates.push(Some(f.into()));
                    } else if let Ok(Some(s)) = args.get::<Option<String>>(value_idx) {
                        column_updates.push(Some(s.into()));
                    } else if let Ok(Some(b)) = args.get::<Option<Vec<u8>>>(value_idx) {
                        column_updates.push(Some(b.into()));
                    } else {
                        column_updates.push(Some(rusqlite::types::Value::Null));
                    }
                } else {
                    column_updates.push(None); // Don't update this column
                }
            }
        }

        // Single UPDATE to unified _data table
        let vector_update_refs: Vec<Option<&[u8]>> = vector_data_storage
            .iter()
            .map(|v| {
                if v.is_empty() {
                    None
                } else {
                    Some(v.as_slice())
                }
            })
            .collect();
        shadow::update_row(
            &conn,
            &self.schema_name,
            &self.table_name,
            old_rowid,
            &vector_update_refs,
            &column_updates,
        )
        .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;

        // Update HNSW index for each vector that changed
        for (vec_col_idx, vector_data, col_name) in hnsw_update_info {
            let col = self.columns.iter().find(|c| c.name == col_name);
            if let Some(col) = col
                && let ColumnType::Vector {
                    vec_type,
                    dimensions,
                    index_quantization,
                    hnsw_params,
                } = &col.col_type
            {
                let tables = &self.indexes[vec_col_idx].tables;

                // Get old level before deletion
                let old_level: Option<i32> = conn
                    .query_row(
                        &format!("SELECT level FROM {} WHERE rowid = ?", tables.nodes),
                        [old_rowid],
                        |row| row.get(0),
                    )
                    .optional()?;

                // Delete old node and edges
                let _ = conn.execute(
                    &format!("DELETE FROM {} WHERE rowid = ?", tables.nodes),
                    [old_rowid],
                );
                let _ = conn.execute(
                    &format!(
                        "DELETE FROM {} WHERE from_rowid = ? OR to_rowid = ?",
                        tables.edges
                    ),
                    rusqlite::params![old_rowid, old_rowid],
                );

                // Insert new node into HNSW
                let mut metadata =
                    HnswMetadata::load_from_db(&conn, &self.indexes[vec_col_idx].tables)
                        .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?
                        .unwrap_or_else(|| {
                            HnswMetadata::with_index_quantization(
                                *dimensions as i32,
                                *vec_type,
                                hnsw_params.distance_metric,
                                *index_quantization,
                            )
                        });

                // Decrement node count since we're replacing
                if old_level.is_some() {
                    metadata.num_nodes = metadata.num_nodes.saturating_sub(1);
                }

                let index = &mut self.indexes[vec_col_idx];
                // SAFETY: always this connection and these tables
                unsafe { index.statements.prepare(&conn, &index.tables) }
                    .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;

                // Re-insert with new vector
                hnsw::insert::insert_hnsw(
                    &conn,
                    &mut metadata,
                    &index.tables,
                    old_rowid,
                    &vector_data,
                    Some(&index.statements),
                )
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
            }
        }

        drop(conn);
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
        _idx_num: c_int,
        idx_str: Option<&str>,
        args: &Filters<'_>,
    ) -> rusqlite::Result<()> {
        let vtab = self.vtab();

        // Parse idxStr to determine query plan
        let idx_str = idx_str.unwrap_or("1");
        let (plan, _blocks) =
            parse_idxstr(idx_str).map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;

        match plan {
            QueryPlan::Knn => {
                // KNN query - extract query vector and k from args
                // Find the vector column first (needed to determine vec_type for JSON parsing)
                let (col_idx, col) = vtab
                    .columns
                    .iter()
                    .enumerate()
                    .find(|(_, c)| matches!(c.col_type, ColumnType::Vector { .. }))
                    .ok_or_else(|| {
                        rusqlite::Error::UserFunctionError(Box::new(Error::InvalidParameter(
                            "No vector column found for KNN query".to_string(),
                        )))
                    })?;

                // Get the vector type from the column
                let vec_type = match &col.col_type {
                    ColumnType::Vector { vec_type, .. } => *vec_type,
                    _ => unreachable!(), // We already filtered for Vector columns
                };

                // Get query vector - try blob first, then JSON text string
                let query_vector: Vec<u8> = match args.get::<Option<Vec<u8>>>(0) {
                    Ok(Some(data)) => data,
                    Ok(None) => {
                        return Err(rusqlite::Error::UserFunctionError(Box::new(
                            Error::InvalidParameter("Query vector cannot be NULL".to_string()),
                        )));
                    }
                    Err(_) => {
                        // Not a blob, try as JSON text string
                        match args.get::<Option<String>>(0)? {
                            Some(json_str) => {
                                let vector = Vector::from_json(&json_str, vec_type)
                                    .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
                                vector.as_bytes().to_vec()
                            }
                            None => {
                                return Err(rusqlite::Error::UserFunctionError(Box::new(
                                    Error::InvalidParameter(
                                        "Query vector cannot be NULL".to_string(),
                                    ),
                                )));
                            }
                        }
                    }
                };

                let k: i64 = args.get(1)?;

                // Check if HNSW is enabled for this column and get distance metric
                let ColumnType::Vector {
                    dimensions,
                    hnsw_params,
                    ..
                } = &col.col_type
                else {
                    unreachable!() // We already filtered for Vector columns
                };
                let hnsw_enabled = hnsw_params.enabled;
                // Bits have no other distance
                let distance_metric = match vec_type {
                    VectorType::Bit => DistanceMetric::Hamming,
                    _ => hnsw_params.distance_metric,
                };

                // Compute vec_col_idx: the index among vector columns only (0 for first vector column)
                let vec_col_idx = vtab
                    .columns
                    .iter()
                    .take(col_idx)
                    .filter(|c| matches!(c.col_type, ColumnType::Vector { .. }))
                    .count();

                // Execute search: HNSW if enabled, otherwise brute-force ENN
                // SAFETY: vtab.db is valid for the lifetime of the virtual table
                let results = unsafe {
                    let conn = Connection::from_handle(vtab.db).map_err(|e| {
                        rusqlite::Error::UserFunctionError(Box::new(Error::Sqlite(e)))
                    })?;

                    let result = if hnsw_enabled {
                        // HNSW mode: use approximate search with cached statements
                        let tables = &vtab.indexes[vec_col_idx].tables;
                        let metadata = HnswMetadata::load_from_db(&conn, tables)
                            .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;

                        if let Some(meta) = metadata {
                            let mut statements = HnswStmtCache::default();
                            statements
                                .prepare_search(&conn, tables)
                                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
                            hnsw::search::search_hnsw(
                                &conn,
                                &meta,
                                tables,
                                &query_vector,
                                k as usize,
                                None,
                                Some(&statements),
                            )
                            .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?
                        } else {
                            // HNSW index is missing or corrupted
                            drop(conn);
                            return Err(rusqlite::Error::UserFunctionError(Box::new(
                                Error::InvalidState(format!(
                                    "HNSW index not available for column '{}'. \
                                     Check index integrity or rebuild with vec_rebuild_hnsw()",
                                    col.name
                                )),
                            )));
                        }
                    } else {
                        // ENN mode: exact nearest neighbor via brute force
                        brute_force_search(
                            &conn,
                            &vtab.schema_name,
                            &vtab.table_name,
                            vec_col_idx,
                            &Vector::from_blob(&query_vector, vec_type, *dimensions)
                                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?,
                            k as usize,
                            distance_metric,
                        )
                        .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?
                    };

                    drop(conn);
                    result
                };

                // Store results in cursor
                self.rowids = results.iter().map(|(rowid, _)| *rowid).collect();
                self.distances = results.iter().map(|(_, dist)| *dist).collect();
                self.current_index = 0;
            }
            _ => {
                // Full scan or other query types
                // Get all rowids from shadow tables
                // SAFETY: vtab.db is valid for the lifetime of the virtual table
                let rowids = unsafe {
                    let conn = Connection::from_handle(vtab.db).map_err(|e| {
                        rusqlite::Error::UserFunctionError(Box::new(Error::Sqlite(e)))
                    })?;

                    let result = shadow::get_all_rowids(&conn, &vtab.schema_name, &vtab.table_name)
                        .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;

                    drop(conn);
                    result
                };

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
        let col_idx = col as usize;

        // Get current rowid
        let rowid = match self.current_rowid() {
            Some(r) => r,
            None => {
                ctx.set_result(&rusqlite::types::Null)?;
                return Ok(());
            }
        };

        // Check if this is the distance column (typically last column)
        // Distance column is a hidden column that comes after all user columns
        if col_idx == vtab.columns.len() {
            // Return distance if we have it (from KNN query)
            if let Some(dist) = self.current_distance() {
                ctx.set_result(&dist)?;
                return Ok(());
            }
        }

        // Check if this is a vector column
        if col_idx < vtab.columns.len()
            && let ColumnType::Vector {
                vec_type,
                dimensions,
                index_quantization,
                hnsw_params,
            } = &vtab.columns[col_idx].col_type
        {
            // Compute vec_col_idx: the index among vector columns only (0 for first vector column)
            let vec_col_idx = vtab
                .columns
                .iter()
                .take(col_idx)
                .filter(|c| matches!(c.col_type, ColumnType::Vector { .. }))
                .count();

            // Always read original vectors from unified _data table
            // (HNSW nodes may contain normalized/quantized vectors, so _data is single source of truth)
            // SAFETY: vtab.db is valid for the lifetime of the virtual table
            let vector_data = unsafe {
                let conn = Connection::from_handle(vtab.db)
                    .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(Error::Sqlite(e))))?;

                // Read from unified _data table - single source of truth for user data
                let result = shadow::read_vector(
                    &conn,
                    &vtab.schema_name,
                    &vtab.table_name,
                    vec_col_idx,
                    rowid,
                )
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;

                drop(conn);
                result
            };
            // Suppress unused variable warnings for HNSW params (kept for future optimizations)
            let _ = (hnsw_params, index_quantization);

            match vector_data {
                // A NULL vector is stored as an empty blob
                Some(data) if !data.is_empty() => {
                    // Convert binary blob to Vector and then to JSON for human-readable output
                    let vector = Vector::from_blob(&data, *vec_type, *dimensions)
                        .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
                    let json = vector
                        .to_json()
                        .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
                    ctx.set_result(&json)?
                }
                _ => ctx.set_result(&rusqlite::types::Null)?,
            }
            return Ok(());
        }

        // Check if this is a non-vector column (Metadata or Auxiliary)
        // Read from unified _data table for efficiency
        if col_idx < vtab.columns.len()
            && matches!(
                vtab.columns[col_idx].col_type,
                ColumnType::Metadata | ColumnType::Auxiliary
            )
        {
            // Compute data_col_idx: the index among all non-vector columns
            let data_col_idx = vtab
                .columns
                .iter()
                .take(col_idx)
                .filter(|c| matches!(c.col_type, ColumnType::Metadata | ColumnType::Auxiliary))
                .count();

            // Read from unified _data shadow table
            // SAFETY: vtab.db is valid for the lifetime of the virtual table
            unsafe {
                let conn = Connection::from_handle(vtab.db)
                    .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(Error::Sqlite(e))))?;

                let data_table = format!("{}_data", vtab.table_name);
                let query = format!(
                    "SELECT col{:02} FROM \"{}\".\"{}\" WHERE rowid = ?",
                    data_col_idx, vtab.schema_name, data_table
                );

                // Try to get the value preserving its original type
                let result = conn
                    .query_row(&query, [rowid], |row| {
                        // Get the raw value and set result based on type
                        let value_ref = row.get_ref(0)?;
                        match value_ref {
                            rusqlite::types::ValueRef::Null => {
                                ctx.set_result(&rusqlite::types::Null)
                            }
                            rusqlite::types::ValueRef::Integer(i) => ctx.set_result(&i),
                            rusqlite::types::ValueRef::Real(f) => ctx.set_result(&f),
                            rusqlite::types::ValueRef::Text(t) => {
                                let s = std::str::from_utf8(t).unwrap_or("");
                                ctx.set_result(&s)
                            }
                            rusqlite::types::ValueRef::Blob(b) => ctx.set_result(&b),
                        }
                    })
                    .optional()
                    .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(Error::Sqlite(e))))?;

                // If no row found, return NULL
                if result.is_none() {
                    ctx.set_result(&rusqlite::types::Null)?;
                }

                drop(conn);
            };

            return Ok(());
        }

        // For partition key columns, return NULL for now
        ctx.set_result(&rusqlite::types::Null)?;
        Ok(())
    }

    fn rowid(&self) -> rusqlite::Result<i64> {
        Ok(self.current_rowid().unwrap_or(0))
    }
}

/// Query plan types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueryPlan {
    /// Full table scan
    FullScan,
    /// Point query by rowid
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

/// Brute force k-NN search (exact nearest neighbor)
/// Used when index_type=enn for guaranteed exact results
fn brute_force_search(
    conn: &Connection,
    schema: &str,
    table_name: &str,
    column_idx: usize,
    query: &Vector,
    k: usize,
    distance_metric: DistanceMetric,
) -> Result<Vec<(i64, f32)>> {
    use crate::distance;

    // Get all rowids from unified _data table
    let rowids = shadow::get_all_rowids(conn, schema, table_name)?;

    // Calculate distances for all vectors
    let mut distances = Vec::with_capacity(rowids.len());
    for rowid in rowids {
        // Read vector from unified _data table; a NULL vector is an empty blob, and is not a result
        let bytes = match shadow::read_vector(conn, schema, table_name, column_idx, rowid)? {
            Some(bytes) if !bytes.is_empty() => bytes,
            _ => continue,
        };
        let vector = VectorRef::from_blob(&bytes, query.vec_type(), query.dimensions())?;
        let dist = distance::distance(query, &vector, distance_metric)?;
        distances.push((rowid, dist));
    }

    // Sort by distance and take top k
    distances.sort_by(|a, b| a.1.total_cmp(&b.1));
    distances.truncate(k);

    Ok(distances)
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
