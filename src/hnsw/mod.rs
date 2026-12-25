//! HNSW (Hierarchical Navigable Small World) index implementation

pub mod cache;
pub mod insert;
pub mod search;
pub mod statements;
pub mod storage;

use crate::connection_ext::step_error;
use crate::distance::DistanceMetric;
use crate::error::{Error, Result};
use crate::sql_name::IndexTables;
use crate::vector::{IndexQuantization, VectorType};
use rusqlite::{Connection, OptionalExtension};

/// HNSW index parameters
#[derive(Debug, Clone, Copy)]
pub struct HnswParams {
    /// Number of bidirectional links per node (default: 32)
    pub m: i32,
    /// Max connections at layer 0 (default: 64, typically 2*M)
    pub max_m0: i32,
    /// Dynamic candidate list size during construction (default: 400)
    pub ef_construction: i32,
    /// Dynamic candidate list size during search (default: 200)
    pub ef_search: i32,
    /// Maximum hierarchy depth (default: 16)
    pub max_level: i32,
    /// Level generation factor for exponential decay (1/ln(M))
    pub level_factor: f64,
    /// Use simple pruning (just keep closest) instead of RNG heuristic
    /// RNG heuristic is O(n²) and dominates insert time for large M
    /// Setting this to true gives ~2x faster inserts with minimal recall impact
    pub simple_prune: bool,
}

impl Default for HnswParams {
    fn default() -> Self {
        HnswParams {
            m: 32,
            max_m0: 64,
            ef_construction: 400,
            ef_search: 200,
            max_level: 16,
            level_factor: 1.0 / (32.0_f64).ln(),
            simple_prune: true, // Default to fast pruning
        }
    }
}

impl HnswParams {
    /// Create parameters for high recall (>95%)
    pub fn high_recall() -> Self {
        HnswParams {
            m: 32,
            max_m0: 64,
            ef_construction: 400,
            ef_search: 200,
            ..Default::default()
        }
    }

    /// Create parameters optimized for fast inserts
    pub fn hot_tier() -> Self {
        HnswParams {
            m: 32,
            max_m0: 64,
            ef_construction: 200,
            ef_search: 100,
            ..Default::default()
        }
    }

    /// Create parameters for balanced performance
    pub fn warm_tier() -> Self {
        HnswParams {
            m: 64,
            max_m0: 128,
            ef_construction: 600,
            ef_search: 400,
            ..Default::default()
        }
    }

    /// Create parameters for high quality index
    pub fn cold_tier() -> Self {
        HnswParams {
            m: 96,
            max_m0: 192,
            ef_construction: 1000,
            ef_search: 800,
            ..Default::default()
        }
    }
}

/// Highest level an index can have. Each level holds a fraction of the one below it, so real indexes stay far under it.
const MAX_LEVEL: i32 = 64;

/// HNSW index metadata (page-cache based - only ~64 bytes in memory)
#[derive(Debug, Clone)]
pub struct HnswMetadata {
    /// Index parameters
    pub params: HnswParams,

    /// Entry point node
    pub entry_point_rowid: i64, // -1 if empty
    pub entry_point_level: i32,

    /// Statistics (approximate, not authoritative)
    pub num_nodes: i32,

    /// Vector metadata
    pub dimensions: i32,
    pub element_type: VectorType,
    pub distance_metric: DistanceMetric,

    /// Index storage quantization (e.g., int8 for HNSW nodes)
    pub index_quantization: IndexQuantization,

    /// RNG seed for level generation
    pub rng_seed: u32,

    /// Version tracking
    pub hnsw_version: i64,

    /// Whether to normalize vectors (always true for Cosine to enable L2 internal)
    pub normalize_vectors: bool,
}

impl HnswMetadata {
    /// Whether the index has no rows. -1 alone can also be the rowid of a row.
    pub fn is_empty(&self) -> bool {
        self.entry_point_rowid == -1 && self.entry_point_level == -1
    }

    /// Whether the index holds normalized vectors. Only `float` vectors can be.
    fn is_normalized(&self) -> bool {
        self.distance_metric == DistanceMetric::Cosine
            && self.normalize_vectors
            && self.element_type == VectorType::Float32
    }

    /// Whether the index holds the `float` vectors of the table as int8.
    fn is_quantized(&self) -> bool {
        self.index_quantization == IndexQuantization::Int8
            && self.element_type == VectorType::Float32
    }

    /// The type of the vectors in the index
    pub fn stored_element_type(&self) -> VectorType {
        match self.is_quantized() {
            true => VectorType::Int8,
            false => self.element_type,
        }
    }

    /// Get the internal distance metric used for graph operations
    /// For Cosine with normalization, we use L2 internally for numerical stability
    pub fn internal_distance_metric(&self) -> DistanceMetric {
        if self.is_normalized() {
            DistanceMetric::L2
        } else {
            self.distance_metric
        }
    }

    /// Convert internal L2 distance to the user-requested metric
    /// For Cosine with normalized vectors: cosine_distance = L2² / 2
    pub fn convert_distance_for_output(&self, internal_dist: f32) -> f32 {
        let distance = match self.is_quantized() {
            // The index holds 127 for 1.0
            true => internal_dist / crate::vector::INDEX_INT8_SCALE,
            false => internal_dist,
        };
        match self.is_normalized() {
            true => distance * distance / 2.0,
            false => distance,
        }
    }
}

impl HnswMetadata {
    /// Create new metadata with default parameters
    pub fn new(dimensions: i32, element_type: VectorType, distance_metric: DistanceMetric) -> Self {
        Self::with_index_quantization(
            dimensions,
            element_type,
            distance_metric,
            IndexQuantization::None,
        )
    }

    /// Create new metadata with specific index quantization
    pub fn with_index_quantization(
        dimensions: i32,
        element_type: VectorType,
        distance_metric: DistanceMetric,
        index_quantization: IndexQuantization,
    ) -> Self {
        use std::collections::hash_map::RandomState;
        use std::hash::BuildHasher;

        // Generate a random seed
        let random_state = RandomState::new();
        let rng_seed = random_state.hash_one(std::time::SystemTime::now()) as u32;

        // Enable normalization by default for Cosine distance
        // This allows using L2 internally for better numerical stability
        let normalize_vectors = distance_metric == DistanceMetric::Cosine;

        HnswMetadata {
            params: HnswParams::default(),
            entry_point_rowid: -1,
            entry_point_level: -1,
            num_nodes: 0,
            dimensions,
            element_type,
            distance_metric,
            index_quantization,
            rng_seed,
            hnsw_version: 1,
            normalize_vectors,
        }
    }

    /// Load metadata from shadow table (single row schema). An error if an index cannot have these values.
    pub fn load_from_db(db: &Connection, tables: &IndexTables) -> Result<Option<Self>> {
        let metadata = Self::load_unchecked(db, tables)?;
        if let Some(metadata) = &metadata {
            metadata.check()?;
        }
        Ok(metadata)
    }

    /// An error if searching or inserting with these values would fail or not end: they come from the database file.
    pub(crate) fn check(&self) -> Result<()> {
        for (name, value, valid) in [
            ("max_level", self.params.max_level, 1..=MAX_LEVEL),
            ("entry_point_level", self.entry_point_level, -1..=MAX_LEVEL),
            ("dimensions", self.dimensions, 1..=i32::MAX),
        ] {
            if !valid.contains(&value) {
                return Err(Error::InvalidState(format!(
                    "HNSW index setting {name} is {value}, not {} to {}; the index is damaged",
                    valid.start(),
                    valid.end()
                )));
            }
        }
        Ok(())
    }

    /// Load metadata as it is in the shadow table, to repair or replace it.
    pub(crate) fn load_unchecked(db: &Connection, tables: &IndexTables) -> Result<Option<Self>> {
        // Single SELECT for all metadata (index_quantization, normalize_vectors are optional for backwards compat)
        let query = format!(
            "SELECT m, max_m0, ef_construction, ef_search, max_level, level_factor, \
             entry_point_rowid, entry_point_level, num_nodes, dimensions, \
             element_type, distance_metric, rng_seed, hnsw_version, \
             COALESCE(index_quantization, 'none') as index_quantization, \
             COALESCE(normalize_vectors, 1) as normalize_vectors \
             FROM {} WHERE id = 1",
            tables.meta
        );

        let result = db
            .query_row(&query, [], |row| {
                let distance_metric = match row.get::<_, String>(11)?.as_str() {
                    "l2" => DistanceMetric::L2,
                    "cosine" => DistanceMetric::Cosine,
                    "l1" => DistanceMetric::L1,
                    _ => DistanceMetric::L2,
                };
                // Default normalize_vectors based on distance metric for backwards compat
                let normalize_vectors_int: i32 = row.get(15)?;
                let normalize_vectors = if normalize_vectors_int != 0 {
                    // If explicitly set to true or default (1), use it
                    // For cosine, default to true; for others, default to false
                    distance_metric == DistanceMetric::Cosine
                } else {
                    false
                };

                Ok(HnswMetadata {
                    params: HnswParams {
                        m: row.get(0)?,
                        max_m0: row.get(1)?,
                        ef_construction: row.get(2)?,
                        ef_search: row.get(3)?,
                        max_level: row.get(4)?,
                        level_factor: row.get(5)?,
                        simple_prune: true, // Default to fast pruning
                    },
                    entry_point_rowid: row.get(6)?,
                    entry_point_level: row.get(7)?,
                    num_nodes: row.get(8)?,
                    dimensions: row.get(9)?,
                    element_type: match row.get::<_, String>(10)?.as_str() {
                        "float32" => VectorType::Float32,
                        "int8" => VectorType::Int8,
                        "bit" => VectorType::Bit,
                        _ => VectorType::Float32,
                    },
                    distance_metric,
                    rng_seed: row.get::<_, i64>(12)? as u32,
                    hnsw_version: row.get(13)?,
                    index_quantization: match row.get::<_, String>(14)?.as_str() {
                        "int8" => IndexQuantization::Int8,
                        _ => IndexQuantization::None,
                    },
                    normalize_vectors,
                })
            })
            .optional();

        match result {
            Ok(opt) => Ok(opt),
            Err(rusqlite::Error::SqliteFailure(err, _))
                if err.code == rusqlite::ErrorCode::Unknown =>
            {
                // Table doesn't exist
                Ok(None)
            }
            Err(e) => Err(Error::Sqlite(e)),
        }
    }

    /// Take over what was chosen for this index after its table was created, unless it cannot be right: the parameters
    /// given to `vec_rebuild_hnsw`, and the search size.
    pub(crate) fn keep_choices(&mut self, db: &Connection, tables: &IndexTables) -> Result<()> {
        let sql = format!(
            "SELECT m, max_m0, ef_construction, ef_search FROM {} WHERE id = 1",
            tables.meta
        );
        let stored: Option<[Option<i32>; 4]> = db
            .query_row(&sql, [], |row| {
                // A value of another type is damaged
                Ok([0, 1, 2, 3].map(|column| row.get(column).ok()))
            })
            .optional()?;
        let Some([m, max_m0, ef_construction, ef_search]) = stored else {
            return Ok(());
        };
        if let (Some(m), Some(max_m0)) = (m, max_m0)
            && m >= 2
            && max_m0 >= 4
        {
            self.params.m = m;
            self.params.max_m0 = max_m0;
        }
        if let Some(ef_construction) = ef_construction.filter(|&ef| ef >= 0) {
            self.params.ef_construction = ef_construction;
        }
        if let Some(ef_search) = ef_search.filter(|&ef| ef >= 0) {
            self.params.ef_search = ef_search;
        }
        Ok(())
    }

    /// Save metadata to shadow table (single row schema)
    pub fn save_to_db(&self, db: &Connection, tables: &IndexTables) -> Result<()> {
        // Single INSERT OR REPLACE for all metadata
        let sql = format!(
            "INSERT OR REPLACE INTO {} \
             (id, m, max_m0, ef_construction, ef_search, max_level, level_factor, \
              entry_point_rowid, entry_point_level, num_nodes, dimensions, \
              element_type, distance_metric, rng_seed, hnsw_version, index_quantization, normalize_vectors) \
             VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            tables.meta
        );

        db.execute(
            &sql,
            rusqlite::params![
                self.params.m,
                self.params.max_m0,
                self.params.ef_construction,
                self.params.ef_search,
                self.params.max_level,
                self.params.level_factor,
                self.entry_point_rowid,
                self.entry_point_level,
                self.num_nodes,
                self.dimensions,
                self.element_type.as_str(),
                self.distance_metric.as_str(),
                self.rng_seed as i64,
                self.hnsw_version,
                self.index_quantization.as_str(),
                self.normalize_vectors as i32,
            ],
        )?;

        Ok(())
    }

    /// Save only dynamic fields that change during operations (single UPDATE)
    /// Only saves: entry_point, num_nodes, hnsw_version
    pub fn save_dynamic_to_db(&self, db: &Connection, tables: &IndexTables) -> Result<()> {
        // Single UPDATE for dynamic fields
        let sql = format!(
            "UPDATE {} SET \
             entry_point_rowid = ?, \
             entry_point_level = ?, \
             num_nodes = ?, \
             hnsw_version = ? \
             WHERE id = 1",
            tables.meta
        );

        db.execute(
            &sql,
            rusqlite::params![
                self.entry_point_rowid,
                self.entry_point_level,
                self.num_nodes,
                self.hnsw_version,
            ],
        )?;

        Ok(())
    }

    /// Save dynamic metadata using cached prepared statement (FAST PATH)
    /// Uses single UPDATE statement for all dynamic fields
    ///
    /// # Safety
    /// cached_stmt must be a valid prepared statement for:
    /// UPDATE meta SET entry_point_rowid=?, entry_point_level=?, num_nodes=?, hnsw_version=? WHERE id=1
    #[allow(unsafe_op_in_unsafe_fn)]
    pub unsafe fn save_dynamic_to_db_cached(
        &self,
        cached_stmt: *mut rusqlite::ffi::sqlite3_stmt,
        _update_entry_point: bool, // ignored - always update all dynamic fields
    ) -> Result<()> {
        use crate::vtab::StmtHandleGuard;
        use rusqlite::ffi;

        // RAII guard: skip reset on create (saves 1 FFI call)
        let guard = StmtHandleGuard::new_skip_reset(cached_stmt)
            .ok_or_else(|| Error::InvalidParameter("null statement".to_string()))?;

        // Bind parameters: entry_point_rowid, entry_point_level, num_nodes, hnsw_version
        ffi::sqlite3_bind_int64(guard.as_ptr(), 1, self.entry_point_rowid);
        ffi::sqlite3_bind_int(guard.as_ptr(), 2, self.entry_point_level);
        ffi::sqlite3_bind_int(guard.as_ptr(), 3, self.num_nodes);
        ffi::sqlite3_bind_int64(guard.as_ptr(), 4, self.hnsw_version);

        let rc = ffi::sqlite3_step(guard.as_ptr());
        // Guard drops here, automatically resets statement

        if rc != ffi::SQLITE_DONE {
            return Err(step_error(guard.as_ptr(), rc));
        }
        Ok(())
    }

    /// Refresh entry point from database
    ///
    /// Reads only the dynamic fields (entry_point_rowid, entry_point_level, num_nodes)
    /// that can change when other connections insert vectors.
    ///
    /// This is called at the start of each insert to ensure we have the current
    /// entry point for HNSW traversal. SQLite's transaction locking ensures
    /// consistency within our operation.
    ///
    /// This replaces the old validate_and_refresh which had version checking overhead.
    pub fn refresh_entry_point(&mut self, db: &Connection, tables: &IndexTables) -> Result<()> {
        // Read only the dynamic fields we need - single row, 3 columns
        let query = format!(
            "SELECT entry_point_rowid, entry_point_level, num_nodes FROM {} WHERE id = 1",
            tables.meta
        );

        if let Some((entry_rowid, entry_level, num_nodes)) = db
            .query_row(&query, [], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, i32>(1)?,
                    row.get::<_, i32>(2)?,
                ))
            })
            .optional()?
        {
            self.entry_point_rowid = entry_rowid;
            self.entry_point_level = entry_level;
            self.num_nodes = num_nodes;
            self.check()?;
        }

        Ok(())
    }

    /// Refresh entry point using cached prepared statement (FAST PATH)
    ///
    /// # Safety
    /// cached_stmt must be a valid prepared statement for:
    /// SELECT entry_point_rowid, entry_point_level, num_nodes FROM meta WHERE id=1
    #[allow(unsafe_op_in_unsafe_fn)]
    pub unsafe fn refresh_entry_point_cached(
        &mut self,
        cached_stmt: *mut rusqlite::ffi::sqlite3_stmt,
    ) -> Result<()> {
        use crate::vtab::StmtHandleGuard;
        use rusqlite::ffi;

        // RAII guard: skip reset on create (saves 1 FFI call)
        let guard = StmtHandleGuard::new_skip_reset(cached_stmt)
            .ok_or_else(|| Error::InvalidParameter("null statement".to_string()))?;

        let rc = ffi::sqlite3_step(guard.as_ptr());
        if rc != ffi::SQLITE_ROW {
            return Err(crate::connection_ext::step_error(guard.as_ptr(), rc));
        }
        self.entry_point_rowid = ffi::sqlite3_column_int64(guard.as_ptr(), 0);
        self.entry_point_level = ffi::sqlite3_column_int(guard.as_ptr(), 1);
        self.num_nodes = ffi::sqlite3_column_int(guard.as_ptr(), 2);
        // Guard drops here, automatically resets statement

        self.check()
    }
}

// NOTE: HNSW operations use page-cache based design (no in-memory index struct)
// - insert::insert_hnsw() for vector insertion with HNSW indexing
// - search::search_hnsw() for k-NN queries using HNSW graph
// All functions query shadow tables directly rather than maintaining in-memory state

#[cfg(test)]
mod tests {
    use super::*;

    fn test_index() -> IndexTables {
        IndexTables::new("main", "test_table", "embedding")
    }

    #[test]
    fn test_hnsw_params_default() {
        let params = HnswParams::default();
        assert_eq!(params.m, 32);
        assert_eq!(params.max_m0, 64);
        assert_eq!(params.ef_construction, 400);
        assert_eq!(params.ef_search, 200);
    }

    #[test]
    fn test_hnsw_params_high_recall() {
        let params = HnswParams::high_recall();
        assert_eq!(params.m, 32);
        assert_eq!(params.ef_construction, 400);
    }

    #[test]
    fn test_hnsw_params_tiers() {
        let hot = HnswParams::hot_tier();
        assert_eq!(hot.m, 32);
        assert_eq!(hot.ef_construction, 200);

        let warm = HnswParams::warm_tier();
        assert_eq!(warm.m, 64);
        assert_eq!(warm.ef_construction, 600);

        let cold = HnswParams::cold_tier();
        assert_eq!(cold.m, 96);
        assert_eq!(cold.ef_construction, 1000);
    }

    #[test]
    fn test_hnsw_metadata_save_and_load() {
        use crate::shadow;

        let db = Connection::open_in_memory().unwrap();

        // Create HNSW shadow tables
        shadow::create_index_tables(&db, &test_index()).unwrap();

        // Create and save metadata
        let metadata = HnswMetadata::new(384, VectorType::Float32, DistanceMetric::L2);
        metadata.save_to_db(&db, &test_index()).unwrap();

        // Load it back
        let loaded = HnswMetadata::load_from_db(&db, &test_index())
            .unwrap()
            .expect("Metadata should exist");

        assert_eq!(loaded.dimensions, 384);
        assert_eq!(loaded.entry_point_rowid, -1);
        assert_eq!(loaded.num_nodes, 0);
        assert_eq!(loaded.params.m, 32);
        assert_eq!(loaded.params.max_m0, 64);
    }

    #[test]
    fn test_hnsw_metadata_load_nonexistent() {
        let db = Connection::open_in_memory().unwrap();

        // Try to load from non-existent table (should return None gracefully)
        let result =
            HnswMetadata::load_from_db(&db, &IndexTables::new("main", "nonexistent", "col"));

        // Should not panic, just return None
        assert!(result.is_ok());
    }
}
