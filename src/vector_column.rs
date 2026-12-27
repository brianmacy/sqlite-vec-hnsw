//! A vector column of a vec0 table, and its index.

use crate::distance::DistanceMetric;
use crate::error::{Error, Result};
use crate::hnsw::statements::HnswStmtCache;
use crate::hnsw::storage::{self, Edge, HnswNode};
use crate::hnsw::{HnswMetadata, insert, search};
use crate::shadow;
use crate::sql_name::{IndexTables, qualified};
use crate::vector::{IndexQuantization, Vector, VectorRef, VectorType};
use rusqlite::types::ValueRef;
use rusqlite::{Connection, ErrorCode, OptionalExtension, ToSql};
use std::cell::RefCell;

/// What indexes have always been created with. It is not the 1/ln(M) of `HnswParams`, but close to it for the default M.
const LEVEL_FACTOR: f64 = 0.28768207245178085;

/// A vector column as the table definition declares it.
pub(crate) struct VectorColumn {
    pub name: String,
    pub vec_type: VectorType,
    pub dimensions: usize,
    pub distance_metric: DistanceMetric,
    /// Only with `hnsw()`
    pub index: Option<Index>,
}

impl VectorColumn {
    /// The bytes to store for a value of this column. NULL is stored as an empty blob.
    pub fn decode(&self, value: ValueRef<'_>) -> Result<Vec<u8>> {
        let bytes = match value {
            ValueRef::Null => return Ok(Vec::new()),
            ValueRef::Blob(blob) => blob.to_vec(),
            ValueRef::Text(text) => {
                let json = std::str::from_utf8(text)
                    .map_err(|e| Error::InvalidVectorFormat(e.to_string()))?;
                Vector::from_json(json, self.vec_type)?.as_bytes().to_vec()
            }
            ValueRef::Integer(_) | ValueRef::Real(_) => {
                return Err(Error::InvalidVectorType(format!(
                    "expected a blob or JSON text, got {}",
                    value.data_type()
                )));
            }
        };
        if bytes.is_empty() {
            return Err(Error::InvalidParameter(
                "zero-length vectors are not supported".to_string(),
            ));
        }
        if bytes.len() != self.vec_type.byte_len(self.dimensions) {
            let actual = match self.vec_type {
                VectorType::Float32 => bytes.len() / 4,
                VectorType::Int8 => bytes.len(),
                VectorType::Bit => bytes.len() * 8,
            };
            return Err(Error::InvalidParameter(format!(
                "Dimension mismatch for vector column: expected {} dimensions, got {actual}",
                self.dimensions
            )));
        }
        Ok(bytes)
    }

    /// The stored vector of a row. NULL is `None`.
    pub fn stored<'a>(&self, rowid: i64, bytes: &'a [u8]) -> Result<Option<VectorRef<'a>>> {
        if bytes.is_empty() {
            return Ok(None);
        }
        VectorRef::from_blob(bytes, self.vec_type, self.dimensions)
            .map(Some)
            .map_err(|error| match error {
                Error::DamagedVector(what) => Error::DamagedVector(format!("row {rowid}: {what}")),
                other => other,
            })
    }

    /// The settings of a new index on this column.
    fn new_settings(&self, index: &Index) -> HnswMetadata {
        let mut settings = HnswMetadata::with_index_quantization(
            self.dimensions as i32,
            self.vec_type,
            self.distance_metric,
            index.quantization,
        );
        settings.params.level_factor = LEVEL_FACTOR;
        // Earlier versions created tables with an M that leaves rows without links
        if let Some(m) = index.m.filter(|&m| m >= 2) {
            settings.params.m = m;
            settings.params.max_m0 = m.saturating_mul(2);
        }
        if let Some(ef_construction) = index.ef_construction {
            settings.params.ef_construction = ef_construction;
        }
        settings
    }

    /// Create the tables of the index, if the column has one.
    pub fn create_index(&self, db: &Connection) -> Result<()> {
        let Some(index) = &self.index else {
            return Ok(());
        };
        shadow::create_index_tables(db, &index.tables)?;
        self.new_settings(index).save_to_db(db, &index.tables)
    }

    /// The settings of the index as they are stored. An error if the index is missing, or is not one of this column.
    pub fn settings(&self, db: &Connection, index: &Index) -> Result<HnswMetadata> {
        let settings = HnswMetadata::load_from_db(db, &index.tables)?.ok_or_else(|| {
            Error::InvalidState(format!(
                "HNSW index not available for column '{}'. Check index integrity or rebuild with vec_rebuild_hnsw()",
                self.name
            ))
        })?;
        if settings.dimensions as usize != self.dimensions || settings.element_type != self.vec_type
        {
            return Err(Error::InvalidState(format!(
                "HNSW index of column '{}' is for {}[{}], not {}[{}]; the index is damaged, rebuild it with vec_rebuild_hnsw()",
                self.name,
                settings.element_type.as_str(),
                settings.dimensions,
                self.vec_type.as_str(),
                self.dimensions
            )));
        }
        Ok(settings)
    }

    /// What writing this vector does to the index. Everything that can be wrong is found here, before the first write.
    pub fn plan(&self, db: &Connection, vector: &[u8]) -> Result<Option<IndexChange>> {
        let Some(index) = &self.index else {
            return Ok(None);
        };
        if vector.is_empty() {
            return Ok(Some(IndexChange::Remove));
        }
        let settings = self.settings(db, index)?;
        if !insert::belongs_in_index(&settings, vector) {
            return Ok(Some(IndexChange::Remove));
        }
        let vector = insert::index_vector(&settings, vector)?;
        Ok(Some(IndexChange::Put { settings, vector }))
    }

    /// Nearest rows and their distances.
    pub fn search(
        &self,
        db: &Connection,
        index: &Index,
        query: &[u8],
        k: usize,
    ) -> Result<Vec<(i64, f32)>> {
        let settings = self.settings(db, index)?;
        let mut statements = HnswStmtCache::default();
        // SAFETY: dropped before the connection is closed
        unsafe { statements.prepare_search(db, &index.tables)? };
        search::search_hnsw(
            db,
            &settings,
            &index.tables,
            query,
            k,
            None,
            Some(&statements),
        )
    }

    /// Make the index again from the table definition and the stored vectors, whatever state it is in.
    ///
    /// Returns the number of vectors in it.
    pub fn rebuild(
        &mut self,
        db: &Connection,
        source: &VectorSource,
        m: Option<i32>,
        ef_construction: Option<i32>,
    ) -> Result<usize> {
        let Some(mut index) = self.index.take() else {
            return Err(Error::InvalidParameter(format!(
                "column '{}' has no HNSW index",
                self.name
            )));
        };
        let result = self.rebuild_index(db, source, &mut index, m, ef_construction);
        self.index = Some(index);
        result
    }

    fn rebuild_index(
        &self,
        db: &Connection,
        source: &VectorSource,
        index: &mut Index,
        m: Option<i32>,
        ef_construction: Option<i32>,
    ) -> Result<usize> {
        shadow::create_missing_index_tables(db, &index.tables)?;
        let mut settings = self.new_settings(index);
        settings.keep_choices(db, &index.tables)?;
        if let Some(m) = m {
            settings.params.m = m;
            settings.params.max_m0 = m.saturating_mul(2);
        }
        if let Some(ef_construction) = ef_construction {
            settings.params.ef_construction = ef_construction;
        }
        let IndexTables { nodes, edges, .. } = &index.tables;
        db.execute(&format!("DELETE FROM {nodes}"), [])?;
        db.execute(&format!("DELETE FROM {edges}"), [])?;
        settings.save_to_db(db, &index.tables)?;

        let mut count = 0;
        let mut statement = db.prepare(&format!(
            "SELECT rowid, {} FROM {} ORDER BY rowid",
            source.column(),
            source.data_table()
        ))?;
        let mut rows = statement.query([])?;
        while let Some(row) = rows.next()? {
            let rowid = row.get(0)?;
            let bytes = match row.get_ref(1)? {
                ValueRef::Null => &[],
                ValueRef::Blob(blob) => blob,
                other => {
                    let what = format!("row {rowid}: {} instead of a blob", other.data_type());
                    return Err(Error::DamagedVector(what));
                }
            };
            if let Some(vector) = self.stored(rowid, bytes)?
                && insert::belongs_in_index(&settings, vector.as_bytes())
            {
                let vector = insert::index_vector(&settings, vector.as_bytes())?;
                index.put(db, rowid, &mut settings, &vector)?;
                count += 1;
            }
        }
        Ok(count)
    }

    /// What is wrong with the stored vectors or the index, for `PRAGMA integrity_check`. The first thing found.
    ///
    /// An error only when the check cannot be done now.
    pub fn damage(&self, db: &Connection, source: &VectorSource) -> Result<Option<String>> {
        let found = self
            .damaged_vector(db, source)
            .and_then(|found| match (&self.index, found) {
                (Some(index), None) => self.damaged_index(db, index),
                (_, found) => Ok(found),
            });
        match found {
            Err(error) if !is_temporary(&error) => Ok(Some(error.to_string())),
            found => found,
        }
    }

    fn damaged_vector(&self, db: &Connection, source: &VectorSource) -> Result<Option<String>> {
        // An empty blob is NULL
        let sql = format!(
            "SELECT rowid FROM {table} WHERE {column} IS NOT NULL AND \
             (typeof({column}) <> 'blob' OR length({column}) NOT IN (0, ?)) LIMIT 1",
            table = source.data_table(),
            column = source.column(),
        );
        let length = self.vec_type.byte_len(self.dimensions) as i64;
        let row = db.query_row(&sql, [length], |row| row.get(0)).optional()?;
        Ok(row.map(|rowid: i64| format!("the stored vector of row {rowid} is damaged")))
    }

    fn damaged_index(&self, db: &Connection, index: &Index) -> Result<Option<String>> {
        let settings = self.settings(db, index)?;
        let IndexTables { nodes, edges, .. } = &index.tables;
        let length = settings
            .stored_element_type()
            .byte_len(settings.dimensions as usize) as i64;
        let damaged: Option<i64> = db
            .query_row(
                &format!(
                    "SELECT rowid FROM {nodes} \
                     WHERE typeof(vector) <> 'blob' OR length(vector) <> ? LIMIT 1"
                ),
                [length],
                |row| row.get(0),
            )
            .optional()?;
        if let Some(rowid) = damaged {
            return Ok(Some(format!(
                "the vector of row {rowid} in the HNSW index is damaged"
            )));
        }
        // Whether the table can be read
        db.query_row(
            &format!("SELECT count(*) FROM (SELECT * FROM {edges} LIMIT 1)"),
            [],
            |_| Ok(()),
        )?;

        let entry = settings.entry_point_rowid;
        let exists = |sql: String, params: &[&dyn ToSql]| -> Result<bool> {
            Ok(db.query_row(&format!("SELECT EXISTS ({sql})"), params, |row| row.get(0))?)
        };
        if settings.is_empty() {
            let has_rows = exists(format!("SELECT 1 FROM {nodes}"), &[])?;
            return Ok(has_rows.then(|| "the HNSW index has rows but no entry point".to_string()));
        }
        let has_entry = exists(format!("SELECT 1 FROM {nodes} WHERE rowid = ?"), &[&entry])?;
        Ok((!has_entry).then(|| {
            format!("the entry point of the HNSW index, row {entry}, does not exist in it")
        }))
    }
}

/// Whether the same check can succeed later, or on another connection.
fn is_temporary(error: &Error) -> bool {
    let Error::Sqlite(rusqlite::Error::SqliteFailure(code, _)) = error else {
        return false;
    };
    matches!(
        code.code,
        ErrorCode::DatabaseBusy
            | ErrorCode::DatabaseLocked
            | ErrorCode::OperationInterrupted
            | ErrorCode::OutOfMemory
            | ErrorCode::SystemIoFailure
    )
}

/// Where the vectors of a column are stored.
pub(crate) struct VectorSource<'a> {
    pub schema: &'a str,
    pub table: &'a str,
    /// Position among the vector columns
    pub slot: usize,
}

impl VectorSource<'_> {
    fn data_table(&self) -> String {
        qualified(self.schema, &format!("{}_data", self.table))
    }

    fn column(&self) -> String {
        format!("vec{:02}", self.slot)
    }
}

/// The index of a vector column.
pub(crate) struct Index {
    pub tables: IndexTables,
    pub statements: HnswStmtCache,
    pub quantization: IndexQuantization,
    /// As declared, if at all
    pub m: Option<i32>,
    pub ef_construction: Option<i32>,
    /// Links of other rows that the last change changed, as they were before it
    pub old_links: RefCell<insert::OldLinks>,
}

/// What a write to a row does to an index.
pub(crate) enum IndexChange {
    Put {
        /// As stored when the change was planned
        settings: HnswMetadata,
        vector: Vector,
    },
    Remove,
}

/// What an index holds about a row, and its settings.
pub(crate) struct Before {
    entry: Option<(HnswNode, Vec<Edge>)>,
    settings: Option<HnswMetadata>,
}

impl Before {
    /// Of an index that does not have the row.
    pub fn without_row(settings: &HnswMetadata) -> Self {
        Before {
            entry: None,
            settings: Some(settings.clone()),
        }
    }
}

impl Index {
    pub fn before(&self, db: &Connection, rowid: i64) -> Result<Before> {
        let entry = match storage::fetch_node_data(db, &self.tables, rowid, None)? {
            Some(node) => Some((node, storage::fetch_edges(db, &self.tables, rowid)?)),
            None => None,
        };
        Ok(Before {
            entry,
            settings: HnswMetadata::load_unchecked(db, &self.tables)?,
        })
    }

    /// Undo changes for a row since `before`.
    pub fn restore(&self, db: &Connection, rowid: i64, before: &Before) -> Result<()> {
        storage::remove_node(db, &self.tables, rowid, None)?;
        let old_links = self.old_links.borrow();
        // The links from and to this row are part of `before`
        for (&(from, level), links) in old_links.iter().filter(|((from, _), _)| *from != rowid) {
            let links: Vec<_> = links
                .iter()
                .copied()
                .filter(|&(to, _)| to != rowid)
                .collect();
            storage::replace_links(db, &self.tables, from, level, &links)?;
        }
        if let Some((node, edges)) = &before.entry {
            storage::insert_node(db, &self.tables, rowid, node.level, &node.vector, None)?;
            storage::insert_edges_batch(db, &self.tables, edges)?;
        }
        match &before.settings {
            Some(settings) => settings.save_dynamic_to_db(db, &self.tables),
            None => Ok(()),
        }
    }

    /// Make a change for a row, whatever the index holds about it now.
    pub fn apply(&mut self, db: &Connection, rowid: i64, change: &mut IndexChange) -> Result<()> {
        self.old_links.borrow_mut().clear();
        match change {
            IndexChange::Remove => self.remove(db, rowid),
            IndexChange::Put { settings, vector } => {
                // Adding it again would only cost time, and could move it to another level
                if storage::has_node(db, &self.tables, rowid, vector.as_bytes())? {
                    return Ok(());
                }
                self.remove(db, rowid)?;
                self.add(db, rowid, settings, vector)
            }
        }
    }

    /// Take a row out, whether the index has it or not.
    fn remove(&self, db: &Connection, rowid: i64) -> Result<()> {
        let settings = HnswMetadata::load_unchecked(db, &self.tables);
        match insert::unless_damaged(settings)?.flatten() {
            Some(settings) => {
                insert::remove_index_vector(db, &settings, &self.tables, rowid, &self.old_links)
            }
            None => storage::remove_node(db, &self.tables, rowid, None),
        }
    }

    /// Add a row that the index does not have.
    pub fn put(
        &mut self,
        db: &Connection,
        rowid: i64,
        settings: &mut HnswMetadata,
        vector: &Vector,
    ) -> Result<()> {
        self.old_links.borrow_mut().clear();
        self.add(db, rowid, settings, vector)
    }

    fn add(
        &mut self,
        db: &Connection,
        rowid: i64,
        settings: &mut HnswMetadata,
        vector: &Vector,
    ) -> Result<()> {
        // SAFETY: always this connection and these tables
        unsafe { self.statements.prepare(db, &self.tables)? };
        let statements = Some(&self.statements);
        insert::insert_index_vector(
            db,
            settings,
            &self.tables,
            rowid,
            vector,
            statements,
            Some(&self.old_links),
        )
    }
}
