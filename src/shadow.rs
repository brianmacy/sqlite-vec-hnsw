//! Shadow table management for vec0 virtual tables
//!
//! The vec0 virtual table uses shadow tables for persistent storage:
//! - {table}_data: All columns (vectors + non-vectors) in unified storage
//! - {table}_info: Version metadata
//! - {table}_{column}_hnsw_meta: HNSW index metadata
//! - {table}_{column}_hnsw_nodes: HNSW graph nodes (rowid, level, vector)
//! - {table}_{column}_hnsw_edges: HNSW graph edges

use crate::error::{Error, Result};
use crate::sql_name::{IndexTables, qualified};
use rusqlite::{Connection, OptionalExtension, Statement, ToSql};

/// Definition of a vector column for the _data table
#[derive(Debug, Clone)]
pub struct VectorColumnDef {
    pub name: String,
    pub dimensions: usize,
    pub element_size: usize, // 4 for float32, 1 for int8, etc.
}

/// Definition of a non-vector column for the _data table
#[derive(Debug, Clone)]
pub struct DataColumnDef {
    pub name: String,
    pub col_type: String, // "INTEGER", "TEXT", "REAL", "BLOB"
}

/// Configuration for shadow table creation
pub struct ShadowTablesConfig {
    /// Vector column definitions
    pub vector_columns: Vec<VectorColumnDef>,
    /// Non-vector column definitions for the unified _data table
    pub data_columns: Vec<DataColumnDef>,
}

/// Create all shadow tables for a vec0 virtual table
///
/// # Arguments
/// * `db` - Database connection
/// * `schema` - Schema name (typically "main")
/// * `table_name` - Name of the virtual table
/// * `config` - Shadow table configuration
pub fn create_shadow_tables(
    db: &Connection,
    schema: &str,
    table_name: &str,
    config: &ShadowTablesConfig,
) -> Result<()> {
    // One _data table for all columns: (rowid, vec00, vec01, ..., col00, col01, ...)
    let mut columns = String::from("rowid INTEGER PRIMARY KEY");
    for i in 0..config.vector_columns.len() {
        columns.push_str(&format!(", vec{i:02} BLOB"));
    }
    for (i, col) in config.data_columns.iter().enumerate() {
        columns.push_str(&format!(", col{i:02} {}", col.col_type));
    }
    let data = qualified(schema, &format!("{table_name}_data"));
    // Version of the table layout
    let info = qualified(schema, &format!("{table_name}_info"));
    db.execute_batch(&format!(
        "CREATE TABLE {data} ({columns});
         CREATE TABLE {info} (key TEXT PRIMARY KEY, value);
         INSERT INTO {info} (key, value) VALUES
             ('CREATE_VERSION', '0.2.0'),
             ('CREATE_VERSION_MAJOR', 0),
             ('CREATE_VERSION_MINOR', 2),
             ('CREATE_VERSION_PATCH', 0),
             ('STORAGE_SCHEMA', 'unified');"
    ))?;
    Ok(())
}

/// Create the tables of one index, without settings.
///
/// An error if one of them is there already: what it holds is not about the rows of the new table.
pub fn create_index_tables(db: &Connection, tables: &IndexTables) -> Result<()> {
    create_index_tables_if(db, tables, "")
}

/// Create the tables of one index that are missing.
pub fn create_missing_index_tables(db: &Connection, tables: &IndexTables) -> Result<()> {
    create_index_tables_if(db, tables, "IF NOT EXISTS")
}

fn create_index_tables_if(db: &Connection, tables: &IndexTables, condition: &str) -> Result<()> {
    let IndexTables { meta, nodes, edges } = tables;
    // The primary key of the edges is also their storage order, so that the links of a node are together. The distance
    // saves computing it again when links are pruned.
    db.execute_batch(&format!(
        "CREATE TABLE {condition} {meta} (\
         id INTEGER PRIMARY KEY CHECK (id = 1), \
         m INTEGER NOT NULL DEFAULT 32, \
         max_m0 INTEGER NOT NULL DEFAULT 64, \
         ef_construction INTEGER NOT NULL DEFAULT 400, \
         ef_search INTEGER NOT NULL DEFAULT 200, \
         max_level INTEGER NOT NULL DEFAULT 16, \
         level_factor REAL NOT NULL DEFAULT 0.28768207245178085, \
         entry_point_rowid INTEGER NOT NULL DEFAULT -1, \
         entry_point_level INTEGER NOT NULL DEFAULT -1, \
         num_nodes INTEGER NOT NULL DEFAULT 0, \
         dimensions INTEGER NOT NULL DEFAULT 0, \
         element_type TEXT NOT NULL DEFAULT 'float32', \
         distance_metric TEXT NOT NULL DEFAULT 'l2', \
         rng_seed INTEGER NOT NULL DEFAULT 12345, \
         hnsw_version INTEGER NOT NULL DEFAULT 1, \
         index_quantization TEXT NOT NULL DEFAULT 'none', \
         normalize_vectors INTEGER NOT NULL DEFAULT 1\
         );
         CREATE TABLE {condition} {nodes} (\
         rowid INTEGER PRIMARY KEY, \
         level INTEGER NOT NULL, \
         vector BLOB, \
         created_at INTEGER DEFAULT (unixepoch())\
         );
         CREATE TABLE {condition} {edges} (\
         from_rowid INTEGER NOT NULL, \
         to_rowid INTEGER NOT NULL, \
         level INTEGER NOT NULL, \
         distance REAL NOT NULL DEFAULT 0.0, \
         PRIMARY KEY (from_rowid, level, to_rowid)\
         ) WITHOUT ROWID;"
    ))?;
    Ok(())
}

/// Create the index on the declared key, column `col{key}` of the _data table, if it is missing.
///
/// It is not UNIQUE: with `OR REPLACE`, SQLite would delete the other row here and leave its vectors in the indexes.
pub(crate) fn create_key_index(
    db: &Connection,
    schema: &str,
    table_name: &str,
    key: usize,
) -> Result<()> {
    if has_key_index(db, schema, table_name, key)? {
        return Ok(());
    }
    // A table that was renamed keeps its index, under the old name
    let mut index = format!("{table_name}_data_key");
    let mut taken = db.prepare(&format!(
        "SELECT EXISTS (SELECT 1 FROM {} WHERE name = ? COLLATE NOCASE)",
        qualified(schema, "sqlite_master")
    ))?;
    let mut number = 1;
    while taken.query_row([&index], |row| row.get(0))? {
        number += 1;
        index = format!("{table_name}_data_key{number}");
    }
    db.execute_batch(&format!(
        "CREATE INDEX {} ON \"{table_name}_data\" (col{key:02})",
        qualified(schema, &index)
    ))?;
    Ok(())
}

/// Whether the declared key has an index, whatever its name. Tables of older versions have none.
pub(crate) fn has_key_index(
    db: &Connection,
    schema: &str,
    table_name: &str,
    key: usize,
) -> Result<bool> {
    Ok(db.query_row(
        "SELECT EXISTS (SELECT 1 FROM pragma_index_list(?1, ?2) AS list, pragma_index_info(list.name, ?2) AS part \
         WHERE NOT list.partial AND part.seqno = 0 AND part.name = ?3)",
        [
            &format!("{table_name}_data"),
            schema,
            &format!("col{key:02}"),
        ],
        |row| row.get(0),
    )?)
}

/// The rows with a value in a column of the _data table.
pub(crate) fn rowids_where(
    db: &Connection,
    schema: &str,
    table_name: &str,
    column: &str,
    value: &dyn ToSql,
) -> Result<Vec<i64>> {
    let data = qualified(schema, &format!("{table_name}_data"));
    let mut statement = db.prepare(&format!(
        "SELECT rowid FROM {data} WHERE {column} = ? ORDER BY rowid"
    ))?;
    let rowids = statement.query_map([value], |row| row.get(0))?;
    Ok(rowids.collect::<rusqlite::Result<_>>()?)
}

/// Check if a table name is a shadow table for vec0
pub fn is_shadow_table(name: &str) -> bool {
    const SHADOWS: &[&str] = &[
        "_data",
        "_info",
        // Old schema (for compatibility checks)
        "_rowids",
        "_chunks",
        "_auxiliary",
        "_metadatachunks00",
        "_metadatachunks01",
        "_metadatachunks02",
        "_metadatachunks03",
        "_metadatatext00",
        "_metadatatext01",
        "_metadatatext02",
        "_metadatatext03",
        "_vector_chunks00",
        "_vector_chunks01",
        "_vector_chunks02",
        "_vector_chunks03",
        "_hnsw_meta",
        "_hnsw_nodes",
        "_hnsw_edges",
    ];

    SHADOWS.iter().any(|&suffix| name.ends_with(suffix))
}

/// Insert a row into the unified _data table. An error if the rowid is taken.
///
/// # Arguments
/// * `db` - Database connection
/// * `schema` - Schema name
/// * `table_name` - Table name
/// * `rowid` - Rowid for the new row
/// * `vectors` - Vector data as bytes (one per vector column)
/// * `columns` - Non-vector column values
pub fn insert_row(
    db: &Connection,
    schema: &str,
    table_name: &str,
    rowid: i64,
    vectors: &[&[u8]],
    columns: &[impl ToSql],
) -> Result<()> {
    write_row(db, "INSERT", schema, table_name, rowid, vectors, columns)
}

/// Like [`insert_row`], but the new row takes the place of one with the same rowid.
pub fn replace_row(
    db: &Connection,
    schema: &str,
    table_name: &str,
    rowid: i64,
    vectors: &[&[u8]],
    columns: &[impl ToSql],
) -> Result<()> {
    write_row(db, "REPLACE", schema, table_name, rowid, vectors, columns)
}

fn write_row(
    db: &Connection,
    verb: &str,
    schema: &str,
    table_name: &str,
    rowid: i64,
    vectors: &[&[u8]],
    columns: &[impl ToSql],
) -> Result<()> {
    let mut names = String::from("rowid");
    let mut params: Vec<&dyn ToSql> = vec![&rowid];
    for (i, vector) in vectors.iter().enumerate() {
        names.push_str(&format!(", vec{i:02}"));
        params.push(vector);
    }
    for (i, column) in columns.iter().enumerate() {
        names.push_str(&format!(", col{i:02}"));
        params.push(column);
    }
    let table = qualified(schema, &format!("{table_name}_data"));
    let slots = vec!["?"; params.len()].join(", ");
    db.execute(
        &format!("{verb} INTO {table} ({names}) VALUES ({slots})"),
        params.as_slice(),
    )?;
    Ok(())
}

/// Read a vector from the unified _data table
///
/// # Arguments
/// * `db` - Database connection
/// * `schema` - Schema name
/// * `table_name` - Table name
/// * `vec_idx` - Vector column index (0, 1, 2, ...)
/// * `rowid` - Rowid of the vector to read
///
/// # Returns
/// Vector data as bytes, or None if not found
pub fn read_vector(
    db: &Connection,
    schema: &str,
    table_name: &str,
    vec_idx: usize,
    rowid: i64,
) -> Result<Option<Vec<u8>>> {
    let data_table = format!("{}_data", table_name);
    let query = format!(
        "SELECT vec{:02} FROM \"{}\".\"{}\" WHERE rowid = ?",
        vec_idx, schema, data_table
    );

    let result = db
        .query_row(&query, [rowid], |row| row.get::<_, Option<Vec<u8>>>(0))
        .optional()
        .map_err(Error::Sqlite)?;

    Ok(result.flatten())
}

/// Read a non-vector column from the unified _data table
///
/// # Arguments
/// * `db` - Database connection
/// * `schema` - Schema name
/// * `table_name` - Table name
/// * `col_idx` - Non-vector column index (0, 1, 2, ...)
/// * `rowid` - Rowid of the row to read
///
/// # Returns
/// Column value, or None if not found
pub fn read_column(
    db: &Connection,
    schema: &str,
    table_name: &str,
    col_idx: usize,
    rowid: i64,
) -> Result<Option<rusqlite::types::Value>> {
    let data_table = format!("{}_data", table_name);
    let query = format!(
        "SELECT col{:02} FROM \"{}\".\"{}\" WHERE rowid = ?",
        col_idx, schema, data_table
    );

    let result = db
        .query_row(&query, [rowid], |row| {
            row.get::<_, rusqlite::types::Value>(0)
        })
        .optional()
        .map_err(Error::Sqlite)?;

    Ok(result)
}

/// Update a row in the unified _data table
///
/// # Arguments
/// * `db` - Database connection
/// * `schema` - Schema name
/// * `table_name` - Table name
/// * `rowid` - Row ID
/// * `vectors` - Vector data as bytes (one per vector column, or None to skip)
/// * `columns` - Non-vector column values (or None to skip)
pub fn update_row(
    db: &Connection,
    schema: &str,
    table_name: &str,
    rowid: i64,
    vectors: &[Option<&[u8]>],
    columns: &[Option<impl ToSql>],
) -> Result<()> {
    let mut changes = Vec::new();
    let mut params: Vec<&dyn ToSql> = Vec::new();
    for (i, vector) in vectors.iter().enumerate() {
        if let Some(vector) = vector {
            changes.push(format!("vec{i:02} = ?"));
            params.push(vector);
        }
    }
    for (i, column) in columns.iter().enumerate() {
        if let Some(column) = column {
            changes.push(format!("col{i:02} = ?"));
            params.push(column);
        }
    }
    if changes.is_empty() {
        return Ok(());
    }
    params.push(&rowid);
    let table = qualified(schema, &format!("{table_name}_data"));
    db.execute(
        &format!("UPDATE {table} SET {} WHERE rowid = ?", changes.join(", ")),
        params.as_slice(),
    )?;
    Ok(())
}

/// A statement that deletes the row of the _data table with the rowid it is given.
pub(crate) fn prepare_delete<'a>(
    db: &'a Connection,
    schema: &str,
    table_name: &str,
) -> Result<Statement<'a>> {
    let table = qualified(schema, &format!("{table_name}_data"));
    Ok(db.prepare(&format!("DELETE FROM {table} WHERE rowid = ?"))?)
}

/// Delete a row from the unified _data table
///
/// # Arguments
/// * `db` - Database connection
/// * `schema` - Schema name
/// * `table_name` - Table name
/// * `rowid` - Row ID to delete
pub fn delete_row(db: &Connection, schema: &str, table_name: &str, rowid: i64) -> Result<()> {
    let data_table = format!("{}_data", table_name);
    let delete_sql = format!(
        "DELETE FROM \"{}\".\"{}\" WHERE rowid = ?",
        schema, data_table
    );

    db.execute(&delete_sql, [rowid]).map_err(Error::Sqlite)?;

    Ok(())
}

/// Get all rowids from the _data table (for full scan)
pub fn get_all_rowids(db: &Connection, schema: &str, table_name: &str) -> Result<Vec<i64>> {
    let data_table = format!("{}_data", table_name);
    let query = format!(
        "SELECT rowid FROM \"{}\".\"{}\" ORDER BY rowid",
        schema, data_table
    );

    let mut stmt = db.prepare(&query).map_err(Error::Sqlite)?;
    let rowids = stmt
        .query_map([], |row| row.get(0))
        .map_err(Error::Sqlite)?
        .collect::<std::result::Result<Vec<i64>, _>>()
        .map_err(Error::Sqlite)?;

    Ok(rowids)
}

/// Check if a row exists in the _data table
pub fn row_exists(db: &Connection, schema: &str, table_name: &str, rowid: i64) -> Result<bool> {
    let data_table = format!("{}_data", table_name);
    let query = format!(
        "SELECT 1 FROM \"{}\".\"{}\" WHERE rowid = ?",
        schema, data_table
    );

    let exists = db
        .query_row(&query, [rowid], |_| Ok(()))
        .optional()
        .map_err(Error::Sqlite)?
        .is_some();

    Ok(exists)
}

/// Get the next available rowid
pub fn next_rowid(db: &Connection, schema: &str, table_name: &str) -> Result<i64> {
    let data_table = format!("{}_data", table_name);
    let query = format!(
        "SELECT COALESCE(MAX(rowid), 0) + 1 FROM \"{}\".\"{}\"",
        schema, data_table
    );

    let rowid = db
        .query_row(&query, [], |row| row.get::<_, i64>(0))
        .map_err(Error::Sqlite)?;

    Ok(rowid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusqlite::Connection;

    #[test]
    fn test_create_shadow_tables_basic() {
        let db = Connection::open_in_memory().unwrap();

        let config = ShadowTablesConfig {
            vector_columns: vec![VectorColumnDef {
                name: "embedding".to_string(),
                dimensions: 768,
                element_size: 4,
            }],
            data_columns: vec![],
        };
        let result = create_shadow_tables(&db, "main", "test_table", &config);
        assert!(
            result.is_ok(),
            "Failed to create shadow tables: {:?}",
            result
        );

        // Verify tables were created
        let tables: Vec<String> = db
            .prepare("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();

        assert!(tables.contains(&"test_table_data".to_string()));
        assert!(tables.contains(&"test_table_info".to_string()));
    }

    #[test]
    fn test_create_shadow_tables_with_columns() {
        let db = Connection::open_in_memory().unwrap();

        let config = ShadowTablesConfig {
            vector_columns: vec![
                VectorColumnDef {
                    name: "embedding".to_string(),
                    dimensions: 768,
                    element_size: 4,
                },
                VectorColumnDef {
                    name: "embedding2".to_string(),
                    dimensions: 384,
                    element_size: 4,
                },
            ],
            data_columns: vec![
                DataColumnDef {
                    name: "id".to_string(),
                    col_type: "TEXT".to_string(),
                },
                DataColumnDef {
                    name: "score".to_string(),
                    col_type: "REAL".to_string(),
                },
            ],
        };
        let result = create_shadow_tables(&db, "main", "test_table", &config);
        assert!(result.is_ok());

        // Verify _data table has correct columns
        let schema: String = db
            .query_row(
                "SELECT sql FROM sqlite_master WHERE name='test_table_data'",
                [],
                |row| row.get(0),
            )
            .unwrap();

        assert!(schema.contains("vec00 BLOB"));
        assert!(schema.contains("vec01 BLOB"));
        assert!(schema.contains("col00 TEXT"));
        assert!(schema.contains("col01 REAL"));
    }

    #[test]
    fn test_create_hnsw_shadow_tables() {
        let db = Connection::open_in_memory().unwrap();

        let result = create_index_tables(&db, &IndexTables::new("main", "test_table", "embedding"));
        assert!(result.is_ok());

        // Verify HNSW tables were created
        let tables: Vec<String> = db
            .prepare("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'test_table_embedding_hnsw_%' ORDER BY name")
            .unwrap()
            .query_map([], |row| row.get(0))
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();

        assert!(tables.contains(&"test_table_embedding_hnsw_meta".to_string()));
        assert!(tables.contains(&"test_table_embedding_hnsw_nodes".to_string()));
        assert!(tables.contains(&"test_table_embedding_hnsw_edges".to_string()));
    }

    #[test]
    fn test_is_shadow_table() {
        assert!(is_shadow_table("test_table_data"));
        assert!(is_shadow_table("test_table_info"));
        assert!(is_shadow_table("test_table_embedding_hnsw_meta"));
        assert!(is_shadow_table("test_table_embedding_hnsw_nodes"));

        assert!(!is_shadow_table("test_table"));
        assert!(!is_shadow_table("other_table"));
    }

    #[test]
    fn test_insert_and_read_row() {
        let db = Connection::open_in_memory().unwrap();

        let config = ShadowTablesConfig {
            vector_columns: vec![VectorColumnDef {
                name: "embedding".to_string(),
                dimensions: 4,
                element_size: 4,
            }],
            data_columns: vec![DataColumnDef {
                name: "label".to_string(),
                col_type: "TEXT".to_string(),
            }],
        };
        create_shadow_tables(&db, "main", "test_table", &config).unwrap();

        // Insert a row
        let vector = [1.0f32, 2.0, 3.0, 4.0];
        let vector_bytes: Vec<u8> = vector.iter().flat_map(|f| f.to_le_bytes()).collect();
        let columns = vec![rusqlite::types::Value::Text("test_label".to_string())];

        insert_row(&db, "main", "test_table", 1, &[&vector_bytes], &columns).unwrap();

        // Read vector back
        let result = read_vector(&db, "main", "test_table", 0, 1).unwrap();
        assert!(result.is_some());
        assert_eq!(result.unwrap(), vector_bytes);

        // Read column back
        let col_result = read_column(&db, "main", "test_table", 0, 1).unwrap();
        assert!(col_result.is_some());
        if let rusqlite::types::Value::Text(s) = col_result.unwrap() {
            assert_eq!(s, "test_label");
        } else {
            panic!("Expected Text value");
        }
    }

    #[test]
    fn test_update_row() {
        let db = Connection::open_in_memory().unwrap();

        let config = ShadowTablesConfig {
            vector_columns: vec![VectorColumnDef {
                name: "embedding".to_string(),
                dimensions: 4,
                element_size: 4,
            }],
            data_columns: vec![DataColumnDef {
                name: "label".to_string(),
                col_type: "TEXT".to_string(),
            }],
        };
        create_shadow_tables(&db, "main", "test_table", &config).unwrap();

        // Insert a row
        let vector = [1.0f32, 2.0, 3.0, 4.0];
        let vector_bytes: Vec<u8> = vector.iter().flat_map(|f| f.to_le_bytes()).collect();
        let columns = vec![rusqlite::types::Value::Text("test_label".to_string())];

        insert_row(&db, "main", "test_table", 1, &[&vector_bytes], &columns).unwrap();

        // Update the row
        let new_vector = [5.0f32, 6.0, 7.0, 8.0];
        let new_vector_bytes: Vec<u8> = new_vector.iter().flat_map(|f| f.to_le_bytes()).collect();
        let new_columns = vec![Some(rusqlite::types::Value::Text("new_label".to_string()))];

        update_row(
            &db,
            "main",
            "test_table",
            1,
            &[Some(&new_vector_bytes[..])],
            &new_columns,
        )
        .unwrap();

        // Read back and verify
        let result = read_vector(&db, "main", "test_table", 0, 1).unwrap();
        assert!(result.is_some());
        assert_eq!(result.unwrap(), new_vector_bytes);

        let col_result = read_column(&db, "main", "test_table", 0, 1).unwrap();
        if let Some(rusqlite::types::Value::Text(s)) = col_result {
            assert_eq!(s, "new_label");
        } else {
            panic!("Expected Text value");
        }
    }

    #[test]
    fn test_delete_row() {
        let db = Connection::open_in_memory().unwrap();

        let config = ShadowTablesConfig {
            vector_columns: vec![VectorColumnDef {
                name: "embedding".to_string(),
                dimensions: 4,
                element_size: 4,
            }],
            data_columns: vec![],
        };
        create_shadow_tables(&db, "main", "test_table", &config).unwrap();

        // Insert a row
        let vector = [1.0f32, 2.0, 3.0, 4.0];
        let vector_bytes: Vec<u8> = vector.iter().flat_map(|f| f.to_le_bytes()).collect();

        insert_row(
            &db,
            "main",
            "test_table",
            1,
            &[&vector_bytes],
            &[] as &[i64],
        )
        .unwrap();

        // Verify it exists
        assert!(row_exists(&db, "main", "test_table", 1).unwrap());

        // Delete it
        delete_row(&db, "main", "test_table", 1).unwrap();

        // Verify it's gone
        assert!(!row_exists(&db, "main", "test_table", 1).unwrap());
    }

    #[test]
    fn test_get_all_rowids() {
        let db = Connection::open_in_memory().unwrap();

        let config = ShadowTablesConfig {
            vector_columns: vec![VectorColumnDef {
                name: "embedding".to_string(),
                dimensions: 4,
                element_size: 4,
            }],
            data_columns: vec![],
        };
        create_shadow_tables(&db, "main", "test_table", &config).unwrap();

        // Insert multiple rows
        let vector = [1.0f32, 2.0, 3.0, 4.0];
        let vector_bytes: Vec<u8> = vector.iter().flat_map(|f| f.to_le_bytes()).collect();

        insert_row(
            &db,
            "main",
            "test_table",
            1,
            &[&vector_bytes],
            &[] as &[i64],
        )
        .unwrap();
        insert_row(
            &db,
            "main",
            "test_table",
            5,
            &[&vector_bytes],
            &[] as &[i64],
        )
        .unwrap();
        insert_row(
            &db,
            "main",
            "test_table",
            10,
            &[&vector_bytes],
            &[] as &[i64],
        )
        .unwrap();

        // Get all rowids
        let rowids = get_all_rowids(&db, "main", "test_table").unwrap();
        assert_eq!(rowids, vec![1, 5, 10]);
    }

    #[test]
    fn test_next_rowid() {
        let db = Connection::open_in_memory().unwrap();

        let config = ShadowTablesConfig {
            vector_columns: vec![VectorColumnDef {
                name: "embedding".to_string(),
                dimensions: 4,
                element_size: 4,
            }],
            data_columns: vec![],
        };
        create_shadow_tables(&db, "main", "test_table", &config).unwrap();

        // Empty table should return 1
        assert_eq!(next_rowid(&db, "main", "test_table").unwrap(), 1);

        // Insert a row
        let vector = [1.0f32, 2.0, 3.0, 4.0];
        let vector_bytes: Vec<u8> = vector.iter().flat_map(|f| f.to_le_bytes()).collect();

        insert_row(
            &db,
            "main",
            "test_table",
            1,
            &[&vector_bytes],
            &[] as &[i64],
        )
        .unwrap();

        // Should return 2
        assert_eq!(next_rowid(&db, "main", "test_table").unwrap(), 2);

        // Insert at rowid 10
        insert_row(
            &db,
            "main",
            "test_table",
            10,
            &[&vector_bytes],
            &[] as &[i64],
        )
        .unwrap();

        // Should return 11
        assert_eq!(next_rowid(&db, "main", "test_table").unwrap(), 11);
    }
}
