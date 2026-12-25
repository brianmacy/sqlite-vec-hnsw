//! SQL scalar function implementations

use crate::distance::{DistanceMetric, distance};
use crate::error::{Error, Result};
use crate::hnsw::HnswParams;
use crate::sql_name::{IndexTables, checked, qualified};
use crate::vector::{Vector, VectorType};
use rusqlite::Connection;
use rusqlite::functions::{Context, FunctionFlags};
use rusqlite::types::ValueRef;

const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Register all SQL functions with the database
pub fn register_all(db: &Connection) -> Result<()> {
    // Vector constructors
    register_vec_f32(db)?;
    register_vec_int8(db)?;
    register_vec_bit(db)?;

    // Distance functions
    register_vec_distance_l2(db)?;
    register_vec_distance_l1(db)?;
    register_vec_distance_cosine(db)?;
    register_vec_distance_hamming(db)?;

    // Vector operations
    register_vec_length(db)?;
    register_vec_type(db)?;
    register_vec_to_json(db)?;

    // Vector operations
    register_vec_add(db)?;
    register_vec_sub(db)?;
    register_vec_normalize(db)?;
    register_vec_slice(db)?;

    // Quantization
    register_vec_quantize_int8(db)?;
    register_vec_quantize_binary(db)?;

    // Metadata
    register_vec_version(db)?;
    let _ = register_vec_debug(db);

    // Management functions
    register_vec_rebuild_hnsw(db)?;

    Ok(())
}

/// Helper to parse vector from SQL value (JSON string or blob)
fn vector_from_sql(value: ValueRef, vec_type: VectorType) -> Result<Vector> {
    match value {
        ValueRef::Text(s) => {
            let json_str = std::str::from_utf8(s)
                .map_err(|e| Error::InvalidVectorFormat(format!("Invalid UTF-8: {}", e)))?;
            Vector::from_json(json_str, vec_type)
        }
        ValueRef::Blob(b) => {
            // Validate and determine dimensions from blob size
            let dimensions = match vec_type {
                VectorType::Float32 => {
                    // Must be a multiple of 4 bytes and non-empty
                    if b.is_empty() || b.len() % 4 != 0 {
                        return Err(Error::InvalidVectorFormat(format!(
                            "Float32 blob must be a non-zero multiple of 4 bytes, got {} bytes",
                            b.len()
                        )));
                    }
                    b.len() / 4
                }
                VectorType::Int8 => {
                    if b.is_empty() {
                        return Err(Error::InvalidVectorFormat(
                            "Int8 blob must not be empty".to_string(),
                        ));
                    }
                    b.len()
                }
                VectorType::Bit => {
                    if b.is_empty() {
                        return Err(Error::InvalidVectorFormat(
                            "Bit blob must not be empty".to_string(),
                        ));
                    }
                    b.len() * 8
                }
            };
            Vector::from_blob(b, vec_type, dimensions)
        }
        _ => Err(Error::InvalidVectorFormat(
            "Vector must be TEXT (JSON) or BLOB".to_string(),
        )),
    }
}

fn register_vec_f32(db: &Connection) -> Result<()> {
    db.create_scalar_function(
        "vec_f32",
        1,
        FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC,
        |ctx| {
            let value = ctx.get_raw(0);
            let vector = vector_from_sql(value, VectorType::Float32)
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
            Ok(vector.as_bytes().to_vec())
        },
    )
    .map_err(Error::Sqlite)?;
    Ok(())
}

fn register_vec_int8(db: &Connection) -> Result<()> {
    db.create_scalar_function(
        "vec_int8",
        1,
        FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC,
        |ctx| {
            let value = ctx.get_raw(0);
            let vector = vector_from_sql(value, VectorType::Int8)
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
            Ok(vector.as_bytes().to_vec())
        },
    )
    .map_err(Error::Sqlite)?;
    Ok(())
}

fn register_vec_bit(db: &Connection) -> Result<()> {
    db.create_scalar_function(
        "vec_bit",
        1,
        FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC,
        |ctx| {
            let value = ctx.get_raw(0);
            let vector = vector_from_sql(value, VectorType::Bit)
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
            Ok(vector.as_bytes().to_vec())
        },
    )
    .map_err(Error::Sqlite)?;
    Ok(())
}

/// Helper to extract two vectors from context for distance functions
fn get_two_vectors(ctx: &Context, vec_type: VectorType) -> rusqlite::Result<(Vector, Vector)> {
    let v1 = vector_from_sql(ctx.get_raw(0), vec_type)
        .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
    let v2 = vector_from_sql(ctx.get_raw(1), vec_type)
        .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
    Ok((v1, v2))
}

fn register_vec_distance_l2(db: &Connection) -> Result<()> {
    db.create_scalar_function(
        "vec_distance_l2",
        2,
        FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC,
        |ctx| {
            let (v1, v2) = get_two_vectors(ctx, VectorType::Float32)?;
            let dist = distance(&v1, &v2, DistanceMetric::L2)
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
            Ok(dist as f64)
        },
    )
    .map_err(Error::Sqlite)?;
    Ok(())
}

fn register_vec_distance_l1(db: &Connection) -> Result<()> {
    db.create_scalar_function(
        "vec_distance_l1",
        2,
        FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC,
        |ctx| {
            let (v1, v2) = get_two_vectors(ctx, VectorType::Float32)?;
            let dist = distance(&v1, &v2, DistanceMetric::L1)
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
            Ok(dist as f64)
        },
    )
    .map_err(Error::Sqlite)?;
    Ok(())
}

fn register_vec_distance_cosine(db: &Connection) -> Result<()> {
    db.create_scalar_function(
        "vec_distance_cosine",
        2,
        FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC,
        |ctx| {
            let (v1, v2) = get_two_vectors(ctx, VectorType::Float32)?;
            let dist = distance(&v1, &v2, DistanceMetric::Cosine)
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
            Ok(dist as f64)
        },
    )
    .map_err(Error::Sqlite)?;
    Ok(())
}

fn register_vec_distance_hamming(db: &Connection) -> Result<()> {
    db.create_scalar_function(
        "vec_distance_hamming",
        2,
        FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC,
        |ctx| {
            let (v1, v2) = get_two_vectors(ctx, VectorType::Bit)?;
            let dist = distance(&v1, &v2, DistanceMetric::Hamming)
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
            Ok(dist as f64)
        },
    )
    .map_err(Error::Sqlite)?;
    Ok(())
}

fn register_vec_length(db: &Connection) -> Result<()> {
    db.create_scalar_function(
        "vec_length",
        1,
        FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC,
        |ctx| {
            let value = ctx.get_raw(0);
            // Try to parse as any vector type
            let vector = vector_from_sql(value, VectorType::Float32)
                .or_else(|_| vector_from_sql(value, VectorType::Int8))
                .or_else(|_| vector_from_sql(value, VectorType::Bit))
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
            Ok(vector.dimensions() as i64)
        },
    )
    .map_err(Error::Sqlite)?;
    Ok(())
}

fn register_vec_type(db: &Connection) -> Result<()> {
    db.create_scalar_function(
        "vec_type",
        1,
        FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC,
        |ctx| {
            let value = ctx.get_raw(0);
            // Try to parse as any vector type
            let vector = vector_from_sql(value, VectorType::Float32)
                .or_else(|_| vector_from_sql(value, VectorType::Int8))
                .or_else(|_| vector_from_sql(value, VectorType::Bit))
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
            Ok(vector.vec_type().as_str())
        },
    )
    .map_err(Error::Sqlite)?;
    Ok(())
}

fn register_vec_to_json(db: &Connection) -> Result<()> {
    db.create_scalar_function(
        "vec_to_json",
        1,
        FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC,
        |ctx| {
            let value = ctx.get_raw(0);
            // Try to parse as any vector type
            let vector = vector_from_sql(value, VectorType::Float32)
                .or_else(|_| vector_from_sql(value, VectorType::Int8))
                .or_else(|_| vector_from_sql(value, VectorType::Bit))
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
            let json = vector
                .to_json()
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
            Ok(json)
        },
    )
    .map_err(Error::Sqlite)?;
    Ok(())
}

fn register_vec_add(db: &Connection) -> Result<()> {
    db.create_scalar_function(
        "vec_add",
        2,
        FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC,
        |ctx| {
            let vec1_blob = ctx.get_raw(0).as_blob()?;
            let vec2_blob = ctx.get_raw(1).as_blob()?;

            // Assume Float32 vectors
            let vec1 = Vector::from_blob(vec1_blob, VectorType::Float32, vec1_blob.len() / 4)
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
            let vec2 = Vector::from_blob(vec2_blob, VectorType::Float32, vec2_blob.len() / 4)
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;

            let result = vec1
                .add(&vec2)
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;

            Ok(result.as_bytes().to_vec())
        },
    )
    .map_err(Error::Sqlite)?;
    Ok(())
}

fn register_vec_sub(db: &Connection) -> Result<()> {
    db.create_scalar_function(
        "vec_sub",
        2,
        FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC,
        |ctx| {
            let vec1_blob = ctx.get_raw(0).as_blob()?;
            let vec2_blob = ctx.get_raw(1).as_blob()?;

            let vec1 = Vector::from_blob(vec1_blob, VectorType::Float32, vec1_blob.len() / 4)
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
            let vec2 = Vector::from_blob(vec2_blob, VectorType::Float32, vec2_blob.len() / 4)
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;

            let result = vec1
                .sub(&vec2)
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;

            Ok(result.as_bytes().to_vec())
        },
    )
    .map_err(Error::Sqlite)?;
    Ok(())
}

fn register_vec_normalize(db: &Connection) -> Result<()> {
    db.create_scalar_function(
        "vec_normalize",
        1,
        FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC,
        |ctx| {
            let vec_blob = ctx.get_raw(0).as_blob()?;

            let vec = Vector::from_blob(vec_blob, VectorType::Float32, vec_blob.len() / 4)
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;

            let result = vec
                .normalize()
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;

            Ok(result.as_bytes().to_vec())
        },
    )
    .map_err(Error::Sqlite)?;
    Ok(())
}

fn register_vec_slice(db: &Connection) -> Result<()> {
    db.create_scalar_function(
        "vec_slice",
        3,
        FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC,
        |ctx| {
            let vec_blob = ctx.get_raw(0).as_blob()?;
            let start = ctx.get::<i64>(1)? as usize;
            let end = ctx.get::<i64>(2)? as usize;

            let vec = Vector::from_blob(vec_blob, VectorType::Float32, vec_blob.len() / 4)
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;

            let result = vec
                .slice(start, end)
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;

            Ok(result.as_bytes().to_vec())
        },
    )
    .map_err(Error::Sqlite)?;
    Ok(())
}

fn register_vec_quantize_int8(db: &Connection) -> Result<()> {
    db.create_scalar_function(
        "vec_quantize_int8",
        1,
        FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC,
        |ctx| {
            let vec_blob = ctx.get_raw(0).as_blob()?;

            let vec = Vector::from_blob(vec_blob, VectorType::Float32, vec_blob.len() / 4)
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;

            let result = vec
                .quantize_int8()
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;

            Ok(result.as_bytes().to_vec())
        },
    )
    .map_err(Error::Sqlite)?;
    Ok(())
}

fn register_vec_quantize_binary(db: &Connection) -> Result<()> {
    db.create_scalar_function(
        "vec_quantize_binary",
        1,
        FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC,
        |ctx| {
            let vec_blob = ctx.get_raw(0).as_blob()?;

            let vec = Vector::from_blob(vec_blob, VectorType::Float32, vec_blob.len() / 4)
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;

            let result = vec
                .quantize_binary()
                .map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;

            Ok(result.as_bytes().to_vec())
        },
    )
    .map_err(Error::Sqlite)?;
    Ok(())
}

fn register_vec_version(db: &Connection) -> Result<()> {
    db.create_scalar_function(
        "vec_version",
        0,
        FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC,
        |_ctx| Ok(format!("sqlite-vec-hnsw {}", VERSION)),
    )
    .map_err(Error::Sqlite)?;
    Ok(())
}

fn register_vec_debug(_db: &Connection) -> Result<()> {
    // TODO: Implement vec_debug() function
    Err(Error::NotImplemented(
        "vec_debug() not yet implemented".to_string(),
    ))
}

/// Run `work` so that it either happens completely or, on an error, not at all. Works inside a transaction and outside.
fn all_or_nothing<T>(
    conn: &Connection,
    work: impl FnOnce() -> rusqlite::Result<T>,
) -> rusqlite::Result<T> {
    let in_transaction = !conn.is_autocommit();
    conn.execute_batch("SAVEPOINT vec_all_or_nothing")?;
    // Outside a transaction the RELEASE is the commit, which can fail too
    let error = match work() {
        Ok(value) => match conn.execute_batch("RELEASE vec_all_or_nothing") {
            Ok(()) => return Ok(value),
            Err(error) => error,
        },
        Err(error) => error,
    };
    // Some errors make SQLite roll back everything by itself. Otherwise the savepoint must not stay open: later writes
    // would wait for a commit that never comes.
    if !conn.is_autocommit() {
        let undone =
            conn.execute_batch("ROLLBACK TO vec_all_or_nothing; RELEASE vec_all_or_nothing");
        if undone.is_err() && !in_transaction {
            conn.execute_batch("ROLLBACK")?;
        } else {
            undone?;
        }
    }
    Err(error)
}

/// The database that has this table: `main` first, then `temp` and the attached ones.
fn schema_of(conn: &Connection, table_name: &str) -> rusqlite::Result<String> {
    let schemas: Vec<String> = conn
        .prepare("SELECT name FROM pragma_database_list ORDER BY seq")?
        .query_map([], |row| row.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    // No vec0 table can be created in a database with another name
    for schema in schemas.into_iter().filter(|name| checked(name).is_ok()) {
        let tables = qualified(&schema, "sqlite_master");
        let found: bool = conn.query_row(
            &format!(
                "SELECT EXISTS (SELECT 1 FROM {tables} WHERE type = 'table' AND name = ? COLLATE NOCASE)"
            ),
            [table_name],
            |row| row.get(0),
        )?;
        if found {
            return Ok(schema);
        }
    }
    Err(rusqlite::Error::UserFunctionError(
        format!("no such table: {table_name}").into(),
    ))
}

/// Rebuild an index by adding every vector to it again. Returns how many there were.
fn rebuild_hnsw(
    conn: &Connection,
    table_name: &str,
    column_name: &str,
    new_m: Option<i32>,
    new_ef_construction: Option<i32>,
) -> rusqlite::Result<usize> {
    let schema = schema_of(conn, table_name)?;
    let IndexTables { meta, nodes, edges } = IndexTables::new(&schema, table_name, column_name);
    let mut settings = vec![
        "entry_point_rowid = -1".to_string(),
        "entry_point_level = -1".to_string(),
        "num_nodes = 0".to_string(),
        "hnsw_version = 1".to_string(),
        format!("max_level = {}", HnswParams::default().max_level),
    ];
    if let Some(m) = new_m {
        settings.push(format!("m = {}", m));
        settings.push(format!("max_m0 = {}", m * 2));
    }
    if let Some(ef) = new_ef_construction {
        settings.push(format!("ef_construction = {}", ef));
    }
    let settings = settings.join(", ");
    conn.execute_batch(&format!(
        "UPDATE {meta} SET {settings} WHERE id = 1; DELETE FROM {nodes}; DELETE FROM {edges};"
    ))?;

    // Writing a vector, even the same one, adds it to the index. No temporary table: SQLite refuses to drop one while
    // another statement on the connection is reading.
    let table = qualified(&schema, table_name);
    conn.execute(
        &format!(
            "UPDATE {table} SET \"{column_name}\" = \"{column_name}\" WHERE \"{column_name}\" IS NOT NULL"
        ),
        [],
    )
}

fn register_vec_rebuild_hnsw(db: &Connection) -> Result<()> {
    db.create_scalar_function(
        "vec_rebuild_hnsw",
        -1, // Variable number of arguments (2 or 4)
        // Only when called directly, never from a view or trigger that came with the database file.
        FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DIRECTONLY,
        |ctx| -> rusqlite::Result<String> {
            let argc = ctx.len();
            if argc != 2 && argc != 4 {
                return Err(rusqlite::Error::UserFunctionError(
                    "vec_rebuild_hnsw() requires 2 or 4 arguments: table_name, column_name [, new_M, new_ef_construction]".into(),
                ));
            }

            let table_name = ctx.get::<String>(0)?;
            let column_name = ctx.get::<String>(1)?;
            for name in [&table_name, &column_name] {
                checked(name).map_err(|e| rusqlite::Error::UserFunctionError(Box::new(e)))?;
            }

            let (new_m, new_ef_construction) = if argc == 4 {
                let m = ctx.get::<i32>(2)?;
                let ef = ctx.get::<i32>(3)?;

                if !(2..=100).contains(&m) {
                    return Err(rusqlite::Error::UserFunctionError(
                        "M must be between 2 and 100".into(),
                    ));
                }
                if !(10..=2000).contains(&ef) {
                    return Err(rusqlite::Error::UserFunctionError(
                        "ef_construction must be between 10 and 2000".into(),
                    ));
                }
                (Some(m), Some(ef))
            } else {
                (None, None)
            };

            // Get database connection using Context::get_connection()
            let conn = unsafe { ctx.get_connection()? };

            let vector_count = all_or_nothing(&conn, || {
                rebuild_hnsw(&conn, &table_name, &column_name, new_m, new_ef_construction)
            })?;

            Ok(format!("Rebuilt HNSW index for {}.{}: {} vectors", table_name, column_name, vector_count))
        },
    )
    .map_err(Error::Sqlite)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_register_all_works() {
        let db = Connection::open_in_memory().unwrap();
        let result = register_all(&db);
        // Should succeed now that implemented functions are registered
        assert!(result.is_ok());
    }

    #[test]
    fn test_vec_f32_registration() {
        let db = Connection::open_in_memory().unwrap();
        assert!(register_vec_f32(&db).is_ok());

        // Test that the function works
        let result: rusqlite::Result<Vec<u8>> =
            db.query_row("SELECT vec_f32('[1.0, 2.0, 3.0]')", [], |row| row.get(0));
        assert!(result.is_ok());
    }

    #[test]
    fn test_vec_distance_l2_registration() {
        let db = Connection::open_in_memory().unwrap();
        assert!(register_vec_f32(&db).is_ok());
        assert!(register_vec_distance_l2(&db).is_ok());

        // Test that the function works
        let result: rusqlite::Result<f64> = db.query_row(
            "SELECT vec_distance_l2('[1.0, 2.0, 3.0]', '[4.0, 5.0, 6.0]')",
            [],
            |row| row.get(0),
        );
        assert!(result.is_ok());
        let distance = result.unwrap();
        // sqrt((3^2 + 3^2 + 3^2)) = sqrt(27) ≈ 5.196
        assert!((distance - 5.196).abs() < 0.01);
    }

    #[test]
    fn test_vec_length_registration() {
        let db = Connection::open_in_memory().unwrap();
        assert!(register_vec_f32(&db).is_ok());
        assert!(register_vec_length(&db).is_ok());

        let result: rusqlite::Result<i64> =
            db.query_row("SELECT vec_length('[1.0, 2.0, 3.0, 4.0]')", [], |row| {
                row.get(0)
            });
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), 4);
    }

    #[test]
    fn test_vec_version_registration() {
        let db = Connection::open_in_memory().unwrap();
        assert!(register_vec_version(&db).is_ok());

        let result: rusqlite::Result<String> =
            db.query_row("SELECT vec_version()", [], |row| row.get(0));
        assert!(result.is_ok());
        let version = result.unwrap();
        assert!(version.contains("sqlite-vec-hnsw"));
    }
}
