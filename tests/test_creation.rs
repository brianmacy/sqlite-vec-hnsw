//! Which tables can be created, and that tables from before a rule still work.

mod common;

use common::*;
use rusqlite::Connection;
use rusqlite::config::DbConfig;

#[test]
fn definitions_that_cannot_work_are_refused() {
    for (columns, reason) in [
        ("v float[3] hnsw(M=0)", "M must be"),
        ("v float[3] hnsw(M=1)", "M must be"),
        ("v float[3] hnsw(M=-1)", "M must be"),
        ("v float[3] hnsw(M=-2147483648)", "M must be"),
        ("v float[3] hnsw(M=1073741824)", "M must be"),
        ("v float[0]", "dimensions"),
        ("v float[0] hnsw()", "dimensions"),
        ("v int8[0]", "dimensions"),
        ("v float[2147483648]", "dimensions"),
        ("v float[4294967296] hnsw()", "dimensions"),
        ("v float[3] hnsw(distance=hamming)", "hamming"),
        ("v int8[3] hnsw(distance=hamming)", "hamming"),
        ("v bit[16] hnsw()", "bit"),
        ("a float[3], v float[3] hnsw(M=0)", "M must be"),
    ] {
        let db = open();
        let created = db.execute_batch(&format!("CREATE VIRTUAL TABLE t USING vec0({columns})"));
        let error = created.expect_err(columns).to_string();
        assert!(error.contains(reason), "{columns}: {error}");
        // Nothing is left of it
        assert_eq!(one::<i64>(&db, "SELECT count(*) FROM sqlite_master"), 0);
    }
}

#[test]
fn other_definitions_are_not() {
    for columns in [
        "v float[3] hnsw(M=2)",
        "v float[3] hnsw(M=100, ef_construction=0)",
        "v float[1]",
        "v bit[16]",
        "v bit[8]",
        "v int8[2] hnsw(distance=cosine)",
        "v float[2147483647]",
    ] {
        table(columns);
    }
}

/// Change a definition behind the back of the extension, as if an earlier version had made the table.
fn redefine(path: &std::path::Path, from: &str, to: &str) {
    let db = Connection::open(path).unwrap();
    // The SQLite of macOS protects sqlite_master unless this is off
    db.set_db_config(DbConfig::SQLITE_DBCONFIG_DEFENSIVE, false)
        .unwrap();
    db.execute_batch(&format!(
        "PRAGMA writable_schema = ON;
         UPDATE sqlite_master SET sql = replace(sql, '{from}', '{to}') WHERE name = 't';
         PRAGMA writable_schema = OFF;"
    ))
    .unwrap();
}

#[test]
fn tables_with_such_definitions_still_open() {
    for (columns, option, old, damage) in [
        (
            "v float[3] hnsw(M=8)",
            "M=8",
            "M=0",
            "UPDATE t_v_hnsw_meta SET m = 0, max_m0 = 0",
        ),
        (
            "v float[3] hnsw(M=8)",
            "M=8",
            "M=-1",
            "UPDATE t_v_hnsw_meta SET m = -1, max_m0 = -2",
        ),
        (
            "v float[3] hnsw(distance=l2)",
            "distance=l2",
            "distance=hamming",
            "UPDATE t_v_hnsw_meta SET distance_metric = 'hamming'",
        ),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.db");
        {
            let db = Connection::open(&path).unwrap();
            sqlite_vec_hnsw::init(&db).unwrap();
            db.execute_batch(&format!("CREATE VIRTUAL TABLE t USING vec0({columns})"))
                .unwrap();
            db.execute_batch(damage).unwrap();
        }
        redefine(&path, option, old);
        let db = Connection::open(&path).unwrap();
        sqlite_vec_hnsw::init(&db).unwrap();
        fill(&db, 40);
        assert_eq!(one::<i64>(&db, "SELECT count(*) FROM t"), 40, "{old}");
        assert!(!search(&db, &vector(3), 5).unwrap().is_empty(), "{old}");
        rebuild(&db).unwrap();
        assert_eq!(lost(&db, 40), [0i64; 0], "{old}");
    }
}
