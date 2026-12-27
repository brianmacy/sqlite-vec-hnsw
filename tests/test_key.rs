//! The declared INTEGER PRIMARY KEY: found without reading the table, and in one row only.

mod common;

use common::{floats, one, table};
use rusqlite::{Connection, Error, params};

const COLUMNS: &str = "label TEXT, id INTEGER PRIMARY KEY, v float[2] hnsw(M=8)";

fn filled(columns: &str) -> Connection {
    let db = table(columns);
    for id in 1..=50 {
        insert(&db, "INSERT", 100 + id).unwrap();
    }
    db
}

fn insert(db: &Connection, verb: &str, id: i64) -> rusqlite::Result<usize> {
    let vector = floats(&[id as f32, 1.0]);
    db.execute(
        &format!("{verb} INTO t (id, label, v) VALUES (?, ?, ?)"),
        params![id, format!("row {id}"), vector],
    )
}

fn plan(db: &Connection, sql: &str) -> String {
    db.query_row(&format!("EXPLAIN QUERY PLAN {sql}"), [], |row| row.get(3))
        .unwrap()
}

fn assert_duplicate(result: rusqlite::Result<usize>) {
    match result {
        Err(Error::SqliteFailure(code, Some(text))) => {
            assert_eq!(code.code, rusqlite::ErrorCode::ConstraintViolation);
            assert_eq!(text, "UNIQUE constraint failed: t.id");
        }
        other => panic!("{other:?}"),
    }
}

/// A table as older versions made it.
fn without_index(db: &Connection) {
    db.execute_batch("DROP INDEX t_data_key").unwrap();
}

fn indexes(db: &Connection) -> i64 {
    one(
        db,
        "SELECT count(*) FROM sqlite_master WHERE name = 't_data_key'",
    )
}

#[test]
fn a_row_is_found_by_its_key_and_by_its_rowid() {
    let db = filled(COLUMNS);
    for query in ["id = 107", "id = '107'", "rowid = 7", "id IN (107, 999)"] {
        let sql = format!("SELECT label FROM t WHERE {query}");
        assert!(plan(&db, &sql).ends_with(":2"), "{}", plan(&db, &sql));
        assert_eq!(one::<String>(&db, &sql), "row 107", "{query}");
    }
    for query in [
        "id = 999",
        "id = NULL",
        "id = 107.5",
        "id = 107 AND rowid = 8",
        "rowid = 99",
    ] {
        let sql = format!("SELECT count(*) FROM t WHERE {query}");
        assert_eq!(one::<i64>(&db, &sql), 0, "{query}");
    }
    let stored = plan(&db, "SELECT rowid FROM t_data WHERE col01 = 1");
    assert!(stored.contains("t_data_key"), "{stored}");
}

#[test]
fn a_key_in_use_is_refused() {
    let db = filled(COLUMNS);
    assert_duplicate(insert(&db, "INSERT", 107));
    assert_duplicate(insert(&db, "INSERT OR REPLACE", 107));
    assert_eq!(insert(&db, "INSERT OR IGNORE", 107).unwrap(), 0);
    assert_duplicate(db.execute("UPDATE t SET id = 107 WHERE id = 108", []));
    assert_eq!(one::<i64>(&db, "SELECT count(*) FROM t"), 50);
    assert_eq!(one::<i64>(&db, "SELECT num_nodes FROM t_v_hnsw_meta"), 50);

    // Its own key, a free one, and no key
    db.execute("UPDATE t SET id = 107, label = 'x' WHERE id = 107", [])
        .unwrap();
    db.execute("UPDATE t SET id = 300 WHERE id = 108", [])
        .unwrap();
    for _ in 0..2 {
        db.execute("INSERT INTO t (v) VALUES (?)", [floats(&[1.0, 2.0])])
            .unwrap();
    }
    db.execute("DELETE FROM t WHERE id = 107", []).unwrap();
    insert(&db, "INSERT", 107).unwrap();
    assert_eq!(one::<i64>(&db, "SELECT count(*) FROM t"), 52);
}

#[test]
fn a_table_of_an_older_version_works_and_a_rebuild_adds_the_index() {
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("old.db");
    let db = filled(COLUMNS);
    without_index(&db);
    db.execute("VACUUM INTO ?", [file.to_str().unwrap()])
        .unwrap();
    drop(db);

    let db = Connection::open(&file).unwrap();
    sqlite_vec_hnsw::init(&db).unwrap();
    assert_eq!(
        one::<String>(&db, "SELECT label FROM t WHERE id = 107"),
        "row 107"
    );
    db.execute("DELETE FROM t WHERE id = 108", []).unwrap();
    // As before: without the index it would read the whole table for each write
    insert(&db, "INSERT", 107).unwrap();
    assert_eq!(one::<i64>(&db, "SELECT count(*) FROM t WHERE id = 107"), 2);
    db.execute("DELETE FROM t WHERE rowid = (SELECT max(rowid) FROM t)", [])
        .unwrap();
    assert_eq!(indexes(&db), 0);

    db.execute_batch("BEGIN; SELECT vec_rebuild_hnsw('t', 'v'); ROLLBACK;")
        .unwrap();
    assert_eq!(indexes(&db), 0);
    insert(&db, "INSERT", 200).unwrap();
    one::<String>(&db, "SELECT vec_rebuild_hnsw('t', 'v')");
    assert_eq!(indexes(&db), 1);
    assert_duplicate(insert(&db, "INSERT", 107));
    assert_eq!(one::<String>(&db, "PRAGMA integrity_check"), "ok");
}
