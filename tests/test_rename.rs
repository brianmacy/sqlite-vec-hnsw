//! `ALTER TABLE ... RENAME TO` keeps the table and what is stored behind it together.

mod common;

use common::{floats, one, open};
use rusqlite::{Connection, params};

const COLUMNS: &str =
    "id INTEGER PRIMARY KEY, label TEXT, v float[2] hnsw(M=8), \"w\" float[2] hnsw(M=8)";

fn create(db: &Connection, table: &str) {
    db.execute_batch(&format!(
        "CREATE VIRTUAL TABLE {table} USING vec0({COLUMNS})"
    ))
    .unwrap();
}

fn insert(db: &Connection, table: &str, id: i64) -> rusqlite::Result<usize> {
    let vector = floats(&[id as f32, 1.0]);
    db.execute(
        &format!("INSERT INTO {table} (id, label, v, w) VALUES (?, ?, ?3, ?3)"),
        params![id, format!("row {id}"), vector],
    )
}

fn filled() -> Connection {
    let db = open();
    create(&db, "t");
    for id in 1..=20 {
        insert(&db, "t", id).unwrap();
    }
    db
}

/// Every way to use the table works, and it has `rows` rows.
fn assert_works(db: &Connection, table: &str, rows: i64) {
    let count = |db: &Connection| one::<i64>(db, &format!("SELECT count(*) FROM {table}"));
    assert_eq!(count(db), rows);
    for column in ["v", "w"] {
        let nearest: String = db
            .query_row(
                &format!("SELECT label FROM {table} WHERE {column} MATCH ? AND k = 1"),
                [floats(&[7.0, 1.0])],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(nearest, "row 7");
    }
    let plan: String = db
        .query_row(
            &format!("EXPLAIN QUERY PLAN SELECT label FROM {table} WHERE id = 7"),
            [],
            |row| row.get(3),
        )
        .unwrap();
    assert!(plan.ends_with(":2"), "{plan}");
    insert(db, table, 500).unwrap();
    assert!(insert(db, table, 500).is_err(), "a second row with the key");
    db.execute(&format!("DELETE FROM {table} WHERE id = 500"), [])
        .unwrap();
    assert_eq!(count(db), rows);
    assert_eq!(one::<String>(db, "PRAGMA integrity_check"), "ok");
}

fn names_like(db: &Connection, schema: &str, pattern: &str) -> i64 {
    one(
        db,
        &format!(
            "SELECT count(*) FROM {schema}.sqlite_master WHERE type = 'table' AND name LIKE '{pattern}'"
        ),
    )
}

#[test]
fn a_renamed_table_works() {
    let db = filled();
    db.execute_batch("ALTER TABLE t RENAME TO \"new name\"")
        .unwrap();
    assert_works(&db, "\"new name\"", 20);
    assert_eq!(names_like(&db, "main", "t%"), 0);
    assert_eq!(names_like(&db, "main", "new name%"), 9);
    db.execute_batch("ALTER TABLE \"new name\" RENAME TO t")
        .unwrap();
    assert_works(&db, "t", 20);
    db.execute_batch("DROP TABLE t").unwrap();
    assert_eq!(one::<i64>(&db, "SELECT count(*) FROM sqlite_master"), 0);
}

#[test]
fn the_old_name_can_be_used_again() {
    let db = filled();
    db.execute_batch("ALTER TABLE t RENAME TO u").unwrap();
    create(&db, "t");
    for id in 1..=20 {
        insert(&db, "t", id).unwrap();
    }
    assert_works(&db, "t", 20);
    assert_works(&db, "u", 20);
}

#[test]
fn a_table_with_statements_that_were_used_before_works() {
    let db = filled();
    let mut count = db.prepare("SELECT count(*) FROM t").unwrap();
    assert_eq!(count.query_row([], |row| row.get::<_, i64>(0)).unwrap(), 20);
    db.execute_batch("ALTER TABLE t RENAME TO u").unwrap();
    assert!(count.query_row([], |row| row.get::<_, i64>(0)).is_err());
    assert_works(&db, "u", 20);
}

#[test]
fn a_rename_is_undone_with_its_transaction() {
    let db = filled();
    db.execute_batch("BEGIN; ALTER TABLE t RENAME TO u")
        .unwrap();
    assert_eq!(one::<i64>(&db, "SELECT count(*) FROM u"), 20);
    db.execute_batch("ROLLBACK").unwrap();
    assert_works(&db, "t", 20);
}

#[test]
fn a_refused_rename_changes_nothing() {
    for transaction in [false, true] {
        let db = filled();
        db.execute_batch("CREATE TABLE u_w_hnsw_edges (x)").unwrap();
        if transaction {
            db.execute_batch("BEGIN").unwrap();
        }
        for name in ["u", "\"a\"\"b\""] {
            db.execute_batch(&format!("ALTER TABLE t RENAME TO {name}"))
                .unwrap_err();
            assert_eq!(one::<i64>(&db, "SELECT count(*) FROM t"), 20);
        }
        if transaction {
            db.execute_batch("COMMIT").unwrap();
        }
        assert_works(&db, "t", 20);
        assert_eq!(names_like(&db, "main", "u%"), 1);
    }
}

#[test]
fn only_the_database_of_the_table_changes() {
    let db = filled();
    db.execute_batch("ATTACH ':memory:' AS other").unwrap();
    create(&db, "other.t");
    insert(&db, "other.t", 7).unwrap();
    db.execute_batch("ALTER TABLE other.t RENAME TO u").unwrap();
    assert_eq!(names_like(&db, "other", "u%"), 9);
    assert_eq!(names_like(&db, "main", "u%"), 0);
    assert_works(&db, "other.u", 1);
    assert_works(&db, "main.t", 20);
}

#[test]
fn a_table_that_an_older_version_renamed_can_be_renamed_back() {
    let db = filled();
    db.execute_batch("ALTER TABLE t RENAME TO u").unwrap();
    // Older versions left these behind
    let behind: Vec<String> = db
        .prepare(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name LIKE 'u\\_%' ESCAPE '\\'",
        )
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(behind.len(), 8);
    for table in behind {
        let old = format!("t{}", &table[1..]);
        db.execute_batch(&format!("ALTER TABLE \"{table}\" RENAME TO \"{old}\""))
            .unwrap();
    }
    assert!(
        db.prepare("SELECT count(*) FROM u")
            .and_then(|mut s| s.query_row([], |r| r.get::<_, i64>(0)))
            .is_err()
    );
    db.execute_batch("ALTER TABLE u RENAME TO t").unwrap();
    assert_works(&db, "t", 20);
    db.execute_batch("ALTER TABLE t RENAME TO u").unwrap();
    assert_works(&db, "u", 20);
}

/// Tables with the names that the storage of old versions had.
fn with_neighbors(db: &Connection) {
    create(db, "t_chunks");
    for id in 1..=20 {
        insert(db, "t_chunks", id).unwrap();
    }
    db.execute_batch(
        "CREATE TABLE t_rowids (mine); CREATE TABLE t_auxiliary (mine); CREATE TABLE t_vector_chunks00 (mine)",
    )
    .unwrap();
}

fn assert_neighbors(db: &Connection) {
    assert_works(db, "t_chunks", 20);
    db.execute_batch("SELECT t_rowids.mine, t_auxiliary.mine, t_vector_chunks00.mine FROM t_rowids, t_auxiliary, t_vector_chunks00")
        .unwrap();
}

#[test]
fn a_rename_and_a_drop_leave_other_tables_alone() {
    let db = filled();
    with_neighbors(&db);
    db.execute_batch("ALTER TABLE t RENAME TO u").unwrap();
    assert_neighbors(&db);
    db.execute_batch("ALTER TABLE u RENAME TO t; DROP TABLE t")
        .unwrap();
    assert_neighbors(&db);
    assert_eq!(names_like(&db, "main", "t\\_v\\_%' ESCAPE '\\"), 0);
}

#[test]
fn the_storage_of_an_old_version_goes_with_its_table() {
    let db = filled();
    db.execute_batch(
        "DELETE FROM t_info WHERE key = 'STORAGE_SCHEMA';
         CREATE TABLE t_chunks (a); CREATE TABLE t_rowids (a); CREATE TABLE t_vector_chunks00 (a);
         CREATE TABLE t_v_hnsw_levels (a);",
    )
    .unwrap();
    db.execute_batch("ALTER TABLE t RENAME TO u").unwrap();
    assert_eq!(names_like(&db, "main", "u%"), 13);
    db.execute_batch("DROP TABLE u").unwrap();
    assert_eq!(one::<i64>(&db, "SELECT count(*) FROM sqlite_master"), 0);
}

#[test]
fn a_table_with_a_damaged_info_table_can_be_renamed_and_dropped() {
    for damage in [
        "DROP TABLE t_info",
        "DROP TABLE t_info; CREATE TABLE t_info (x)",
    ] {
        let db = filled();
        db.execute_batch(damage).unwrap();
        db.execute_batch("ALTER TABLE t RENAME TO u").unwrap();
        assert_works(&db, "u", 20);
        db.execute_batch("DROP TABLE u").unwrap();
        assert_eq!(one::<i64>(&db, "SELECT count(*) FROM sqlite_master"), 0);
    }
}
