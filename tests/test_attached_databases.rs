//! A table and its index belong to one database: the one the table was created in.

mod common;

use common::*;
use rusqlite::Connection;

const SCHEMAS: [&str; 3] = ["main", "temp", "other"];

/// A table `t` in every database of one connection, each with one row that only it has.
fn one_table_per_schema() -> Connection {
    let db = open();
    db.execute_batch("ATTACH ':memory:' AS other").unwrap();
    for (i, schema) in SCHEMAS.into_iter().enumerate() {
        db.execute_batch(&format!(
            "CREATE VIRTUAL TABLE {schema}.t USING vec0({INDEXED}, note TEXT)"
        ))
        .unwrap_or_else(|e| panic!("{schema}: {e}"));
        add(&db, schema, i as i64 + 1);
    }
    db
}

fn add(db: &Connection, schema: &str, rowid: i64) {
    db.execute(
        &format!("INSERT INTO {schema}.t (rowid, v) VALUES (?, ?)"),
        rusqlite::params![rowid, vector(rowid)],
    )
    .unwrap_or_else(|e| panic!("{schema}: {e}"));
}

fn rows(db: &Connection, schema: &str) -> Vec<i64> {
    search_in(db, &format!("{schema}.t"), "v", &vector(1), 10)
        .unwrap_or_else(|e| panic!("{schema}: {e}"))
        .into_iter()
        .map(|(rowid, _)| rowid)
        .collect()
}

#[test]
fn the_index_is_in_the_database_of_its_table() {
    for schema in SCHEMAS {
        let db = open();
        db.execute_batch(&format!(
            "ATTACH ':memory:' AS other;
             CREATE VIRTUAL TABLE {schema}.t USING vec0({INDEXED});"
        ))
        .unwrap();
        for part in ["meta", "nodes", "edges"] {
            let found: i64 = one(
                &db,
                &format!(
                    "SELECT count(*) FROM {schema}.sqlite_master WHERE name = 't_v_hnsw_{part}'"
                ),
            );
            assert_eq!(found, 1, "{schema}, {part}");
        }
    }
}

#[test]
fn tables_with_the_same_name_do_not_share_an_index() {
    let db = one_table_per_schema();
    for (i, schema) in SCHEMAS.into_iter().enumerate() {
        assert_eq!(rows(&db, schema), [i as i64 + 1], "{schema}");
    }

    db.execute("UPDATE other.t SET v = ?", [vector(50)])
        .unwrap();
    db.execute("DELETE FROM temp.t", []).unwrap();
    add(&db, "other", 9);
    assert_eq!(rows(&db, "main"), [1]);
    assert_eq!(rows(&db, "temp"), [0i64; 0]);
    assert_eq!(rows(&db, "other"), [9, 3]);
    let level: Vec<u8> = one(&db, "SELECT vector FROM main.t_v_hnsw_nodes");
    assert_eq!(level.len(), 12);
}

#[test]
fn dropping_a_table_drops_only_its_own_index() {
    let db = one_table_per_schema();
    db.execute_batch("DROP TABLE other.t").unwrap();
    assert_eq!(rows(&db, "main"), [1]);
    assert_eq!(rows(&db, "temp"), [2]);
    let left: i64 = one(
        &db,
        "SELECT count(*) FROM other.sqlite_master WHERE name LIKE 't%'",
    );
    assert_eq!(left, 0);
    db.execute_batch(&format!(
        "CREATE VIRTUAL TABLE other.t USING vec0({INDEXED})"
    ))
    .unwrap();
    assert_eq!(rows(&db, "other"), [0i64; 0]);
}

/// The name in `ATTACH` is not part of the file, and may differ each time.
#[test]
fn a_file_keeps_its_index_when_attached() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("t.db");
    let path = file.to_str().unwrap();
    {
        let db = open();
        db.execute("ATTACH ? AS first", [path]).unwrap();
        db.execute_batch(&format!(
            "CREATE VIRTUAL TABLE first.t USING vec0({INDEXED})"
        ))
        .unwrap();
        add(&db, "first", 1);
    }
    {
        let db = open();
        db.execute("ATTACH ? AS \"second one\"", [path]).unwrap();
        add(&db, "\"second one\"", 2);
        assert_eq!(rows(&db, "\"second one\""), [1, 2]);
    }
    let db = Connection::open(&file).unwrap();
    sqlite_vec_hnsw::init(&db).unwrap();
    add(&db, "main", 3);
    assert_eq!(rows(&db, "main"), [1, 2, 3]);
    assert_index_holds(&db, "v", &[1, 2, 3]);
}

#[test]
fn rebuild_works_on_an_attached_table() {
    let db = open();
    db.execute_batch(&format!(
        "ATTACH ':memory:' AS other;
         CREATE VIRTUAL TABLE other.t USING vec0({INDEXED});"
    ))
    .unwrap();
    for rowid in 1..=5 {
        add(&db, "other", rowid);
    }
    db.execute_batch("DELETE FROM other.t_v_hnsw_nodes; DELETE FROM other.t_v_hnsw_edges")
        .unwrap();
    assert!(rebuild(&db).unwrap().contains("5 vectors"));
    assert_eq!(rows(&db, "other"), [1, 2, 3, 4, 5]);
}

/// With the same name twice, `main` is the one that is rebuilt.
#[test]
fn rebuild_prefers_main() {
    let db = one_table_per_schema();
    for schema in SCHEMAS {
        db.execute_batch(&format!(
            "DELETE FROM {schema}.t_v_hnsw_nodes; DELETE FROM {schema}.t_v_hnsw_edges;"
        ))
        .unwrap();
    }
    rebuild(&db).unwrap();
    assert_eq!(rows(&db, "main"), [1]);
    let others: i64 = one(
        &db,
        "SELECT (SELECT count(*) FROM temp.t_v_hnsw_nodes)
              + (SELECT count(*) FROM other.t_v_hnsw_nodes)",
    );
    assert_eq!(others, 0);
}

/// An index table that is already there does not belong to the new table, and what it holds is not about its rows.
#[test]
fn a_new_table_does_not_take_over_a_leftover_index() {
    let db = filled(INDEXED, 5);
    db.execute_batch(
        "CREATE TABLE keep AS SELECT * FROM t_v_hnsw_nodes;
         DROP TABLE t;
         CREATE TABLE t_v_hnsw_nodes (rowid INTEGER PRIMARY KEY, level, vector);
         INSERT INTO t_v_hnsw_nodes SELECT rowid, level, vector FROM keep;",
    )
    .unwrap();
    let created = db.execute_batch(&format!("CREATE VIRTUAL TABLE t USING vec0({INDEXED})"));
    let error = created.unwrap_err().to_string();
    assert!(error.contains("already exists"), "{error}");
    assert_eq!(one::<i64>(&db, "SELECT count(*) FROM t_v_hnsw_nodes"), 5);
}

/// Earlier versions put the index of an attached table in `main`.
#[test]
fn an_index_left_in_main_can_be_rebuilt_where_it_belongs() {
    let db = open();
    db.execute_batch(&format!(
        "ATTACH ':memory:' AS other;
         CREATE VIRTUAL TABLE other.t USING vec0({INDEXED});"
    ))
    .unwrap();
    add(&db, "other", 1);
    add(&db, "other", 2);
    db.execute_batch(
        "DROP TABLE IF EXISTS other.t_v_hnsw_meta;
         DROP TABLE IF EXISTS other.t_v_hnsw_nodes;
         DROP TABLE IF EXISTS other.t_v_hnsw_edges;",
    )
    .unwrap();

    let error = search_in(&db, "other.t", "v", &vector(1), 1)
        .unwrap_err()
        .to_string();
    assert!(error.contains("vec_rebuild_hnsw"), "{error}");
    db.execute("DELETE FROM other.t WHERE rowid = 2", [])
        .unwrap();
    rebuild(&db).unwrap();
    assert_eq!(rows(&db, "other"), [1]);
}
