//! `vec_rebuild_hnsw` makes an index from the table definition and the stored vectors, whatever state it is in, or
//! changes nothing.

mod common;

use common::*;
use rusqlite::{Connection, ErrorCode};

const ROWS: i64 = 60;

fn settings(db: &Connection, column: &str) -> String {
    one(
        db,
        &format!(
            "SELECT m || ' ' || max_m0 || ' ' || ef_construction || ' ' || dimensions || ' ' || element_type
                || ' ' || distance_metric || ' ' || index_quantization || ' ' || normalize_vectors
             FROM t_{column}_hnsw_meta"
        ),
    )
}

fn all() -> Vec<i64> {
    (1..=ROWS).collect()
}

#[test]
fn every_kind_of_damage_is_repaired() {
    for metric in ["cosine", "l2", "l1"] {
        let declared = format!("v float[3] hnsw(M=8, ef_construction=50, distance={metric})");
        for damage in [
            "UPDATE t_v_hnsw_meta SET dimensions = 2",
            "UPDATE t_v_hnsw_meta SET dimensions = 8",
            "UPDATE t_v_hnsw_meta SET element_type = 'int8'",
            "UPDATE t_v_hnsw_meta SET distance_metric = 'nonsense'",
            "UPDATE t_v_hnsw_meta SET index_quantization = 'int8'",
            "UPDATE t_v_hnsw_meta SET max_level = 0, entry_point_level = 99",
            "UPDATE t_v_hnsw_meta SET dimensions = 'text', num_nodes = 'text'",
            "UPDATE t_v_hnsw_meta SET m = 0, max_m0 = 0",
            "UPDATE t_v_hnsw_meta SET level_factor = 1e300",
            "DELETE FROM t_v_hnsw_meta",
            "DROP TABLE t_v_hnsw_meta",
            "DROP TABLE t_v_hnsw_nodes",
            "DROP TABLE t_v_hnsw_edges",
            "DROP TABLE t_v_hnsw_meta; DROP TABLE t_v_hnsw_nodes; DROP TABLE t_v_hnsw_edges",
            "DELETE FROM t_v_hnsw_nodes",
            "UPDATE t_v_hnsw_nodes SET vector = x'00'",
        ] {
            let db = filled(&declared, ROWS);
            let before = settings(&db, "v");
            db.execute_batch(damage).unwrap();
            let result = rebuild(&db).unwrap_or_else(|e| panic!("{metric}, {damage}: {e}"));
            assert!(result.contains("60 vectors"), "{result}");
            assert_eq!(settings(&db, "v"), before, "{metric}, {damage}");
            assert_index_holds(&db, "v", &all());
            assert_eq!(lost(&db, ROWS), [0i64; 0], "{metric}, {damage}");
            insert(&db, ROWS + 1);
        }
    }
}

#[test]
fn an_empty_table_is_repaired_too() {
    let db = table("v float[3] hnsw(M=8, ef_construction=50)");
    let before = settings(&db, "v");
    db.execute_batch("DELETE FROM t_v_hnsw_meta").unwrap();
    assert!(rebuild(&db).unwrap().contains("0 vectors"));
    assert_eq!(settings(&db, "v"), before);
    insert(&db, 1);
    assert_index_holds(&db, "v", &[1]);
}

/// Rebuilding one index wrote to all, so damage in another stopped it.
#[test]
fn one_index_is_rebuilt_while_another_is_damaged() {
    let db = table("v float[3] hnsw(), w float[2] hnsw(distance=l2)");
    for rowid in 1..=ROWS {
        db.execute(
            "INSERT INTO t (rowid, v, w) VALUES (?, ?, ?)",
            rusqlite::params![rowid, vector(rowid), floats(&[rowid as f32, 1.0])],
        )
        .unwrap();
    }
    db.execute_batch(
        "UPDATE t_v_hnsw_meta SET max_level = 0; UPDATE t_w_hnsw_meta SET max_level = 0;",
    )
    .unwrap();
    rebuild_column(&db, "v").unwrap();
    assert_index_holds(&db, "v", &all());
    assert_eq!(lost(&db, ROWS), [0i64; 0]);
    assert!(search_in(&db, "t", "w", &floats(&[5.0, 1.0]), 1).is_err());
    let nodes = "SELECT sum(rowid * (level + 1)) FROM t_v_hnsw_nodes";
    let before: i64 = one(&db, nodes);
    rebuild_column(&db, "w").unwrap();
    assert_index_holds(&db, "w", &all());
    assert_eq!(one::<i64>(&db, nodes), before);
    let nearest = search_in(&db, "t", "w", &floats(&[5.0, 1.0]), 1).unwrap();
    assert_eq!(nearest[0].0, 5);
}

/// The values came through their text, which NaN does not have.
#[test]
fn values_without_a_text_do_not_stop_a_rebuild() {
    let db = filled(INDEXED, ROWS);
    db.execute_batch(
        "INSERT INTO t (rowid, v) VALUES (101, x'0000C07F0000803F00000040');
         INSERT INTO t (rowid, v) VALUES (102, x'0000807F0000803F00000040');
         INSERT INTO t (rowid, v) VALUES (103, NULL);",
    )
    .unwrap();
    rebuild(&db).unwrap();
    assert_eq!(lost(&db, ROWS), [0i64; 0]);
    assert_eq!(one::<i64>(&db, "SELECT count(*) FROM t_data"), ROWS + 3);
}

#[test]
fn new_parameters_stay_until_the_next_ones() {
    let db = filled(INDEXED, ROWS);
    db.query_row("SELECT vec_rebuild_hnsw('t', 'v', 6, 77)", [], |_| Ok(()))
        .unwrap();
    let chosen = settings(&db, "v");
    assert!(chosen.starts_with("6 12 77 3 float32"), "{chosen}");
    rebuild(&db).unwrap();
    assert_eq!(settings(&db, "v"), chosen);
}

/// The search size has no option, so programs set it in the index table.
#[test]
fn a_rebuild_keeps_the_search_size() {
    let db = filled(INDEXED, ROWS);
    db.execute_batch("UPDATE t_v_hnsw_meta SET ef_search = 321")
        .unwrap();
    rebuild(&db).unwrap();
    assert_eq!(one::<i64>(&db, "SELECT ef_search FROM t_v_hnsw_meta"), 321);
}

#[test]
fn a_stored_vector_that_is_damaged_stops_the_rebuild() {
    let db = filled(INDEXED, ROWS);
    db.execute_batch("UPDATE t_data SET vec00 = x'0102' WHERE rowid = 7")
        .unwrap();
    let error = rebuild(&db).unwrap_err().to_string();
    assert!(error.contains("row 7"), "{error}");
    assert!(error.contains("Stored vector is damaged"), "{error}");
    assert_index_holds(&db, "v", &all());
}

#[test]
fn there_must_be_an_index_to_rebuild() {
    let db = filled("v float[3], note TEXT", 3);
    db.execute_batch(
        "CREATE TABLE plain (v); INSERT INTO plain VALUES (1); CREATE VIEW seen AS SELECT 1 AS v;",
    )
    .unwrap();
    for (table, column) in [
        ("t", "v"),
        ("t", "note"),
        ("t", "missing"),
        ("missing", "v"),
        ("plain", "v"),
        ("seen", "v"),
    ] {
        let result = db.query_row("SELECT vec_rebuild_hnsw(?, ?)", [table, column], |_| Ok(()));
        assert!(result.is_err(), "{table}, {column}");
    }
    assert_eq!(one::<i64>(&db, "SELECT count(*) FROM plain"), 1);
    assert_eq!(one::<i64>(&db, "SELECT count(*) FROM t"), 3);
}

/// Names are the same in any case, as elsewhere in SQL.
#[test]
fn names_in_another_case() {
    let db = filled(INDEXED, 5);
    db.query_row("SELECT vec_rebuild_hnsw('T', 'V')", [], |_| Ok(()))
        .unwrap();
    assert_index_holds(&db, "v", &[1, 2, 3, 4, 5]);
}

/// An interrupted rebuild left a transaction open that nobody knew of: everything written later was lost.
#[test]
fn an_interrupted_rebuild_leaves_nothing_behind() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.db");
    let db = Connection::open(&path).unwrap();
    sqlite_vec_hnsw::init(&db).unwrap();
    db.execute_batch(&format!("CREATE VIRTUAL TABLE t USING vec0({INDEXED})"))
        .unwrap();
    fill(&db, 60);
    let mut rows = 60;
    let mut interrupted = 0;
    // Close together at first, where the savepoint is made and the index emptied
    for after in (1..100).chain((100..40_000).step_by(611)) {
        if let Err(error) = interrupted_after(&db, after, || rebuild(&db)) {
            interrupted += 1;
            assert_eq!(
                error.sqlite_error_code(),
                Some(ErrorCode::OperationInterrupted),
                "{after}: {error}"
            );
        }
        assert!(db.is_autocommit(), "after {after}");
        if after % 7 == 0 {
            rows += 1;
            insert(&db, rows);
            let other = Connection::open(&path).unwrap();
            assert_eq!(one::<i64>(&other, "SELECT count(*) FROM t_data"), rows);
        }
        assert_index_holds(&db, "v", &(1..=rows).collect::<Vec<_>>());
    }
    assert!(interrupted > 100, "{interrupted}");
}

/// In a transaction of the program, SQLite may undo all of it, as for any interrupted write. It must not keep half.
#[test]
fn a_rebuild_interrupted_in_a_transaction() {
    let mut interrupted = 0;
    for after in (1..60).chain((60..40_000).step_by(1811)) {
        let db = filled(INDEXED, 60);
        db.execute_batch("BEGIN").unwrap();
        insert(&db, 61);
        interrupted += usize::from(interrupted_after(&db, after, || rebuild(&db)).is_err());
        if !db.is_autocommit() {
            db.execute_batch("COMMIT").unwrap();
        }
        let rows: i64 = one(&db, "SELECT count(*) FROM t_data");
        assert_index_holds(&db, "v", &(1..=rows).collect::<Vec<_>>());
    }
    assert!(interrupted > 50, "{interrupted}");
}
