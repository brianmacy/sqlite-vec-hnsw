//! `PRAGMA integrity_check` on tables with vectors.

mod common;

use common::*;
use rusqlite::Connection;

fn findings(db: &Connection) -> Vec<String> {
    db.prepare("PRAGMA integrity_check")
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

/// SQLite asks virtual tables since 3.44.
fn is_checked() -> bool {
    rusqlite::version_number() >= 3_044_000
}

#[test]
fn healthy_tables_have_no_findings() {
    if !is_checked() {
        return;
    }
    for columns in [
        PLAIN,
        INDEXED,
        "v float[3] hnsw(index_quantization=int8)",
        "v float[3] hnsw(distance=l1), w int8[2] hnsw(), x bit[9], note TEXT",
    ] {
        let db = table(columns);
        assert_eq!(findings(&db), ["ok"], "{columns}: empty");
        fill(&db, 30);
        // NULL, a rowid below zero, and one that is not in the index
        db.execute_batch(
            "INSERT INTO t (rowid, v) VALUES (-1, '[1,2,3]'), (-5, '[1,2,4]'), (99, NULL)",
        )
        .unwrap();
        db.execute(
            "INSERT INTO t (rowid, v) VALUES (100, ?)",
            [floats(&[f32::NAN, 0.0, 1.0])],
        )
        .unwrap();
        db.execute_batch("DELETE FROM t WHERE rowid BETWEEN 1 AND 10")
            .unwrap();
        assert_eq!(findings(&db), ["ok"], "{columns}");
        db.execute_batch("DELETE FROM t").unwrap();
        assert_eq!(findings(&db), ["ok"], "{columns}: all deleted");
    }
}

#[test]
fn damage_is_found() {
    if !is_checked() {
        return;
    }
    for (damage, finding) in [
        (
            "DELETE FROM t_v_hnsw_nodes WHERE rowid = (SELECT entry_point_rowid FROM t_v_hnsw_meta)",
            "entry point",
        ),
        ("DELETE FROM t_v_hnsw_nodes", "entry point"),
        (
            "UPDATE t_v_hnsw_meta SET entry_point_rowid = -1, entry_point_level = -1",
            "entry point",
        ),
        ("DELETE FROM t_v_hnsw_meta", "vec_rebuild_hnsw"),
        ("DROP TABLE t_v_hnsw_meta", "vec_rebuild_hnsw"),
        (
            "UPDATE t_v_hnsw_meta SET dimensions = 9",
            "vec_rebuild_hnsw",
        ),
        ("UPDATE t_v_hnsw_meta SET dimensions = 'x'", "'v'"),
        ("DROP TABLE t_v_hnsw_nodes", "t_v_hnsw_nodes"),
        ("DROP TABLE t_v_hnsw_edges", "t_v_hnsw_edges"),
        (
            "UPDATE t_v_hnsw_nodes SET vector = x'01' WHERE rowid = 7",
            "row 7",
        ),
        ("UPDATE t_data SET vec00 = x'01' WHERE rowid = 6", "row 6"),
        ("UPDATE t_data SET vec00 = 'text' WHERE rowid = 6", "row 6"),
    ] {
        let db = filled(INDEXED, 10);
        // A finding does not hide those of other tables
        db.execute_batch(
            "CREATE VIRTUAL TABLE another USING vec0(v float[3] hnsw());
             INSERT INTO another (rowid, v) VALUES (1, '[1,2,3]');
             DELETE FROM another_v_hnsw_nodes;",
        )
        .unwrap();
        db.execute_batch(damage).unwrap();
        let found = findings(&db);
        assert_eq!(found.len(), 2, "{damage}: {found:?}");
        assert!(
            found.iter().any(|text| text.contains(finding)),
            "{damage}: {found:?}"
        );
        // And a rebuild repairs all of it but the stored vectors
        if !damage.contains("t_data") {
            rebuild(&db).unwrap();
            assert_eq!(findings(&db).len(), 1, "{damage}");
            assert_eq!(lost(&db, 10), [0i64; 0], "{damage}");
        }
    }
}

#[test]
fn every_column_is_checked_in_its_own_database() {
    if !is_checked() {
        return;
    }
    let db = open();
    db.execute_batch(
        "ATTACH ':memory:' AS other;
         CREATE VIRTUAL TABLE main.t USING vec0(v float[3] hnsw(), w float[3] hnsw());
         CREATE VIRTUAL TABLE other.t USING vec0(v float[3] hnsw(), w float[3] hnsw());
         INSERT INTO main.t (rowid, v, w) VALUES (1, '[1,2,3]', '[1,2,3]');
         INSERT INTO other.t (rowid, v, w) VALUES (1, '[1,2,3]', '[1,2,3]');
         DELETE FROM other.t_w_hnsw_nodes;",
    )
    .unwrap();
    let of = |schema: &str| -> String {
        db.query_row(&format!("PRAGMA {schema}.integrity_check"), [], |r| {
            r.get(0)
        })
        .unwrap()
    };
    assert_eq!(of("main"), "ok");
    assert!(of("other").contains("'w'"), "{}", of("other"));
}
