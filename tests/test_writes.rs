//! INSERT, UPDATE and DELETE either do all of their work, on the row and in every index, or fail and do none of it.

mod common;

use common::*;
use rusqlite::{Connection, ErrorCode, params};

const TWO_INDEXES: &str = "v float[3] hnsw(), w float[3] hnsw(distance=l2), note TEXT";
const NOTE_INDEXED: &str = "v float[3] hnsw(), note TEXT";
const NOTE_PLAIN: &str = "v float[3], note TEXT";

fn no_change_is_reliable() -> bool {
    rusqlite::version_number() >= 3_037_000
}

/// `t` with two indexed vectors for each row.
fn two_indexes(rows: i64) -> Connection {
    let db = table(TWO_INDEXES);
    for rowid in 1..=rows {
        db.execute(
            "INSERT INTO t (rowid, v, w) VALUES (?, ?, ?)",
            params![rowid, vector(rowid), vector(rowid)],
        )
        .unwrap();
    }
    db
}

fn entry(db: &Connection) -> i64 {
    one(db, "SELECT entry_point_rowid FROM t_v_hnsw_meta")
}

fn all(rows: i64) -> Vec<i64> {
    (1..=rows).collect()
}

/// A trigger that refuses this change to an index table.
fn refuse(db: &Connection, change: &str) {
    db.execute_batch(&format!(
        "CREATE TRIGGER refuse BEFORE {change} BEGIN SELECT RAISE(ABORT, 'refused'); END"
    ))
    .unwrap();
}

/// Everything stored, to see whether a statement changed anything.
fn stored(db: &Connection) -> Vec<String> {
    let mut rows = Vec::new();
    let tables: Vec<String> = db
        .prepare(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND rootpage > 0 ORDER BY name",
        )
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    for table in tables {
        let mut statement = db.prepare(&format!("SELECT * FROM \"{table}\"")).unwrap();
        let columns = statement.column_count();
        let mut found = statement.query([]).unwrap();
        while let Some(row) = found.next().unwrap() {
            let values: Vec<_> = (0..columns)
                .map(|i| format!("{:?}", row.get_ref(i).unwrap()))
                .collect();
            rows.push(format!("{table}: {}", values.join(", ")));
        }
    }
    rows.sort();
    rows
}

// --- UPDATE ---

#[test]
fn updating_the_row_a_search_starts_from() {
    // Few links would lose a vector far away from all others
    let db = filled("v float[3] hnsw(M=128)", 200);
    for _ in 0..5 {
        let rowid = entry(&db);
        db.execute(
            "UPDATE t SET v = ? WHERE rowid = ?",
            params![vector(rowid), rowid],
        )
        .unwrap();
        db.execute(
            "UPDATE t SET v = ? WHERE rowid = ?",
            params![vector(rowid + 1000), rowid],
        )
        .unwrap();
        assert_index_holds(&db, "v", &all(200));
        assert_eq!(search(&db, &vector(rowid + 1000), 1).unwrap(), [rowid]);
        db.execute(
            "UPDATE t SET v = ? WHERE rowid = ?",
            params![vector(rowid), rowid],
        )
        .unwrap();
    }
    assert_eq!(lost(&db, 200), [0i64; 0]);
}

#[test]
fn updating_every_vector() {
    let db = filled(INDEXED, 200);
    for rowid in 1..=200 {
        db.execute(
            "UPDATE t SET v = ? WHERE rowid = ?",
            params![vector(201 - rowid), rowid],
        )
        .unwrap();
    }
    assert_index_holds(&db, "v", &all(200));
    let wrong = (1..=200)
        .filter(|&rowid| search(&db, &vector(201 - rowid), 1).unwrap() != [rowid])
        .count();
    assert_eq!(wrong, 0);
}

#[test]
fn updating_another_column_leaves_the_index_alone() {
    let db = filled(NOTE_INDEXED, 200);
    let nodes =
        |db: &Connection| -> i64 { one(db, "SELECT sum(rowid * (level + 1)) FROM t_v_hnsw_nodes") };
    let before = nodes(&db);
    assert_eq!(db.execute("UPDATE t SET note = 'x'", []).unwrap(), 200);
    assert_eq!(
        one::<i64>(&db, "SELECT count(*) FROM t WHERE note = 'x'"),
        200
    );
    assert_index_holds(&db, "v", &all(200));
    assert_eq!(nodes(&db), before);
    assert_eq!(lost(&db, 200), [0i64; 0]);
}

#[test]
fn writing_the_same_vector_again_leaves_the_index_alone() {
    let db = filled(INDEXED, 100);
    let before = stored(&db);
    for rowid in 1..=100 {
        db.execute(
            "UPDATE t SET v = ? WHERE rowid = ?",
            params![vector(rowid), rowid],
        )
        .unwrap();
    }
    assert_eq!(stored(&db), before);
}

#[test]
fn updating_the_only_row() {
    let db = filled(INDEXED, 1);
    db.execute("UPDATE t SET v = ?", [vector(70)]).unwrap();
    assert_index_holds(&db, "v", &[1]);
    insert(&db, 2);
    assert_eq!(search(&db, &vector(70), 1).unwrap(), [1]);
    assert_eq!(search(&db, &vector(2), 2).unwrap(), [2, 1]);
}

/// The settings name a first row that the index no longer has, as earlier versions left it.
#[test]
fn removing_a_first_row_that_has_no_node() {
    for sql in [
        "DELETE FROM t WHERE rowid = ?",
        "UPDATE t SET v = NULL WHERE rowid = ?",
    ] {
        let db = filled(INDEXED, 50);
        let first = entry(&db);
        db.execute("DELETE FROM t_v_hnsw_nodes WHERE rowid = ?", [first])
            .unwrap();
        db.execute("UPDATE t_v_hnsw_meta SET num_nodes = 49", [])
            .unwrap();
        assert!(search(&db, &vector(1), 1).is_err());
        db.execute(sql, [first]).unwrap();
        let rest: Vec<i64> = all(50).into_iter().filter(|&r| r != first).collect();
        assert_index_holds(&db, "v", &rest);
        assert_eq!(search(&db, &vector(first), 50).unwrap().len(), 49, "{sql}");
    }
}

#[test]
fn a_vector_can_be_set_to_null() {
    for columns in [NOTE_PLAIN, NOTE_INDEXED] {
        let db = filled(columns, 20);
        let rows = if columns == NOTE_INDEXED {
            vec![entry(&db), 5, 6]
        } else {
            vec![4, 5, 6]
        };
        for &rowid in &rows {
            let sql = "UPDATE t SET v = NULL, note = 'gone' WHERE rowid = ?";
            db.execute(sql, [rowid]).unwrap();
            let null: bool = db
                .query_row("SELECT v IS NULL FROM t WHERE rowid = ?", [rowid], |r| {
                    r.get(0)
                })
                .unwrap();
            assert!(null, "{columns}");
        }
        let found = search(&db, &vector(5), 20).unwrap();
        assert_eq!(
            found.len(),
            20 - rows.iter().collect::<std::collections::HashSet<_>>().len()
        );
        assert!(rows.iter().all(|row| !found.contains(row)), "{columns}");

        db.execute("UPDATE t SET v = ? WHERE rowid = 5", [vector(5)])
            .unwrap();
        assert_eq!(search(&db, &vector(5), 1).unwrap(), [5], "{columns}");
        db.execute("UPDATE t SET v = NULL", []).unwrap();
        assert_eq!(search(&db, &vector(5), 20).unwrap(), [0i64; 0]);
        if columns == NOTE_INDEXED {
            assert_index_holds(&db, "v", &[]);
        }
        db.execute("UPDATE t SET v = ? WHERE rowid = 7", [vector(7)])
            .unwrap();
        assert_eq!(search(&db, &vector(5), 20).unwrap(), [7], "{columns}");
    }
}

#[test]
fn setting_one_of_two_vectors_to_null() {
    let db = two_indexes(20);
    db.execute("UPDATE t SET w = NULL WHERE rowid <= 3", [])
        .unwrap();
    assert_index_holds(&db, "v", &all(20));
    assert_index_holds(&db, "w", &(4..=20).collect::<Vec<_>>());
}

/// Deleting a row whose vector is NULL took one off the count, although the index never had it.
#[test]
fn deleting_a_null_vector_does_not_lower_the_count() {
    let db = filled(INDEXED, 5);
    db.execute_batch("INSERT INTO t (rowid, v) VALUES (9, NULL); DELETE FROM t WHERE rowid = 9")
        .unwrap();
    assert_index_holds(&db, "v", &all(5));
}

/// `bit` columns cannot be read, and NaN is not JSON, so writing back what was read failed.
#[test]
fn updating_another_column_of_a_vector_that_has_no_text() {
    if !no_change_is_reliable() {
        return;
    }
    for (columns, vector) in [
        ("v bit[16], note TEXT", vec![0x0F, 0xF0]),
        (NOTE_PLAIN, floats(&[f32::NAN, 1.0, 2.0])),
        (NOTE_PLAIN, floats(&[f32::INFINITY, 1.0, 2.0])),
    ] {
        let db = table(columns);
        db.execute("INSERT INTO t (rowid, v) VALUES (1, ?)", [&vector])
            .unwrap();
        db.execute("UPDATE t SET note = 'x'", []).unwrap();
        assert_eq!(one::<String>(&db, "SELECT note FROM t"), "x");
        assert_eq!(one::<Vec<u8>>(&db, "SELECT vec00 FROM t_data"), vector);
    }
}

#[test]
fn updating_one_column_keeps_the_others() {
    let db = table("v float[3], a TEXT, b INTEGER, +c BLOB, w float[2]");
    db.execute(
        "INSERT INTO t (rowid, v, a, b, c, w) VALUES (1, ?, 'one', 2, x'03', '[1.5, 2.5]')",
        [vector(1)],
    )
    .unwrap();
    let row = |db: &Connection| -> (String, Option<i64>, Vec<u8>, String) {
        db.query_row("SELECT a, b, c, w FROM t", [], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
        })
        .unwrap()
    };
    db.execute("UPDATE t SET b = 7", []).unwrap();
    assert_eq!(
        row(&db),
        ("one".into(), Some(7), vec![3], "[1.5,2.5]".into())
    );
    db.execute("UPDATE t SET b = NULL, a = a || b", []).unwrap();
    assert_eq!(row(&db), ("one7".into(), None, vec![3], "[1.5,2.5]".into()));
    db.execute("UPDATE t SET w = v WHERE 0", []).unwrap();
    db.execute("UPDATE t SET a = a, w = w", []).unwrap();
    assert_eq!(row(&db), ("one7".into(), None, vec![3], "[1.5,2.5]".into()));
}

/// It was stored as NULL, or read as an empty text that the next update then stored.
#[test]
fn text_that_is_not_utf8_is_kept() {
    let bytes = |db: &Connection| -> (String, Vec<u8>) {
        db.query_row("SELECT typeof(note), CAST(note AS BLOB) FROM t", [], |r| {
            Ok((r.get(0)?, r.get(1)?))
        })
        .unwrap()
    };
    let expected = ("text".to_string(), vec![0xFF, b'a']);
    let db = table("v float[3], note TEXT, other TEXT");
    db.execute(
        "INSERT INTO t (rowid, v, note) VALUES (1, ?, CAST(x'FF61' AS TEXT))",
        [vector(1)],
    )
    .unwrap();
    assert_eq!(bytes(&db), expected);
    db.execute("UPDATE t SET other = 'x'", []).unwrap();
    assert_eq!(bytes(&db), expected);
    db.execute("UPDATE t SET note = 'plain'", []).unwrap();
    db.execute("UPDATE t SET note = CAST(x'FF61' AS TEXT)", [])
        .unwrap();
    assert_eq!(bytes(&db), expected);
}

// --- Errors ---

#[test]
fn a_change_that_the_index_refuses_is_an_error() {
    for (change, sql) in [
        ("DELETE ON t_v_hnsw_nodes", "DELETE FROM t WHERE rowid = 5"),
        ("DELETE ON t_v_hnsw_edges", "DELETE FROM t WHERE rowid = 5"),
        ("UPDATE ON t_v_hnsw_meta", "DELETE FROM t WHERE rowid = 5"),
        (
            "DELETE ON t_v_hnsw_nodes",
            "UPDATE t SET v = '[9,8,7]' WHERE rowid = 5",
        ),
        (
            "DELETE ON t_v_hnsw_edges",
            "UPDATE t SET v = '[9,8,7]' WHERE rowid = 5",
        ),
        (
            "INSERT ON t_v_hnsw_nodes",
            "UPDATE t SET v = '[9,8,7]' WHERE rowid = 5",
        ),
        (
            "DELETE ON t_v_hnsw_nodes",
            "UPDATE t SET v = NULL WHERE rowid = 5",
        ),
        (
            "INSERT ON t_v_hnsw_nodes",
            "INSERT INTO t (rowid, v) VALUES (99, '[9,8,7]')",
        ),
        (
            "INSERT ON t_v_hnsw_edges",
            "INSERT INTO t (rowid, v) VALUES (99, '[9,8,7]')",
        ),
        (
            "INSERT ON t_v_hnsw_nodes",
            "INSERT INTO t (v) VALUES ('[9,8,7]')",
        ),
        (
            "INSERT ON t_v_hnsw_nodes",
            "INSERT OR IGNORE INTO t (v) VALUES ('[9,8,7]')",
        ),
        (
            "INSERT ON t_data",
            "INSERT INTO t (rowid, v) VALUES (99, '[9,8,7]')",
        ),
    ] {
        for transaction in [false, true] {
            let db = filled(INDEXED, 20);
            refuse(&db, change);
            if transaction {
                db.execute_batch("BEGIN").unwrap();
            }
            let before: Vec<i64> = all(20);
            let error = error_of(&db, sql, &[]).to_string();
            assert!(error.contains("refused"), "{change}, {sql}: {error}");
            assert_eq!(db.is_autocommit(), !transaction);
            db.execute_batch("DROP TRIGGER refuse").unwrap();
            if transaction {
                db.execute_batch("COMMIT").unwrap();
            }
            assert_index_holds(&db, "v", &before);
            assert_eq!(one::<i64>(&db, "SELECT count(*) FROM t_data"), 20);
            assert_eq!(lost(&db, 20), [0i64; 0], "{change}, {sql}");
        }
    }
}

/// Such a row stayed in the table without its index entry when the transaction went on.
#[test]
fn an_insert_that_fails_leaves_nothing_behind() {
    for damage in [
        "UPDATE t_v_hnsw_meta SET entry_point_level = 2147483647",
        "UPDATE t_v_hnsw_meta SET max_level = 0",
        "DELETE FROM t_v_hnsw_meta",
        "UPDATE t_v_hnsw_nodes SET vector = x'00'",
        "UPDATE t_w_hnsw_meta SET max_level = 0",
        "UPDATE t_w_hnsw_nodes SET vector = x'00'",
        "UPDATE t_w_hnsw_nodes SET vector = x'00' WHERE rowid = 3",
    ] {
        let db = two_indexes(10);
        db.execute_batch(damage).unwrap();
        let before = stored(&db);
        db.execute_batch("BEGIN").unwrap();
        let insert = "INSERT INTO t (rowid, v, w) VALUES (99, '[9,8,7]', '[9,8,7]')";
        error_of(&db, insert, &[]);
        db.execute_batch("COMMIT").unwrap();
        let rows: i64 = one(&db, "SELECT count(*) FROM t_data");
        let nodes: i64 = one(
            &db,
            "SELECT (SELECT count(*) FROM t_v_hnsw_nodes) + (SELECT count(*) FROM t_w_hnsw_nodes)",
        );
        assert_eq!((rows, nodes), (10, 20), "{damage}");
        if !damage.contains("_w_") {
            assert_eq!(stored(&db), before, "{damage}");
        }
    }

    // The cosine distance to a zero vector means nothing
    let db = filled(INDEXED, 10);
    let before = stored(&db);
    db.execute_batch("BEGIN").unwrap();
    error_of(&db, "INSERT INTO t (rowid, v) VALUES (99, '[0,0,0]')", &[]);
    db.execute_batch("COMMIT").unwrap();
    assert_eq!(stored(&db), before);
}

#[test]
fn writing_to_an_index_without_settings_is_an_error() {
    for damage in ["DELETE FROM t_v_hnsw_meta", "DROP TABLE t_v_hnsw_meta"] {
        for sql in [
            "INSERT INTO t (rowid, v) VALUES (99, '[9,8,7]')",
            "UPDATE t SET v = '[9,8,7]' WHERE rowid = 5",
        ] {
            let db = filled(INDEXED, 10);
            db.execute_batch(damage).unwrap();
            let error = error_of(&db, sql, &[]).to_string();
            assert!(
                error.contains("vec_rebuild_hnsw"),
                "{damage}, {sql}: {error}"
            );
            // Rows can still be taken out
            assert_eq!(db.execute("DELETE FROM t WHERE rowid < 5", []).unwrap(), 4);
        }
    }
}

/// SQLite undoes the whole transaction when a write is interrupted. DELETE and UPDATE reported success all the same.
#[test]
fn an_interrupted_statement_says_so() {
    for sql in [
        "DELETE FROM t WHERE rowid = 30",
        "UPDATE t SET v = '[9,8,7]' WHERE rowid = 30",
        "UPDATE t SET v = NULL WHERE rowid = 30",
        "INSERT INTO t (rowid, v) VALUES (99, '[9,8,7]')",
        "INSERT OR REPLACE INTO t (rowid, v) VALUES (30, '[9,8,7]')",
        "INSERT OR IGNORE INTO t (rowid, v) VALUES (99, '[9,8,7]')",
    ] {
        let mut interrupted = 0;
        for after in (1..4000).step_by(37) {
            let db = filled(INDEXED, 40);
            db.execute_batch("BEGIN; INSERT INTO t (rowid, v) VALUES (77, '[7,7,7]')")
                .unwrap();
            let result = interrupted_after(&db, after, || db.execute(sql, []));
            match result {
                // The interrupt may have come after the last step
                Ok(_) => assert!(
                    !db.is_autocommit(),
                    "{sql}, {after}: undone without an error"
                ),
                Err(error) => {
                    interrupted += 1;
                    assert_eq!(
                        error.sqlite_error_code(),
                        Some(ErrorCode::OperationInterrupted),
                        "{sql}, {after}: {error}"
                    );
                }
            }
            if !db.is_autocommit() {
                db.execute_batch("COMMIT").unwrap();
            }
            let rows: Vec<i64> = db
                .prepare("SELECT rowid FROM t_data WHERE length(vec00) > 0 ORDER BY rowid")
                .unwrap()
                .query_map([], |r| r.get(0))
                .unwrap()
                .map(Result::unwrap)
                .collect();
            assert_index_holds(&db, "v", &rows);
        }
        assert!(interrupted > 3, "{sql}: {interrupted}");
    }
}

// --- INSERT OR ... ---

fn note(db: &Connection, rowid: i64) -> Option<String> {
    db.query_row("SELECT note FROM t WHERE rowid = ?", [rowid], |r| r.get(0))
        .unwrap()
}

/// `INSERT` of a rowid that exists replaced the row, and left its old vector in the index.
#[test]
fn a_rowid_that_exists_is_a_conflict() {
    for columns in [NOTE_PLAIN, NOTE_INDEXED] {
        for (clause, transaction_goes_on) in [
            ("", true),
            ("OR ABORT", true),
            ("OR FAIL", true),
            ("OR ROLLBACK", false),
        ] {
            let db = filled(columns, 10);
            let before = stored(&db);
            db.execute_batch("BEGIN").unwrap();
            let sql =
                format!("INSERT {clause} INTO t (rowid, v, note) VALUES (5, '[9,8,7]', 'new')");
            let error = error_of(&db, &sql, &[]);
            assert_eq!(
                error.sqlite_error_code(),
                Some(ErrorCode::ConstraintViolation),
                "{sql}: {error}"
            );
            assert!(
                error
                    .to_string()
                    .contains("UNIQUE constraint failed: t.rowid"),
                "{error}"
            );
            assert_eq!(!db.is_autocommit(), transaction_goes_on, "{sql}");
            assert_eq!(stored(&db), before, "{sql}");
        }

        let db = filled(columns, 10);
        let before = stored(&db);
        let ignored = "INSERT OR IGNORE INTO t (rowid, v, note) VALUES (5, '[9,8,7]', 'new')";
        assert_eq!(db.execute(ignored, []).unwrap(), 0);
        assert_eq!(stored(&db), before);
    }
}

fn rowids(db: &Connection) -> Vec<i64> {
    db.prepare("SELECT rowid FROM t")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

/// Programs in C and Python get the general result codes unless they ask for the extended ones, as rusqlite does.
fn use_general_result_codes(db: &Connection) {
    // SAFETY: the connection is open
    unsafe { rusqlite::ffi::sqlite3_extended_result_codes(db.handle(), 0) };
}

#[test]
fn a_conflict_does_not_depend_on_extended_result_codes() {
    for columns in [NOTE_PLAIN, NOTE_INDEXED] {
        for (clause, code, rows, transaction_goes_on) in [
            ("OR IGNORE", None, vec![21, 22], true),
            (
                "OR FAIL",
                Some(ErrorCode::ConstraintViolation),
                vec![21],
                true,
            ),
            (
                "OR ABORT",
                Some(ErrorCode::ConstraintViolation),
                vec![],
                true,
            ),
            (
                "OR ROLLBACK",
                Some(ErrorCode::ConstraintViolation),
                vec![],
                false,
            ),
        ] {
            let db = filled(columns, 10);
            use_general_result_codes(&db);
            db.execute_batch("BEGIN").unwrap();
            let sql = format!(
                "INSERT {clause} INTO t (rowid, v) VALUES (21, '[9,8,7]'), (5, '[9,8,7]'), (22, '[7,8,9]')"
            );
            let error = db.execute(&sql, []).err();
            assert_eq!(error.and_then(|e| e.sqlite_error_code()), code, "{clause}");
            assert_eq!(!db.is_autocommit(), transaction_goes_on, "{clause}");
            let expected: Vec<i64> = all(10).into_iter().chain(rows).collect();
            let found = rowids(&db);
            assert_eq!(found, expected, "{clause}");
        }
    }
}

#[test]
fn several_rows_with_a_conflict_in_the_middle() {
    let values = "(21, '[9,8,7]', 'a'), (5, '[9,8,7]', 'b'), (22, '[7,8,9]', 'c')";
    for columns in [NOTE_PLAIN, NOTE_INDEXED] {
        for (clause, rows) in [
            ("", vec![]),
            ("OR FAIL", vec![21]),
            ("OR IGNORE", vec![21, 22]),
            ("OR REPLACE", vec![21, 22]),
        ] {
            let db = filled(columns, 10);
            let result = db.execute(
                &format!("INSERT {clause} INTO t (rowid, v, note) VALUES {values}"),
                [],
            );
            assert_eq!(
                result.is_ok(),
                matches!(clause, "OR IGNORE" | "OR REPLACE"),
                "{clause}"
            );
            let expected: Vec<i64> = all(10).into_iter().chain(rows).collect();
            let found = rowids(&db);
            assert_eq!(found, expected, "{clause}");
            let replaced = clause == "OR REPLACE";
            assert_eq!(note(&db, 5), replaced.then(|| "b".to_string()), "{clause}");
            if columns == NOTE_INDEXED {
                assert_index_holds(&db, "v", &expected);
            }
        }
    }
}

#[test]
fn replacing_a_row_replaces_its_index_entry() {
    let db = filled(NOTE_INDEXED, 50);
    for rowid in [entry(&db), 7] {
        db.execute(
            "INSERT OR REPLACE INTO t (rowid, v, note) VALUES (?, ?, 'new')",
            params![rowid, vector(rowid + 500)],
        )
        .unwrap();
        assert_index_holds(&db, "v", &all(50));
        assert_eq!(search(&db, &vector(rowid + 500), 1).unwrap(), [rowid]);
        assert_eq!(note(&db, rowid).as_deref(), Some("new"));
    }
    db.execute("INSERT OR REPLACE INTO t (rowid, v) VALUES (8, NULL)", [])
        .unwrap();
    let rest: Vec<i64> = all(50).into_iter().filter(|&r| r != 8).collect();
    assert_index_holds(&db, "v", &rest);
    assert_eq!(note(&db, 8), None);
    assert!(!search(&db, &vector(8), 50).unwrap().contains(&8));
}

#[test]
fn a_replace_that_fails_keeps_the_old_row() {
    for damage in [
        "UPDATE t_w_hnsw_meta SET max_level = 0",
        "UPDATE t_w_hnsw_nodes SET vector = x'00' WHERE rowid <> 5",
        "CREATE TRIGGER refuse BEFORE INSERT ON t_w_hnsw_nodes WHEN hex(NEW.vector) NOT IN
            (SELECT hex(vec01) FROM t_data) BEGIN SELECT RAISE(ABORT, 'refused'); END",
    ] {
        let db = two_indexes(10);
        db.execute_batch(damage).unwrap();
        db.execute_batch("BEGIN").unwrap();
        error_of(
            &db,
            "INSERT OR REPLACE INTO t (rowid, v, w, note) VALUES (5, '[9,8,7]', '[9,8,7]', 'new')",
            &[],
        );
        db.execute_batch("COMMIT; DROP TRIGGER IF EXISTS refuse")
            .unwrap();
        assert_eq!(note(&db, 5), None, "{damage}");
        assert_index_holds(&db, "v", &all(10));
        assert_index_holds(&db, "w", &all(10));
        assert_eq!(lost(&db, 10), [0i64; 0], "{damage}");
    }
}

#[test]
fn replacing_with_a_vector_of_the_wrong_length_keeps_the_old_row() {
    for columns in [NOTE_PLAIN, NOTE_INDEXED] {
        let db = filled(columns, 10);
        let before = stored(&db);
        db.execute_batch("BEGIN").unwrap();
        for vector in ["'[1,2]'", "x''", "x'00'", "'nonsense'", "17"] {
            let sql = format!("INSERT OR REPLACE INTO t (rowid, v) VALUES (5, {vector})");
            error_of(&db, &sql, &[]);
        }
        db.execute_batch("COMMIT").unwrap();
        assert_eq!(stored(&db), before);
    }
}
