//! A damaged or crafted database file must give an error, never a crash, a hang or a huge allocation.

use rusqlite::{Connection, Result};
use sqlite_vec_hnsw::init;

const ROWS: usize = 40;

/// A table with [`ROWS`] vectors, whose shadow tables `damage` then changes.
fn damaged(column: &str, damage: &str) -> Connection {
    let db = Connection::open_in_memory().unwrap();
    init(&db).unwrap();
    db.execute_batch(&format!("CREATE VIRTUAL TABLE t USING vec0({column})"))
        .unwrap();
    for i in 0..ROWS {
        insert(&db, i).unwrap();
    }
    db.execute_batch(damage).unwrap();
    db
}

fn insert(db: &Connection, i: usize) -> Result<usize> {
    let bytes: Vec<u8> = if db.query_row(
        "SELECT sql LIKE '%int8%' FROM sqlite_master WHERE name = 't'",
        [],
        |r| r.get(0),
    )? {
        vec![i as u8, 1, 2]
    } else {
        [i as f32, 1.0, 2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect()
    };
    db.execute("INSERT INTO t (v) VALUES (?)", [bytes])
}

fn search(db: &Connection, query: &[u8]) -> Result<Vec<i64>> {
    db.prepare("SELECT rowid FROM t WHERE v MATCH ? AND k = 3")?
        .query_map([query], |r| r.get(0))?
        .collect()
}

fn query() -> Vec<u8> {
    [1.0f32, 1.0, 2.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

const INDEXED: &str = "v float[3] hnsw()";

fn search_after(damage: &str) -> Result<Vec<i64>> {
    search(&damaged(INDEXED, damage), &query())
}

fn exact_search_after(column: &str, damage: &str, query: &[u8]) -> Result<Vec<i64>> {
    search(&damaged(column, damage), query)
}

#[test]
fn undamaged_index_works() {
    assert_eq!(search_after("").unwrap().len(), 3);
}

#[test]
fn index_vector_of_the_wrong_length() {
    for vector in ["x'0102030405'", "x'00000000'", "zeroblob(400)", "x''"] {
        for rows in [
            "1",
            "rowid <> (SELECT entry_point_rowid FROM t_v_hnsw_meta)",
        ] {
            let damage = format!("UPDATE t_v_hnsw_nodes SET vector = {vector} WHERE {rows}");
            assert!(search_after(&damage).is_err(), "{damage}");
        }
    }
}

#[test]
fn index_settings_out_of_range() {
    for (setting, values) in [
        ("max_level", &[0, i32::MIN, i32::MAX][..]),
        ("entry_point_level", &[-2, i32::MIN, i32::MAX]),
        ("dimensions", &[-1, 0, 2, i32::MAX]),
    ] {
        for value in values {
            let db = damaged(
                INDEXED,
                &format!("UPDATE t_v_hnsw_meta SET {setting} = {value}"),
            );
            assert!(
                search(&db, &query()).is_err(),
                "search, {setting} = {value}"
            );
            assert!(insert(&db, 50).is_err(), "insert, {setting} = {value}");
        }
    }
}

/// `CREATE VIRTUAL TABLE` accepts any number for some of these, and negative ones act as no limit.
#[test]
fn unusual_index_settings_still_work() {
    for setting in ["m", "max_m0", "ef_construction", "ef_search"] {
        for value in [i32::MIN, -1, 0, i32::MAX] {
            let db = damaged(
                INDEXED,
                &format!("UPDATE t_v_hnsw_meta SET {setting} = {value}"),
            );
            for i in 0..5 {
                insert(&db, i).unwrap();
            }
            let found = search(&db, &query()).unwrap().len();
            // With no links at all, how many rows a search reaches depends on the random levels
            let least = if value == 0 { 1 } else { 3 };
            assert!((least..=3).contains(&found), "{setting} = {value}: {found}");
        }
    }
    for option in ["M=0", "M=-1", "ef_construction=0", "ef_construction=-1"] {
        let db = damaged(&format!("v float[3] hnsw({option})"), "");
        assert!(!search(&db, &query()).unwrap().is_empty(), "{option}");
    }
    let db = damaged("v float[3] hnsw(ef_construction=0)", "");
    assert_eq!(search(&db, &query()).unwrap().len(), 3);
}

/// NaN has no place in an order, and sorting by it panicked.
#[test]
fn vectors_that_are_not_numbers_come_last() {
    for value in ["0000C07F", "0000C0FF", "0000807F"] {
        for metric in ["cosine", "l2", "l1"] {
            let db = damaged(
                &format!("v float[3] hnsw(distance={metric})"),
                &format!(
                    "UPDATE t_v_hnsw_nodes SET vector = x'{value}0000803F00000040' WHERE rowid % 3 = 1"
                ),
            );
            let rows = search(&db, &query()).unwrap();
            assert_eq!(rows.len(), 3);
            assert!(
                rows.iter().all(|row| row % 3 != 1),
                "{value}, {metric}: {rows:?}"
            );
        }
    }
}

#[test]
fn node_count_out_of_range_still_works() {
    for value in [i32::MIN, -1, 0, i32::MAX] {
        let db = damaged(
            INDEXED,
            &format!("UPDATE t_v_hnsw_meta SET num_nodes = {value}"),
        );
        assert_eq!(search(&db, &query()).unwrap().len(), 3, "{value}");
        insert(&db, 50).unwrap();
    }
}

#[test]
fn a_damaged_index_can_be_emptied_and_rebuilt() {
    let damage = "UPDATE t_v_hnsw_meta SET entry_point_level = 2147483647;
                  UPDATE t_v_hnsw_nodes SET vector = x'00'";
    let db = damaged(INDEXED, damage);
    db.query_row("SELECT vec_rebuild_hnsw('t', 'v')", [], |_| Ok(()))
        .unwrap();
    assert_eq!(search(&db, &query()).unwrap().len(), 3);

    let db = damaged(INDEXED, damage);
    assert_eq!(db.execute("DELETE FROM t", []).unwrap(), ROWS);
}

#[test]
fn stored_vector_of_the_wrong_length() {
    for vector in ["x'0102030405'", "x'00000000'"] {
        let damage = format!("UPDATE t_data SET vec00 = {vector} WHERE rowid = 5");
        let db = damaged("v float[3]", &damage);
        let read = |rowid: i64| {
            db.query_row("SELECT v FROM t WHERE rowid = ?", [rowid], |r| {
                r.get::<_, String>(0)
            })
        };
        assert!(read(5).is_err(), "{vector}");
        assert_eq!(read(4).unwrap(), "[3.0,1.0,2.0]");
        assert!(search(&db, &query()).is_err(), "{vector}");
    }
}

#[test]
fn a_null_vector_is_not_damage() {
    for column in ["v float[3]", INDEXED] {
        let db = damaged(
            &format!("{column}, note text"),
            "INSERT INTO t (rowid, v) VALUES (99, NULL)",
        );
        assert_eq!(search(&db, &query()).unwrap().len(), 3);
        // It read back as '[]', which an update of any other column then refused to store
        db.execute("UPDATE t SET note = 'x' WHERE rowid = 99", [])
            .unwrap();
        let (null, note): (bool, String) = db
            .query_row("SELECT v IS NULL, note FROM t WHERE rowid = 99", [], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })
            .unwrap();
        assert!(null);
        assert_eq!(note, "x");
    }
}

#[test]
fn rebuild_with_a_null_vector() {
    let db = damaged(INDEXED, "INSERT INTO t (rowid, v) VALUES (99, NULL)");
    let before = search(&db, &query()).unwrap();
    db.query_row("SELECT vec_rebuild_hnsw('t', 'v')", [], |_| Ok(()))
        .unwrap();
    assert_eq!(search(&db, &query()).unwrap(), before);
}

#[test]
fn a_rebuild_that_fails_changes_nothing() {
    let everything = |db: &Connection| -> Vec<(i64, Vec<u8>)> {
        db.prepare("SELECT rowid, vec00 FROM t_data ORDER BY rowid")
            .unwrap()
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .map(Result::unwrap)
            .collect()
    };
    for transaction in [false, true] {
        // Fails after the vectors were cleared
        let db = damaged(
            INDEXED,
            "CREATE TRIGGER stop BEFORE INSERT ON t_v_hnsw_nodes WHEN NEW.rowid = 20
             BEGIN SELECT RAISE(ABORT, 'stopped'); END;",
        );
        if transaction {
            db.execute_batch("BEGIN").unwrap();
        }
        let vectors = everything(&db);
        let rows = search(&db, &query()).unwrap();
        let rebuild = || db.query_row("SELECT vec_rebuild_hnsw('t', 'v')", [], |_| Ok(()));
        assert!(rebuild().is_err());
        assert_eq!(db.is_autocommit(), !transaction);
        assert_eq!(everything(&db), vectors);
        assert_eq!(search(&db, &query()).unwrap(), rows);
        db.execute_batch("DROP TRIGGER stop").unwrap();
        rebuild().unwrap();
        assert_eq!(everything(&db), vectors);
    }
}

/// The bytes of any column without an index used to be read as float32, whatever its type.
#[test]
fn exact_search_reads_the_type_of_the_column() {
    assert_eq!(
        exact_search_after("v int8[3]", "", &[1, 1, 2]).unwrap()[0],
        2
    );

    let db = Connection::open_in_memory().unwrap();
    init(&db).unwrap();
    db.execute_batch(
        "CREATE VIRTUAL TABLE t USING vec0(v bit[16]);
         INSERT INTO t (rowid, v) VALUES (1, x'FFFF'), (2, x'0F00'), (3, x'0001'), (4, x'0F03');",
    )
    .unwrap();
    assert_eq!(search(&db, &[0x0F, 0]).unwrap(), [2, 4, 3]);
}

#[test]
fn a_query_of_the_wrong_length_is_an_error() {
    for column in ["v float[3]", INDEXED] {
        for length in [0, 5, 8, 16] {
            assert!(
                exact_search_after(column, "", &vec![1; length]).is_err(),
                "{column}, {length}"
            );
        }
    }
}
