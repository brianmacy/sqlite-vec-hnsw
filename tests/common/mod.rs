//! Helpers for the tests that work through SQL. The table is called `t` and its vector column `v` unless a test says so.

#![allow(dead_code)] // each test file uses some of them

use rusqlite::{Connection, Result, ToSql};
use sqlite_vec_hnsw::init;

pub const INDEXED: &str = "v float[3] hnsw()";
pub const PLAIN: &str = "v float[3]";

pub fn open() -> Connection {
    let db = Connection::open_in_memory().unwrap();
    init(&db).unwrap();
    db
}

/// A new database with a table `t` of these columns.
pub fn table(columns: &str) -> Connection {
    let db = open();
    db.execute_batch(&format!("CREATE VIRTUAL TABLE t USING vec0({columns})"))
        .unwrap();
    db
}

pub fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Different directions and lengths for different `i`, so that every distance has one nearest row.
pub fn vector(i: i64) -> Vec<u8> {
    let angle = i as f32 * 0.01;
    floats(&[angle.cos() * 5.0, angle.sin() * 5.0, 1.0])
}

pub fn insert(db: &Connection, rowid: i64) {
    db.execute(
        "INSERT INTO t (rowid, v) VALUES (?, ?)",
        rusqlite::params![rowid, vector(rowid)],
    )
    .unwrap();
}

/// `t` with the rows 1 to `rows`, each with [`vector`] of its rowid.
pub fn filled(columns: &str, rows: i64) -> Connection {
    let db = table(columns);
    fill(&db, rows);
    db
}

pub fn fill(db: &Connection, rows: i64) {
    db.execute_batch("BEGIN").unwrap();
    for rowid in 1..=rows {
        insert(db, rowid);
    }
    db.execute_batch("COMMIT").unwrap();
}

/// Rowids and distances, nearest first.
pub fn search_in(
    db: &Connection,
    table: &str,
    column: &str,
    query: &[u8],
    k: i64,
) -> Result<Vec<(i64, f64)>> {
    db.prepare(&format!(
        "SELECT rowid, distance FROM {table} WHERE {column} MATCH ? AND k = ?"
    ))?
    .query_map(rusqlite::params![query, k], |r| Ok((r.get(0)?, r.get(1)?)))?
    .collect()
}

pub fn search(db: &Connection, query: &[u8], k: i64) -> Result<Vec<i64>> {
    Ok(search_in(db, "t", "v", query, k)?
        .into_iter()
        .map(|(rowid, _)| rowid)
        .collect())
}

/// The rows of 1 to `rows` that a search for their own vector does not find.
pub fn lost(db: &Connection, rows: i64) -> Vec<i64> {
    (1..=rows)
        .filter(|&rowid| search(db, &vector(rowid), 1).unwrap() != [rowid])
        .collect()
}

pub fn one<T: rusqlite::types::FromSql>(db: &Connection, sql: &str) -> T {
    db.query_row(sql, [], |r| r.get(0))
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
}

pub fn error_of(db: &Connection, sql: &str, params: &[&dyn ToSql]) -> rusqlite::Error {
    db.execute(sql, params)
        .expect_err("the statement must fail")
}

pub fn rebuild(db: &Connection) -> Result<String> {
    rebuild_column(db, "v")
}

pub fn rebuild_column(db: &Connection, column: &str) -> Result<String> {
    db.query_row("SELECT vec_rebuild_hnsw('t', ?)", [column], |r| r.get(0))
}

/// The index of `column` holds these rows and nothing about others, and counts them.
pub fn assert_index_holds(db: &Connection, column: &str, rows: &[i64]) {
    let nodes: Vec<i64> = db
        .prepare(&format!(
            "SELECT rowid FROM t_{column}_hnsw_nodes ORDER BY rowid"
        ))
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(nodes, rows, "nodes of {column}");
    let stray: i64 = one(
        db,
        &format!(
            "SELECT count(*) FROM t_{column}_hnsw_edges
             WHERE from_rowid NOT IN (SELECT rowid FROM t_{column}_hnsw_nodes)
                OR to_rowid NOT IN (SELECT rowid FROM t_{column}_hnsw_nodes)"
        ),
    );
    assert_eq!(stray, 0, "links of {column} to rows that are not there");
    let counted: i64 = one(db, &format!("SELECT num_nodes FROM t_{column}_hnsw_meta"));
    assert_eq!(counted, rows.len() as i64, "num_nodes of {column}");
    let entry: i64 = one(
        db,
        &format!(
            "SELECT count(*) FROM t_{column}_hnsw_meta m, t_{column}_hnsw_nodes n
             WHERE m.entry_point_rowid = n.rowid AND m.entry_point_level = n.level"
        ),
    );
    assert_eq!(
        entry,
        i64::from(!rows.is_empty()),
        "entry point of {column}"
    );
}

/// Run `work` and call `sqlite3_interrupt` after this many steps of its statements.
pub fn interrupted_after<T>(db: &Connection, steps: i64, work: impl FnOnce() -> T) -> T {
    use rusqlite::ffi;
    use std::ffi::{c_int, c_void};

    struct Countdown {
        left: i64,
        handle: rusqlite::InterruptHandle,
    }
    unsafe extern "C" fn step(countdown: *mut c_void) -> c_int {
        let countdown = unsafe { &mut *countdown.cast::<Countdown>() };
        countdown.left -= 1;
        if countdown.left == 0 {
            countdown.handle.interrupt();
        }
        0
    }

    let countdown = Box::into_raw(Box::new(Countdown {
        left: steps,
        handle: db.get_interrupt_handle(),
    }));
    let result;
    // SAFETY: the handler is removed before what it uses is freed
    unsafe {
        ffi::sqlite3_progress_handler(db.handle(), 1, Some(step), countdown.cast());
        result = work();
        ffi::sqlite3_progress_handler(db.handle(), 0, None, std::ptr::null_mut());
        drop(Box::from_raw(countdown));
    }
    result
}
