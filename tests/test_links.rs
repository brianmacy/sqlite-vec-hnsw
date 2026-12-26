//! The links of an index lead from the row where searches start to every other one, whatever was written.

mod common;

use common::{floats, one, table};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rusqlite::{Connection, params};
use std::collections::{HashMap, HashSet};

fn random_vector(rng: &mut StdRng) -> Vec<u8> {
    let vector: [f32; 8] = std::array::from_fn(|_| rng.random_range(-1.0..1.0));
    floats(&vector)
}

fn insert(db: &Connection, rowid: i64, vector: &[u8]) {
    db.execute(
        "INSERT INTO t (rowid, v) VALUES (?, ?)",
        params![rowid, vector],
    )
    .unwrap();
}

/// How many rows the links on the lowest level do not lead to.
fn unreachable(db: &Connection) -> usize {
    let mut links: HashMap<i64, Vec<i64>> = HashMap::new();
    let mut statement = db
        .prepare("SELECT from_rowid, to_rowid FROM t_v_hnsw_edges WHERE level = 0")
        .unwrap();
    let mut rows = statement.query([]).unwrap();
    while let Some(row) = rows.next().unwrap() {
        links
            .entry(row.get(0).unwrap())
            .or_default()
            .push(row.get(1).unwrap());
    }
    let start: i64 = one(db, "SELECT entry_point_rowid FROM t_v_hnsw_meta");
    let mut reached = HashSet::from([start]);
    let mut next = vec![start];
    while let Some(rowid) = next.pop() {
        for &to in links.get(&rowid).into_iter().flatten() {
            if reached.insert(to) {
                next.push(to);
            }
        }
    }
    let nodes: i64 = one(db, "SELECT count(*) FROM t_v_hnsw_nodes");
    nodes as usize - reached.len()
}

#[test]
fn deleting_most_rows_leaves_the_others_reachable() {
    let mut rng = StdRng::seed_from_u64(1);
    let db = table("v float[8] hnsw(M=8)");
    for rowid in 1..=1000 {
        insert(&db, rowid, &random_vector(&mut rng));
    }
    db.execute("DELETE FROM t WHERE rowid % 10 != 0", [])
        .unwrap();
    assert_eq!(unreachable(&db), 0);
}

#[test]
fn more_identical_vectors_than_links_do_not_cut_others_off() {
    let mut rng = StdRng::seed_from_u64(2);
    let db = table("v float[8] hnsw(M=8)");
    let same = random_vector(&mut rng);
    for rowid in 1..=20 {
        insert(&db, rowid, &random_vector(&mut rng));
    }
    for rowid in 21..=320 {
        insert(&db, rowid, &same);
    }
    for rowid in 321..=340 {
        insert(&db, rowid, &random_vector(&mut rng));
    }
    assert_eq!(unreachable(&db), 0);
}

/// Inside a transaction SQLite does not undo a failed INSERT of one row by itself. The first index has the row by then, and
/// the rows around it gave up links for it.
#[test]
fn an_insert_that_fails_gives_other_rows_their_links_back() {
    failed_inserts_change_no_links("M=2", random_vector);
}

/// Then the new row can also get links that others had.
#[test]
fn an_insert_that_fails_among_equal_distances_changes_no_links() {
    failed_inserts_change_no_links("M=8, distance=l2", |rng| {
        let vector: [f32; 8] = std::array::from_fn(|i| match i {
            0 | 1 => rng.random_range(0..4) as f32,
            _ => 0.0,
        });
        floats(&vector)
    });
}

fn failed_inserts_change_no_links(options: &str, new_vector: fn(&mut StdRng) -> Vec<u8>) {
    let mut rng = StdRng::seed_from_u64(3);
    let db = table(&format!(
        "v float[8] hnsw({options}), w float[8] hnsw({options})"
    ));
    let write = |sql: &str, rowid: i64, rng: &mut StdRng| {
        let vector = new_vector(rng);
        db.execute(sql, params![rowid, vector, vector])
    };
    const INSERT: &str = "INSERT INTO t (rowid, v, w) VALUES (?, ?, ?)";
    const REPLACE: &str = "INSERT OR REPLACE INTO t (rowid, v, w) VALUES (?, ?, ?)";
    // Every other rowid, so that new ones come between them
    for rowid in 1..=300 {
        write(INSERT, 2 * rowid, &mut rng).unwrap();
    }
    db.execute_batch("UPDATE t_w_hnsw_nodes SET vector = x'00'")
        .unwrap();
    let links = || -> Vec<(i64, i64, i64, f64)> {
        db.prepare(
            "SELECT from_rowid, level, to_rowid, distance FROM t_v_hnsw_edges ORDER BY 1, 2, 3",
        )
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))
        .unwrap()
        .map(Result::unwrap)
        .collect()
    };
    let before = links();
    db.execute_batch("BEGIN").unwrap();
    for (sql, first) in [(INSERT, 101), (REPLACE, 100)] {
        for rowid in (first..first + 200).step_by(2) {
            write(sql, rowid, &mut rng).expect_err("the second index is damaged");
            assert!(links() == before, "{sql}: row {rowid}");
        }
    }
    db.execute_batch("COMMIT").unwrap();
}
