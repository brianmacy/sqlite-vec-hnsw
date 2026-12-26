//! Recall and insert speed on real embeddings.
//!
//! `cargo run --release --example recall_on_file -- <file> <dimensions> <rows> <queries> [hnsw options] [keep one of]`
//!
//! The file holds little-endian f32 values, one normalized vector after the other. The last `<queries>` vectors are the
//! queries, the first `<rows>` are inserted. With `[keep one of]` = N, all but every Nth row are deleted again before
//! the searches.
use rusqlite::{Connection, params};
use std::collections::{HashMap, HashSet};
use std::time::Instant;

const K: usize = 10;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let [_, file, dimensions, rows, queries, rest @ ..] = args.as_slice() else {
        return Err("arguments: <file> <dimensions> <rows> <queries> [hnsw options]".into());
    };
    let (dimensions, rows, queries): (usize, usize, usize) =
        (dimensions.parse()?, rows.parse()?, queries.parse()?);
    let options = rest
        .first()
        .map_or("distance=cosine, M=16, ef_construction=200", String::as_str);
    let keep_one_of: usize = rest.get(1).map_or(Ok(1), |n| n.parse())?;
    let bytes = std::fs::read(file)?;
    let vectors: Vec<&[u8]> = bytes.chunks_exact(dimensions * 4).collect();
    if rows + queries > vectors.len() {
        return Err(format!("the file has only {} vectors", vectors.len()).into());
    }
    let values: Vec<Vec<f32>> = vectors
        .iter()
        .map(|v| {
            let (values, _) = v.as_chunks::<4>();
            values.iter().map(|&b| f32::from_le_bytes(b)).collect()
        })
        .collect();

    let db = Connection::open_in_memory()?;
    sqlite_vec_hnsw::init(&db)?;
    db.execute_batch(&format!(
        "CREATE VIRTUAL TABLE t USING vec0(e float[{dimensions}] hnsw({options}))"
    ))?;
    let start = Instant::now();
    db.execute_batch("BEGIN")?;
    {
        let mut insert = db.prepare("INSERT INTO t(rowid, e) VALUES (?, ?)")?;
        for (i, vector) in vectors[..rows].iter().enumerate() {
            insert.execute(params![i as i64, vector])?;
        }
    }
    db.execute_batch("COMMIT")?;
    let insert_rate = rows as f64 / start.elapsed().as_secs_f64();

    let start = Instant::now();
    let deleted = db.execute("DELETE FROM t WHERE rowid % ? != 0", [keep_one_of as i64])?;
    let delete_time = 1000.0 * start.elapsed().as_secs_f64() / deleted.max(1) as f64;

    let mut search =
        db.prepare("SELECT rowid FROM t WHERE e MATCH ? AND k = ? ORDER BY distance")?;
    let (mut found, mut worst, mut search_time) = (0, K, 0.0);
    for q in vectors.len() - queries..vectors.len() {
        let mut exact: Vec<(f32, i64)> = values[..rows]
            .iter()
            .enumerate()
            .step_by(keep_one_of)
            .map(|(i, v)| {
                let dot: f32 = v.iter().zip(&values[q]).map(|(a, b)| a * b).sum();
                (-dot, i as i64)
            })
            .collect();
        exact.select_nth_unstable_by(K, |a, b| a.0.total_cmp(&b.0));
        let exact: HashSet<i64> = exact[..K].iter().map(|e| e.1).collect();
        let start = Instant::now();
        let hits = search
            .query_map(params![vectors[q], K as i64], |r| r.get::<_, i64>(0))?
            .collect::<Result<Vec<_>, _>>()?;
        search_time += start.elapsed().as_secs_f64();
        let hits = hits.iter().filter(|r| exact.contains(r)).count();
        found += hits;
        worst = worst.min(hits);
    }

    // Rows that no path from the entry point reaches at level 0: no search can find them.
    let mut edges: HashMap<i64, Vec<i64>> = HashMap::new();
    let mut statement =
        db.prepare("SELECT from_rowid, to_rowid FROM t_e_hnsw_edges WHERE level = 0")?;
    let mut result = statement.query([])?;
    while let Some(row) = result.next()? {
        edges.entry(row.get(0)?).or_default().push(row.get(1)?);
    }
    let degree = edges.values().map(Vec::len).sum::<usize>() as f64 / (rows - deleted) as f64;
    let entry: i64 = db.query_row("SELECT entry_point_rowid FROM t_e_hnsw_meta", [], |r| {
        r.get(0)
    })?;
    let (mut reached, mut stack) = (HashSet::from([entry]), vec![entry]);
    while let Some(node) = stack.pop() {
        for &next in edges.get(&node).into_iter().flatten() {
            if reached.insert(next) {
                stack.push(next);
            }
        }
    }
    println!(
        "{file} rows={rows} recall@{K}={:.4} worst={worst}/{K} unreachable={} links={degree:.1} insert={insert_rate:.0}/s search={:.2}ms deleted={deleted} delete={delete_time:.2}ms",
        found as f64 / (queries * K) as f64,
        rows - deleted - reached.len(),
        1000.0 * search_time / queries as f64
    );
    Ok(())
}
