//! Searches find the nearest rows when the vectors are in tight groups, as real embeddings of similar names are.

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rusqlite::{Connection, params};
use std::collections::HashSet;

const DIMENSIONS: usize = 32;
const GROUPS: usize = 60;
const ROWS: usize = 3000;
const QUERIES: usize = 100;
const K: usize = 10;

fn near(center: &[f32], spread: f32, rng: &mut StdRng) -> Vec<f32> {
    let vector: Vec<f32> = center
        .iter()
        .map(|c| c + spread * rng.random_range(-1.0..1.0f32))
        .collect();
    let length = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
    vector.iter().map(|v| v / length).collect()
}

fn to_blob(vector: &[f32]) -> Vec<u8> {
    vector.iter().flat_map(|v| v.to_ne_bytes()).collect()
}

fn nearest(rows: &[Vec<f32>], query: &[f32]) -> HashSet<i64> {
    let mut by_similarity: Vec<(f32, i64)> = (0i64..)
        .zip(rows)
        .map(|(i, row)| (row.iter().zip(query).map(|(a, b)| a * b).sum(), i))
        .collect();
    by_similarity.sort_by(|a, b| b.0.total_cmp(&a.0));
    by_similarity[..K].iter().map(|(_, i)| *i).collect()
}

fn recall(options: &str) -> f64 {
    let mut rng = StdRng::seed_from_u64(5416);
    let origin = [0.0; DIMENSIONS];
    let centers: Vec<Vec<f32>> = (0..GROUPS).map(|_| near(&origin, 1.0, &mut rng)).collect();
    let mut one_of_a_group = |i: usize| near(&centers[i % GROUPS], 0.03, &mut rng);
    let rows: Vec<Vec<f32>> = (0..ROWS).map(&mut one_of_a_group).collect();
    let queries: Vec<Vec<f32>> = (0..QUERIES).map(&mut one_of_a_group).collect();

    let db = Connection::open_in_memory().unwrap();
    sqlite_vec_hnsw::init(&db).unwrap();
    db.execute_batch(&format!(
        "CREATE VIRTUAL TABLE t USING vec0(e float[{DIMENSIONS}] hnsw({options})); BEGIN"
    ))
    .unwrap();
    for (rowid, row) in (0i64..).zip(&rows) {
        db.execute(
            "INSERT INTO t(rowid, e) VALUES (?, ?)",
            params![rowid, to_blob(row)],
        )
        .unwrap();
    }
    db.execute_batch("COMMIT").unwrap();

    let mut search = db
        .prepare("SELECT rowid FROM t WHERE e MATCH ? AND k = ?")
        .unwrap();
    let mut found = 0;
    for query in &queries {
        let hits: HashSet<i64> = search
            .query_map(params![to_blob(query), K as i64], |r| r.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        found += hits.intersection(&nearest(&rows, query)).count();
    }
    found as f64 / (QUERIES * K) as f64
}

#[test]
fn searches_find_the_nearest_rows_in_tight_groups() {
    let recall = recall("distance=cosine, M=16, ef_construction=200");
    assert!(recall > 0.95, "recall@{K} is {recall}");
}

/// Rounding to int8 changes the order inside a group, so that less than all is expected; groups must still be reachable.
#[test]
fn searches_find_the_nearest_rows_in_tight_groups_of_a_quantized_index() {
    let recall = recall("distance=cosine, M=16, ef_construction=200, index_quantization=int8");
    assert!(recall > 0.80, "recall@{K} is {recall}");
}
