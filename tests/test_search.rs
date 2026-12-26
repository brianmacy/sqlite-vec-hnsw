//! What a search returns, and which searches are errors.

mod common;

use common::*;
use rusqlite::{Connection, params};

const NO_ROWS: [i64; 0] = [];

fn rowids(found: &[(i64, f64)]) -> Vec<i64> {
    found.iter().map(|(rowid, _)| *rowid).collect()
}

fn insert_vector(db: &Connection, rowid: i64, vector: &[f32]) {
    db.execute(
        "INSERT INTO t (rowid, v) VALUES (?, ?)",
        params![rowid, floats(vector)],
    )
    .unwrap();
}

fn assert_close(actual: f64, expected: f64) {
    let difference = (actual - expected).abs();
    assert!(
        difference < 1e-3 * expected.abs().max(1.0),
        "{actual}, not {expected}"
    );
}

// --- Which column ---

/// Every search went to the first vector column.
#[test]
fn the_column_that_is_named_is_searched() {
    for (a, b) in [
        ("", ""),
        ("hnsw(distance=l2)", "hnsw(distance=l2)"),
        ("hnsw(distance=l2)", ""),
        ("", "hnsw(distance=l2)"),
        ("hnsw(distance=l2)", "hnsw(distance=l1)"),
    ] {
        let db = table(&format!(
            "a float[2] {a}, note TEXT, b float[3] {b}, c int8[2] {b}"
        ));
        for rowid in 1..=30 {
            let x = rowid as f32;
            db.execute(
                "INSERT INTO t (rowid, a, b, c) VALUES (?, ?, ?, ?)",
                params![
                    rowid,
                    floats(&[x, 1.0]),
                    floats(&[31.0 - x, 1.0, 1.0]),
                    vec![((rowid * 7) % 31) as u8, 1]
                ],
            )
            .unwrap();
        }
        let of_a = search_in(&db, "t", "a", &floats(&[4.0, 1.0]), 1).unwrap();
        assert_eq!(rowids(&of_a), [4], "{a}, {b}");
        let of_b = search_in(&db, "t", "b", &floats(&[4.0, 1.0, 1.0]), 1).unwrap();
        assert_eq!(rowids(&of_b), [27], "{a}, {b}");
        let of_c = search_in(&db, "t", "c", &[14, 1], 1).unwrap();
        assert_eq!(rowids(&of_c), [2], "{a}, {b}");

        // Both in one statement
        let joined: Vec<(i64, i64)> = db
            .prepare(
                "SELECT x.rowid, y.rowid FROM t x, t y
                 WHERE x.a MATCH '[4,1]' AND x.k = 1 AND y.b MATCH '[4,1,1]' AND y.k = 1",
            )
            .unwrap()
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_eq!(joined, [(4, 27)]);

        let both = db.query_row(
            "SELECT rowid FROM t WHERE a MATCH '[4,1]' AND b MATCH '[4,1,1]' AND k = 1",
            [],
            |r| r.get::<_, i64>(0),
        );
        assert!(both.is_err());
    }
}

// --- Errors ---

#[test]
fn a_query_of_the_wrong_length_is_an_error() {
    for columns in [INDEXED, PLAIN, "v float[3] hnsw(index_quantization=int8)"] {
        for rows in [0, 5] {
            let db = filled(columns, rows);
            for query in [floats(&[1.0, 2.0]), floats(&[1.0; 4]), vec![1, 2, 3]] {
                let error = search(&db, &query, 1).unwrap_err().to_string();
                assert!(error.contains("Dimension mismatch"), "{columns}: {error}");
            }
            let error = search(&db, &[], 1).unwrap_err().to_string();
            assert!(error.contains("zero-length vector"), "{columns}: {error}");
            let null = db.query_row("SELECT 1 FROM t WHERE v MATCH NULL AND k = 1", [], |_| {
                Ok(())
            });
            let error = null.unwrap_err().to_string();
            assert!(error.contains("Query vector"), "{columns}: {error}");
        }
    }
}

/// Programs take "parsing error" for a wrong vector of their own.
#[test]
fn a_damaged_stored_vector_has_its_own_error() {
    for (columns, damage) in [
        (PLAIN, "UPDATE t_data SET vec00 = x'0102' WHERE rowid = 3"),
        (INDEXED, "UPDATE t_v_hnsw_nodes SET vector = x'0102'"),
        (
            INDEXED,
            "UPDATE t_v_hnsw_nodes SET vector = x'0102' WHERE rowid = 3",
        ),
    ] {
        let db = filled(columns, 5);
        db.execute_batch(damage).unwrap();
        let error = search(&db, &vector(1), 5).unwrap_err().to_string();
        assert!(error.contains("Stored vector is damaged"), "{error}");
        assert!(!error.contains("parsing error"), "{error}");
    }
    let db = filled(PLAIN, 5);
    db.execute_batch("UPDATE t_data SET vec00 = x'0102' WHERE rowid = 3")
        .unwrap();
    let read = db.query_row("SELECT v FROM t WHERE rowid = 3", [], |r| {
        r.get::<_, String>(0)
    });
    let error = read.unwrap_err().to_string();
    assert!(error.contains("Stored vector is damaged: row 3"), "{error}");
}

#[test]
fn settings_of_another_column_are_an_error() {
    for damage in [
        "UPDATE t_v_hnsw_meta SET dimensions = 8",
        "UPDATE t_v_hnsw_meta SET dimensions = 2",
        "UPDATE t_v_hnsw_meta SET element_type = 'int8'",
    ] {
        let db = filled(INDEXED, 5);
        db.execute_batch(damage).unwrap();
        let error = search(&db, &vector(1), 1).unwrap_err().to_string();
        assert!(error.contains("index is damaged"), "{damage}: {error}");
        let insert = "INSERT INTO t (rowid, v) VALUES (9, '[1,2,3]')";
        let error = error_of(&db, insert, &[]).to_string();
        assert!(error.contains("index is damaged"), "{damage}: {error}");
    }
}

// --- k ---

#[test]
fn k_can_be_any_number() {
    for columns in [INDEXED, PLAIN] {
        let db = filled(columns, 300);
        for k in [300, 301, 1 << 31, (1 << 32) + 1, 1 << 33, i64::MAX] {
            assert_eq!(search(&db, &vector(1), k).unwrap().len(), 300, "{k}");
        }
        assert_eq!(search(&db, &vector(1), 0).unwrap(), NO_ROWS);
    }
}

// --- Rowids ---

/// -1 also stands for "no row" in the index.
#[test]
fn a_row_can_have_any_rowid() {
    for others in [0, 1, 40] {
        for rowid in [-1, 0, i64::MIN, i64::MAX, -7] {
            let db = table(INDEXED);
            insert(&db, rowid);
            assert_eq!(search(&db, &vector(rowid), 1).unwrap(), [rowid]);
            for other in 1..=others {
                insert(&db, other);
            }
            let found = search(&db, &vector(rowid), others + 1).unwrap();
            assert_eq!(found.len() as i64, others + 1, "{rowid}, {others}");
            let mut rows: Vec<i64> = (1..=others).chain([rowid]).collect();
            rows.sort();
            assert_index_holds(&db, "v", &rows);
            for other in 1..=others {
                assert_eq!(search(&db, &vector(other), 1).unwrap(), [other]);
            }
        }
    }
}

/// The unused places of a fetch of several nodes were filled with -1, which can be a row that was seen already.
#[test]
fn a_row_is_found_once() {
    let db = table("v float[3] hnsw(M=8)");
    for rowid in -1..=60 {
        insert(&db, rowid);
    }
    for query in -1..=60 {
        let mut found = search(&db, &vector(query), 62).unwrap();
        found.sort();
        assert_eq!(found, (-1..=60).collect::<Vec<_>>(), "{query}");
    }
}

// --- Values that are not finite ---

/// They have no distance to anything, so in an index they were next to everything, and hid other rows.
#[test]
fn values_that_are_not_finite_do_not_hide_other_rows() {
    for metric in ["l2", "l1", "cosine"] {
        for value in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            let columns = format!("v float[3] hnsw(M=8, distance={metric})");
            let db = table(&columns);
            for rowid in 1001..=1100 {
                insert_vector(&db, rowid, &[value, 1.0, rowid as f32]);
            }
            fill(&db, 400);
            assert_eq!(lost(&db, 400), NO_ROWS, "{metric}, {value}");
            assert_index_holds(&db, "v", &(1..=400).collect::<Vec<_>>());
            assert_eq!(one::<i64>(&db, "SELECT count(*) FROM t"), 500);
            rebuild(&db).unwrap();
            assert_index_holds(&db, "v", &(1..=400).collect::<Vec<_>>());

            // Changing a row to such a value takes it out, and back
            db.execute(
                "UPDATE t SET v = ? WHERE rowid = 5",
                [floats(&[value, 1.0, 2.0])],
            )
            .unwrap();
            assert!(!search(&db, &vector(5), 400).unwrap().contains(&5));
            db.execute("UPDATE t SET v = ? WHERE rowid = 5", [vector(5)])
                .unwrap();
            assert_index_holds(&db, "v", &(1..=400).collect::<Vec<_>>());
        }
    }
}

// --- Cosine distance of very large and very small values ---

#[test]
fn the_cosine_distance_does_not_depend_on_the_length() {
    for scale in [
        1.0f32, 1e18, 1e19, 1e20, 1e30, 1e37, 1e-14, 1e-16, 1e-18, 1e-19, 1e-20, 1e-21, 1e-22,
        1e-30, 1e-37,
    ] {
        let scaled = |v: [f32; 3]| v.map(|x| x * scale);
        for columns in [INDEXED, PLAIN] {
            let db = table(columns);
            insert_vector(&db, 1, &scaled([1.0, 0.0, 0.0]));
            insert_vector(&db, 2, &scaled([1.0, 1.0, 0.0]));
            insert_vector(&db, 3, &scaled([0.0, 1.0, 0.0]));
            insert_vector(&db, 4, &scaled([-1.0, 0.0, 0.0]));
            for query in [[1.0, 0.0, 0.0], scaled([1.0, 0.0, 0.0])] {
                let found = search_in(&db, "t", "v", &floats(&query), 4).unwrap();
                assert_eq!(
                    rowids(&found),
                    [1, 2, 3, 4],
                    "{columns}, {scale}: {found:?}"
                );
                for ((_, distance), expected) in found.iter().zip([0.0, 0.292893, 1.0, 2.0]) {
                    assert_close(*distance, expected);
                }
            }
        }
        let db = open();
        let of = |a: [f32; 3], b: [f32; 3]| -> f64 {
            db.query_row(
                "SELECT vec_distance_cosine(?, ?)",
                [floats(&a), floats(&b)],
                |r| r.get(0),
            )
            .unwrap()
        };
        assert_close(of(scaled([1.0, 2.0, 3.0]), [1.0, 2.0, 3.0]), 0.0);
        assert_close(of(scaled([1.0, 2.0, 3.0]), scaled([2.0, 4.0, 6.0])), 0.0);
        assert_close(of(scaled([1.0, 2.0, 0.0]), scaled([2.0, 1.0, 0.0])), 0.2);
        let unit: Vec<u8> = db
            .query_row(
                "SELECT vec_normalize(?)",
                [floats(&scaled([3.0, 4.0, 0.0]))],
                |r| r.get(0),
            )
            .unwrap();
        let unit: Vec<f32> = unit
            .chunks(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        for (actual, expected) in unit.iter().zip([0.6, 0.8, 0.0]) {
            assert_close(f64::from(*actual), expected);
        }
    }
}

#[test]
fn a_zero_vector_has_the_distances_it_had() {
    let db = filled(PLAIN, 1);
    insert_vector(&db, 2, &[0.0; 3]);
    let of_zero = search_in(&db, "t", "v", &floats(&[0.0; 3]), 2).unwrap();
    assert_eq!(of_zero, [(2, 0.0), (1, 1.0)]);
    let indexed = filled(INDEXED, 1);
    let insert = "INSERT INTO t (rowid, v) VALUES (2, '[0,0,0]')";
    let error = error_of(&indexed, insert, &[]).to_string();
    assert!(error.contains("zero vector"), "{error}");
}

// --- Distances of an index that is quantized, or on int8 ---

#[test]
fn a_quantized_index_gives_the_distances_of_the_table() {
    for metric in ["l2", "l1", "cosine"] {
        let columns = format!("v float[3] hnsw(distance={metric}, index_quantization=int8)");
        let db = table(&columns);
        insert_vector(&db, 1, &[0.5, 0.0, 0.0]);
        insert_vector(&db, 2, &[0.0, 0.5, 0.0]);
        insert_vector(&db, 3, &[-0.5, 0.0, 0.0]);
        let found = search_in(&db, "t", "v", &floats(&[0.5, 0.0, 0.0]), 3).unwrap();
        assert_eq!(rowids(&found), [1, 2, 3], "{metric}");
        let expected = match metric {
            "l2" => [0.0, 0.5f64.sqrt(), 1.0],
            "l1" => [0.0, 1.0, 1.0],
            _ => [0.0, 1.0, 2.0],
        };
        for ((_, distance), expected) in found.iter().zip(expected) {
            assert!(
                (distance - expected).abs() < 0.02,
                "{metric}: {distance}, not {expected}"
            );
        }
    }
}

#[test]
fn an_index_on_int8_gives_the_distances_of_the_table() {
    for metric in ["l2", "l1", "cosine"] {
        let rows: Vec<[i8; 3]> = (0..60)
            .map(|i| {
                let angle = f64::from(i) * 0.1;
                let length = 20.0 + f64::from(i % 7) * 15.0;
                [
                    (angle.cos() * length) as i8,
                    (angle.sin() * length) as i8,
                    10,
                ]
            })
            .collect();
        let db = table(&format!("v int8[3] hnsw(distance={metric})"));
        let bytes = |v: &[i8; 3]| v.map(|x| x as u8).to_vec();
        for (rowid, row) in rows.iter().enumerate() {
            db.execute(
                "INSERT INTO t (rowid, v) VALUES (?, ?)",
                params![rowid as i64, bytes(row)],
            )
            .unwrap();
        }
        let distance = |a: &[i8; 3], b: &[i8; 3]| -> f64 {
            let pairs = || a.iter().zip(b).map(|(x, y)| (f64::from(*x), f64::from(*y)));
            let dot = |v: &[i8; 3], w: &[i8; 3]| -> f64 {
                v.iter()
                    .zip(w)
                    .map(|(x, y)| f64::from(*x) * f64::from(*y))
                    .sum()
            };
            match metric {
                "l2" => pairs().map(|(x, y)| (x - y).powi(2)).sum::<f64>().sqrt(),
                "l1" => pairs().map(|(x, y)| (x - y).abs()).sum(),
                _ => 1.0 - dot(a, b) / (dot(a, a) * dot(b, b)).sqrt(),
            }
        };
        for query in &rows {
            let found = search_in(&db, "t", "v", &bytes(query), 5).unwrap();
            let mut all: Vec<f64> = rows.iter().map(|row| distance(query, row)).collect();
            all.sort_by(f64::total_cmp);
            for ((rowid, actual), expected) in found.iter().zip(&all) {
                assert_close(*actual, *expected);
                assert_close(*actual, distance(query, &rows[*rowid as usize]));
            }
        }
    }
}
