//! Vectors that the SQL functions cannot use as they are.

mod common;

use common::*;
use rusqlite::Connection;

fn distance(db: &Connection, metric: &str, a: &[f32], b: &[f32]) -> f64 {
    db.query_row(
        &format!("SELECT vec_distance_{metric}(?, ?)"),
        [floats(a), floats(b)],
        |row| row.get(0),
    )
    .unwrap()
}

#[test]
fn the_distance_to_a_vector_that_is_not_finite_is_infinite() {
    let db = open();
    for metric in ["l2", "l1", "cosine"] {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let odd = [value, 1.0, 2.0];
            let plain = [1.0, 2.0, 3.0];
            for (a, b) in [(odd, plain), (plain, odd), (odd, odd)] {
                assert_eq!(
                    distance(&db, metric, &a, &b),
                    f64::INFINITY,
                    "{metric}: {a:?}, {b:?}"
                );
            }
        }
        assert!(distance(&db, metric, &[1.0, 0.0], &[1.0, 0.0]) < 1e-6);
    }
}

#[test]
fn a_blob_that_is_not_whole_numbers_is_an_error() {
    let db = open();
    for call in [
        "vec_add(x'0000803F00', x'0000803F00')",
        "vec_sub(x'0000803F00', x'0000803F00')",
        "vec_normalize(x'0000803F00')",
        "vec_slice(x'0000803F0000803F00', 0, 1)",
        "vec_quantize_int8(x'0000803F00')",
        "vec_quantize_binary(x'0000803F00')",
    ] {
        let result = db.query_row(&format!("SELECT {call}"), [], |_| Ok(()));
        assert!(result.is_err(), "{call}");
    }
}

/// The examples of the README.
#[test]
fn vector_operations_take_what_vec_f32_makes() {
    let db = open();
    for (call, expected) in [
        (
            "vec_add(vec_f32('[1,2,3]'), vec_f32('[4,5,6]'))",
            vec![5.0, 7.0, 9.0],
        ),
        (
            "vec_sub(vec_f32('[4,5,6]'), vec_f32('[1,2,3]'))",
            vec![3.0, 3.0, 3.0],
        ),
        ("vec_normalize(vec_f32('[3,4]'))", vec![0.6, 0.8]),
        ("vec_slice(vec_f32('[1,2,3,4,5]'), 1, 3)", vec![2.0, 3.0]),
    ] {
        let blob: Vec<u8> = db
            .query_row(&format!("SELECT {call}"), [], |row| row.get(0))
            .unwrap();
        assert_eq!(blob, floats(&expected), "{call}");
        let json: String = db
            .query_row(&format!("SELECT vec_to_json({call})"), [], |row| row.get(0))
            .unwrap();
        println!("{call} = {json}");
    }
    db.query_row("SELECT vec_distance_l2('[1,2,3]', '[4,5,6]')", [], |_| {
        Ok(())
    })
    .unwrap();
}
