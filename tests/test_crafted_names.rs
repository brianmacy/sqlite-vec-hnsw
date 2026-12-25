//! Names from the database file (table definitions) and from `vec_rebuild_hnsw` arguments must stay names: a quote
//! inside one must not end it and let the rest run as SQL.

use rusqlite::Connection;
use rusqlite::config::DbConfig;

fn connection(path: &std::path::Path) -> Connection {
    let db = Connection::open(path).unwrap();
    sqlite_vec_hnsw::init(&db).unwrap();
    db
}

fn vector(values: [f32; 3]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn insert(db: &Connection, rowid: i64, values: [f32; 3]) {
    db.execute(
        "INSERT INTO docs (rowid, vec) VALUES (?, ?)",
        rusqlite::params![rowid, vector(values)],
    )
    .unwrap();
}

fn nearest(db: &Connection) -> rusqlite::Result<i64> {
    db.query_row(
        "SELECT rowid FROM docs WHERE vec MATCH ? AND k = 1",
        [vector([1.0, 0.0, 0.0])],
        |row| row.get(0),
    )
}

/// `vec"AS"` declares a column `vec`, and used to turn `"docs_vec..."` into another table with an alias.
#[test]
fn a_quote_in_a_stored_column_name_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("docs.db");
    {
        let db = connection(&path);
        db.execute_batch("CREATE VIRTUAL TABLE docs USING vec0(vec float[3] hnsw())")
            .unwrap();
        insert(&db, 1, [1.0, 0.0, 0.0]);
        // The SQLite of macOS protects sqlite_master unless this is off
        db.set_db_config(DbConfig::SQLITE_DBCONFIG_DEFENSIVE, false)
            .unwrap();
        db.execute_batch(
            r#"PRAGMA writable_schema = ON;
               UPDATE sqlite_master SET sql = replace(sql, 'vec float', 'vec"AS" float') WHERE name = 'docs';"#,
        )
        .unwrap();
    }
    let result =
        connection(&path).query_row("SELECT count(*) FROM docs", [], |row| row.get::<_, i64>(0));
    let error = result.unwrap_err().to_string();
    assert!(error.contains("must not contain a quote"), "{error}");
}

#[test]
fn quoted_column_names_work() {
    for column in [r#""vec""#, "vec", "[vec]", "`vec`"] {
        for options in ["", " hnsw()"] {
            let dir = tempfile::tempdir().unwrap();
            let db = connection(&dir.path().join("docs.db"));
            db.execute_batch(&format!(
                r#"CREATE VIRTUAL TABLE docs USING vec0({column} float[3]{options}, "order" TEXT)"#
            ))
            .unwrap_or_else(|e| panic!("{column}{options}: {e}"));
            insert(&db, 1, [0.0, 1.0, 0.0]);
            insert(&db, 2, [1.0, 0.0, 0.0]);
            assert_eq!(nearest(&db).unwrap(), 2, "{column}{options}");
        }
    }
}

#[test]
fn rebuild_refuses_a_quote_in_its_arguments() {
    let dir = tempfile::tempdir().unwrap();
    let db = connection(&dir.path().join("docs.db"));
    db.execute_batch("CREATE VIRTUAL TABLE docs USING vec0(vec float[3] hnsw())")
        .unwrap();
    insert(&db, 1, [1.0, 0.0, 0.0]);
    for (table, column) in [(r#"docs" --"#, "vec"), ("docs", r#"vec" --"#)] {
        let error = db
            .query_row("SELECT vec_rebuild_hnsw(?, ?)", [table, column], |row| {
                row.get::<_, String>(0)
            })
            .unwrap_err()
            .to_string();
        assert!(error.contains("must not contain a quote"), "{error}");
    }
    assert_eq!(nearest(&db).unwrap(), 1);
}

/// A view or trigger in the file must not be able to rebuild an index.
#[test]
fn rebuild_is_refused_inside_a_view() {
    let dir = tempfile::tempdir().unwrap();
    let db = connection(&dir.path().join("docs.db"));
    db.execute_batch(
        "CREATE VIRTUAL TABLE docs USING vec0(vec float[3] hnsw());
         CREATE VIEW v AS SELECT vec_rebuild_hnsw('docs', 'vec') AS result;",
    )
    .unwrap();
    let error = db
        .query_row("SELECT result FROM v", [], |row| row.get::<_, String>(0))
        .unwrap_err()
        .to_string();
    assert!(error.contains("unsafe use of"), "{error}");
}

#[test]
fn a_table_works_with_an_untrusted_schema() {
    let dir = tempfile::tempdir().unwrap();
    let db = connection(&dir.path().join("docs.db"));
    db.execute_batch(
        "PRAGMA trusted_schema = OFF;
         CREATE VIRTUAL TABLE docs USING vec0(vec float[3] hnsw());",
    )
    .unwrap();
    insert(&db, 1, [0.0, 1.0, 0.0]);
    insert(&db, 2, [1.0, 0.0, 0.0]);
    assert_eq!(nearest(&db).unwrap(), 2);
    db.query_row("SELECT vec_rebuild_hnsw('docs', 'vec')", [], |_| Ok(()))
        .unwrap();
    assert_eq!(nearest(&db).unwrap(), 2);
    db.execute("DELETE FROM docs WHERE rowid = 2", []).unwrap();
    assert_eq!(nearest(&db).unwrap(), 1);
}

#[test]
fn a_malformed_vector_column_is_an_error() {
    for column in [
        "vec float[ 3]",
        "vec float[3é x]",
        "vec float[]",
        "İİİİ float[3] hnsw(é)",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let db = connection(&dir.path().join("docs.db"));
        let created = db.execute_batch(&format!("CREATE VIRTUAL TABLE docs USING vec0({column})"));
        assert!(created.is_err(), "{column}");
    }
}

#[test]
fn a_quote_in_a_table_name_does_not_run_in_the_integrity_check() {
    let dir = tempfile::tempdir().unwrap();
    let db = connection(&dir.path().join("docs.db"));
    let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counter = calls.clone();
    db.create_scalar_function(
        "injected",
        0,
        rusqlite::functions::FunctionFlags::SQLITE_UTF8,
        move |_| Ok(counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed) as i64),
    )
    .unwrap();
    db.execute_batch(
        r#"CREATE VIRTUAL TABLE "x' OR (SELECT injected()) --" USING vec0(vec float[3])"#,
    )
    .unwrap();
    db.query_row("PRAGMA integrity_check", [], |_| Ok(()))
        .unwrap();
    assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 0);
}

/// Tables created by earlier versions: the index tables carry the name as it was written.
#[test]
fn index_tables_keep_the_column_name_as_written() {
    for (column, index_table) in [
        ("vec", "docs_vec_hnsw_nodes"),
        ("[vec]", "docs_[vec]_hnsw_nodes"),
        ("`vec`", "docs_`vec`_hnsw_nodes"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let db = connection(&dir.path().join("docs.db"));
        db.execute_batch(&format!(
            "CREATE VIRTUAL TABLE docs USING vec0({column} float[3] hnsw())"
        ))
        .unwrap();
        let found: i64 = db
            .query_row(
                "SELECT count(*) FROM sqlite_master WHERE name = ?",
                [index_table],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(found, 1, "{index_table}");
    }
}

#[test]
fn text_columns_and_options_are_read_as_before() {
    let dir = tempfile::tempdir().unwrap();
    let db = connection(&dir.path().join("docs.db"));
    db.execute_batch(r#"CREATE VIRTUAL TABLE docs USING vec0(vec float[3], "a""b" TEXT)"#)
        .unwrap();
    db.query_row(r#"SELECT count("a""b") FROM docs"#, [], |_| Ok(()))
        .unwrap();
    let option = db.execute_batch("CREATE VIRTUAL TABLE o USING vec0(v float[3], chunk_size=32)");
    assert!(option.is_err());
}

#[test]
fn a_crafted_index_size_does_not_end_the_process() {
    for (column, value) in [
        ("num_nodes", -1),
        ("num_nodes", i32::MAX),
        ("ef_search", i32::MAX),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let db = connection(&dir.path().join("docs.db"));
        db.execute_batch("CREATE VIRTUAL TABLE docs USING vec0(vec float[3] hnsw())")
            .unwrap();
        insert(&db, 1, [1.0, 0.0, 0.0]);
        db.execute(
            &format!("UPDATE docs_vec_hnsw_meta SET {column} = {value}"),
            [],
        )
        .unwrap();
        assert_eq!(nearest(&db).unwrap(), 1, "{column} = {value}");
    }
}
