//! Names that end up inside double quotes in generated SQL.

use crate::error::{Error, Result};

/// Refuses a name that would end its own quotes, so that the rest of it could run as SQL. Shadow table names are built
/// from these in many places; checking them where they enter covers all of those.
pub(crate) fn checked(name: &str) -> Result<&str> {
    if name.contains('"') {
        return Err(Error::InvalidParameter(format!(
            "name must not contain a quote: {name}"
        )));
    }
    Ok(name)
}

/// The part of the index table names that comes from a vector column, written as in the table definition.
///
/// `"a"` gives `a`. Other quotes stay (`[a]`), because the index tables of existing databases have them in their names.
pub(crate) fn index_name(written: &str) -> Result<&str> {
    let inner = written
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'));
    checked(inner.unwrap_or(written))
}

/// `"schema"."table"`, ready for a statement. The schema is never left out: SQLite would then look for the table in
/// `temp` and `main` first, and create it in `main`.
pub(crate) fn qualified(schema: &str, table: &str) -> String {
    format!("\"{schema}\".\"{table}\"")
}

/// The tables that hold the index of one vector column, ready for a statement.
///
/// They are in the database of the virtual table, and named after the table and the column.
#[derive(Debug, Clone)]
pub struct IndexTables {
    pub(crate) meta: String,
    pub(crate) nodes: String,
    pub(crate) edges: String,
}

impl IndexTables {
    /// `schema` is `main`, `temp` or the name given in `ATTACH`.
    pub fn new(schema: &str, table: &str, column: &str) -> Self {
        let name = |part: &str| qualified(schema, &format!("{table}_{column}_hnsw_{part}"));
        IndexTables {
            meta: name("meta"),
            nodes: name("nodes"),
            edges: name("edges"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_name_drops_only_double_quotes_around_it() {
        for (written, expected) in [("a", "a"), ("\"a\"", "a"), ("[a]", "[a]"), ("`a`", "`a`")] {
            assert_eq!(index_name(written).unwrap(), expected);
        }
        for written in ["\"", "\"a", "a\"b", "\"a\"\"b\"", "a\"AS\""] {
            assert!(index_name(written).is_err(), "{written}");
        }
    }
}
