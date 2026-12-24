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
