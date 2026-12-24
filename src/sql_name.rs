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

/// A column name as written in the table definition, without the quotes around it (`"a"`, `'a'`, `` `a` `` or `[a]`).
pub(crate) fn column_name(written: &str) -> Result<&str> {
    let inner = [('"', '"'), ('\'', '\''), ('`', '`'), ('[', ']')]
        .iter()
        .find_map(|(open, close)| written.strip_prefix(*open)?.strip_suffix(*close));
    checked(inner.unwrap_or(written))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn column_name_drops_the_quotes_around_it() {
        for written in ["a", "\"a\"", "'a'", "`a`", "[a]"] {
            assert_eq!(column_name(written).unwrap(), "a", "{written}");
        }
        for written in ["\"a", "a\"b", "\"a\"\"b\"", "a\"AS\""] {
            assert!(column_name(written).is_err(), "{written}");
        }
    }
}
