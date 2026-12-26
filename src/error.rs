//! Error types for sqlite-vec-hnsw

use rusqlite::ErrorCode;
use thiserror::Error;

#[derive(Error, Debug)]
pub enum Error {
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("Vector parsing error: {0}")]
    InvalidVectorFormat(String),

    /// What is in the database file cannot be a vector of its column
    #[error("Stored vector is damaged: {0}")]
    DamagedVector(String),

    #[error("Dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },

    #[error("Invalid vector type: {0}")]
    InvalidVectorType(String),

    #[error("Invalid distance metric: {0}")]
    InvalidDistanceMetric(String),

    #[error("HNSW error: {0}")]
    Hnsw(String),

    #[error("Not implemented: {0}")]
    NotImplemented(String),

    #[error("Invalid parameter: {0}")]
    InvalidParameter(String),

    #[error("Invalid state: {0}")]
    InvalidState(String),

    #[error("JSON parsing error: {0}")]
    JsonParse(#[from] serde_json::Error),
}

impl Error {
    /// Whether this is about what is in the database file, not about reading it.
    pub(crate) fn is_damage(&self) -> bool {
        use rusqlite::Error as Sqlite;
        match self {
            Error::DamagedVector(_) => true,
            Error::Sqlite(
                Sqlite::InvalidColumnType(..)
                | Sqlite::IntegralValueOutOfRange(..)
                | Sqlite::FromSqlConversionFailure(..),
            ) => true,
            Error::Sqlite(error) => is_missing_table(error),
            _ => false,
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;

impl From<Error> for rusqlite::Error {
    /// The error to give to SQLite. One that comes from SQLite keeps its code: SQLite and programs treat an interrupt, a
    /// lock or a full disk differently from other errors.
    ///
    /// Except for a constraint. On one of our own tables it is not a conflict of the row being written, but SQLite would
    /// take it for that, and ignore it for `INSERT OR IGNORE`.
    fn from(error: Error) -> Self {
        let text = error.to_string();
        match error {
            Error::Sqlite(rusqlite::Error::SqliteFailure(code, _))
                if code.code != ErrorCode::ConstraintViolation =>
            {
                rusqlite::Error::SqliteFailure(code, Some(text))
            }
            other => rusqlite::Error::UserFunctionError(Box::new(other)),
        }
    }
}

/// Whether a statement failed because a table does not exist.
pub(crate) fn is_missing_table(error: &rusqlite::Error) -> bool {
    matches!(error, rusqlite::Error::SqliteFailure(_, Some(message)) if message.starts_with("no such table"))
}
