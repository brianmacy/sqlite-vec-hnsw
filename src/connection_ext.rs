//! Extension trait for rusqlite::Connection to support lazy statement preparation
//!
//! Adds prepare_or_reuse() method for vtab use cases where statements need
//! lazy initialization without requiring rusqlite fork modifications.

use crate::error::{Error, Result};
use rusqlite::{Connection, ffi};
use std::ffi::CString;

/// Extension trait adding lazy statement preparation to Connection
pub trait ConnectionExt {
    /// Prepare a statement if null, reuse if already prepared
    ///
    /// This helper enables lazy statement preparation for virtual table implementations
    /// where statements can't be prepared until shadow tables are created.
    ///
    /// # Safety
    /// - stmt_ptr must be either null or a valid prepared statement for this connection
    /// - If stmt_ptr is non-null, it must have been prepared on THIS connection
    /// - Caller is responsible for finalizing the statement when done
    ///
    /// # Arguments
    /// * `stmt_ptr` - Mutable reference to statement pointer (will be set if null)
    /// * `sql` - Makes the SQL to prepare; not called when the statement is reused
    ///
    /// # Returns
    /// Ok(()) if statement is ready (either reused or newly prepared)
    unsafe fn prepare_or_reuse(
        &self,
        stmt_ptr: &mut *mut ffi::sqlite3_stmt,
        sql: impl FnOnce() -> String,
    ) -> Result<()>;
}

impl ConnectionExt for Connection {
    #[allow(unsafe_op_in_unsafe_fn)]
    unsafe fn prepare_or_reuse(
        &self,
        stmt_ptr: &mut *mut ffi::sqlite3_stmt,
        sql: impl FnOnce() -> String,
    ) -> Result<()> {
        // If already prepared, just reuse it
        if !stmt_ptr.is_null() {
            return Ok(());
        }

        // Prepare the statement on this connection
        let c_sql = CString::new(sql())
            .map_err(|e| Error::InvalidParameter(format!("Invalid SQL: {}", e)))?;

        let rc = ffi::sqlite3_prepare_v2(
            self.handle(),
            c_sql.as_ptr(),
            -1,
            stmt_ptr,
            std::ptr::null_mut(),
        );

        if rc != ffi::SQLITE_OK {
            return Err(last_error(self.handle(), rc));
        }

        Ok(())
    }
}

/// The error of the call that returned `rc`, with SQLite's own text.
///
/// # Safety
/// `db` must be an open connection, and `rc` what its last call returned.
pub(crate) unsafe fn last_error(db: *mut ffi::sqlite3, rc: std::ffi::c_int) -> Error {
    // SAFETY: the text stays valid until the next call on the connection, and is copied before
    let (code, message) = unsafe {
        (
            ffi::sqlite3_extended_errcode(db),
            std::ffi::CStr::from_ptr(ffi::sqlite3_errmsg(db))
                .to_string_lossy()
                .into_owned(),
        )
    };
    // The connection has another error when `rc` did not come from it
    let code = if code & 0xff == rc & 0xff { code } else { rc };
    Error::Sqlite(rusqlite::Error::SqliteFailure(
        ffi::Error::new(code),
        Some(message),
    ))
}

/// The error of the `sqlite3_step` on `statement` that returned `rc`.
///
/// # Safety
/// `statement` must be a prepared statement, not used since.
pub(crate) unsafe fn step_error(statement: *mut ffi::sqlite3_stmt, rc: std::ffi::c_int) -> Error {
    // SAFETY: a statement belongs to an open connection
    unsafe { last_error(ffi::sqlite3_db_handle(statement), rc) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prepare_or_reuse() {
        let db = Connection::open_in_memory().unwrap();

        let mut stmt: *mut ffi::sqlite3_stmt = std::ptr::null_mut();

        // First call: prepares the statement
        unsafe {
            db.prepare_or_reuse(&mut stmt, || "SELECT 1".to_string())
                .unwrap();
            assert!(!stmt.is_null());

            // Second call: reuses the statement
            let stmt_before = stmt;
            db.prepare_or_reuse(&mut stmt, || "SELECT 1".to_string())
                .unwrap();
            assert_eq!(stmt, stmt_before, "Should reuse same statement");

            // Cleanup
            ffi::sqlite3_finalize(stmt);
        }
    }
}
