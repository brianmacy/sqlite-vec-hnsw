//! How `vec_rebuild_hnsw` reaches the table.
//!
//! Only the table itself knows its definition, and only a statement on it is undone as a whole when it fails, inside a
//! transaction or not. So the function leaves its request here and writes to the table, which does the rebuild instead of
//! the write. No SQL can make such a request in another way.

use crate::sql_name::qualified;
use rusqlite::{Connection, Error, Result};
use std::cell::RefCell;

#[derive(Debug, Clone)]
pub(crate) struct Request {
    pub column: String,
    pub m: Option<i32>,
    pub ef_construction: Option<i32>,
}

enum State {
    Idle,
    Requested(Request),
    /// The number of vectors in the new index
    Done(usize),
}

thread_local! {
    static STATE: RefCell<State> = const { RefCell::new(State::Idle) };
}

fn replace_state(state: State) -> State {
    STATE.with_borrow_mut(|current| std::mem::replace(current, state))
}

/// The request that the current write to the table stands for, if it does.
pub(crate) fn take_request() -> Option<Request> {
    STATE.with_borrow_mut(|state| match state {
        State::Requested(request) => {
            let request = request.clone();
            *state = State::Idle;
            Some(request)
        }
        _ => None,
    })
}

pub(crate) fn done(vectors: usize) {
    replace_state(State::Done(vectors));
}

/// Rebuild an index of `table`, which must be a vec0 table. Returns the number of vectors in it.
pub(crate) fn run(conn: &Connection, schema: &str, table: &str, request: Request) -> Result<usize> {
    // With a SELECT, SQLite keeps what it needs to undo this statement alone; not with VALUES
    let sql = format!(
        "INSERT INTO {} (rowid) SELECT NULL",
        qualified(schema, table)
    );
    let mut statement = conn.prepare(&sql)?;
    replace_state(State::Requested(request));
    let written = statement.execute([]);
    let state = replace_state(State::Idle);
    written?;
    match state {
        State::Done(vectors) => Ok(vectors),
        _ => Err(Error::UserFunctionError("the table was not rebuilt".into())),
    }
}
