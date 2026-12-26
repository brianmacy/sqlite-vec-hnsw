//! Prepared statements for the tables of one index.

use crate::connection_ext::ConnectionExt;
use crate::error::Result;
use crate::sql_name::IndexTables;
use rusqlite::{Connection, ffi};
use std::ptr::null_mut;

/// Rows that `batch_fetch_nodes` can fetch at once
pub(crate) const NODES_PER_BATCH: usize = 64;

/// Prepared statements for searching and changing one index, finalized when dropped. A null pointer is one that has not
/// been prepared.
///
/// A prepared statement holds a lock on the schema in shared-cache mode, so they are only prepared when first used.
pub struct HnswStmtCache {
    pub get_node_data: *mut ffi::sqlite3_stmt,
    pub get_edges: *mut ffi::sqlite3_stmt,
    /// Fetches edges with their stored distances, so that pruning does not compute them again
    pub get_edges_with_dist: *mut ffi::sqlite3_stmt,
    pub insert_node: *mut ffi::sqlite3_stmt,
    pub update_meta: *mut ffi::sqlite3_stmt,
    pub batch_fetch_nodes: *mut ffi::sqlite3_stmt,
}

impl Default for HnswStmtCache {
    fn default() -> Self {
        HnswStmtCache {
            get_node_data: null_mut(),
            get_edges: null_mut(),
            get_edges_with_dist: null_mut(),
            insert_node: null_mut(),
            update_meta: null_mut(),
            batch_fetch_nodes: null_mut(),
        }
    }
}

impl HnswStmtCache {
    /// Prepare the statements that a search needs, unless they are already.
    ///
    /// # Safety
    /// Always with the same connection and tables, and the connection must stay open until this is dropped.
    pub unsafe fn prepare_search(&mut self, db: &Connection, tables: &IndexTables) -> Result<()> {
        let IndexTables { nodes, edges, .. } = tables;
        let slots = vec!["?"; NODES_PER_BATCH].join(",");
        // SAFETY: the statements belong to this connection
        unsafe {
            db.prepare_or_reuse(&mut self.get_node_data, || {
                format!("SELECT rowid, level, vector FROM {nodes} WHERE rowid = ?")
            })?;
            db.prepare_or_reuse(&mut self.get_edges, || {
                format!("SELECT to_rowid FROM {edges} WHERE from_rowid = ? AND level = ?")
            })?;
            db.prepare_or_reuse(&mut self.batch_fetch_nodes, || {
                format!("SELECT rowid, level, vector FROM {nodes} WHERE rowid IN ({slots})")
            })
        }
    }

    /// Prepare all statements, unless they are already.
    ///
    /// # Safety
    /// As for [`Self::prepare_search`].
    pub unsafe fn prepare(&mut self, db: &Connection, tables: &IndexTables) -> Result<()> {
        let IndexTables { meta, nodes, edges } = tables;
        // SAFETY: the statements belong to this connection
        unsafe {
            self.prepare_search(db, tables)?;
            db.prepare_or_reuse(&mut self.get_edges_with_dist, || {
                format!("SELECT to_rowid, distance FROM {edges} WHERE from_rowid = ? AND level = ?")
            })?;
            db.prepare_or_reuse(&mut self.insert_node, || {
                format!("INSERT OR REPLACE INTO {nodes} (rowid, level, vector) VALUES (?, ?, ?)")
            })?;
            db.prepare_or_reuse(&mut self.update_meta, || {
                format!(
                    "UPDATE {meta} SET entry_point_rowid = ?, entry_point_level = ?, num_nodes = ?, \
                     hnsw_version = ? WHERE id = 1"
                )
            })
        }
    }

    /// Finalize all statements.
    pub fn finalize(&mut self) {
        for statement in [
            &mut self.get_node_data,
            &mut self.get_edges,
            &mut self.get_edges_with_dist,
            &mut self.insert_node,
            &mut self.update_meta,
            &mut self.batch_fetch_nodes,
        ] {
            // SAFETY: null, or prepared here and not finalized yet
            unsafe { ffi::sqlite3_finalize(std::mem::replace(statement, null_mut())) };
        }
    }
}

impl Drop for HnswStmtCache {
    fn drop(&mut self) {
        self.finalize();
    }
}
