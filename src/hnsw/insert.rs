//! HNSW insert algorithm implementation
//!
//! Implements the page-cache based insert algorithm that persists nodes and edges
//! to shadow tables while maintaining HNSW graph invariants.

use crate::distance;
use crate::error::Result;
use crate::hnsw::statements::HnswStmtCache;
use crate::hnsw::{HnswMetadata, search, storage};
use crate::sql_name::IndexTables;
use crate::vector::{IndexQuantization, Vector, VectorRef, VectorType};
use rusqlite::Connection;
use std::collections::{BTreeSet, HashMap};
#[cfg(feature = "timing")]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(feature = "timing")]
use std::time::Instant;

// Global timing counters (only when timing feature is enabled)
#[cfg(feature = "timing")]
static VALIDATE_TIME: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "timing")]
static SEARCH_LAYER_TIME: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "timing")]
static INSERT_EDGE_TIME: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "timing")]
static PRUNE_TIME: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "timing")]
static PRUNE_FETCH_TIME: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "timing")]
static PRUNE_DELETE_TIME: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "timing")]
static METADATA_TIME: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "timing")]
static PRUNE_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "timing")]
static PRUNE_EARLY_RETURNS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "timing")]
static PRUNE_ACTUAL_PRUNES: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "timing")]
static PRUNE_EDGES_DELETED: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "timing")]
pub fn print_timing_stats() {
    let prune_actual = PRUNE_ACTUAL_PRUNES.load(Ordering::Relaxed);
    let edges_deleted = PRUNE_EDGES_DELETED.load(Ordering::Relaxed);

    eprintln!("\n=== INSERT TIMING BREAKDOWN ===");
    eprintln!(
        "  validate:     {}ms",
        VALIDATE_TIME.load(Ordering::Relaxed) / 1000
    );
    eprintln!(
        "  search_layer: {}ms",
        SEARCH_LAYER_TIME.load(Ordering::Relaxed) / 1000
    );
    eprintln!(
        "  insert_edge:  {}ms",
        INSERT_EDGE_TIME.load(Ordering::Relaxed) / 1000
    );
    eprintln!(
        "  prune:        {}ms",
        PRUNE_TIME.load(Ordering::Relaxed) / 1000
    );
    eprintln!("    - calls:    {}", PRUNE_CALLS.load(Ordering::Relaxed));
    eprintln!(
        "    - early:    {}",
        PRUNE_EARLY_RETURNS.load(Ordering::Relaxed)
    );
    eprintln!("    - actual:   {} prunes", prune_actual);
    eprintln!("    - deleted:  {} edges total", edges_deleted);
    if prune_actual > 0 {
        eprintln!(
            "    - avg edges/prune: {:.1}",
            edges_deleted as f64 / prune_actual as f64
        );
    }
    eprintln!(
        "    - fetch:    {}ms",
        PRUNE_FETCH_TIME.load(Ordering::Relaxed) / 1000
    );
    eprintln!(
        "    - delete:   {}ms",
        PRUNE_DELETE_TIME.load(Ordering::Relaxed) / 1000
    );
    eprintln!(
        "  metadata:     {}ms",
        METADATA_TIME.load(Ordering::Relaxed) / 1000
    );
}

#[cfg(not(feature = "timing"))]
#[inline(always)]
pub fn print_timing_stats() {}

/// Generate a random level for a new node
///
/// Uses exponential decay: level = floor(-ln(uniform_random()) * level_factor)
fn generate_level(metadata: &HnswMetadata) -> i32 {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};

    // Generate pseudo-random number based on current metadata state
    let random_state = RandomState::new();
    let mut hasher = random_state.build_hasher();
    hasher.write_u32(metadata.rng_seed);
    hasher.write_i32(metadata.num_nodes);
    hasher.write_u64(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64,
    );

    let random_val = (hasher.finish() % 1_000_000) as f64 / 1_000_000.0; // [0, 1)

    // Avoid log(0)
    let random_val = random_val.max(1e-9);

    let level = (-random_val.ln() * metadata.params.level_factor).floor() as i32;
    level.min(metadata.params.max_level - 1).max(0)
}

/// An index, for changes to its links.
struct Graph<'a> {
    db: &'a Connection,
    metadata: &'a HnswMetadata,
    tables: &'a IndexTables,
    stmt_cache: Option<&'a HnswStmtCache>,
}

/// Most links of a node on a level.
fn max_connections(metadata: &HnswMetadata, level: i32) -> usize {
    let most = if level == 0 {
        metadata.params.max_m0
    } else {
        metadata.params.m
    };
    most as usize
}

/// Take a node out of the index, and link the nodes that had a link to it to the ones it had links to. Without that,
/// removing many nodes would cut others off.
pub(crate) fn remove_index_vector(
    db: &Connection,
    metadata: &HnswMetadata,
    tables: &IndexTables,
    rowid: i64,
) -> Result<()> {
    let links = storage::fetch_edges(db, tables, rowid)?;
    storage::remove_node(db, tables, rowid)?;
    let graph = Graph {
        db,
        metadata,
        tables,
        stmt_cache: None,
    };
    let levels: BTreeSet<i32> = links.iter().map(|(_, _, level, _)| *level).collect();
    for level in levels {
        let on_level = |other: fn(&storage::Edge) -> i64| -> Vec<i64> {
            links
                .iter()
                .filter(|link| link.2 == level)
                .map(other)
                .filter(|&other| other != rowid)
                .collect()
        };
        reconnect(
            &graph,
            level,
            &on_level(|link| link.0),
            &on_level(|link| link.1),
        )?;
    }
    Ok(())
}

/// Link each node of `from` to the best ones of `to`. Damaged vectors are left alone: removing a row has to work in a
/// damaged index too.
fn reconnect(graph: &Graph, level: i32, from: &[i64], to: &[i64]) -> Result<()> {
    let metadata = graph.metadata;
    let mut nodes = storage::fetch_nodes(graph.db, graph.tables, to, None)?;
    nodes.retain(|node| stored_vector(node, metadata).is_ok());
    let limit = max_connections(metadata, level);
    for source in storage::fetch_nodes(graph.db, graph.tables, from, None)? {
        let Ok(source_vector) = stored_vector(&source, metadata) else {
            continue;
        };
        let mut links = Vec::with_capacity(nodes.len());
        for node in nodes.iter().filter(|node| node.rowid != source.rowid) {
            let vector = stored_vector(node, metadata)?;
            let metric = metadata.internal_distance_metric();
            links.push((
                node.rowid,
                distance::distance(&source_vector, &vector, metric)?,
            ));
        }
        links.sort_by(|a, b| a.1.total_cmp(&b.1));
        let dropped = links_to_drop(source.rowid, &links, &nodes, limit, metadata)?;
        let new: Vec<storage::Edge> = links
            .into_iter()
            .filter(|(rowid, _)| !dropped.contains(rowid))
            .map(|(rowid, distance)| (source.rowid, rowid, level, distance))
            .collect();
        storage::insert_edges_batch(graph.db, graph.tables, &new)?;
        prune_links_if_needed(graph, source.rowid, level, limit)?;
    }
    Ok(())
}

fn stored_vector<'a>(
    node: &'a storage::HnswNode,
    metadata: &HnswMetadata,
) -> Result<VectorRef<'a>> {
    VectorRef::from_blob(
        &node.vector,
        metadata.stored_element_type(),
        metadata.dimensions as usize,
    )
}

/// Drop links of a node that has more than `max_connections`.
///
/// Keeping only the closest ones would cut groups of close vectors off from the rest: all their links would stay inside
/// the group, and searches could no longer get in. See [`links_to_drop`] for the choice.
fn prune_links_if_needed(
    graph: &Graph,
    rowid: i64,
    level: i32,
    max_connections: usize,
) -> Result<()> {
    #[cfg(feature = "timing")]
    PRUNE_CALLS.fetch_add(1, Ordering::Relaxed);

    #[cfg(feature = "timing")]
    let t = Instant::now();
    let get_edges_with_dist_stmt = graph
        .stmt_cache
        .map(|c| c.get_edges_with_dist)
        .filter(|p| !p.is_null());
    let mut links = storage::fetch_neighbors_with_distances(
        graph.db,
        graph.tables,
        rowid,
        level,
        get_edges_with_dist_stmt,
    )?;
    if links.len() <= max_connections {
        #[cfg(feature = "timing")]
        PRUNE_EARLY_RETURNS.fetch_add(1, Ordering::Relaxed);
        return Ok(());
    }
    links.sort_by(|a, b| a.1.total_cmp(&b.1));
    let rowids: Vec<i64> = links.iter().map(|(rowid, _)| *rowid).collect();
    let nodes = storage::fetch_nodes(graph.db, graph.tables, &rowids, graph.stmt_cache)?;
    #[cfg(feature = "timing")]
    PRUNE_FETCH_TIME.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);

    let dropped = links_to_drop(rowid, &links, &nodes, max_connections, graph.metadata)?;
    #[cfg(feature = "timing")]
    {
        PRUNE_ACTUAL_PRUNES.fetch_add(1, Ordering::Relaxed);
        PRUNE_EDGES_DELETED.fetch_add(dropped.len() as u64, Ordering::Relaxed);
    }

    #[cfg(feature = "timing")]
    let t = Instant::now();
    storage::delete_edges_batch(graph.db, graph.tables, rowid, level, &dropped)?;
    #[cfg(feature = "timing")]
    PRUNE_DELETE_TIME.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
    Ok(())
}

/// The links that the node `rowid` with too many of them gives up. `links` has the closest one first.
///
/// A link stays if its vector is closer to the node than to every link that stays before it. One that is not can be
/// reached through that other link. This keeps links in all directions, and the closest one always. Links to nodes that
/// do not exist go too.
fn links_to_drop(
    rowid: i64,
    links: &[(i64, f32)],
    nodes: &[storage::HnswNode],
    max_connections: usize,
    metadata: &HnswMetadata,
) -> Result<Vec<i64>> {
    let vectors: HashMap<i64, VectorRef> = nodes
        .iter()
        .map(|node| Ok((node.rowid, stored_vector(node, metadata)?)))
        .collect::<Result<_>>()?;
    let mut kept: Vec<(i64, &VectorRef)> = Vec::with_capacity(max_connections);
    let mut dropped = Vec::with_capacity(links.len());
    for &(link, distance) in links {
        match vectors.get(&link) {
            Some(vector)
                if kept.len() < max_connections
                    && !is_covered(vector, (distance, rowid), &kept, metadata)? =>
            {
                kept.push((link, vector));
            }
            _ => dropped.push(link),
        }
    }
    Ok(dropped)
}

/// Whether one of `others` is closer to a vector than the node is, given as its distance and rowid.
///
/// The lower rowid wins a tie. Two nodes at the same distance would otherwise both leave the link to the other one.
fn is_covered(
    vector: &VectorRef,
    node: (f32, i64),
    others: &[(i64, &VectorRef)],
    metadata: &HnswMetadata,
) -> Result<bool> {
    let metric = metadata.internal_distance_metric();
    for (rowid, other) in others {
        if (distance::distance(vector, *other, metric)?, *rowid) < node {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Insert a vector into the HNSW index
///
/// # Arguments
/// * `db` - Database connection
/// * `metadata` - HNSW index metadata (will be updated)
/// * `tables` - Tables of the index
/// * `rowid` - Rowid for the new vector
/// * `vector` - Vector data as bytes. Nothing is inserted when a value is NaN or infinite: it has no distance to others.
///
/// # Algorithm
/// 1. Generate random level for new node
/// 2. Insert node into _hnsw_nodes shadow table
/// 3. If first node, set as entry point
/// 4. Otherwise, find nearest neighbors at each level
/// 5. Create bidirectional edges
/// 6. Prune edges to maintain M connections
/// 7. Update entry point if new node has higher level
pub fn insert_hnsw(
    db: &Connection,
    metadata: &mut HnswMetadata,
    tables: &IndexTables,
    rowid: i64,
    vector: &[u8],
    stmt_cache: Option<&HnswStmtCache>,
) -> Result<()> {
    if !belongs_in_index(metadata, vector) {
        return Ok(());
    }
    let vector = index_vector(metadata, vector)?;
    insert_index_vector(db, metadata, tables, rowid, &vector, stmt_cache)
}

/// Whether a vector has a distance to others. One with a NaN or infinite value has none: in the graph it would be as far
/// from everything as from its neighbors, and searches would not get past it.
pub(crate) fn belongs_in_index(metadata: &HnswMetadata, vector: &[u8]) -> bool {
    let (values, _) = vector.as_chunks::<4>();
    metadata.element_type != VectorType::Float32
        || values
            .iter()
            .all(|&value| f32::from_ne_bytes(value).is_finite())
}

/// The form of a vector that the index stores and compares: normalized for the cosine distance, then quantized if the
/// index is.
pub(crate) fn index_vector(metadata: &HnswMetadata, vector: &[u8]) -> Result<Vector> {
    let mut vector =
        Vector::from_blob(vector, metadata.element_type, metadata.dimensions as usize)?;
    if metadata.element_type == VectorType::Float32 {
        // Allows L2 distances inside, which are cheaper
        if metadata.normalize_vectors {
            vector = vector.normalize()?;
        }
        if metadata.index_quantization == IndexQuantization::Int8 {
            vector = vector.quantize_int8_for_index()?;
        }
    }
    Ok(vector)
}

/// Insert what [`index_vector`] made.
pub(crate) fn insert_index_vector(
    db: &Connection,
    metadata: &mut HnswMetadata,
    tables: &IndexTables,
    rowid: i64,
    vector: &Vector,
    stmt_cache: Option<&HnswStmtCache>,
) -> Result<()> {
    // Refresh entry point from database (multi-connection safety)
    // This ensures we have the current entry point for HNSW traversal
    // SQLite's transaction locking ensures consistency within our operation
    #[cfg(feature = "timing")]
    let t = Instant::now();
    metadata.refresh_entry_point(db, tables)?;
    #[cfg(feature = "timing")]
    VALIDATE_TIME.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);

    // Generate level for new node
    let level = generate_level(metadata);

    // Insert node into shadow table (possibly quantized)
    let insert_node_stmt = stmt_cache.map(|c| c.insert_node);
    storage::insert_node(
        db,
        tables,
        rowid,
        level,
        vector.as_bytes(),
        insert_node_stmt,
    )?;

    // Handle first node case
    if metadata.is_empty() {
        metadata.entry_point_rowid = rowid;
        metadata.entry_point_level = level;
        metadata.num_nodes = 1;
        metadata.hnsw_version = metadata.hnsw_version.wrapping_add(1);

        // Use cached statement if available, otherwise fallback
        if let Some(cache) = stmt_cache {
            unsafe {
                metadata.save_dynamic_to_db_cached(cache.update_meta, true)?;
            }
        } else {
            metadata.save_dynamic_to_db(db, tables)?;
        }
        return Ok(());
    }

    // Find insertion points by searching from entry point down
    let mut current_nearest = metadata.entry_point_rowid;

    // Create search context for all search operations
    let ctx = search::SearchContext {
        db,
        metadata,
        tables,
        query_vec: vector,
        stmt_cache,
    };

    let graph = Graph {
        db,
        metadata,
        tables,
        stmt_cache,
    };

    // Traverse from top level down to insertion level + 1 (greedy search with ef=1)
    // This matches C implementation's hnsw_search_layer_query with ef=1
    for lv in (level + 1..=metadata.entry_point_level).rev() {
        #[cfg(feature = "timing")]
        let t = Instant::now();
        let results = search::search_layer(&ctx, current_nearest, 1, lv)?;
        #[cfg(feature = "timing")]
        SEARCH_LAYER_TIME.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        if let Some((nearest_rowid, _dist)) = results.first() {
            current_nearest = *nearest_rowid;
        }
    }

    // Insert at each level from insertion level down to 0
    for lv in (0..=level).rev() {
        // Find M nearest neighbors at this level
        #[cfg(feature = "timing")]
        let t = Instant::now();
        let neighbors = search::search_layer(
            &ctx,
            current_nearest,
            metadata.params.ef_construction as usize,
            lv,
        )?;
        #[cfg(feature = "timing")]
        SEARCH_LAYER_TIME.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);

        // Determine max connections for this level
        let max_connections = max_connections(metadata, lv);

        // Select M closest neighbors from search results (already sorted by distance)
        // No need to re-fetch vectors - distances are computed during search
        let selected: Vec<(i64, f32)> = neighbors.into_iter().take(max_connections).collect();

        // The distance is stored too, so that pruning does not compute it again
        #[cfg(feature = "timing")]
        let t = Instant::now();
        let mut edges_to_insert: Vec<(i64, i64, i32, f32)> = Vec::with_capacity(selected.len() * 2);
        for (neighbor_rowid, dist) in selected.iter() {
            // Edge: new_node -> neighbor (distance from new_node's perspective)
            edges_to_insert.push((rowid, *neighbor_rowid, lv, *dist));
            // Edge: neighbor -> new_node (distance is symmetric for L2/cosine)
            edges_to_insert.push((*neighbor_rowid, rowid, lv, *dist));
        }
        storage::insert_edges_batch(db, tables, &edges_to_insert)?;
        #[cfg(feature = "timing")]
        INSERT_EDGE_TIME.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);

        for (neighbor_rowid, _) in &selected {
            #[cfg(feature = "timing")]
            let t = Instant::now();
            prune_links_if_needed(&graph, *neighbor_rowid, lv, max_connections)?;
            #[cfg(feature = "timing")]
            PRUNE_TIME.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        }

        // Update current_nearest for next level
        if let Some((nearest, _)) = selected.first() {
            current_nearest = *nearest;
        }
    }

    // Update entry point if new node has higher level
    let entry_point_changed = level > metadata.entry_point_level;
    if entry_point_changed {
        metadata.entry_point_rowid = rowid;
        metadata.entry_point_level = level;
    }

    // Update metadata (always increment num_nodes and version)
    metadata.num_nodes = metadata.num_nodes.saturating_add(1);
    metadata.hnsw_version = metadata.hnsw_version.wrapping_add(1);

    // Use cached statement if available (FAST PATH - like C)
    #[cfg(feature = "timing")]
    let t = Instant::now();
    if let Some(cache) = stmt_cache {
        unsafe {
            metadata.save_dynamic_to_db_cached(cache.update_meta, entry_point_changed)?;
        }
    } else {
        // Fallback: slower path for tests without cache
        metadata.save_dynamic_to_db(db, tables)?;
    }
    #[cfg(feature = "timing")]
    METADATA_TIME.fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::DistanceMetric;
    use crate::shadow;

    fn test_index() -> IndexTables {
        IndexTables::new("main", "test_table", "embedding")
    }
    use crate::vector::VectorType;

    #[test]
    fn test_generate_level() {
        let metadata = HnswMetadata::new(128, VectorType::Float32, DistanceMetric::L2);

        // Generate multiple levels to test distribution
        let mut levels = Vec::new();
        for i in 0..100 {
            let mut meta = metadata.clone();
            meta.num_nodes = i; // Vary state for different random values
            let level = generate_level(&meta);
            levels.push(level);
        }

        // Most levels should be 0 (exponential decay)
        let level_0_count = levels.iter().filter(|&&l| l == 0).count();
        assert!(level_0_count > 50, "Most nodes should be at level 0");

        // All levels should be valid
        for level in levels {
            assert!((0..16).contains(&level));
        }
    }

    /// Higher than the rowids of its links
    const NODE: i64 = 100;

    /// Links of the node, at the origin, to nodes at the given places, closest first, and what `links_to_drop` drops of them.
    fn dropped_of(places: &[[f32; 2]], max_connections: usize) -> Vec<i64> {
        let metadata = HnswMetadata::new(2, VectorType::Float32, DistanceMetric::L2);
        let nodes: Vec<storage::HnswNode> = (1..)
            .zip(places)
            .map(|(rowid, place)| storage::HnswNode {
                rowid,
                level: 0,
                vector: place.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            })
            .collect();
        let links: Vec<(i64, f32)> = (1..)
            .zip(places)
            .map(|(rowid, [x, y])| (rowid, x.hypot(*y)))
            .collect();
        links_to_drop(NODE, &links, &nodes, max_connections, &metadata).unwrap()
    }

    #[test]
    fn test_prune_keeps_the_only_link_to_another_group() {
        // Three close together, one far away on the other side: the closest ones alone would cut that one off
        let places = [[1.0, 0.0], [1.1, 0.0], [1.2, 0.0], [-9.0, 0.0]];
        assert_eq!(dropped_of(&places, 3), [2, 3]);
    }

    #[test]
    fn test_prune_keeps_no_more_than_the_limit() {
        let places = [[1.0, 0.0], [0.0, 1.1], [-1.2, 0.0], [0.0, -1.3]];
        assert_eq!(dropped_of(&places, 3), [4]);
        assert!(dropped_of(&places, 4).is_empty());
    }

    #[test]
    fn test_prune_keeps_one_of_identical_vectors() {
        assert_eq!(dropped_of(&[[0.0, 0.0]; 3], 2), [2, 3]);
    }

    #[test]
    fn test_prune_ties_leave_one_link() {
        // Nodes 1 and 2 are as far from node 3, and from each other. One of them has to keep the link to node 3
        let metadata = HnswMetadata::new(2, VectorType::Float32, DistanceMetric::L2);
        let node = |rowid, place: [f32; 2]| storage::HnswNode {
            rowid,
            level: 0,
            vector: place.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        };
        let nodes = [
            node(1, [0.0, 0.0]),
            node(2, [0.0, 0.0]),
            node(3, [1.0, 0.0]),
        ];
        let dropped = |rowid, other| {
            links_to_drop(rowid, &[(other, 0.0), (3, 1.0)], &nodes, 2, &metadata).unwrap()
        };
        assert!(dropped(1, 2).is_empty());
        assert_eq!(dropped(2, 1), [3]);
    }

    #[test]
    fn test_prune_drops_links_to_missing_nodes() {
        let metadata = HnswMetadata::new(2, VectorType::Float32, DistanceMetric::L2);
        assert_eq!(
            links_to_drop(NODE, &[(7, 1.0)], &[], 3, &metadata).unwrap(),
            [7]
        );
    }

    #[test]
    fn test_insert_first_node() {
        let db = Connection::open_in_memory().unwrap();
        shadow::create_index_tables(&db, &test_index()).unwrap();

        let mut metadata = HnswMetadata::new(3, VectorType::Float32, DistanceMetric::L2);

        // Insert first vector
        let vector = vec![1u8, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]; // [1.0, 2.0, 3.0]
        insert_hnsw(&db, &mut metadata, &test_index(), 1, &vector, None).unwrap();

        // Verify metadata updated
        assert_eq!(metadata.entry_point_rowid, 1);
        assert_eq!(metadata.num_nodes, 1);
        assert!(metadata.entry_point_level >= 0);

        // Verify node was persisted
        let node = storage::fetch_node_data(&db, &test_index(), 1, None)
            .unwrap()
            .expect("Node should exist");

        assert_eq!(node.rowid, 1);
        assert_eq!(node.vector, vector);
    }

    #[test]
    fn test_insert_multiple_nodes() {
        let db = Connection::open_in_memory().unwrap();
        shadow::create_index_tables(&db, &test_index()).unwrap();

        let mut metadata = HnswMetadata::new(3, VectorType::Float32, DistanceMetric::L2);

        // Insert multiple vectors
        for i in 1..=5 {
            let vector = vec![
                i as u8,
                0,
                0,
                0,
                (i + 1) as u8,
                0,
                0,
                0,
                (i + 2) as u8,
                0,
                0,
                0,
            ];
            insert_hnsw(&db, &mut metadata, &test_index(), i, &vector, None).unwrap();
        }

        // Verify all nodes inserted
        assert_eq!(metadata.num_nodes, 5);

        let count = storage::count_nodes(&db, &test_index()).unwrap();
        assert_eq!(count, 5);

        // Verify entry point is set
        assert!(metadata.entry_point_rowid > 0);
    }

    #[test]
    fn test_insert_creates_edges() {
        let db = Connection::open_in_memory().unwrap();
        shadow::create_index_tables(&db, &test_index()).unwrap();

        let mut metadata = HnswMetadata::new(3, VectorType::Float32, DistanceMetric::L2);

        // Insert a few vectors
        for i in 1..=3 {
            let vector = vec![i as u8, 0, 0, 0, i as u8, 0, 0, 0, i as u8, 0, 0, 0];
            insert_hnsw(&db, &mut metadata, &test_index(), i, &vector, None).unwrap();
        }

        // Check that edges were created (at least for some nodes)
        let edges_count: i64 = db
            .query_row(
                "SELECT COUNT(*) FROM test_table_embedding_hnsw_edges",
                [],
                |row| row.get(0),
            )
            .unwrap();

        println!("Edges created: {}", edges_count);
        // After 3 inserts, should have some edges (bidirectional)
        assert!(edges_count > 0, "Should have created some edges");
    }
}
