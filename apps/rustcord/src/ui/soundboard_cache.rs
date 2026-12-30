//! In-memory + local disk LRU cache for Discord CDN soundboard audio files
//! (`https://cdn.discordapp.com/soundboard-sounds/{sound_id}`).
//!
//! Uses `crate::paths::cache_dir()` (never querying OS directories directly)
//! so unit tests never touch user files and operate solely on temporary folders.

use discord::model::Id;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// In-memory LRU bounds: 32 sounds or 16 MiB total.
const MEM_MAX_ITEMS: usize = 32;
const MEM_MAX_BYTES: usize = 16 << 20;

/// On-disk LRU bounds: 64 files or 32 MiB total.
const DISK_MAX_ITEMS: usize = 64;
const DISK_MAX_BYTES: usize = 32 << 20;

/// Two-tier LRU cache for downloaded soundboard audio clips.
pub struct SoundboardCache {
    mem: HashMap<Id, Arc<[u8]>>,
    mem_order: VecDeque<Id>,
    mem_bytes: usize,
    mem_max_items: usize,
    mem_max_bytes: usize,
    disk_dir: Option<PathBuf>,
    disk_max_items: usize,
    disk_max_bytes: usize,
}

impl Default for SoundboardCache {
    fn default() -> Self {
        Self::new(crate::paths::cache_dir().map(|d| d.join("soundboard")))
    }
}

impl SoundboardCache {
    pub fn new(disk_dir: Option<PathBuf>) -> Self {
        Self::with_limits(disk_dir, MEM_MAX_ITEMS, MEM_MAX_BYTES, DISK_MAX_ITEMS, DISK_MAX_BYTES)
    }

    pub fn with_limits(
        disk_dir: Option<PathBuf>,
        mem_max_items: usize,
        mem_max_bytes: usize,
        disk_max_items: usize,
        disk_max_bytes: usize,
    ) -> Self {
        Self {
            mem: HashMap::new(),
            mem_order: VecDeque::new(),
            mem_bytes: 0,
            mem_max_items,
            mem_max_bytes,
            disk_dir,
            disk_max_items,
            disk_max_bytes,
        }
    }

    fn disk_path(dir: &Path, id: Id) -> PathBuf {
        dir.join(format!("{}.bin", id.0))
    }

    fn touch_mem(&mut self, id: Id) {
        self.mem_order.retain(|existing| *existing != id);
        self.mem_order.push_back(id);
    }

    fn evict_mem(&mut self) {
        while self.mem.len() > self.mem_max_items || self.mem_bytes > self.mem_max_bytes {
            let Some(oldest) = self.mem_order.pop_front() else {
                break;
            };
            if let Some(removed) = self.mem.remove(&oldest) {
                self.mem_bytes = self.mem_bytes.saturating_sub(removed.len());
            }
        }
    }

    fn insert_mem(&mut self, id: Id, bytes: Arc<[u8]>) {
        if let Some(old) = self.mem.remove(&id) {
            self.mem_bytes = self.mem_bytes.saturating_sub(old.len());
        }
        self.mem_bytes += bytes.len();
        self.mem.insert(id, bytes);
        self.touch_mem(id);
        self.evict_mem();
    }

    /// Look up `id` in the in-memory LRU cache, falling back to the local disk LRU.
    pub fn get(&mut self, id: Id) -> Option<Arc<[u8]>> {
        if let Some(hit) = self.mem.get(&id).cloned() {
            self.touch_mem(id);
            return Some(hit);
        }
        let dir = self.disk_dir.as_ref()?;
        let path = Self::disk_path(dir, id);
        let data = std::fs::read(&path).ok()?;
        if data.is_empty() {
            return None;
        }
        let arc: Arc<[u8]> = Arc::from(data);
        // Update access order on disk by refreshing modified timestamp.
        let _ = touch_file(&path);
        self.insert_mem(id, arc.clone());
        Some(arc)
    }

    /// Store `bytes` in both memory LRU and local disk LRU (evicting oldest entries).
    pub fn put(&mut self, id: Id, bytes: Arc<[u8]>) {
        if bytes.is_empty() {
            return;
        }
        self.insert_mem(id, bytes.clone());
        let Some(dir) = self.disk_dir.clone() else {
            return;
        };
        if std::fs::create_dir_all(&dir).is_err() {
            return;
        }
        let path = Self::disk_path(&dir, id);
        let temp = dir.join(format!("{}.bin.tmp.{}", id.0, std::process::id()));
        if std::fs::write(&temp, &bytes[..]).is_ok() {
            let _ = std::fs::rename(&temp, &path);
        } else {
            let _ = std::fs::remove_file(&temp);
        }
        prune_disk(&dir, self.disk_max_items, self.disk_max_bytes);
    }

    #[cfg(test)]
    pub fn mem_len(&self) -> usize {
        self.mem.len()
    }
}

/// Best-effort mtime refresh so recently read disk entries survive LRU pruning.
fn touch_file(path: &Path) -> std::io::Result<()> {
    let file = std::fs::OpenOptions::new().write(true).open(path)?;
    file.set_modified(std::time::SystemTime::now())
}

/// Evict oldest cached sound files on disk when count or total bytes exceed limits.
fn prune_disk(dir: &Path, max_items: usize, max_bytes: usize) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<(PathBuf, u64, std::time::SystemTime)> = entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("bin") {
                return None;
            }
            let meta = entry.metadata().ok()?;
            let modified = meta.modified().unwrap_or(std::time::SystemTime::UNIX_EPOCH);
            Some((path, meta.len(), modified))
        })
        .collect();
    let mut total: u64 = files.iter().map(|(_, len, _)| *len).sum();
    if files.len() <= max_items && total <= max_bytes as u64 {
        return;
    }
    files.sort_by_key(|(_, _, modified)| *modified);
    let mut count = files.len();
    for (path, len, _) in files {
        if count <= max_items && total <= max_bytes as u64 {
            break;
        }
        if std::fs::remove_file(path).is_ok() {
            count = count.saturating_sub(1);
            total = total.saturating_sub(len);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_and_disk_lru_hit_and_evict_oldest() {
        let dir = std::env::temp_dir().join(format!("rustcord-sb-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut cache = SoundboardCache::with_limits(Some(dir.clone()), 2, 1024, 2, 1024);

        cache.put(Id(1), Arc::from(&b"one"[..]));
        cache.put(Id(2), Arc::from(&b"two"[..]));
        assert_eq!(cache.mem_len(), 2);
        // Accessing Id(1) marks it most-recently used so Id(2) is evicted next.
        assert_eq!(cache.get(Id(1)).as_deref(), Some(&b"one"[..]));
        cache.put(Id(3), Arc::from(&b"three"[..]));
        assert_eq!(cache.mem_len(), 2);
        assert!(cache.mem.contains_key(&Id(1)));
        assert!(cache.mem.contains_key(&Id(3)));
        assert!(!cache.mem.contains_key(&Id(2)));

        // Reloading from disk hits persisted Id(3).
        let mut cold = SoundboardCache::with_limits(Some(dir.clone()), 2, 1024, 2, 1024);
        assert_eq!(cold.get(Id(3)).as_deref(), Some(&b"three"[..]));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_entries_are_ignored() {
        let mut cache = SoundboardCache::with_limits(None, 4, 1024, 4, 1024);
        cache.put(Id(9), Arc::from(&b""[..]));
        assert_eq!(cache.mem_len(), 0);
        assert!(cache.get(Id(9)).is_none());
    }
}
