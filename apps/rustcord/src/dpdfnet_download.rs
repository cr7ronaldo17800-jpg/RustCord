// RustCord addition (not from Serein); MIT OR Apache-2.0 like the rest of the crate.
//! On-demand downloader, SHA-256 verifier, pure-Rust archive extractor, and
//! preflight-validated dynamic loader for DPDFNet 48 kHz HR (`Ceva-IP/DPDFNet`)
//! and Microsoft ONNX Runtime (`v1.23.2`).
//!
//! Caches everything under `crate::paths::cache_dir()` (`dpdfnet/` and `onnxruntime/`).
//! No hardcoded AVX2 flags; `ort` loads `onnxruntime.dll` dynamically at runtime so
//! `rustcord.exe` stays free of `vcruntime140.dll` static imports.

use flate2::read::{DeflateDecoder, GzDecoder};
use sha2::{Digest, Sha256};
use std::ffi::{CStr, c_char, c_void};
use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use voice::DpdfModel;

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const ORT_ARCHIVE_URL: Option<(&str, u64, &str, &str, bool)> = Some((
    "https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/onnxruntime-win-x64-1.23.2.zip",
    78_127_794,
    "0b38df9af21834e41e73d602d90db5cb06dbd1ca618948b8f1d66d607ac9f3cd",
    "onnxruntime.dll",
    true,
));

#[cfg(all(target_os = "windows", target_arch = "aarch64"))]
const ORT_ARCHIVE_URL: Option<(&str, u64, &str, &str, bool)> = Some((
    "https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/onnxruntime-win-arm64-1.23.2.zip",
    78_932_411,
    "1cfe88b6435df3b5fb0e9f6bd7d6f5df1e887b6174de7f6e2a47bab956f3f168",
    "onnxruntime.dll",
    true,
));

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const ORT_ARCHIVE_URL: Option<(&str, u64, &str, &str, bool)> = Some((
    "https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/onnxruntime-linux-x64-1.23.2.tgz",
    8_309_231,
    "1fa4dcaef22f6f7d5cd81b28c2800414350c10116f5fdd46a2160082551c5f9b",
    "libonnxruntime.so",
    false,
));

#[cfg(not(any(
    all(target_os = "windows", target_arch = "x86_64"),
    all(target_os = "windows", target_arch = "aarch64"),
    all(target_os = "linux", target_arch = "x86_64"),
)))]
const ORT_ARCHIVE_URL: Option<(&str, u64, &str, &str, bool)> = None;

fn ort_soname() -> &'static str {
    if cfg!(target_os = "windows") {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    }
}

/// Register the preflight runtime loader and auto-downloader hooks with `crates/voice`.
pub fn register() {
    voice::set_dpdfnet_hooks(
        Arc::new(preflight_and_init_ort),
        Arc::new(provision_assets),
    );
    voice::set_silero_hook(Arc::new(provision_silero));
}

#[repr(C)]
struct OrtApiBase {
    get_api: extern "C" fn(u32) -> *const c_void,
    get_version_string: unsafe extern "C" fn() -> *const c_char,
}

static PINNED_LIBS: OnceLock<Mutex<Vec<libloading::Library>>> = OnceLock::new();

/// Mirror `ort`'s relative-path resolution so `preflight` checks the exact library `ort` opens.
fn resolve_like_ort(path: &Path) -> PathBuf {
    if path.is_absolute() {
        return path.to_path_buf();
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join(path);
            if candidate.exists() {
                return candidate;
            }
        }
    }
    path.to_path_buf()
}

/// Validate the ONNX Runtime shared library BEFORE calling `voice::init_ort_from`
/// (in `ort 2.0.0-rc.12`, a failed `init_from` deadlocks while constructing its error).
fn preflight_and_init_ort(path: &Path) -> Result<(), String> {
    let resolved = resolve_like_ort(path);
    // Keep any sibling DLLs (e.g. onnxruntime_providers_shared.dll) discoverable on Windows.
    let lib = unsafe { libloading::Library::new(&resolved) }
        .map_err(|e| format!("ONNX Runtime failed to load from {}: {e}", resolved.display()))?;
    let base_getter: libloading::Symbol<unsafe extern "C" fn() -> *const OrtApiBase> =
        unsafe { lib.get(b"OrtGetApiBase") }.map_err(|_| {
            format!(
                "{} is not a valid ONNX Runtime library (missing OrtGetApiBase)",
                resolved.display()
            )
        })?;
    let base = unsafe { base_getter() };
    if base.is_null() {
        return Err(format!("{}: OrtGetApiBase returned null", resolved.display()));
    }
    let version_ptr = unsafe { ((*base).get_version_string)() };
    if version_ptr.is_null() {
        return Err(format!("{}: GetVersionString returned null", resolved.display()));
    }
    let version = unsafe { CStr::from_ptr(version_ptr) }
        .to_string_lossy()
        .into_owned();
    let minor = version
        .split('.')
        .nth(1)
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);
    if minor < voice::ORT_MINOR_VERSION {
        return Err(format!(
            "ONNX Runtime at {} is version {version}; need >= 1.{}",
            resolved.display(),
            voice::ORT_MINOR_VERSION
        ));
    }
    PINNED_LIBS
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(lib);
    voice::init_ort_from(&resolved).map(|_| ())
}

fn sha256_file_hex(path: &Path) -> Result<String, String> {
    let mut file = std::fs::File::open(path)
        .map_err(|e| format!("could not open {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("could not read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_lower(&hasher.finalize()))
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn download_verified(
    url: &str,
    dest: &Path,
    expected_size: u64,
    expected_sha256: &str,
    stage: &str,
    progress: &dyn Fn(u8, &str),
) -> Result<(), String> {
    let parent = dest
        .parent()
        .ok_or_else(|| format!("invalid destination path {}", dest.display()))?;
    std::fs::create_dir_all(parent)
        .map_err(|e| format!("could not create {}: {e}", parent.display()))?;
    let tmp = dest.with_extension(format!("part.{}", std::process::id()));

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("could not start download runtime: {e}"))?;

    let download = rt.block_on(async {
        let client = reqwest::Client::builder()
            .user_agent(concat!("RustCord/", env!("CARGO_PKG_VERSION")))
            .timeout(std::time::Duration::from_secs(180))
            .build()
            .map_err(|e| format!("HTTP client error: {e}"))?;
        let mut resp = client
            .get(url)
            .send()
            .await
            .map_err(|e| format!("download failed for {stage}: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("download failed for {stage}: HTTP {}", resp.status()));
        }
        let total = resp.content_length().unwrap_or(expected_size).max(1);
        let mut file = std::fs::File::create(&tmp)
            .map_err(|e| format!("could not create temp file {}: {e}", tmp.display()))?;
        let mut hasher = Sha256::new();
        let mut received = 0u64;
        let mut last_pct = 255u8;
        progress(0, stage);
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| format!("download stream error for {stage}: {e}"))?
        {
            file.write_all(&chunk)
                .map_err(|e| format!("write error for {stage}: {e}"))?;
            hasher.update(&chunk);
            received = received.saturating_add(chunk.len() as u64);
            let pct = ((received.saturating_mul(100)) / total).min(100) as u8;
            if pct != last_pct {
                last_pct = pct;
                progress(pct, stage);
            }
        }
        file.flush()
            .map_err(|e| format!("flush error for {stage}: {e}"))?;
        Ok::<String, String>(hex_lower(&hasher.finalize()))
    });

    let got_sha = match download {
        Ok(h) => h,
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
    };
    if got_sha != expected_sha256 {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!(
            "SHA-256 verification failed for {stage}: expected {expected_sha256}, got {got_sha}"
        ));
    }
    if dest.exists() {
        let _ = std::fs::remove_file(dest);
    }
    std::fs::rename(&tmp, dest).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("could not finalize {}: {e}", dest.display())
    })?;
    Ok(())
}

/// Pure-Rust ZIP extractor driven by the Central Directory (supports Stored & Deflate
/// and handles data descriptors). Only extracts matching basenames inside `lib/`.
fn extract_zip_lib_files(archive: &[u8], out_dir: &Path, wanted: &[&str]) -> Result<Vec<PathBuf>, String> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("could not create {}: {e}", out_dir.display()))?;
    let eocd_sig = [0x50u8, 0x4b, 0x05, 0x06];
    let search_start = archive.len().saturating_sub(65_557);
    let eocd_pos = archive[search_start..]
        .windows(4)
        .rposition(|w| w == eocd_sig)
        .map(|off| search_start + off)
        .ok_or("ONNX Runtime ZIP archive missing end-of-central-directory record")?;
    if eocd_pos + 22 > archive.len() {
        return Err("ONNX Runtime ZIP archive truncated EOCD".into());
    }
    let total_entries = read_u16(archive, eocd_pos + 10)? as usize;
    let cd_size = read_u32(archive, eocd_pos + 12)? as usize;
    let cd_offset = read_u32(archive, eocd_pos + 16)? as usize;
    if cd_offset + cd_size > archive.len() {
        return Err("ONNX Runtime ZIP central directory out of bounds".into());
    }

    let mut pos = cd_offset;
    let mut extracted = Vec::new();
    for _ in 0..total_entries {
        if pos + 46 > archive.len() || &archive[pos..pos + 4] != b"PK\x01\x02" {
            return Err("invalid ZIP central directory entry".into());
        }
        let method = read_u16(archive, pos + 10)?;
        let comp_size = read_u32(archive, pos + 20)? as usize;
        let name_len = read_u16(archive, pos + 28)? as usize;
        let extra_len = read_u16(archive, pos + 30)? as usize;
        let comment_len = read_u16(archive, pos + 32)? as usize;
        let local_offset = read_u32(archive, pos + 42)? as usize;
        let name_end = pos + 46 + name_len;
        if name_end > archive.len() {
            return Err("ZIP entry name out of bounds".into());
        }
        let entry_name = String::from_utf8_lossy(&archive[pos + 46..name_end]);
        pos = name_end + extra_len + comment_len;

        let base = entry_name.rsplit('/').next().unwrap_or("");
        if !entry_name.contains("/lib/") || !wanted.iter().any(|w| w.eq_ignore_ascii_case(base)) {
            continue;
        }
        if local_offset + 30 > archive.len() || &archive[local_offset..local_offset + 4] != b"PK\x03\x04" {
            return Err(format!("invalid ZIP local header for {entry_name}"));
        }
        let lh_name_len = read_u16(archive, local_offset + 26)? as usize;
        let lh_extra_len = read_u16(archive, local_offset + 28)? as usize;
        let data_start = local_offset + 30 + lh_name_len + lh_extra_len;
        let data_end = data_start
            .checked_add(comp_size)
            .filter(|&e| e <= archive.len())
            .ok_or_else(|| format!("ZIP entry {entry_name} data out of bounds"))?;
        let comp = &archive[data_start..data_end];
        let dest = out_dir.join(base);
        let mut out_file = std::fs::File::create(&dest)
            .map_err(|e| format!("could not write {}: {e}", dest.display()))?;
        match method {
            0 => out_file
                .write_all(comp)
                .map_err(|e| format!("could not write {base}: {e}"))?,
            8 => {
                let mut dec = DeflateDecoder::new(Cursor::new(comp));
                std::io::copy(&mut dec, &mut out_file)
                    .map_err(|e| format!("could not deflate {base}: {e}"))?;
            }
            other => return Err(format!("unsupported ZIP compression method {other} for {base}")),
        }
        extracted.push(dest);
    }
    Ok(extracted)
}

/// Minimal pure-Rust `.tar.gz` extractor for Linux x64 ONNX Runtime releases.
fn extract_tgz_lib_file(archive: &[u8], out_dir: &Path, wanted_prefix: &str) -> Result<Option<PathBuf>, String> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("could not create {}: {e}", out_dir.display()))?;
    let mut gz = GzDecoder::new(Cursor::new(archive));
    let mut header = [0u8; 512];
    let mut best: Option<(usize, PathBuf)> = None;
    loop {
        if gz.read_exact(&mut header).is_err() {
            break;
        }
        if header.iter().all(|&b| b == 0) {
            break;
        }
        let name_end = header[..100].iter().position(|&b| b == 0).unwrap_or(100);
        let name = String::from_utf8_lossy(&header[..name_end]).to_string();
        let size_end = header[124..136].iter().position(|&b| b == 0 || b == b' ').unwrap_or(12);
        let size_str = std::str::from_utf8(&header[124..124 + size_end]).unwrap_or("0").trim();
        let size = usize::from_str_radix(size_str, 8).unwrap_or(0);
        let typeflag = header[156];
        let padded = size.div_ceil(512) * 512;
        let base = name.rsplit('/').next().unwrap_or("");
        if (typeflag == 0 || typeflag == b'0') && name.contains("/lib/") && base.starts_with(wanted_prefix) && size > 0 {
            let dest = out_dir.join(base);
            let mut out = std::fs::File::create(&dest)
                .map_err(|e| format!("could not write {}: {e}", dest.display()))?;
            let mut take = (&mut gz).take(size as u64);
            std::io::copy(&mut take, &mut out)
                .map_err(|e| format!("could not extract {base}: {e}"))?;
            let rem = padded - size;
            if rem > 0 {
                std::io::copy(&mut (&mut gz).take(rem as u64), &mut std::io::sink())
                    .map_err(|e| format!("tar skip error: {e}"))?;
            }
            if best.as_ref().is_none_or(|(prev, _)| size > *prev) {
                best = Some((size, dest));
            }
        } else if padded > 0 {
            std::io::copy(&mut (&mut gz).take(padded as u64), &mut std::io::sink())
                .map_err(|e| format!("tar skip error: {e}"))?;
        }
    }
    if let Some((_, ref p)) = best {
        let link_dest = out_dir.join(wanted_prefix);
        if p != &link_dest {
            let _ = std::fs::copy(p, &link_dest);
            return Ok(Some(link_dest));
        }
    }
    Ok(best.map(|(_, p)| p))
}

fn read_u16(data: &[u8], off: usize) -> Result<u16, String> {
    let slice: [u8; 2] = data
        .get(off..off + 2)
        .ok_or("unexpected EOF reading ZIP u16")?
        .try_into()
        .unwrap();
    Ok(u16::from_le_bytes(slice))
}

fn read_u32(data: &[u8], off: usize) -> Result<u32, String> {
    let slice: [u8; 4] = data
        .get(off..off + 4)
        .ok_or("unexpected EOF reading ZIP u32")?
        .try_into()
        .unwrap();
    Ok(u32::from_le_bytes(slice))
}

fn ensure_onnx_runtime(cache_root: &Path, progress: &dyn Fn(u8, &str)) -> Result<PathBuf, String> {
    if let Ok(env_path) = std::env::var("ORT_DYLIB_PATH") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return Ok(p);
            }
        }
    }
    let soname = ort_soname();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let beside = dir.join(soname);
            if beside.is_file() {
                return Ok(beside);
            }
        }
    }
    let rt_dir = cache_root.join("onnxruntime");
    let cached = rt_dir.join(soname);
    if cached.is_file() {
        return Ok(cached);
    }

    let Some((url, size, sha256, lib_name, is_zip)) = ORT_ARCHIVE_URL else {
        return Err(format!(
            "No automatic ONNX Runtime download for this platform; install {soname} and set ORT_DYLIB_PATH"
        ));
    };

    let archive_path = rt_dir.join(if is_zip { "onnxruntime.zip" } else { "onnxruntime.tgz" });
    download_verified(url, &archive_path, size, sha256, "ONNX Runtime", progress)?;
    progress(100, "Extracting ONNX Runtime");
    let bytes = std::fs::read(&archive_path)
        .map_err(|e| format!("could not read downloaded archive: {e}"))?;
    let _ = std::fs::remove_file(&archive_path);
    if is_zip {
        let files = extract_zip_lib_files(
            &bytes,
            &rt_dir,
            &[lib_name, "onnxruntime_providers_shared.dll"],
        )?;
        files
            .into_iter()
            .find(|p| p.file_name().is_some_and(|n| n.eq_ignore_ascii_case(lib_name)))
            .ok_or_else(|| format!("ONNX Runtime ZIP did not contain lib/{lib_name}"))
    } else {
        extract_tgz_lib_file(&bytes, &rt_dir, lib_name)?
            .ok_or_else(|| format!("ONNX Runtime archive did not contain lib/{lib_name}"))
    }
}

fn ensure_model(cache_root: &Path, model: DpdfModel, progress: &dyn Fn(u8, &str)) -> Result<PathBuf, String> {
    let dir = cache_root.join("dpdfnet");
    let path = dir.join(model.filename());
    if path.is_file() {
        if sha256_file_hex(&path).is_ok_and(|h| h == model.expected_sha256()) {
            return Ok(path);
        }
        log::warn!("dpdfnet: cached {} failed SHA-256 check; re-downloading", path.display());
        let _ = std::fs::remove_file(&path);
    }
    download_verified(
        model.download_url(),
        &path,
        model.expected_size(),
        model.expected_sha256(),
        model.display_name(),
        progress,
    )?;
    Ok(path)
}

fn provision_assets(model: DpdfModel, progress: &dyn Fn(u8, &str)) -> Result<(PathBuf, PathBuf), String> {
    let cache_root = crate::paths::cache_dir()
        .ok_or("RustCord cache directory is unavailable on this platform")?;
    let runtime = ensure_onnx_runtime(&cache_root, progress)?;
    let onnx = ensure_model(&cache_root, model, progress)?;
    Ok((runtime, onnx))
}

fn provision_silero(progress: &dyn Fn(u8, &str)) -> Result<(PathBuf, PathBuf), String> {
    let cache_root = crate::paths::cache_dir()
        .ok_or("RustCord cache directory is unavailable on this platform")?;
    let runtime = ensure_onnx_runtime(&cache_root, progress)?;
    let dir = cache_root.join("silero");
    let path = dir.join(voice::SILERO_FILENAME);
    if path.is_file() {
        if sha256_file_hex(&path).is_ok_and(|h| h == voice::SILERO_SHA256) {
            return Ok((runtime, path));
        }
        log::warn!("silero vad: cached {} failed SHA-256 check; re-downloading", path.display());
        let _ = std::fs::remove_file(&path);
    }
    download_verified(
        voice::SILERO_URL,
        &path,
        voice::SILERO_SIZE,
        voice::SILERO_SHA256,
        "Silero VAD v5",
        progress,
    )?;
    Ok((runtime, path))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for (name, data) in entries {
            let offset = out.len() as u32;
            let name_b = name.as_bytes();
            out.extend_from_slice(b"PK\x03\x04");
            out.extend_from_slice(&20u16.to_le_bytes()); // version needed
            out.extend_from_slice(&0u16.to_le_bytes());  // flags
            out.extend_from_slice(&0u16.to_le_bytes());  // stored
            out.extend_from_slice(&0u32.to_le_bytes());  // mod time/date
            out.extend_from_slice(&0u32.to_le_bytes());  // crc (unused, outer zip SHA-256 verified)
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(name_b);
            out.extend_from_slice(data);

            cd.extend_from_slice(b"PK\x01\x02");
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(data.len() as u32).to_le_bytes());
            cd.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes()); // extra
            cd.extend_from_slice(&0u16.to_le_bytes()); // comment
            cd.extend_from_slice(&0u16.to_le_bytes()); // disk
            cd.extend_from_slice(&0u16.to_le_bytes()); // iattr
            cd.extend_from_slice(&0u32.to_le_bytes()); // eattr
            cd.extend_from_slice(&offset.to_le_bytes());
            cd.extend_from_slice(name_b);
        }
        let cd_offset = out.len() as u32;
        let cd_size = cd.len() as u32;
        out.extend_from_slice(&cd);
        out.extend_from_slice(b"PK\x05\x06");
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn zip_extractor_pulls_only_requested_lib_entries() {
        let zip = build_stored_zip(&[
            ("onnxruntime-win-x64-1.23.2/README.md", b"ignore"),
            ("onnxruntime-win-x64-1.23.2/lib/onnxruntime.dll", b"MZ-fake-ort"),
            ("onnxruntime-win-x64-1.23.2/lib/other.dll", b"nope"),
        ]);
        let dir = std::env::temp_dir().join(format!("rustcord-ort-zip-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let got = extract_zip_lib_files(&zip, &dir, &["onnxruntime.dll"]).expect("extract");
        assert_eq!(got.len(), 1);
        assert_eq!(std::fs::read(&got[0]).unwrap(), b"MZ-fake-ort");
        assert!(!dir.join("other.dll").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
