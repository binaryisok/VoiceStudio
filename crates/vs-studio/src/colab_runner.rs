//! `Runner` on a real Colab VM through the engine's session manager.
//!
//! Colab's file API sends a whole file as one base64 JSON body, which cannot
//! carry a model of a gigabyte or more. Files above `PART_BYTES` therefore
//! travel in numbered parts that a small Python helper splits or joins on the
//! VM, so memory stays bounded on both sides.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use vs_engine::config::RuntimeRequest;
use vs_engine::session::{Emit, SessionManager};
use vs_engine::{Error, Result};

use crate::runner::{ExecOutcome, LineSink, Provisioned, Runner};

/// Largest file sent or received in one piece.
pub const PART_BYTES: u64 = 48 * 1024 * 1024;

/// Colab VMs live at most 12 hours.
const EXEC_TIMEOUT: Duration = Duration::from_secs(12 * 3600);
const HELPER_TIMEOUT: Duration = Duration::from_secs(30 * 60);

#[derive(Clone)]
pub struct ColabRunner {
    sessions: SessionManager,
    /// Session -> endpoint of VMs whose release Colab did not confirm. The
    /// session manager forgets a session before it unassigns, so a retried
    /// `release` unassigns the remembered endpoint directly.
    unconfirmed: Arc<Mutex<HashMap<String, String>>>,
}

impl ColabRunner {
    pub fn new(sessions: SessionManager) -> Self {
        Self { sessions, unconfirmed: Arc::default() }
    }

    async fn download_to(&self, session: &str, remote: &str, local: &Path) -> Result<u64> {
        let size = self.remote_size(session, remote).await?;
        if size.is_none_or(|size| size <= PART_BYTES) {
            let bytes = self.sessions.download_file(session, remote).await?;
            tokio::fs::write(local, &bytes).await?;
            return Ok(bytes.len() as u64);
        }
        let lines = self.helper(session, &split_code(remote, PART_BYTES)).await?;
        let parts = lines
            .iter()
            .find_map(|line| line.strip_prefix(PARTS_MARKER))
            .and_then(|count| count.trim().parse::<usize>().ok())
            .ok_or_else(|| {
                Error::runtime(
                    None,
                    "The VM did not report how many parts the file was split into.",
                )
            })?;
        let mut out = tokio::fs::File::create(local).await?;
        let mut total = 0u64;
        for index in 0..parts {
            let part = part_name(remote, index);
            let bytes = self.sessions.download_file(session, &part).await?;
            out.write_all(&bytes).await?;
            total += bytes.len() as u64;
            if let Err(error) = self.sessions.delete_file(session, &part).await {
                tracing::debug!("Could not delete {part} on the VM: {error}");
            }
        }
        out.flush().await?;
        Ok(total)
    }

    async fn run_cell(
        &self,
        session: &str,
        code: &str,
        timeout: Duration,
        on_line: LineSink,
    ) -> Result<ExecOutcome> {
        let buffer = Arc::new(Mutex::new(Buffer::default()));
        let emit: Emit = {
            let buffer = buffer.clone();
            let on_line = on_line.clone();
            Arc::new(move |event: Value| match event.get("type").and_then(Value::as_str) {
                Some("stream") => {
                    let text = event.get("text").and_then(Value::as_str).unwrap_or_default();
                    let lines = {
                        let mut buffer = lock(&buffer);
                        buffer.pending.push_str(text);
                        drain_lines(&mut buffer.pending)
                    };
                    for line in lines {
                        on_line(line);
                    }
                }
                Some("error") => {
                    let field = |key: &str| {
                        event.get(key).and_then(Value::as_str).unwrap_or_default().to_owned()
                    };
                    lock(&buffer).error = Some(format!("{}: {}", field("ename"), field("evalue")));
                    for entry in
                        event.get("traceback").and_then(Value::as_array).into_iter().flatten()
                    {
                        for line in strip_ansi(entry.as_str().unwrap_or_default()).lines() {
                            on_line(line.to_owned());
                        }
                    }
                }
                _ => {}
            })
        };
        let reply = self.sessions.execute(session, code, timeout, false, &emit).await?;

        let (rest, error) = {
            let mut buffer = lock(&buffer);
            (std::mem::take(&mut buffer.pending), buffer.error.clone())
        };
        let rest = rest.trim();
        if !rest.is_empty() {
            on_line(rest.to_owned());
        }
        let ok = reply.get("status").and_then(Value::as_str) == Some("ok");
        Ok(ExecOutcome {
            ok,
            error: (!ok)
                .then(|| error.unwrap_or_else(|| "the script stopped with an error".into())),
        })
    }

    /// Run a helper cell and return its output lines; a failure is an error.
    async fn helper(&self, session: &str, code: &str) -> Result<Vec<String>> {
        let lines = Arc::new(Mutex::new(Vec::<String>::new()));
        let sink: LineSink = {
            let lines = lines.clone();
            Arc::new(move |line| lock(&lines).push(line))
        };
        let outcome = self.run_cell(session, code, HELPER_TIMEOUT, sink).await?;
        if !outcome.ok {
            let reason = outcome.error.unwrap_or_default();
            return Err(Error::runtime(
                None,
                format!("A file transfer step failed on the VM: {reason}"),
            ));
        }
        let lines = lock(&lines).clone();
        Ok(lines)
    }

    async fn remote_size(&self, session: &str, remote: &str) -> Result<Option<u64>> {
        let (dir, name) = remote.rsplit_once('/').unwrap_or(("", remote));
        let listing = self.sessions.list_files(session, dir).await?;
        listing
            .entries
            .iter()
            .find(|entry| entry.name == name)
            .map(|entry| entry.size)
            .ok_or_else(|| Error::not_found(format!("{remote} does not exist on the VM.")))
    }
}

#[async_trait]
impl Runner for ColabRunner {
    async fn provision(&self, session: &str, gpu: &str, high_mem: bool) -> Result<Provisioned> {
        let request = RuntimeRequest {
            name: session.to_owned(),
            gpu: Some(gpu.to_ascii_lowercase()),
            tpu: None,
            high_mem,
        };
        let view = self.sessions.create(request).await?;
        Ok(Provisioned { colab_url: view.colab_url })
    }

    async fn upload(&self, session: &str, local: &Path, remote: &str) -> Result<()> {
        let size = tokio::fs::metadata(local).await?.len();
        self.sessions.make_parents(session, remote).await;
        if size <= PART_BYTES {
            let bytes = tokio::fs::read(local).await?;
            self.sessions.upload_file(session, remote, &bytes).await?;
            return Ok(());
        }
        let mut file = tokio::fs::File::open(local).await?;
        let mut parts = 0usize;
        loop {
            let chunk = read_chunk(&mut file, PART_BYTES as usize).await?;
            if chunk.is_empty() {
                break;
            }
            self.sessions.upload_file(session, &part_name(remote, parts), &chunk).await?;
            parts += 1;
        }
        self.helper(session, &join_code(remote, parts)).await?;
        Ok(())
    }

    async fn exec(&self, session: &str, script: &str, on_line: LineSink) -> Result<ExecOutcome> {
        self.run_cell(session, script, EXEC_TIMEOUT, on_line).await
    }

    /// The file is written next to `local` and renamed into place once complete,
    /// so a failed or interrupted transfer never leaves a truncated file behind.
    async fn download(&self, session: &str, remote: &str, local: &Path) -> Result<u64> {
        if let Some(parent) = local.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let partial = partial_path(local);
        let result = self.download_to(session, remote, &partial).await;
        match result {
            Ok(size) => {
                tokio::fs::rename(&partial, local).await?;
                Ok(size)
            }
            Err(error) => {
                let _ = tokio::fs::remove_file(&partial).await;
                Err(error)
            }
        }
    }

    /// Safe to call again after a failure: the retry unassigns the VM that
    /// Colab did not confirm releasing.
    async fn release(&self, session: &str) -> Result<()> {
        let pending = lock(&self.unconfirmed).get(session).cloned();
        if let Some(endpoint) = pending {
            return match self.sessions.client().unassign(&endpoint).await {
                // 404: the VM is gone already.
                Err(error) if error.status() != Some(404) => Err(error),
                _ => {
                    lock(&self.unconfirmed).remove(session);
                    Ok(())
                }
            };
        }
        let endpoint = self.sessions.view(session).ok().map(|view| view.endpoint);
        match self.sessions.stop(session, true).await {
            Ok(outcome) if outcome.released => Ok(()),
            Ok(outcome) => {
                if let Some(endpoint) = endpoint.filter(|endpoint| !endpoint.is_empty()) {
                    lock(&self.unconfirmed).insert(session.to_owned(), endpoint);
                }
                Err(Error::runtime(
                    None,
                    outcome.warning.unwrap_or_else(|| "Colab did not confirm the release.".into()),
                ))
            }
            // Already gone.
            Err(Error::NotFound(_)) => Ok(()),
            Err(error) => Err(error),
        }
    }
}

// ----------------------------------------------------------------- helpers

#[derive(Default)]
struct Buffer {
    pending: String,
    error: Option<String>,
}

/// Where a download is written before it is complete: `model.zip.partial`.
fn partial_path(local: &Path) -> PathBuf {
    let mut name = local.file_name().unwrap_or_default().to_os_string();
    name.push(".partial");
    local.with_file_name(name)
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Remove and return every complete line (`\n` or `\r` ends one, so progress
/// bars that redraw with `\r` arrive as separate lines). Empty lines are dropped.
fn drain_lines(pending: &mut String) -> Vec<String> {
    let mut lines = Vec::new();
    while let Some(end) = pending.find(['\n', '\r']) {
        let line: String = pending.drain(..=end).collect();
        let line = line.trim_end_matches(['\n', '\r']);
        if !line.is_empty() {
            lines.push(line.to_owned());
        }
    }
    lines
}

/// Remove ANSI escape sequences (tracebacks arrive colored).
fn strip_ansi(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\u{1b}' {
            out.push(c);
            continue;
        }
        if chars.peek() == Some(&'[') {
            chars.next();
            for next in chars.by_ref() {
                if next.is_ascii_alphabetic() {
                    break;
                }
            }
        }
    }
    out
}

/// Read up to `max` bytes; fewer only at the end of the file.
async fn read_chunk(file: &mut tokio::fs::File, max: usize) -> Result<Vec<u8>> {
    let mut chunk = vec![0u8; max];
    let mut filled = 0;
    while filled < max {
        let read = file.read(&mut chunk[filled..]).await?;
        if read == 0 {
            break;
        }
        filled += read;
    }
    chunk.truncate(filled);
    Ok(chunk)
}

const PARTS_MARKER: &str = "@@PARTS ";

fn part_name(remote: &str, index: usize) -> String {
    format!("{remote}.part{index:04}")
}

/// A Python string literal (JSON strings are valid Python).
fn py_str(text: &str) -> String {
    serde_json::to_string(text).unwrap_or_else(|_| "\"\"".to_owned())
}

/// Python for the VM: cut `remote` into parts of `part_bytes` and print how many.
pub(crate) fn split_code(remote: &str, part_bytes: u64) -> String {
    format!(
        "_src = {src}\n\
         _n = 0\n\
         with open(_src, 'rb') as _f:\n\
         \x20   while True:\n\
         \x20       _b = _f.read({part_bytes})\n\
         \x20       if not _b:\n\
         \x20           break\n\
         \x20       with open('%s.part%04d' % (_src, _n), 'wb') as _o:\n\
         \x20           _o.write(_b)\n\
         \x20       _n += 1\n\
         print('{PARTS_MARKER}%d' % _n)\n",
        src = py_str(remote),
    )
}

/// Python for the VM: join `parts` uploaded parts into `remote` and delete them.
pub(crate) fn join_code(remote: &str, parts: usize) -> String {
    format!(
        "import os\n\
         _dst = {dst}\n\
         with open(_dst, 'wb') as _o:\n\
         \x20   for _i in range({parts}):\n\
         \x20       _p = '%s.part%04d' % (_dst, _i)\n\
         \x20       with open(_p, 'rb') as _f:\n\
         \x20           while True:\n\
         \x20               _b = _f.read(16 * 1024 * 1024)\n\
         \x20               if not _b:\n\
         \x20                   break\n\
         \x20               _o.write(_b)\n\
         \x20       os.remove(_p)\n\
         print('joined', os.path.getsize(_dst))\n",
        dst = py_str(remote),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_are_split_on_newlines_and_carriage_returns() {
        let mut pending = "one\ntwo\r\nbar 10%\rbar 20%\rpart".to_owned();
        assert_eq!(drain_lines(&mut pending), ["one", "two", "bar 10%", "bar 20%"]);
        assert_eq!(pending, "part");
        pending.push_str(" more\n");
        assert_eq!(drain_lines(&mut pending), ["part more"]);
        assert!(pending.is_empty());
    }

    #[test]
    fn ansi_codes_are_removed() {
        assert_eq!(strip_ansi("\u{1b}[0;31mError\u{1b}[0m: boom"), "Error: boom");
        assert_eq!(strip_ansi("plain"), "plain");
    }

    #[test]
    fn partial_downloads_sit_next_to_the_target() {
        assert_eq!(partial_path(Path::new("/a/b/m.zip")), Path::new("/a/b/m.zip.partial"));
    }

    #[test]
    fn part_names_sort_in_order() {
        assert_eq!(part_name("/content/m.zip", 3), "/content/m.zip.part0003");
    }

    #[test]
    fn helper_scripts_quote_the_path_as_data() {
        let path = "/content/it's \"odd\"\n.zip";
        for code in [split_code(path, 1024), join_code(path, 3)] {
            // A raw quote followed by a newline would end the literal early.
            assert!(!code.contains("odd\"\n"));
            assert!(code.contains(&py_str(path)));
        }
        assert!(split_code("/a", 99).contains("_f.read(99)"));
        assert!(split_code("/a", 99).contains("print('@@PARTS %d' % _n)"));
        assert!(join_code("/a", 3).contains("range(3)"));
    }
}
