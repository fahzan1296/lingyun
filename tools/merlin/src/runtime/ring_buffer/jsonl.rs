use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

pub(super) struct RotatingJsonlWriter {
    base_path: PathBuf,
    writer: BufWriter<File>,
    written_bytes: u64,
    max_bytes: u64,
    max_backups: usize,
}

impl RotatingJsonlWriter {
    pub(super) fn open(
        base_path: PathBuf,
        max_bytes: u64,
        max_backups: usize,
    ) -> std::io::Result<Self> {
        let existing = fs::metadata(&base_path).map(|m| m.len()).unwrap_or(0);
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&base_path)?;
        Ok(Self {
            base_path,
            writer: BufWriter::with_capacity(64 * 1024, file),
            written_bytes: existing,
            max_bytes: max_bytes.max(1024),
            max_backups,
        })
    }

    fn backup_path(&self, idx: usize) -> PathBuf {
        let mut os = self.base_path.as_os_str().to_os_string();
        os.push(format!(".{idx}"));
        PathBuf::from(os)
    }

    fn rotate(&mut self) -> std::io::Result<()> {
        let _ = self.writer.flush();
        if self.max_backups == 0 {
            let file = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&self.base_path)?;
            self.writer = BufWriter::with_capacity(64 * 1024, file);
            self.written_bytes = 0;
            return Ok(());
        }
        // Remove oldest backup and shift .k-1 -> .k
        let _ = fs::remove_file(self.backup_path(self.max_backups));
        for k in (1..self.max_backups).rev() {
            let src = self.backup_path(k);
            if src.exists() {
                let _ = fs::rename(&src, self.backup_path(k + 1));
            }
        }
        if self.base_path.exists() {
            let _ = fs::rename(&self.base_path, self.backup_path(1));
        }
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&self.base_path)?;
        self.writer = BufWriter::with_capacity(64 * 1024, file);
        self.written_bytes = 0;
        Ok(())
    }

    pub(super) fn write_batch(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        if self.written_bytes + bytes.len() as u64 > self.max_bytes && self.written_bytes > 0 {
            let _ = self.rotate();
        }
        if self.writer.write_all(bytes).is_ok() {
            self.written_bytes += bytes.len() as u64;
        }
    }

    pub(super) fn flush(&mut self) {
        let _ = self.writer.flush();
    }
}
