//! Only the current unsaved Markdown text is recoverable. Neither chat state
//! nor the path of an opened document belongs in the recovery directory.
use super::files::{read_text, validate_text};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const UNAVAILABLE: &str = "Local recovery unavailable. Save a copy before closing.";
const CONFLICT: &str = "The recovery file changed. Save a copy before closing.";

pub(super) struct Store {
    path: PathBuf,
    _lock: File,
    latest: Mutex<Version>,
}

struct Version {
    revision: u64,
    text: Option<String>,
}

impl Store {
    pub(super) fn open(root: &Path) -> Result<(Self, Option<String>), &'static str> {
        let dir = root.join("report-recovery");
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder
            .recursive(true)
            .create(&dir)
            .map_err(|_| UNAVAILABLE)?;
        check_directory(&dir)?;

        // A second window must never overwrite the first window's recovery.
        // A process crash releases the OS lock, even if the lock file remains.
        let lock_path = dir.join("writer.lock");
        check_regular_file(&lock_path)?;
        let lock = private_file()
            .read(true)
            .create(true)
            .truncate(false)
            .open(lock_path)
            .map_err(|_| UNAVAILABLE)?;
        lock.try_lock().map_err(|err| match err {
            std::fs::TryLockError::WouldBlock => {
                "Another window owns recovery. Save a copy before closing."
            }
            std::fs::TryLockError::Error(_) => UNAVAILABLE,
        })?;

        let path = dir.join("draft.md");
        let text = read_current(&path)?;
        let latest = Mutex::new(Version {
            revision: 0,
            text: text.clone(),
        });
        Ok((
            Self {
                path,
                _lock: lock,
                latest,
            },
            text,
        ))
    }

    // A cancelled GPUI task can already be running on a blocking thread. Order
    // writes and deletions together, including final flushes and user clears.
    pub(super) fn update(&self, revision: u64, text: Option<String>) -> Result<(), &'static str> {
        let mut previous = self.latest.lock().map_err(|_| UNAVAILABLE)?;
        if revision < previous.revision {
            return Ok(());
        }
        previous.revision = revision;
        if let Some(text) = &text {
            validate_text(text)?;
        }
        check_directory(self.path.parent().ok_or(UNAVAILABLE)?)?;
        let current = read_current(&self.path)?;
        if current.is_none() && text.is_none() {
            // A user may have already removed the stale copy after a failed
            // cleanup. Reconcile ownership without deleting another file.
            previous.text = None;
            return Ok(());
        }
        if current != previous.text {
            return Err(CONFLICT);
        }
        if previous.text == text {
            return Ok(());
        }
        match &text {
            Some(markdown) => replace_atomic(&self.path, markdown).map_err(|_| UNAVAILABLE)?,
            None => fs::remove_file(&self.path).map_err(|_| UNAVAILABLE)?,
        }
        previous.text = text;
        Ok(())
    }
}

fn private_file() -> OpenOptions {
    let mut options = OpenOptions::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.write(true);
    options
}

fn is_link(metadata: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
        metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
    }
    #[cfg(not(windows))]
    metadata.is_symlink()
}

fn check_directory(path: &Path) -> Result<(), &'static str> {
    if fs::symlink_metadata(path).is_ok_and(|m| m.is_dir() && !is_link(&m)) {
        Ok(())
    } else {
        Err(UNAVAILABLE)
    }
}

fn check_regular_file(path: &Path) -> Result<bool, &'static str> {
    match fs::symlink_metadata(path) {
        Ok(m) if m.is_file() && !is_link(&m) => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        _ => Err(UNAVAILABLE),
    }
}

fn read_current(path: &Path) -> Result<Option<String>, &'static str> {
    if !check_regular_file(path)? {
        return Ok(None);
    }
    let file = File::open(path).map_err(|_| UNAVAILABLE)?;
    read_text(file)
        .map(Some)
        .map_err(|_| "Unreadable recovery file left intact. Save a copy before closing.")
}

fn replace_atomic(path: &Path, text: &str) -> io::Result<()> {
    let nonce = getrandom::u64().map_err(|_| io::Error::other("No temporary file name"))?;
    let staged = path.with_file_name(format!(".draft-{nonce:016x}.tmp"));
    let mut file = private_file().create_new(true).open(&staged)?;
    let result = file
        .write_all(text.as_bytes())
        .and_then(|()| file.sync_all());
    drop(file);
    let result = result.and_then(|()| fs::rename(&staged, path));
    if result.is_err() {
        let _ = fs::remove_file(staged);
    }
    result
}
