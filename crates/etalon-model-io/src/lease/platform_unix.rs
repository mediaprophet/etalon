// Copyright (c) 2026-2027 Timothy Charles Holborn — CC BY-NC-ND 4.0.

use sha2::{Digest, Sha256};
use std::{
    ffi::CString,
    fs::File,
    io,
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd},
        unix::ffi::OsStrExt,
    },
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

const MAX_UNIX_PATH_BYTES: usize = 32_768;
const HASH_CHUNK_BYTES: usize = 64 * 1024;

#[derive(Debug)]
pub enum LeaseError {
    UnsupportedPlatform,
    UnsupportedBacking,
    InvalidIdentity,
    InvalidLength,
    Budget,
    PathBudget,
    NotFile,
    Cancelled,
    ContentMismatch,
    InvalidBundle,
    Io(io::Error),
    #[cfg(test)]
    Injected,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeaseIdentity {
    pub content_sha256: [u8; 32],
    pub byte_len: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct LeaseLimits {
    pub max_source_bytes: u64,
    pub max_mapped_bytes: u64,
    pub max_total_bytes: u64,
}

impl LeaseLimits {
    pub(crate) fn admit(self, length: u64) -> Result<usize, LeaseError> {
        let size = usize::try_from(length).map_err(|_| LeaseError::InvalidLength)?;
        if size == 0 || size > isize::MAX as usize {
            return Err(LeaseError::InvalidLength);
        }
        let charged = length.checked_add(length).ok_or(LeaseError::Budget)?;
        if length > self.max_source_bytes
            || length > self.max_mapped_bytes
            || charged > self.max_total_bytes
        {
            return Err(LeaseError::Budget);
        }
        Ok(size)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnixBackingPolicy {
    LocalOrContainerVerified,
    VerifiedDigestReadOnlyMount,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnixFileStamp {
    pub dev: u64,
    pub ino: u64,
    pub byte_len: u64,
    pub mtime_sec: i64,
    pub mtime_nsec: i64,
}

#[derive(Debug)]
pub struct ModelLease {
    mapping: memmap2::Mmap,
    _file: File,
    identity: LeaseIdentity,
    stamp: UnixFileStamp,
}

impl ModelLease {
    pub fn open(
        path: &Path,
        expected: [u8; 32],
        limits: LeaseLimits,
        cancelled: &AtomicBool,
    ) -> Result<Self, LeaseError> {
        Self::open_with_policy(
            path,
            expected,
            limits,
            UnixBackingPolicy::LocalOrContainerVerified,
            cancelled,
        )
    }

    pub fn open_with_policy(
        path: &Path,
        expected: [u8; 32],
        limits: LeaseLimits,
        policy: UnixBackingPolicy,
        cancelled: &AtomicBool,
    ) -> Result<Self, LeaseError> {
        if expected == [0; 32] {
            return Err(LeaseError::InvalidIdentity);
        }
        if cancelled.load(Ordering::Acquire) {
            return Err(LeaseError::Cancelled);
        }
        let raw_path = path.as_os_str().as_bytes();
        if raw_path.is_empty() || raw_path.len() >= MAX_UNIX_PATH_BYTES || raw_path.contains(&0) {
            return Err(LeaseError::PathBudget);
        }
        let c_path = CString::new(raw_path).map_err(|_| LeaseError::PathBudget)?;
        let file = open_regular_readonly(&c_path)?;
        let stamp_before = fstat_regular(&file)?;
        validate_backing_fs(&file, policy)?;
        let len = limits.admit(stamp_before.byte_len)?;
        if cancelled.load(Ordering::Acquire) {
            return Err(LeaseError::Cancelled);
        }

        // SAFETY: `file` is a private O_RDONLY|O_CLOEXEC regular-file descriptor whose
        // `(dev, ino, size, mtime)` stamp is verified before mapping, after mapping,
        // and after full-file SHA-256 verification.
        let mapping =
            unsafe { memmap2::MmapOptions::new().len(len).map(&file) }.map_err(LeaseError::Io)?;
        advise_willneed(&file, &mapping);

        if fstat_regular(&file)? != stamp_before {
            return Err(LeaseError::ContentMismatch);
        }

        let mut hasher = Sha256::new();
        for chunk in mapping.chunks(HASH_CHUNK_BYTES) {
            if cancelled.load(Ordering::Acquire) {
                return Err(LeaseError::Cancelled);
            }
            hasher.update(chunk);
        }
        if cancelled.load(Ordering::Acquire) {
            return Err(LeaseError::Cancelled);
        }
        if fstat_regular(&file)? != stamp_before {
            return Err(LeaseError::ContentMismatch);
        }
        let digest: [u8; 32] = hasher.finalize().into();
        if digest != expected {
            return Err(LeaseError::ContentMismatch);
        }
        Ok(Self {
            mapping,
            _file: file,
            identity: LeaseIdentity {
                content_sha256: digest,
                byte_len: stamp_before.byte_len,
            },
            stamp: stamp_before,
        })
    }

    pub fn identity(&self) -> LeaseIdentity {
        self.identity
    }

    pub fn stamp(&self) -> UnixFileStamp {
        self.stamp
    }

    pub fn verify_unchanged(&self) -> Result<(), LeaseError> {
        if fstat_regular(&self._file)? != self.stamp {
            return Err(LeaseError::ContentMismatch);
        }
        Ok(())
    }

    pub fn bytes(&self) -> &[u8] {
        &self.mapping
    }
}

fn open_regular_readonly(c_path: &CString) -> Result<File, LeaseError> {
    // O_NONBLOCK prevents blocking if caller points at a named FIFO; O_NOFOLLOW refuses symlinks.
    let flags = libc::O_RDONLY | libc::O_CLOEXEC | libc::O_NOFOLLOW | libc::O_NONBLOCK;
    // SAFETY: `c_path` is a valid NUL-terminated path buffer owned for the duration of `open`.
    let fd = unsafe { libc::open(c_path.as_ptr(), flags) };
    if fd < 0 {
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ELOOP) {
            return Err(LeaseError::NotFile);
        }
        return Err(LeaseError::Io(err));
    }
    // SAFETY: `fd` is a newly opened non-negative file descriptor owned exclusively here.
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };
    let file = File::from(owned);
    let _ = fstat_regular(&file)?;
    // Clear O_NONBLOCK now that `S_ISREG` has been confirmed.
    // SAFETY: `file` owns a valid open descriptor.
    unsafe {
        let current = libc::fcntl(file.as_raw_fd(), libc::F_GETFL);
        if current >= 0 {
            let _ = libc::fcntl(file.as_raw_fd(), libc::F_SETFL, current & !libc::O_NONBLOCK);
        }
    }
    Ok(file)
}

fn fstat_regular(file: &File) -> Result<UnixFileStamp, LeaseError> {
    let mut st = std::mem::MaybeUninit::<libc::stat>::zeroed();
    // SAFETY: `file.as_raw_fd()` is valid and `st` points to writable `libc::stat` storage.
    let rc = unsafe { libc::fstat(file.as_raw_fd(), st.as_mut_ptr()) };
    if rc != 0 {
        return Err(LeaseError::Io(io::Error::last_os_error()));
    }
    // SAFETY: `fstat` succeeded and initialized `st`.
    let st = unsafe { st.assume_init() };
    if (st.st_mode & libc::S_IFMT) != libc::S_IFREG {
        return Err(LeaseError::NotFile);
    }
    let byte_len = u64::try_from(st.st_size).map_err(|_| LeaseError::InvalidLength)?;
    Ok(UnixFileStamp {
        dev: st.st_dev as u64,
        ino: st.st_ino as u64,
        byte_len,
        mtime_sec: st.st_mtime as i64,
        mtime_nsec: st.st_mtime_nsec as i64,
    })
}

fn validate_backing_fs(file: &File, policy: UnixBackingPolicy) -> Result<(), LeaseError> {
    if policy == UnixBackingPolicy::VerifiedDigestReadOnlyMount {
        return Ok(());
    }
    #[cfg(target_os = "linux")]
    {
        let mut sfs = std::mem::MaybeUninit::<libc::statfs>::zeroed();
        // SAFETY: `file.as_raw_fd()` is valid and `sfs` is properly aligned `libc::statfs`.
        let rc = unsafe { libc::fstatfs(file.as_raw_fd(), sfs.as_mut_ptr()) };
        if rc != 0 {
            return Err(LeaseError::UnsupportedBacking);
        }
        // SAFETY: `fstatfs` returned 0, initializing `sfs`.
        let fs_type = unsafe { sfs.assume_init() }.f_type as u64;
        if is_untrusted_remote_linux_fs(fs_type) {
            return Err(LeaseError::UnsupportedBacking);
        }
    }
    #[cfg(target_os = "macos")]
    {
        let mut sfs = std::mem::MaybeUninit::<libc::statfs>::zeroed();
        let rc = unsafe { libc::fstatfs(file.as_raw_fd(), sfs.as_mut_ptr()) };
        if rc != 0 {
            return Err(LeaseError::UnsupportedBacking);
        }
        let flags = unsafe { sfs.assume_init() }.f_flags;
        if (flags & (libc::MNT_LOCAL as u32)) == 0 {
            return Err(LeaseError::UnsupportedBacking);
        }
    }
    let _ = file;
    Ok(())
}

#[cfg(target_os = "linux")]
const fn is_untrusted_remote_linux_fs(fs_type: u64) -> bool {
    matches!(
        fs_type,
        0x6969 | 0x517B | 0xFE53_4D42 | 0xFF53_4D42 | 0x7375_7245 | 0x5346_414F
    )
}

fn advise_willneed(file: &File, mapping: &memmap2::Mmap) {
    #[cfg(target_os = "linux")]
    // SAFETY: Advisory hint on a live file descriptor; failure is non-fatal.
    unsafe {
        let _ = libc::posix_fadvise(
            file.as_raw_fd(),
            0,
            mapping.len() as libc::off_t,
            libc::POSIX_FADV_WILLNEED,
        );
    }
    let _ = (file, mapping);
}

#[cfg(test)]
#[path = "allocation_counter.rs"]
mod allocation_counter;

#[cfg(test)]
mod tests {
    use super::{allocation_counter, *};
    use crate::lease::{bundle_digest, BundleLimits, ModelPart, ModelPartRole};
    use std::{fs, sync::Arc};

    fn digest(bytes: &[u8]) -> [u8; 32] {
        Sha256::digest(bytes).into()
    }

    fn limits(n: u64) -> LeaseLimits {
        LeaseLimits {
            max_source_bytes: n,
            max_mapped_bytes: n,
            max_total_bytes: n.checked_mul(2).unwrap(),
        }
    }

    #[test]
    fn unix_multichunk_mmap_identity_budgets_and_zero_alloc_hot_borrow() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("weights.bin");
        let payload: Vec<u8> = (0..131_079).map(|i| ((i * 73) % 251) as u8).collect();
        fs::write(&path, &payload).unwrap();
        let expected = digest(&payload);
        let cancel = AtomicBool::new(false);

        let lease = Arc::new(
            ModelLease::open(&path, expected, limits(payload.len() as u64), &cancel).unwrap(),
        );
        assert_eq!(lease.bytes(), payload.as_slice());
        assert_eq!(lease.identity().byte_len, payload.len() as u64);
        assert_eq!(lease.identity().content_sha256, expected);
        assert!(lease.verify_unchanged().is_ok());

        allocation_counter::assert_zero_alloc("unix_lease_hot_borrow", || {
            let cloned = Arc::clone(&lease);
            assert_eq!(cloned.bytes().len(), payload.len());
            let parts = [ModelPart {
                role: ModelPartRole::BaseModel,
                format_version: 1,
                ordinal: 0,
                lease: &cloned,
            }];
            assert!(bundle_digest(
                &parts,
                BundleLimits {
                    max_parts: 1,
                    max_source_bytes: payload.len() as u64,
                },
            )
            .is_ok());
        });

        // Unlinking and replacing pathname leaves retained inode mapping untouched.
        fs::remove_file(&path).unwrap();
        fs::write(&path, b"different file at old pathname").unwrap();
        assert_eq!(lease.bytes(), payload.as_slice());
        assert!(lease.verify_unchanged().is_ok());
    }

    #[test]
    fn unix_rejects_fifo_symlink_dir_empty_bad_hash_budgets_and_mutation() {
        let dir = tempfile::tempdir().unwrap();
        let cancel = AtomicBool::new(false);

        // Directory refused.
        assert!(matches!(
            ModelLease::open(dir.path(), [1; 32], limits(4096), &cancel),
            Err(LeaseError::NotFile | LeaseError::Io(_))
        ));

        // Empty file refused.
        let empty_path = dir.path().join("empty.bin");
        fs::write(&empty_path, b"").unwrap();
        assert!(matches!(
            ModelLease::open(&empty_path, digest(b""), limits(4096), &cancel),
            Err(LeaseError::InvalidLength)
        ));

        // Named FIFO refused without blocking (O_NONBLOCK + S_IFREG gate).
        let fifo_path = dir.path().join("pipe.fifo");
        let c_fifo = CString::new(fifo_path.as_os_str().as_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) }, 0);
        assert!(matches!(
            ModelLease::open(&fifo_path, [2; 32], limits(4096), &cancel),
            Err(LeaseError::NotFile)
        ));

        // Symlink refused by O_NOFOLLOW.
        let real_path = dir.path().join("real.bin");
        fs::write(&real_path, [9u8; 4096]).unwrap();
        let link_path = dir.path().join("link.bin");
        std::os::unix::fs::symlink(&real_path, &link_path).unwrap();
        assert!(matches!(
            ModelLease::open(&link_path, digest(&[9u8; 4096]), limits(4096), &cancel),
            Err(LeaseError::NotFile)
        ));

        // Zero digest, wrong digest, cancellation, and budget enforcement.
        assert!(matches!(
            ModelLease::open(&real_path, [0; 32], limits(4096), &cancel),
            Err(LeaseError::InvalidIdentity)
        ));
        assert!(matches!(
            ModelLease::open(&real_path, [3; 32], limits(4096), &cancel),
            Err(LeaseError::ContentMismatch)
        ));
        assert!(matches!(
            ModelLease::open(&real_path, digest(&[9u8; 4096]), limits(4095), &cancel),
            Err(LeaseError::Budget)
        ));
        assert!(matches!(
            ModelLease::open(
                &real_path,
                digest(&[9u8; 4096]),
                limits(4096),
                &AtomicBool::new(true)
            ),
            Err(LeaseError::Cancelled)
        ));

        // Direct in-place truncation/mutation of underlying inode trips verify_unchanged().
        let lease =
            ModelLease::open(&real_path, digest(&[9u8; 4096]), limits(4096), &cancel).unwrap();
        fs::write(&real_path, [5u8; 128]).unwrap();
        assert!(matches!(
            lease.verify_unchanged(),
            Err(LeaseError::ContentMismatch)
        ));
    }
}
