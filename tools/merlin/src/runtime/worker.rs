//! Micro-Branching Workers with `setpgid`, `PR_SET_CHILD_SUBREAPER`,
//! `waitpid(-1, WNOHANG)` Reaping, and Private `/dev/shm` Isolation (Section 6.1).
//!
//! Prevents grandchild zombie (`Z`) leaks during 24/7 operation when candidate
//! micro-branch workers exceed `T_worker` and are terminated via `kill(-pgid, SIGTERM/SIGKILL)`.

use std::fs;
use std::io;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(target_os = "linux")]
const PR_SET_CHILD_SUBREAPER: i32 = 36;
const SIGTERM: i32 = 15;
const SIGKILL: i32 = 9;
const WNOHANG: i32 = 1;

unsafe extern "C" {
    #[cfg(target_os = "linux")]
    fn prctl(option: i32, arg2: u64, arg3: u64, arg4: u64, arg5: u64) -> i32;
    fn setpgid(pid: i32, pgid: i32) -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
    fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
}

/// Enables `PR_SET_CHILD_SUBREAPER` on the current coordinator process (Linux).
///
/// Adopted orphaned grandchildren will be reparented to this coordinator so
/// `reap_zombies()` (`waitpid(-1, WNOHANG)`) can reap them cleanly.
pub fn enable_child_subreaper() -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) is a standard Linux syscall.
        let rc = unsafe { prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

/// Sweeps and reaps all terminated child / adopted grandchild processes via `waitpid(-1, WNOHANG)`.
/// Returns the number of reaped PIDs.
pub fn reap_zombies() -> usize {
    let mut reaped = 0usize;
    loop {
        let mut status: i32 = 0;
        // SAFETY: waitpid(-1, &mut status, WNOHANG) is non-blocking and safe on valid pointer.
        let pid = unsafe { waitpid(-1, &mut status, WNOHANG) };
        if pid > 0 {
            reaped += 1;
        } else {
            break;
        }
    }
    reaped
}

/// Counts zombie (`Z`) processes in `/proc` whose PPid matches the current process.
pub fn count_own_zombies_in_proc() -> usize {
    let my_pid = std::process::id();
    let mut zombies = 0usize;
    let Ok(entries) = fs::read_dir("/proc") else {
        return 0;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(s) = name.to_str() else { continue };
        if !s.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let status_path = entry.path().join("status");
        let Ok(content) = fs::read_to_string(status_path) else {
            continue;
        };
        let mut is_zombie = false;
        let mut ppid_matches = false;
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("State:")
                && rest.trim_start().starts_with('Z')
            {
                is_zombie = true;
            } else if let Some(rest) = line.strip_prefix("PPid:")
                && rest.trim().parse::<u32>().ok() == Some(my_pid)
            {
                ppid_matches = true;
            }
        }
        if is_zombie && ppid_matches {
            zombies += 1;
        }
    }
    zombies
}

/// Outcome of running an isolated Micro-Branch worker.
#[derive(Debug, Clone)]
pub struct WorkerRunResult {
    pub branch_id: String,
    pub workdir_cleaned: bool,
    pub timed_out: bool,
    pub exit_code: Option<i32>,
    pub reaped_grandchildren: usize,
    pub elapsed: Duration,
}

/// Coordinator for isolated Micro-Branching workers.
#[derive(Debug, Clone)]
pub struct MicroBranchCoordinator {
    run_id: String,
    shm_root: PathBuf,
}

impl MicroBranchCoordinator {
    pub fn new(run_id: impl Into<String>) -> io::Result<Self> {
        enable_child_subreaper()?;
        let shm_root = if Path::new("/dev/shm").is_dir() {
            PathBuf::from("/dev/shm")
        } else {
            std::env::temp_dir()
        };
        Ok(Self {
            run_id: run_id.into(),
            shm_root,
        })
    }

    /// Creates private workspace `/dev/shm/orch_<run>_<branch>/`.
    pub fn private_dir(&self, branch_id: &str) -> PathBuf {
        self.shm_root
            .join(format!("orch_{}_{}", self.run_id, branch_id))
    }

    /// Executes a worker command inside its own process group (`setpgid(0, 0)`) and private `/dev/shm`
    /// directory. On timeout `t_worker`, sends `kill(-pgid, SIGTERM)` then `SIGKILL`, reaps all
    /// adopted grandchildren, and removes the private workspace directory.
    pub fn run_isolated_worker(
        &self,
        branch_id: &str,
        program: &str,
        args: &[&str],
        t_worker: Duration,
        sigterm_grace: Duration,
    ) -> io::Result<WorkerRunResult> {
        let start = Instant::now();
        let workdir = self.private_dir(branch_id);
        fs::create_dir_all(&workdir)?;

        let mut cmd = Command::new(program);
        cmd.args(args)
            .current_dir(&workdir)
            .env("MERLIN_BRANCH_DIR", &workdir)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        // SAFETY: `setpgid(0, 0)` is async-signal-safe and isolates the worker & all its
        // descendants into a dedicated process group.
        unsafe {
            cmd.pre_exec(|| {
                if setpgid(0, 0) != 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }

        let mut child = cmd.spawn()?;
        let pgid = child.id() as i32;

        let mut timed_out = false;
        let mut exit_code = None;

        loop {
            if let Some(status) = child.try_wait()? {
                exit_code = status.code();
                break;
            }
            if start.elapsed() >= t_worker {
                timed_out = true;
                // Send SIGTERM to the entire process group (-pgid)
                // SAFETY: pgid > 0, so -pgid targets the worker's process group.
                unsafe {
                    kill(-pgid, SIGTERM);
                }
                let grace_start = Instant::now();
                let mut exited_gracefully = false;
                while grace_start.elapsed() < sigterm_grace {
                    if child.try_wait()?.is_some() {
                        exited_gracefully = true;
                        break;
                    }
                    thread::sleep(Duration::from_millis(5));
                }
                if !exited_gracefully {
                    // Escalate to SIGKILL for the entire process group
                    unsafe {
                        kill(-pgid, SIGKILL);
                    }
                    let _ = child.wait();
                }
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }

        // Sweep adopted grandchildren via waitpid(-1, WNOHANG) with brief settle passes
        let mut reaped_grandchildren = 0usize;
        for _ in 0..10 {
            let n = reap_zombies();
            reaped_grandchildren += n;
            if n == 0 && count_own_zombies_in_proc() == 0 {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        // Final sweep
        reaped_grandchildren += reap_zombies();

        // Clean up private /dev/shm workspace
        let _ = fs::remove_dir_all(&workdir);
        let workdir_cleaned = !workdir.exists();

        Ok(WorkerRunResult {
            branch_id: branch_id.to_string(),
            workdir_cleaned,
            timed_out,
            exit_code,
            reaped_grandchildren,
            elapsed: start.elapsed(),
        })
    }
}
