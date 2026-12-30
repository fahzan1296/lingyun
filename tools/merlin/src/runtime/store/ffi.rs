use crate::error::{MerlinError, MerlinResult};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr;

const RTLD_NOW: c_int = 2;
pub(super) const SQLITE_OK: c_int = 0;
pub(super) const SQLITE_BUSY: c_int = 5;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

type SqliteCallback =
    unsafe extern "C" fn(*mut c_void, c_int, *mut *mut c_char, *mut *mut c_char) -> c_int;
type Sqlite3OpenFn = unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int;
type Sqlite3CloseFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type Sqlite3ExecFn = unsafe extern "C" fn(
    *mut c_void,
    *const c_char,
    Option<SqliteCallback>,
    *mut c_void,
    *mut *mut c_char,
) -> c_int;
type Sqlite3FreeFn = unsafe extern "C" fn(*mut c_void);

unsafe extern "C" fn count_callback(
    data: *mut c_void,
    argc: c_int,
    argv: *mut *mut c_char,
    _cols: *mut *mut c_char,
) -> c_int {
    if !data.is_null() && argc > 0 && !argv.is_null() {
        let first = unsafe { *argv };
        if !first.is_null()
            && let Ok(s) = unsafe { CStr::from_ptr(first) }.to_str()
            && let Ok(v) = s.parse::<u64>()
        {
            unsafe {
                *(data as *mut u64) = v;
            }
        }
    }
    0
}

pub(super) struct SqliteApi {
    _lib: *mut c_void,
    pub(super) open: Sqlite3OpenFn,
    pub(super) close: Sqlite3CloseFn,
    pub(super) exec: Sqlite3ExecFn,
    pub(super) free: Sqlite3FreeFn,
}

// SAFETY: Function pointers loaded from libsqlite3.so.0 are immutable and thread-safe;
// the actual sqlite3* connection handle lives exclusively on the Single-Writer thread.
unsafe impl Send for SqliteApi {}

impl SqliteApi {
    pub(super) fn load() -> MerlinResult<Self> {
        let candidates = ["libsqlite3.so.0", "libsqlite3.so", "libsqlite3.dylib"];
        let mut handle = ptr::null_mut();
        for name in candidates {
            let cname = CString::new(name).unwrap();
            let h = unsafe { dlopen(cname.as_ptr(), RTLD_NOW) };
            if !h.is_null() {
                handle = h;
                break;
            }
        }
        if handle.is_null() {
            return Err(MerlinError::Store(
                "Failed to load libsqlite3.so.0 via dlopen".to_string(),
            ));
        }

        unsafe fn load_sym<T>(handle: *mut c_void, sym: &str) -> MerlinResult<T> {
            let csym = CString::new(sym).unwrap();
            let ptr = unsafe { dlsym(handle, csym.as_ptr()) };
            if ptr.is_null() {
                return Err(MerlinError::Store(format!("Missing SQLite symbol: {sym}")));
            }
            Ok(unsafe { std::mem::transmute_copy(&ptr) })
        }

        unsafe {
            Ok(Self {
                _lib: handle,
                open: load_sym(handle, "sqlite3_open")?,
                close: load_sym(handle, "sqlite3_close")?,
                exec: load_sym(handle, "sqlite3_exec")?,
                free: load_sym(handle, "sqlite3_free")?,
            })
        }
    }

    pub(super) fn exec_sql(&self, db: *mut c_void, sql: &str) -> Result<(), (c_int, String)> {
        let csql = CString::new(sql).map_err(|_| (-1, "SQL contained NUL byte".to_string()))?;
        let mut errmsg: *mut c_char = ptr::null_mut();
        let rc = unsafe { (self.exec)(db, csql.as_ptr(), None, ptr::null_mut(), &mut errmsg) };
        if rc == SQLITE_OK {
            Ok(())
        } else {
            let msg = if !errmsg.is_null() {
                let s = unsafe { CStr::from_ptr(errmsg) }
                    .to_string_lossy()
                    .into_owned();
                unsafe { (self.free)(errmsg as *mut c_void) };
                s
            } else {
                format!("sqlite3_exec error code {rc}")
            };
            Err((rc, msg))
        }
    }

    pub(super) fn query_u64(&self, db: *mut c_void, sql: &str) -> Result<u64, (c_int, String)> {
        let csql = CString::new(sql).map_err(|_| (-1, "SQL contained NUL byte".to_string()))?;
        let mut errmsg: *mut c_char = ptr::null_mut();
        let mut out: u64 = 0;
        let rc = unsafe {
            (self.exec)(
                db,
                csql.as_ptr(),
                Some(count_callback),
                (&mut out as *mut u64) as *mut c_void,
                &mut errmsg,
            )
        };
        if rc == SQLITE_OK {
            Ok(out)
        } else {
            let msg = if !errmsg.is_null() {
                let s = unsafe { CStr::from_ptr(errmsg) }
                    .to_string_lossy()
                    .into_owned();
                unsafe { (self.free)(errmsg as *mut c_void) };
                s
            } else {
                format!("sqlite3_exec error code {rc}")
            };
            Err((rc, msg))
        }
    }
}

impl Drop for SqliteApi {
    fn drop(&mut self) {
        if !self._lib.is_null() {
            unsafe {
                dlclose(self._lib);
            }
        }
    }
}
