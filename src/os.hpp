// The operating system, in one place (docs/DESIGN.md, "Windows"). Everything the program asks of the OS that Linux and Windows do differently sits here; on Linux each function is the POSIX call it
// always was, on Windows the native equivalent. The rest of the program is written once. Stage by stage: random bytes, files (size, resize, sync, positional I/O, memory mapping), aligned memory.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <thread>
#include <mutex>
#include <filesystem>
#include <string>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#include <psapi.h>
#include <fcntl.h>
#include <io.h>
#include <malloc.h>
#include <process.h>
#include <sys/stat.h>
#include <sys/types.h>
#else
#include <fcntl.h>
#include <malloc.h>
#include <pthread.h>
#include <signal.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif
#ifndef __wasi__   // (WebAssembly builds: no processes, locks or priorities - the training core runs in a browser worker; os.hpp keeps what files need)
#include <sys/file.h>
#endif
#include <sys/mman.h>
#ifndef __wasi__
#include <sys/resource.h>
#include <sys/wait.h>
#endif
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifdef _WIN32
#define getpid _getpid   // (the tests and a few messages use the POSIX name)
#endif
namespace swarm::os {

#ifdef _WIN32
// Files are bytes: no translation of line ends (the program writes the same files on every system, and hashes some of them).
inline int init_once() { _set_fmode(_O_BINARY); _setmode(_fileno(stdin), _O_BINARY); _setmode(_fileno(stdout), _O_BINARY); _setmode(_fileno(stderr), _O_BINARY); SetConsoleOutputCP(CP_UTF8); return 1; }
inline const int initialized = init_once();   // (an inline variable: initialized once, before main, in whichever program includes this header)

inline bool random_bytes(void* p, size_t n) { return BCryptGenRandom(nullptr, (PUCHAR)p, (ULONG)n, BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0; }
inline uint64_t file_size(int fd) { return (uint64_t)_filelengthi64(fd); }
inline bool resize_file(int fd, uint64_t n) { return _chsize_s(fd, (__int64)n) == 0; }
inline bool skip_flush() { static const bool v = getenv("SYNCZERO_SKIP_FSYNC") != nullptr; return v; }   // (an experiment: are the disk flushes what stalls training on Windows?)
inline int sync_fd(int fd) { return skip_flush() ? 0 : _commit(fd); }
inline long pread_n(int fd, void* b, size_t n, uint64_t off) {   // like pread(2): at an offset, not moving the file position, safe from several threads
  OVERLAPPED o{}; o.Offset = (DWORD)(off & 0xffffffffu); o.OffsetHigh = (DWORD)(off >> 32); DWORD got = 0;
  if (!ReadFile((HANDLE)_get_osfhandle(fd), b, (DWORD)n, &got, &o)) return GetLastError() == ERROR_HANDLE_EOF ? 0 : -1; return (long)got;
}
inline long pwrite_n(int fd, const void* b, size_t n, uint64_t off) {
  OVERLAPPED o{}; o.Offset = (DWORD)(off & 0xffffffffu); o.OffsetHigh = (DWORD)(off >> 32); DWORD put = 0;
  if (!WriteFile((HANDLE)_get_osfhandle(fd), b, (DWORD)n, &put, &o)) return -1; return (long)put;
}
inline void* alloc_aligned(size_t align, size_t n) { return _aligned_malloc(n, align); }
inline void free_aligned(void* p) { _aligned_free(p); }
// A file mapped into memory, shared: what is written to the memory is written to the file.
inline uint8_t* map_file(int fd, size_t size, bool writable, void** handle) {
  (void)size; HANDLE m = CreateFileMappingA((HANDLE)_get_osfhandle(fd), nullptr, writable ? PAGE_READWRITE : PAGE_READONLY, 0, 0, nullptr); if (!m) return nullptr;
  void* p = MapViewOfFile(m, writable ? FILE_MAP_WRITE : FILE_MAP_READ, 0, 0, 0); if (!p) { CloseHandle(m); return nullptr; } *handle = m; return (uint8_t*)p;
}
inline int sync_data(int fd) { return skip_flush() ? 0 : _commit(fd); }
inline bool local_time(time_t t, struct tm* out) { return localtime_s(out, &t) == 0; }
inline int hard_link(const std::string& from, const std::string& to) { std::error_code ec; std::filesystem::create_hard_link(from, to, ec); return ec ? -1 : 0; }
struct HeapInfo { size_t uordblks = 0, fordblks = 0, hblkhd = 0; };   // (what glibc's mallinfo says; nothing on other systems)
inline HeapInfo heap_info() { return {}; }
inline void heap_trim() {}
inline void limit_malloc_arenas() {}
// Flushing files to the disk takes seconds on some Windows disks (FlushFileBuffers), and a request that flushes holds the worker's lock for that long. So on Windows a file that was written and renamed into place is
// flushed a second later by a thread of its own (flush_later); on Linux the caller flushes before the rename, as it always did (a crash in between could leave a file of the right size and zeros in it).
inline std::mutex& flush_mu() { static std::mutex m; return m; }
inline std::set<std::string>& flush_set() { static std::set<std::string> s; return s; }
inline void flush_pending() {
  std::set<std::string> t; { std::lock_guard<std::mutex> lk(flush_mu()); t.swap(flush_set()); }
  for (auto& f : t) { HANDLE h = CreateFileA(f.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h != INVALID_HANDLE_VALUE) { const DWORD t0 = GetTickCount(); FlushFileBuffers(h); CloseHandle(h); const DWORD ms = GetTickCount() - t0; if (ms > 300) fprintf(stderr, "[os] slow flush: %lu ms for %s\n", (unsigned long)ms, f.c_str()); } }
}
inline bool lazy_flush() { static const bool v = getenv("SYNCZERO_LAZY_FLUSH") != nullptr; return v; }   // opt-in: flush in the background instead of before the rename (for disks on which a flush takes seconds)
inline void flush_later(const std::string& path) {
  if (!lazy_flush()) return;
  static const bool started = [] { std::thread([] { for (;;) { Sleep(1000); flush_pending(); } }).detach(); return true; }(); (void)started;
  std::lock_guard<std::mutex> lk(flush_mu()); flush_set().insert(path);
}
inline void sync_range(uint8_t* p, size_t n, bool) { FlushViewOfFile(p, n); }
inline void unmap(uint8_t* base, size_t, void* handle) { FlushViewOfFile(base, 0); UnmapViewOfFile(base); CloseHandle((HANDLE)handle); }
inline void advise_willneed(uint8_t*, size_t) {}
inline void advise_dontneed(uint8_t*, size_t) {}
inline void drop_file_cache(int) {}

// ---- the system this program runs on -------------------------------------------------------------------------------------------------------------------------------------------------------------
inline void unset_env(const char* name) { _putenv_s(name, ""); }   // (an empty value removes the variable)
inline void set_env(const char* name, const char* value) { _putenv_s(name, value); }
inline std::string exe_path() {   // the file this program was started from
  wchar_t w[4096]; const DWORD n = GetModuleFileNameW(nullptr, w, 4096); if (n == 0 || n >= 4096) return "";
  const int len = WideCharToMultiByte(CP_UTF8, 0, w, (int)n, nullptr, 0, nullptr, nullptr); std::string out((size_t)len, '\0'); WideCharToMultiByte(CP_UTF8, 0, w, (int)n, &out[0], len, nullptr, nullptr); return out;
}
inline std::string home_dir() { const char* h = getenv("HOME"); if (!h || !*h) h = getenv("USERPROFILE"); return h && *h ? h : "."; }
inline size_t rss_bytes() { PROCESS_MEMORY_COUNTERS pmc{}; return GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc) ? (size_t)pmc.WorkingSetSize : 0; }
inline double load_average() { return 0; }   // (Windows has no load average)
inline size_t mem_total_bytes() { MEMORYSTATUSEX m{}; m.dwLength = sizeof m; return GlobalMemoryStatusEx(&m) ? (size_t)m.ullTotalPhys : 0; }
inline bool is_tty(int fd) { return _isatty(fd) != 0; }
inline void set_nice(int n) { if (n > 0) SetPriorityClass(GetCurrentProcess(), n >= 10 ? BELOW_NORMAL_PRIORITY_CLASS : NORMAL_PRIORITY_CLASS); }   // politer to whatever else runs: every thread started from now on
inline std::string ram_root() { char t[MAX_PATH + 1]; const DWORD n = GetTempPathA(MAX_PATH, t); std::string r(t, n); while (!r.empty() && (r.back() == '\\' || r.back() == '/')) r.pop_back(); return r; }   // (no tmpfs: a directory in the temp folder)
inline long user_tag() { return 0; }
enum class Lock { Held, Busy, Error };
inline Lock lock_exclusive(int fd) {   // an exclusive lock on the file that lives as long as the descriptor: a second program that asks is told Busy
  OVERLAPPED o{}; return LockFileEx((HANDLE)_get_osfhandle(fd), LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &o) ? Lock::Held : (GetLastError() == ERROR_LOCK_VIOLATION ? Lock::Busy : Lock::Error);
}
inline void unlock(int fd) { OVERLAPPED o{}; UnlockFileEx((HANDLE)_get_osfhandle(fd), 0, 1, 0, &o); }
inline void die_with_parent() {}   // (the parent puts its children in a job object that ends them with it, see spawn)

// Child programs: the node starts the leader role and the trainer as programs of their own, asks them to stop (a final snapshot) or ends them.
struct SpawnOpts { std::string log_file; bool close_fds = false; };
inline std::string quote_arg(const std::string& a) {   // CommandLineToArgvW's rules
  if (!a.empty() && a.find_first_of(" \t\n\v\"") == std::string::npos) return a;
  std::string q = "\""; size_t bs = 0;
  for (char c : a) { if (c == '\\') { bs++; continue; } if (c == '"') { q.append(bs * 2 + 1, '\\'); q += '"'; } else { q.append(bs, '\\'); q += c; } bs = 0; }
  q.append(bs * 2, '\\'); q += '"'; return q;
}
inline std::map<DWORD, HANDLE>& procs() { static std::map<DWORD, HANDLE> m; return m; }
inline std::mutex& procs_mu() { static std::mutex m; return m; }
inline long spawn(const std::string& exe, const std::vector<std::string>& args, const SpawnOpts& o = {}) {
  static HANDLE job = [] { HANDLE j = CreateJobObjectA(nullptr, nullptr); JOBOBJECT_EXTENDED_LIMIT_INFORMATION li{}; li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE; SetInformationJobObject(j, JobObjectExtendedLimitInformation, &li, sizeof li); return j; }();
  std::string cmd = quote_arg(exe); for (size_t i = 1; i < args.size(); i++) cmd += " " + quote_arg(args[i]);
  SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE}; HANDLE hin = GetStdHandle(STD_INPUT_HANDLE), hout = GetStdHandle(STD_OUTPUT_HANDLE), herr = GetStdHandle(STD_ERROR_HANDLE), logh = INVALID_HANDLE_VALUE;
  if (!o.log_file.empty()) { logh = CreateFileA(o.log_file.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr); if (logh != INVALID_HANDLE_VALUE) hout = herr = logh; }
  HANDLE hl[3]; DWORD nh = 0;   // only these handles are inherited: not the node's sockets and directory lock, they must end with the node
  for (HANDLE h : {hin, hout, herr}) { if (!h || h == INVALID_HANDLE_VALUE) continue; bool dup = false; for (DWORD i = 0; i < nh; i++) if (hl[i] == h) dup = true; if (!dup) { SetHandleInformation(h, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT); hl[nh++] = h; } }
  STARTUPINFOEXA si{}; si.StartupInfo.cb = sizeof si; si.StartupInfo.dwFlags = STARTF_USESTDHANDLES; si.StartupInfo.hStdInput = hin; si.StartupInfo.hStdOutput = hout; si.StartupInfo.hStdError = herr;
  SIZE_T sz = 0; InitializeProcThreadAttributeList(nullptr, 1, 0, &sz); std::vector<char> attr(sz); si.lpAttributeList = (LPPROC_THREAD_ATTRIBUTE_LIST)attr.data();
  InitializeProcThreadAttributeList(si.lpAttributeList, 1, 0, &sz); if (nh) UpdateProcThreadAttribute(si.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, hl, nh * sizeof(HANDLE), nullptr, nullptr);
  PROCESS_INFORMATION pi{}; const BOOL ok = CreateProcessA(exe.c_str(), &cmd[0], nullptr, nullptr, TRUE, EXTENDED_STARTUPINFO_PRESENT | CREATE_NEW_PROCESS_GROUP | CREATE_SUSPENDED, nullptr, nullptr, &si.StartupInfo, &pi);
  DeleteProcThreadAttributeList(si.lpAttributeList); if (logh != INVALID_HANDLE_VALUE) CloseHandle(logh);
  if (!ok) return -1;
  AssignProcessToJobObject(job, pi.hProcess); ResumeThread(pi.hThread); CloseHandle(pi.hThread);
  { std::lock_guard<std::mutex> lk(procs_mu()); procs()[pi.dwProcessId] = pi.hProcess; } return (long)pi.dwProcessId;
}
inline bool reap(long pid, int* rc = nullptr) {   // has it ended? (and then forget it)
  HANDLE h = nullptr; { std::lock_guard<std::mutex> lk(procs_mu()); auto it = procs().find((DWORD)pid); if (it != procs().end()) h = it->second; }
  if (!h) { if (rc) *rc = -1; return true; }
  if (WaitForSingleObject(h, 0) != WAIT_OBJECT_0) return false;
  DWORD code = 0; GetExitCodeProcess(h, &code); if (rc) *rc = (int)code; CloseHandle(h); { std::lock_guard<std::mutex> lk(procs_mu()); procs().erase((DWORD)pid); } return true;
}
inline void stop(long pid) { GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, (DWORD)pid); }   // the child's stop handler (src/signals.hpp) takes it like SIGTERM
inline void kill_hard(long pid) { HANDLE h = nullptr; { std::lock_guard<std::mutex> lk(procs_mu()); auto it = procs().find((DWORD)pid); if (it != procs().end()) h = it->second; } if (h) TerminateProcess(h, 1); }
#else
inline bool random_bytes(void* p, size_t n) { FILE* f = fopen("/dev/urandom", "rb"); const size_t got = f ? fread(p, 1, n, f) : 0; if (f) fclose(f); return got == n; }
inline uint64_t file_size(int fd) { struct stat st; return fstat(fd, &st) == 0 ? (uint64_t)st.st_size : 0; }
inline bool resize_file(int fd, uint64_t n) { return ftruncate(fd, (off_t)n) == 0; }
inline int sync_fd(int fd) { return fsync(fd); }
inline long pread_n(int fd, void* b, size_t n, uint64_t off) { return (long)pread(fd, b, n, (off_t)off); }
inline long pwrite_n(int fd, const void* b, size_t n, uint64_t off) { return (long)pwrite(fd, b, n, (off_t)off); }
inline void* alloc_aligned(size_t align, size_t n) { void* p = nullptr; return posix_memalign(&p, align, n) == 0 ? p : nullptr; }
inline void free_aligned(void* p) { free(p); }
inline uint8_t* map_file(int fd, size_t size, bool writable, void** handle) {
  (void)handle; void* p = mmap(nullptr, size, writable ? PROT_READ | PROT_WRITE : PROT_READ, MAP_SHARED, fd, 0); return p == MAP_FAILED ? nullptr : (uint8_t*)p;
}
inline int sync_data(int fd) { return fdatasync(fd); }
inline bool local_time(time_t t, struct tm* out) { return localtime_r(&t, out) != nullptr; }
inline int hard_link(const std::string& from, const std::string& to) { return ::link(from.c_str(), to.c_str()); }
#ifdef __GLIBC__
struct HeapInfo { size_t uordblks = 0, fordblks = 0, hblkhd = 0; };
inline HeapInfo heap_info() { struct mallinfo m = mallinfo(); return {(size_t)m.uordblks, (size_t)m.fordblks, (size_t)m.hblkhd}; }
inline void heap_trim() { malloc_trim(0); }   // give the memory that training has freed back to the system
inline void limit_malloc_arenas() { mallopt(M_ARENA_MAX, 1); }   // one arena: freed memory is found again, the process does not grow by one per thread
#else
struct HeapInfo { size_t uordblks = 0, fordblks = 0, hblkhd = 0; };
inline HeapInfo heap_info() { return {}; }
inline void heap_trim() {}
inline void limit_malloc_arenas() {}
#endif
inline bool lazy_flush() { return false; }
inline void flush_later(const std::string&) {}   // (Linux flushes before the rename, in the caller)
inline void flush_pending() {}
inline void sync_range(uint8_t* p, size_t n, bool wait) { msync(p, n, wait ? MS_SYNC : MS_ASYNC); }
inline void unmap(uint8_t* base, size_t size, void*) { msync(base, size, MS_SYNC); munmap(base, size); }
inline void advise_willneed(uint8_t* p, size_t n) { madvise(p, n, MADV_WILLNEED); }
inline void advise_dontneed(uint8_t* p, size_t n) { madvise(p, n, MADV_DONTNEED); }
inline void drop_file_cache(int fd) { posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); }
// ---- the system this program runs on -------------------------------------------------------------------------------------------------------------------------------------------------------------
inline void unset_env(const char* name) { unsetenv(name); }
inline void set_env(const char* name, const char* value) { setenv(name, value, 1); }
inline std::string exe_path() { char b[4096]; const ssize_t n = readlink("/proc/self/exe", b, sizeof b - 1); return n > 0 ? std::string(b, (size_t)n) : std::string(); }
inline std::string home_dir() { const char* h = getenv("HOME"); return h && *h ? h : "."; }
inline size_t rss_bytes() { FILE* f = fopen("/proc/self/statm", "r"); unsigned long a = 0, b = 0; if (f) { if (fscanf(f, "%lu %lu", &a, &b) != 2) b = 0; fclose(f); } return (size_t)b * (size_t)sysconf(_SC_PAGESIZE); }
#ifdef __wasi__
inline double load_average() { return 0; }
#else
inline double load_average() { double la[1] = {0}; getloadavg(la, 1); return la[0]; }
#endif
inline size_t mem_total_bytes() { FILE* f = fopen("/proc/meminfo", "r"); size_t v = 0; if (f) { char k[64], u[16]; unsigned long long x; while (fscanf(f, "%63s %llu %15s", k, &x, u) >= 2) if (!strcmp(k, "MemTotal:")) { v = (size_t)x * 1024; break; } fclose(f); } return v; }
inline bool is_tty(int fd) { return isatty(fd) != 0; }
#ifdef __wasi__
inline void set_nice(int) {}
#else
inline void set_nice(int n) { if (n > 0) setpriority(PRIO_PROCESS, 0, n); }   // this thread and every thread started from now on
#endif
inline std::string ram_root() { return "/dev/shm"; }
#ifdef __wasi__
inline long user_tag() { return 0; }
#else
inline long user_tag() { return (long)getuid(); }
#endif
enum class Lock { Held, Busy, Error };
#ifdef __wasi__
inline Lock lock_exclusive(int) { return Lock::Held; }
inline void unlock(int) {}
#else
inline Lock lock_exclusive(int fd) { if (flock(fd, LOCK_EX | LOCK_NB) == 0) return Lock::Held; return errno == EWOULDBLOCK ? Lock::Busy : Lock::Error; }
inline void unlock(int fd) { flock(fd, LOCK_UN); }
#endif
inline void die_with_parent() {
#ifdef __linux__
  prctl(PR_SET_PDEATHSIG, SIGKILL);   // the child ends with the process that started it
#endif
}

// Child programs: the node starts the leader role and the trainer as programs of their own, asks them to stop (a final snapshot) or ends them.
struct SpawnOpts { std::string log_file; bool close_fds = false; };
#ifdef __wasi__
inline long spawn(const std::string&, const std::vector<std::string>&, const SpawnOpts& = {}) { return -1; }   // (no processes in a browser)
inline bool reap(long, int* rc = nullptr) { if (rc) *rc = -1; return true; }
inline void stop(long) {}
inline void kill_hard(long) {}
#else
inline long spawn(const std::string& exe, const std::vector<std::string>& args, const SpawnOpts& o = {}) {
  std::vector<char*> av; for (auto& s : args) av.push_back(const_cast<char*>(s.c_str())); av.push_back(nullptr);
  const pid_t pid = fork(); if (pid < 0) return -1;
  if (pid == 0) {
    if (!o.log_file.empty()) { const int fd = ::open(o.log_file.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644); if (fd >= 0) { dup2(fd, 1); dup2(fd, 2); if (fd > 2) ::close(fd); } }
    sigset_t none; sigemptyset(&none); pthread_sigmask(SIG_SETMASK, &none, nullptr);   // (a program that is started must not inherit blocked stop signals)
    if (o.close_fds) for (int f = 3; f < 1024; f++) ::close(f);                         // (not the node's sockets and directory lock: they must end with the node, not with a child that outlives it)
    execv(exe.c_str(), av.data()); _exit(127);
  }
  return pid;
}
inline bool reap(long pid, int* rc = nullptr) {   // has it ended? (and then forget it); rc: its exit code, 128 + the signal if it was killed, -1 if unknown
  int st = 0; const pid_t r = waitpid((pid_t)pid, &st, WNOHANG);
  if (r == (pid_t)pid) { if (rc) *rc = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st); return true; }
  if (r < 0 && errno == ECHILD) { if (rc) *rc = -1; return true; }
  return false;
}
inline void stop(long pid) { kill((pid_t)pid, SIGTERM); }
inline void kill_hard(long pid) { kill((pid_t)pid, SIGKILL); }
#endif
#endif

// Replace `to` by `from`. On Linux that works whatever else has `to` open or mapped; Windows refuses while another handle has the file open without share-delete, or a view of it is mapped: it is tried
// again for a moment (a reader has a file open for a few microseconds), and `release` (if given) is called before every new attempt - the owner of a mapping lets go of it there.
template <class F>
inline void rename_with(const std::filesystem::path& from, const std::filesystem::path& to, std::error_code& ec, F release) {
#ifdef _WIN32
  const DWORD t0 = GetTickCount();
  for (int i = 0; i < 400; i++) {
    release(); ec.clear(); if (MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING)) { const DWORD ms = GetTickCount() - t0; if (ms > 300 || i > 0) fprintf(stderr, "[os] slow rename: %lu ms, %d tries, %s\n", (unsigned long)ms, i + 1, to.string().c_str()); return; }
    const DWORD e = GetLastError(); ec = std::error_code((int)e, std::system_category());
    if (e != ERROR_ACCESS_DENIED && e != ERROR_SHARING_VIOLATION && e != ERROR_LOCK_VIOLATION && e != ERROR_USER_MAPPED_FILE) return;
    Sleep(5);
  }
#else
  (void)release; std::filesystem::rename(from, to, ec);
#endif
}
inline void rename(const std::filesystem::path& from, const std::filesystem::path& to, std::error_code& ec) { rename_with(from, to, ec, [] {}); }
inline void rename(const std::filesystem::path& from, const std::filesystem::path& to) { std::error_code ec; rename_with(from, to, ec, [] {}); if (ec) throw std::filesystem::filesystem_error("rename", from, to, ec); }

}  // namespace swarm::os
