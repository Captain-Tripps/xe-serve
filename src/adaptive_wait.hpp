// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Shared cross-engine wait primitives: bounded pause->yield polling, Linux eventfd wakeups,
// and pidfd-backed process exit waits with progressive-backoff fallbacks.

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <thread>

#include <poll.h>
#include <signal.h>
#include <sys/types.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/eventfd.h>
#include <sys/syscall.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace xe2 {

inline void cpu_pause_hint() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// Polls pred() until true: pauses in batches of `Batch` before sampling steady_clock (cutting
// clock_gettime overhead ~32x vs per-poll checks), then yields once per batch after `spin_us`
// so oversubscribed CPUs never dead-spin at 100% CPU.
template <class Clock = std::chrono::steady_clock, int Batch = 32, class Pred>
inline void spin_until_bounded(Pred&& pred, uint32_t spin_us = 50u) noexcept(noexcept(pred())) {
    if (pred()) return;
    if (spin_us == 0u) {
        while (!pred()) std::this_thread::yield();
        return;
    }
    const auto t0 = Clock::now();
    const auto spin_lim = std::chrono::microseconds(spin_us);
    for (;;) {
        for (int i = 0; i < Batch; ++i) {
            cpu_pause_hint();
            if (pred()) return;
        }
        if (Clock::now() - t0 >= spin_lim) {
            while (!pred()) std::this_thread::yield();
            return;
        }
    }
}

// Async-signal-safe write to a non-blocking eventfd descriptor.
inline void signal_eventfd_async_safe(int fd) noexcept {
    if (fd < 0) return;
    const int saved = errno;
    const uint64_t one = 1;
    const ssize_t wr = ::write(fd, &one, sizeof(one));
    (void)wr;
    errno = saved;
}

// Non-blocking Linux eventfd used to replace fixed poll() timeouts in accept loops with 0 Hz idle
// waits and sub-10 us stop/reap wakeups.
class WakeEventFd {
public:
    WakeEventFd() noexcept {
#if defined(__linux__)
        fd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
#endif
    }
    ~WakeEventFd() { reset(); }
    WakeEventFd(const WakeEventFd&) = delete;
    WakeEventFd& operator=(const WakeEventFd&) = delete;
    WakeEventFd(WakeEventFd&& o) noexcept : fd_(o.fd_) { o.fd_ = -1; }
    WakeEventFd& operator=(WakeEventFd&& o) noexcept {
        if (this != &o) { reset(); fd_ = o.fd_; o.fd_ = -1; }
        return *this;
    }

    bool valid() const noexcept { return fd_ >= 0; }
    int fd() const noexcept { return fd_; }

    void signal() const noexcept { signal_eventfd_async_safe(fd_); }

    void drain() const noexcept {
        if (fd_ < 0) return;
        uint64_t val = 0;
        while (::read(fd_, &val, sizeof(val)) == static_cast<ssize_t>(sizeof(val))) {}
    }

    void reset() noexcept {
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
    }

private:
    int fd_ = -1;
};

// Progressive health-check backoff (10 -> 20 -> 40 -> 80 -> 160 -> 250 ms).
inline int pid_backoff_next_ms(int cur_ms) noexcept {
    if (cur_ms < 10) return 10;
    return std::min(250, cur_ms * 2);
}

// RAII Linux pidfd waiter for instant (<50 us) process-exit detection without sleep polling.
// Falls back cleanly to kill(pid, 0) + short sleeps if pidfd_open is unavailable or denied.
class PidExitWaiter {
public:
    explicit PidExitWaiter(pid_t pid) noexcept : pid_(pid) {
        if (pid <= 0) { exited_early_ = true; return; }
#if defined(__linux__) && defined(SYS_pidfd_open)
        const long r = ::syscall(SYS_pidfd_open, pid, 0);
        if (r >= 0) {
            fd_ = static_cast<int>(r);
        } else if (errno == ESRCH) {
            exited_early_ = true;
        }
#endif
    }
    ~PidExitWaiter() { if (fd_ >= 0) ::close(fd_); }
    PidExitWaiter(const PidExitWaiter&) = delete;
    PidExitWaiter& operator=(const PidExitWaiter&) = delete;

    bool using_pidfd() const noexcept { return fd_ >= 0; }

    // Waits up to `timeout_ms` for process exit. Returns true once exited, false on timeout.
    bool wait_slice(int timeout_ms) const noexcept {
        if (exited_early_) return true;
        if (::kill(pid_, 0) != 0 && errno == ESRCH) return true;
        if (timeout_ms <= 0) return false;
        using clk = std::chrono::steady_clock;
        const auto deadline = clk::now() + std::chrono::milliseconds(timeout_ms);
        if (fd_ >= 0) {
            for (;;) {
                const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - clk::now()).count();
                if (rem <= 0) return ::kill(pid_, 0) != 0 && errno == ESRCH;
                pollfd pfd{fd_, POLLIN, 0};
                const int pr = ::poll(&pfd, 1, static_cast<int>(std::min<long long>(rem, 0x7FFFFFFFLL)));
                if (pr > 0) return true;
                if (pr == 0) return ::kill(pid_, 0) != 0 && errno == ESRCH;
                if (errno != EINTR) return ::kill(pid_, 0) != 0 && errno == ESRCH;
            }
        }
        int step_ms = 1;
        for (;;) {
            if (::kill(pid_, 0) != 0 && errno == ESRCH) return true;
            const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - clk::now()).count();
            if (rem <= 0) return false;
            const int sl = static_cast<int>(std::min<long long>({rem, static_cast<long long>(step_ms), 50LL}));
            std::this_thread::sleep_for(std::chrono::milliseconds(sl));
            step_ms = std::min(50, step_ms * 2);
        }
    }

private:
    pid_t pid_ = -1;
    int fd_ = -1;
    bool exited_early_ = false;
};

inline bool wait_pid_exit(pid_t pid, int timeout_ms) noexcept {
    PidExitWaiter w(pid);
    return w.wait_slice(timeout_ms);
}

} // namespace xe2
