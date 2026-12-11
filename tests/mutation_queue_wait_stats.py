#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Mutation check for src/queue_wait_stats.hpp. Not part of CI (it compiles two suites per mutation).

    python3 tests/mutation_queue_wait_stats.py [--fast]

For every mutation of the header it builds a scratch copy of src/ and runs test_queue_wait_stats and, unless --fast,
test_http_observability, and prints which of them failed. A mutation no suite catches is a gap: exit status 1.
Three mutations (non-atomic recording, a non-atomic sum and a load/store log-once guard) are data races: they are only
caught when threads really run in parallel, so they are marked probabilistic, run up to ten times, and a survivor does not fail
the script.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HDR = "src/queue_wait_stats.hpp"
HTTP_SRC = ["src/tokenizer.cpp", "src/qwen4_vision.cpp", "src/structured_output.cpp"]

# (name, old text, new text[, "probabilistic"]); `old` must occur exactly once in the header. A mutation marked probabilistic
# is a data race that no CPU test can pin deterministically (only multi-core timing exposes it); it is run and reported, but a
# survivor does not fail the script.
# Not mutated on purpose (equivalent mutants). Writes by a single thread: the scheduler thread is the only writer of
# start_begin, start_us_ and the blocked counters, so a load+store version of those cannot be told apart from fetch_add
# (the same is true in practice of the 'non-atomic' record and sum mutations below, which are kept as a guard on the type and
# are probabilistic). A guard `<= 0` in start_end, and the unreachable `return "no_slot"` after the switch in the reason-name
# function, change nothing observable. Others: a guard `seconds < -1e-9`, or dropping `seconds < 0` in bucket_of, changes nothing
# observable, because a negative duration of that size rounds to 0 microseconds (llround) or lands in the first bucket either way.
MUTATIONS = [
    ("kv_wait ignored", "return kv_wait ? QueueWaitReason::KvPoolAdmit : QueueWaitReason::NotBlocked;", "return QueueWaitReason::NotBlocked;"),
    ("no-slot check dropped", "if (!slots_free) return QueueWaitReason::NoSlot;", ""),
    ("bucket edge exclusive", "if (seconds <= kBounds[i]) return i;", "if (seconds < kBounds[i]) return i;"),
    ("buckets not cumulative", "cumulative += counts_[r][b].load(std::memory_order_relaxed);", "cumulative = counts_[r][b].load(std::memory_order_relaxed);"),
    ("sum in wrong unit", "(double)sum_us_[r].load(std::memory_order_relaxed) / 1e6", "(double)sum_us_[r].load(std::memory_order_relaxed) / 1e3"),
    ("reason label swapped", 'case QueueWaitReason::NoSlot: return "no_slot";', 'case QueueWaitReason::NoSlot: return "kv_pool_admit";'),
    ("miss_reason default dropped", 'std::string_view("-")', 'std::string_view("")'),
    ("NaN queue time unguarded", "std::isfinite(f.queue_ms) && f.queue_ms > 0 ? f.queue_ms : 0.0", "f.queue_ms"),
    ("blocked counter dropped", "blocked_[(size_t)r].fetch_add(1, std::memory_order_relaxed);", "(void)r;"),
    ("non-atomic record", "counts_[(size_t)r][bucket_of(seconds)].fetch_add(1, std::memory_order_relaxed);",
     "{ auto& c = counts_[(size_t)r][bucket_of(seconds)]; c.store(c.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed); }", "probabilistic"),
    ("not_blocked counted", "if (r == QueueWaitReason::NotBlocked) return;", ""),
    ("not_blocked exported in blocked counter", "for (size_t r = 1; r < kQueueWaitReasons; ++r)\n            out << \"xe_serve_scheduler_admission", "for (size_t r = 0; r < kQueueWaitReasons; ++r)\n            out << \"xe_serve_scheduler_admission"),
    ("le printed from a double", 'out << (b < kBounds.size() ? kBoundLabels[b] : "+Inf");',
     'if (b < kBounds.size()) out << kBounds[b]; else out << "+Inf";'),
    ("sum precision not restored", "            out.precision(old_precision);\n            out << \"xe_serve_scheduler_queue_seconds_count",
     "            out << \"xe_serve_scheduler_queue_seconds_count"),
    ("start-seconds precision not restored", "            out << \"xe_serve_scheduler_start_seconds_total \" << (double)start_us_.load(std::memory_order_relaxed) / 1e6 << '\\n';\n            out.precision(old_precision);",
     "            out << \"xe_serve_scheduler_start_seconds_total \" << (double)start_us_.load(std::memory_order_relaxed) / 1e6 << '\\n';"),
    ("outcome dropped", 's += " outcome=" + std::string(f.outcome);', ""),
    ("log-once always true", "return !taken_.exchange(true, std::memory_order_relaxed);", "return true;"),
    ("log-once never", "return !taken_.exchange(true, std::memory_order_relaxed);", "return false;"),
    ("sum truncates instead of rounding", "sum_us_[(size_t)r].fetch_add((uint64_t)std::llround(seconds * 1e6), std::memory_order_relaxed);",
     "sum_us_[(size_t)r].fetch_add((uint64_t)(seconds * 1e6), std::memory_order_relaxed);"),
    ("starting never decremented", "starting_.fetch_sub(1, std::memory_order_relaxed);", ""),
    ("set_pending writes free_slots", "void set_pending(uint64_t pending) { pending_.store(pending, std::memory_order_relaxed); }",
     "void set_pending(uint64_t pending) { free_slots_.store(pending, std::memory_order_relaxed); }"),
    ("set_pending has no effect", "void set_pending(uint64_t pending) { pending_.store(pending, std::memory_order_relaxed); }",
     "void set_pending(uint64_t pending) { (void)pending; }"),
    ("set_free_slots has no effect", "void set_free_slots(uint64_t free_slots) { free_slots_.store(free_slots, std::memory_order_relaxed); }",
     "void set_free_slots(uint64_t free_slots) { (void)free_slots; }"),
    ("record_admitted without the NaN/negative guard",
     "    void record_admitted(QueueWaitReason r, double seconds) {\n        if (!std::isfinite(seconds) || seconds < 0) seconds = 0;\n",
     "    void record_admitted(QueueWaitReason r, double seconds) {\n"),
    ("start_end without the NaN/negative guard",
     "        starting_.fetch_sub(1, std::memory_order_relaxed);\n        if (!std::isfinite(seconds) || seconds < 0) seconds = 0;\n",
     "        starting_.fetch_sub(1, std::memory_order_relaxed);\n"),
    ("queue sum precision 12 -> 6", "const auto old_precision = out.precision(12);\n            out << \"xe_serve_scheduler_queue_seconds_sum",
     "const auto old_precision = out.precision(6);\n            out << \"xe_serve_scheduler_queue_seconds_sum"),
    ("start-seconds precision 12 -> 6", "const auto old_precision = out.precision(12);\n            out << \"xe_serve_scheduler_start_seconds_total",
     "const auto old_precision = out.precision(6);\n            out << \"xe_serve_scheduler_start_seconds_total"),
    ("le label \"1\" -> \"1.0\"", '"0.5",   "1",    "2.5",', '"0.5",   "1.0",    "2.5",'),
    ("le label \"10\" -> \"100\"", '"5",    "10",  "30"}', '"5",    "100",  "30"}'),
    ("bound 0.25 -> 0.3 (labels out of sync)", "0.1, 0.25,\n", "0.1, 0.3,\n"),
    ("bound 2.5 -> 3 (labels out of sync)", "1.0,  2.5,   5.0,", "1.0,  3.0,   5.0,"),
    ("bound 10 -> 20 (labels out of sync)", "5.0,  10.0, 30.0};", "5.0,  20.0, 30.0};"),
    ("pending TYPE gauge -> counter", "# TYPE xe_serve_scheduler_pending gauge", "# TYPE xe_serve_scheduler_pending counter"),
    ("queue_seconds TYPE histogram -> summary", "# TYPE xe_serve_scheduler_queue_seconds histogram", "# TYPE xe_serve_scheduler_queue_seconds summary"),
    ("free_slots TYPE removed", '<< "# TYPE xe_serve_scheduler_free_slots gauge\\n"\n', ""),
    ("blocked counter HELP removed", '"# HELP xe_serve_scheduler_admission_blocked_iterations_total', '"# NOHELP xe_serve_scheduler_admission_blocked_iterations_total'),
    ("negative queue_ms not clamped", "std::isfinite(f.queue_ms) && f.queue_ms > 0 ? f.queue_ms : 0.0", "std::isfinite(f.queue_ms) ? f.queue_ms : 0.0"),
    ("pending TYPE emitted after its sample", '<< "# TYPE xe_serve_scheduler_pending gauge\\n"\n            << "xe_serve_scheduler_pending " << pending() << \'\\n\'',
     '<< "xe_serve_scheduler_pending " << pending() << \'\\n\'\n            << "# TYPE xe_serve_scheduler_pending gauge\\n"'),
    ("free_slots HELP duplicated", '<< "# HELP xe_serve_scheduler_free_slots Serving slots not occupied by a request.\\n"',
     '<< "# HELP xe_serve_scheduler_free_slots Serving slots not occupied by a request.\\n# HELP xe_serve_scheduler_free_slots Serving slots not occupied by a request.\\n"'),
    ("line break inside the pending HELP", "Requests in the scheduler queue, not yet given a slot.", "Requests in the scheduler queue,\\n not yet given a slot."),
    ("record_admitted guard < 0 -> < -1", "    void record_admitted(QueueWaitReason r, double seconds) {\n        if (!std::isfinite(seconds) || seconds < 0) seconds = 0;\n",
     "    void record_admitted(QueueWaitReason r, double seconds) {\n        if (!std::isfinite(seconds) || seconds < -1) seconds = 0;\n"),
    ("queue_ms guard > 0 -> > -1", "std::isfinite(f.queue_ms) && f.queue_ms > 0 ? f.queue_ms : 0.0", "std::isfinite(f.queue_ms) && f.queue_ms > -1 ? f.queue_ms : 0.0"),
    ("bucket_of: isnan instead of isfinite", "static size_t bucket_of(double seconds) {\n        if (!std::isfinite(seconds) || seconds < 0) seconds = 0;",
     "static size_t bucket_of(double seconds) {\n        if (std::isnan(seconds) || seconds < 0) seconds = 0;"),
    ("log-once: load/store instead of exchange", "return !taken_.exchange(true, std::memory_order_relaxed);",
     "{ const bool was = taken_.load(std::memory_order_relaxed); taken_.store(true, std::memory_order_relaxed); return !was; }", "probabilistic"),
    ("queue_ms guard > 0 -> > -0.5", "std::isfinite(f.queue_ms) && f.queue_ms > 0 ? f.queue_ms : 0.0", "std::isfinite(f.queue_ms) && f.queue_ms > -0.5 ? f.queue_ms : 0.0"),
    ("record_admitted guard < 0 -> < -0.5", "    void record_admitted(QueueWaitReason r, double seconds) {\n        if (!std::isfinite(seconds) || seconds < 0) seconds = 0;\n",
     "    void record_admitted(QueueWaitReason r, double seconds) {\n        if (!std::isfinite(seconds) || seconds < -0.5) seconds = 0;\n"),
    ("start_end guard < 0 -> < -0.5", "        starting_.fetch_sub(1, std::memory_order_relaxed);\n        if (!std::isfinite(seconds) || seconds < 0) seconds = 0;\n",
     "        starting_.fetch_sub(1, std::memory_order_relaxed);\n        if (!std::isfinite(seconds) || seconds < -0.5) seconds = 0;\n"),
    ("queue_ms: isnan instead of isfinite", "std::isfinite(f.queue_ms) && f.queue_ms > 0 ? f.queue_ms : 0.0", "!std::isnan(f.queue_ms) && f.queue_ms > 0 ? f.queue_ms : 0.0"),
    ("queue_ms guard > 0 -> >= 0", "std::isfinite(f.queue_ms) && f.queue_ms > 0 ? f.queue_ms : 0.0", "std::isfinite(f.queue_ms) && f.queue_ms >= 0 ? f.queue_ms : 0.0"),
    ("start seconds precision 12 -> 11", "const auto old_precision = out.precision(12);\n            out << \"xe_serve_scheduler_start_seconds_total \"", "const auto old_precision = out.precision(11);\n            out << \"xe_serve_scheduler_start_seconds_total \""),
    ("start seconds truncated, not rounded", "start_us_.fetch_add((uint64_t)std::llround(seconds * 1e6), std::memory_order_relaxed);", "start_us_.fetch_add((uint64_t)(seconds * 1e6), std::memory_order_relaxed);"),
    ("start seconds precision 12 -> 16", "const auto old_precision = out.precision(12);\n            out << \"xe_serve_scheduler_start_seconds_total \"", "const auto old_precision = out.precision(16);\n            out << \"xe_serve_scheduler_start_seconds_total \""),
    ("queue sum precision 12 -> 16", "const auto old_precision = out.precision(12);\n            out << \"xe_serve_scheduler_queue_seconds_sum", "const auto old_precision = out.precision(16);\n            out << \"xe_serve_scheduler_queue_seconds_sum"),
    ("non-atomic sum", "sum_us_[(size_t)r].fetch_add((uint64_t)std::llround(seconds * 1e6), std::memory_order_relaxed);", "{ auto& c = sum_us_[(size_t)r]; c.store(c.load(std::memory_order_relaxed) + (uint64_t)std::llround(seconds * 1e6), std::memory_order_relaxed); }", "probabilistic"),
    ("start seconds precision 12 -> 13", "const auto old_precision = out.precision(12);\n            out << \"xe_serve_scheduler_start_seconds_total \"", "const auto old_precision = out.precision(13);\n            out << \"xe_serve_scheduler_start_seconds_total \""),
    ("queue sum precision 12 -> 13", "const auto old_precision = out.precision(12);\n            out << \"xe_serve_scheduler_queue_seconds_sum", "const auto old_precision = out.precision(13);\n            out << \"xe_serve_scheduler_queue_seconds_sum"),
    ("start seconds precision 12 -> 15", "const auto old_precision = out.precision(12);\n            out << \"xe_serve_scheduler_start_seconds_total \"", "const auto old_precision = out.precision(15);\n            out << \"xe_serve_scheduler_start_seconds_total \""),
    ("queue sum precision 12 -> 15", "const auto old_precision = out.precision(12);\n            out << \"xe_serve_scheduler_queue_seconds_sum", "const auto old_precision = out.precision(15);\n            out << \"xe_serve_scheduler_queue_seconds_sum"),
    ("HELP: non-finite sentence dropped", "(not_blocked: no admission stop happened while it was queued); a non-finite duration is recorded as 0.\\n\"", "(not_blocked: no admission stop happened while it was queued).\\n\""),
    ("HELP: pre-slot exclusion dropped", "Excludes work done before the slot is given, such as the \"", "Excludes the \""),
    ("queue_ms offset by 0.04", "std::isfinite(f.queue_ms) && f.queue_ms > 0 ? f.queue_ms : 0.0", "std::isfinite(f.queue_ms) && f.queue_ms > 0 ? f.queue_ms + 0.04 : 0.0"),
    ("HELP: starting pre-slot sentence dropped", "\"Work done before the slot is given (including the prefix-cache lookup and a Tier-3 disk read) is not counted here.\\n\"", "\"\\n\""),
    ("HELP: queue_seconds work list dropped", "among other work done before the slot is given: the image probe, live-slot matching, the KV admission check \"\n               \"and the prefix-cache lookup, such as a Tier-3 disk read), by", "among other work done before the slot is given), by"),
    ("HELP: pending wording changed", "Requests in the scheduler queue, not yet given a slot.", "Requests waiting."),
    ("queue_ms buffer 32 -> 8", "char ms[32];", "char ms[8];"),
    ("queue_ms scaled by 1.00001", "f.queue_ms > 0 ? f.queue_ms : 0.0", "f.queue_ms > 0 ? f.queue_ms * 1.00001 : 0.0"),
    ("HELP: blocked counter sentence dropped", " Counts loop iterations, not requests or time.\\n\"", "\\n\""),
    ("HELP: blocked counter reasons dropped", "by reason (no_slot, kv_pool_admit).", "by reason."),
    ("HELP: free_slots reworded", "Serving slots not occupied by a request.", "Free slots."),
    ("HELP: starting waiting/running sentence dropped", "xe_serve_num_requests_waiting still counts them and xe_serve_num_requests_running does not yet. \"", "\""),
    ("HELP: not_blocked clause dropped", "(not_blocked: no admission stop happened while it was queued); a non-finite", "a non-finite"),
    ("HELP: start_seconds work list dropped", "(among other work: draining deferred work, snapshot restore into the slot, cache-miss diagnosis, drafter and \"\n               \"vision preparation), summed", "summed"),
    ("record_admitted guard < 0 -> < -0.1", "    void record_admitted(QueueWaitReason r, double seconds) {\n        if (!std::isfinite(seconds) || seconds < 0) seconds = 0;\n",
     "    void record_admitted(QueueWaitReason r, double seconds) {\n        if (!std::isfinite(seconds) || seconds < -0.1) seconds = 0;\n"),
    ("start_end guard < 0 -> < -0.1", "        starting_.fetch_sub(1, std::memory_order_relaxed);\n        if (!std::isfinite(seconds) || seconds < 0) seconds = 0;\n",
     "        starting_.fetch_sub(1, std::memory_order_relaxed);\n        if (!std::isfinite(seconds) || seconds < -0.1) seconds = 0;\n"),
    ("record_admitted guard < 0 -> < -0.01", "    void record_admitted(QueueWaitReason r, double seconds) {\n        if (!std::isfinite(seconds) || seconds < 0) seconds = 0;\n",
     "    void record_admitted(QueueWaitReason r, double seconds) {\n        if (!std::isfinite(seconds) || seconds < -0.01) seconds = 0;\n"),
    ("start_end guard < 0 -> < -0.01", "        starting_.fetch_sub(1, std::memory_order_relaxed);\n        if (!std::isfinite(seconds) || seconds < 0) seconds = 0;\n",
     "        starting_.fetch_sub(1, std::memory_order_relaxed);\n        if (!std::isfinite(seconds) || seconds < -0.01) seconds = 0;\n"),
    ("record_admitted guard < 0 -> < -1e-6", "    void record_admitted(QueueWaitReason r, double seconds) {\n        if (!std::isfinite(seconds) || seconds < 0) seconds = 0;\n",
     "    void record_admitted(QueueWaitReason r, double seconds) {\n        if (!std::isfinite(seconds) || seconds < -1e-6) seconds = 0;\n"),
    ("start_end guard < 0 -> < -1e-6", "        starting_.fetch_sub(1, std::memory_order_relaxed);\n        if (!std::isfinite(seconds) || seconds < 0) seconds = 0;\n",
     "        starting_.fetch_sub(1, std::memory_order_relaxed);\n        if (!std::isfinite(seconds) || seconds < -1e-6) seconds = 0;\n"),
    ("record_admitted guard < 0 -> < -0.25", "    void record_admitted(QueueWaitReason r, double seconds) {\n        if (!std::isfinite(seconds) || seconds < 0) seconds = 0;\n",
     "    void record_admitted(QueueWaitReason r, double seconds) {\n        if (!std::isfinite(seconds) || seconds < -0.25) seconds = 0;\n"),
    ("start_end guard < 0 -> < -0.25", "        starting_.fetch_sub(1, std::memory_order_relaxed);\n        if (!std::isfinite(seconds) || seconds < 0) seconds = 0;\n",
     "        starting_.fetch_sub(1, std::memory_order_relaxed);\n        if (!std::isfinite(seconds) || seconds < -0.25) seconds = 0;\n"),
    ("queue_ms buffer 32 -> 9", "char ms[32];", "char ms[9];"),
    ("queue_ms buffer 32 -> 12", "char ms[32];", "char ms[12];"),
    ("queue_ms offset by 0.01", "f.queue_ms > 0 ? f.queue_ms : 0.0", "f.queue_ms > 0 ? f.queue_ms + 0.01 : 0.0"),
    ("queue_ms offset by 0.005", "f.queue_ms > 0 ? f.queue_ms : 0.0", "f.queue_ms > 0 ? f.queue_ms + 0.005 : 0.0"),
    ("start seconds ceil instead of round", "start_us_.fetch_add((uint64_t)std::llround(seconds * 1e6), std::memory_order_relaxed);", "start_us_.fetch_add((uint64_t)std::ceil(seconds * 1e6), std::memory_order_relaxed);"),
    ("queue sum ceil instead of round", "sum_us_[(size_t)r].fetch_add((uint64_t)std::llround(seconds * 1e6), std::memory_order_relaxed);", "sum_us_[(size_t)r].fetch_add((uint64_t)std::ceil(seconds * 1e6), std::memory_order_relaxed);"),
    ("HELP: starting 'has not finished' -> 'has finished'", "has not \"\n               \"finished;", "has \"\n               \"finished;"),
    ("HELP: starting opening reworded", "Requests given a slot whose setup (among other work", "Requests with a slot whose setup (among other work"),
    ("HELP: start_seconds opening reworded", "Time spent between being given a slot and the end of setup", "Time spent between entering the queue and the end of setup"),
    ("HELP: start_seconds 'summed over requests' dropped", "), summed over requests. Excludes", "). Excludes"),
    ("HELP: blocked counter opening reworded", "Scheduler loop iterations that ended admission", "Scheduler loop passes that ended admission"),
    ("HELP: blocked counter 'still queued' dropped", "with requests still queued, by reason", "by reason"),
    ("HELP: queue_seconds 'to being given a slot' reworded", "to being given a slot (it includes, ", "to the first token (it includes, "),
    ("HELP: queue_seconds 'last reason' dropped", "by the last reason the request was held back \"\n", "by reason \"\n"),
    ("start seconds not summed", "start_us_.fetch_add((uint64_t)std::llround(seconds * 1e6), std::memory_order_relaxed);", ""),
]


def build_and_run(work: Path, name: str, srcs: list, runs: int = 1) -> bool:
    exe = work / name
    cmd = ["nice", "-n", "19", "g++", "-std=c++20", "-O2", "-Isrc", f"tests/{name}.cpp", *srcs, "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections", "-lpthread", "-o", str(exe)]
    if subprocess.run(cmd, cwd=work, capture_output=True).returncode != 0:
        return False  # a mutation that stops the suite compiling counts as caught
    return all(subprocess.run([str(exe)], cwd=work, capture_output=True).returncode == 0 for _ in range(runs))


def main() -> int:
    fast = "--fast" in sys.argv
    original = (ROOT / HDR).read_text()
    uncaught = 0
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copytree(ROOT / "src", work / "src")
        if (ROOT / "third_party").exists():
            shutil.copytree(ROOT / "third_party", work / "third_party")
        (work / "tests").mkdir()
        for t in ("test_queue_wait_stats", "test_http_observability"):
            shutil.copy(ROOT / "tests" / f"{t}.cpp", work / "tests")
        # the unmutated header must pass, otherwise "caught" means nothing
        for base, srcs in (("test_queue_wait_stats", []), *([] if fast else [("test_http_observability", HTTP_SRC)])):
            if not build_and_run(work, base, srcs):
                print(f"baseline {base} does not build and pass on the unmutated header; fix that first")
                return 2
        for name, old, new, *flags in MUTATIONS:
            prob = "probabilistic" in flags
            if original.count(old) != 1:
                print(f"[SKIP] {name}: pattern not found exactly once (update this script)")
                uncaught += 1
                continue
            (work / HDR).write_text(original.replace(old, new))
            caught = []
            if not build_and_run(work, "test_queue_wait_stats", [], runs=10 if prob else 1):
                caught.append("test_queue_wait_stats")
            if not fast and not build_and_run(work, "test_http_observability", HTTP_SRC):
                caught.append("test_http_observability")
            tag = "caught" if caught else ("SURVIVED (probabilistic: needs multi-core timing, not counted)" if prob else "SURVIVED")
            print(f"[{tag}] {name}: {', '.join(caught) if caught else '-'}" + (" (probabilistic)" if prob and caught else ""), flush=True)
            uncaught += (not caught) and not prob
    print(f"{len(MUTATIONS)} mutations, {uncaught} not caught")
    return 1 if uncaught else 0


if __name__ == "__main__":
    sys.exit(main())
