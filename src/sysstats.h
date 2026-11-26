// sysstats: macOS memory / CPU counters used for per-token reporting.
#pragma once

#include <mach/mach.h>
#include <sys/resource.h>
#include <unistd.h>

#include <cstdint>

struct SysSnapshot {
    vm_statistics64_data_t vm{};
    uint64_t faults = 0;       // this process
    double user_s = 0, sys_s = 0;

    static SysSnapshot take() {
        SysSnapshot s;
        mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
        host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &s.vm, &n);
        task_events_info_data_t ev{};
        n = TASK_EVENTS_INFO_COUNT;
        task_info(mach_task_self(), TASK_EVENTS_INFO, (task_info_t) &ev, &n);
        s.faults = (uint64_t) ev.faults;
        rusage ru{};
        getrusage(RUSAGE_SELF, &ru);
        s.user_s = ru.ru_utime.tv_sec + ru.ru_utime.tv_usec / 1e6;
        s.sys_s = ru.ru_stime.tv_sec + ru.ru_stime.tv_usec / 1e6;
        return s;
    }
};

inline double page_mb(uint64_t pages) { return pages * (double) getpagesize() / 1e6; }
