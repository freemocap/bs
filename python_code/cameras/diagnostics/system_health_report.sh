#!/usr/bin/env bash
# Snapshot of the lab PC's state, to track why recording performance degrades between reboots.
# Run it when no recording is going: right after a reboot, then after each recording.
#
#   sudo bash python_code/cameras/diagnostics/system_health_report.sh
#
# With sudo it also lists the kernel's largest memory caches (slabs), which shows WHICH kernel memory grows.
#
# Prints a report and appends one line per run to $HISTORY_FILE, then shows the recent history
# so you can see which numbers grow from run to run.

set -u

# Under sudo, $HOME is root's: keep using the lab user's history file.
REAL_HOME="$(getent passwd "${SUDO_USER:-$USER}" | cut -d: -f6)"
HISTORY_FILE="${HISTORY_FILE:-$REAL_HOME/recordings/basler_logs/system_health_history.tsv}"
PYTHON="${PYTHON:-python3}"

mkdir -p "$(dirname "$HISTORY_FILE")"

meminfo_kb() { awk -v key="$1:" '$1 == key {print $2}' /proc/meminfo; }
cgroup_stat() { awk -v key="$1" '$1 == key {print $2}' /sys/fs/cgroup/cgroup.stat; }

now="$(date '+%Y-%m-%d %H:%M:%S')"
uptime_h="$(awk '{printf "%.1f", $1/3600}' /proc/uptime)"

echo "=== system health report: $now (up ${uptime_h} h) ==="

# 1. Recording-related processes still alive (there should be none if no recording is running)
echo
echo "--- leftover recording processes (should be empty when not recording) ---"
leftovers="$(ps -eo pid,etimes,stat,comm,args --no-headers | awk '$4 ~ /^(ffmpeg|python|python3)$/ && $0 ~ /ffmpeg|multicamera|pylon|grab_drop/' | grep -v system_health_report)"
if [ -n "$leftovers" ]; then
    echo "  PID  AGE(s) STAT COMMAND"
    echo "$leftovers" | cut -c1-160
    n_leftover="$(echo "$leftovers" | wc -l)"
else
    echo "  none"
    n_leftover=0
fi

# 2. Kernel bookkeeping that can build up between reboots
echo
echo "--- cgroups (nr_dying_descendants growing run to run = leftover kernel bookkeeping) ---"
cgroups_live="$(cgroup_stat nr_descendants)"
cgroups_dying="$(cgroup_stat nr_dying_descendants)"
echo "  live: $cgroups_live   dying: $cgroups_dying"

echo
echo "--- kernel memory (growing run to run = memory not given back) ---"
sunreclaim_mb=$(( $(meminfo_kb SUnreclaim) / 1024 ))
percpu_mb=$(( $(meminfo_kb Percpu) / 1024 ))
pagetables_mb=$(( $(meminfo_kb PageTables) / 1024 ))
free_gb=$(( $(meminfo_kb MemAvailable) / 1024 / 1024 ))
echo "  SUnreclaim: ${sunreclaim_mb} MB   Percpu: ${percpu_mb} MB   PageTables: ${pagetables_mb} MB   available: ${free_gb} GB"

# 2a. Page cache and fragmentation. Writing hundreds of GB of video fills RAM with file cache: "available" stays
# high, but truly free memory, and especially free 2 MB blocks, run out, so every fresh allocation has to
# reclaim or compact memory first. That slows down with use and resets on reboot or after dropping caches.
echo
echo "--- page cache and fragmentation (memfree / free 2MB blocks shrinking, stalls growing = memory pressure) ---"
memfree_gb=$(( $(meminfo_kb MemFree) / 1024 / 1024 ))
cached_gb=$(( $(meminfo_kb Cached) / 1024 / 1024 ))
# /proc/buddyinfo columns 5.. are free blocks of order 0..10; order 9 = 2 MB, order 10 = 4 MB
free_2mb_gb="$(awk '{s += $14 * 2 + $15 * 4} END {printf "%.0f", s / 1024}' /proc/buddyinfo)"
vmstat_sum() { awk -v pat="$1" '$1 ~ pat {s += $2} END {print s + 0}' /proc/vmstat; }
compact_stall="$(vmstat_sum '^compact_stall$')"
alloc_stall="$(vmstat_sum '^allocstall_')"
thp_fallback="$(vmstat_sum '^thp_fault_fallback$')"
echo "  MemFree: ${memfree_gb} GB   file cache: ${cached_gb} GB   free in 2MB+ blocks: ${free_2mb_gb} GB"
echo "  since boot: compaction stalls: ${compact_stall}   reclaim stalls: ${alloc_stall}   huge page fallbacks: ${thp_fallback}"

# 2b. Which kernel caches are biggest (needs root to read /proc/slabinfo)
echo
if [ -r /proc/slabinfo ]; then
    echo "--- largest kernel caches (run to run, look for one that keeps growing; iova/iommu = IOMMU mappings) ---"
    awk 'NR > 2 {printf "%10.1f MB  %s\n", $3 * $4 / 1048576, $1}' /proc/slabinfo | sort -rn | head -8
    iommu_slab_mb="$(awk 'NR > 2 && $1 ~ /iova|iommu/ {s += $3 * $4} END {printf "%.1f", s / 1048576}' /proc/slabinfo)"
    echo "  IOMMU-related caches total: ${iommu_slab_mb} MB"
else
    echo "--- largest kernel caches: run with sudo to see these ---"
    iommu_slab_mb="n/a"
fi

# 3. Memory speed: the copy that needs fresh memory is the one that got slow
echo
echo "--- memory copy speed (1 MB) ---"
copy_times="$("$PYTHON" - <<'EOF'
import time
import numpy as np
a = np.ones(1 << 20, np.uint8)
t = time.perf_counter(); [a.copy() for _ in range(2000)]; fresh = (time.perf_counter() - t) / 2
b = np.empty_like(a)
t = time.perf_counter(); [np.copyto(b, a) for _ in range(2000)]; reuse = (time.perf_counter() - t) / 2
print(f"{fresh:.3f} {reuse:.3f}")
EOF
)"
copy_fresh="${copy_times% *}"
copy_reuse="${copy_times#* }"
echo "  into fresh memory: ${copy_fresh} ms   into existing memory: ${copy_reuse} ms"
echo "  (fresh well above ~0.5 ms, or existing above ~0.05 ms, = machine in its slow state)"

# 4. Things that reset on reboot and matter for recording
echo
echo "--- settings ---"
governor="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo '?')"
ftdi_latency="$(cat /sys/bus/usb-serial/devices/ttyUSB0/latency_timer 2>/dev/null || echo 'n/a')"
echo "  CPU governor: $governor (should be performance)   ttyUSB0 latency_timer: $ftdi_latency (should be 1 if you use that device)"
thp_enabled="$(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null)"
thp_defrag="$(cat /sys/kernel/mm/transparent_hugepage/defrag 2>/dev/null)"
echo "  huge pages enabled: $thp_enabled   defrag: $thp_defrag"
echo "  zone_reclaim_mode: $(cat /proc/sys/vm/zone_reclaim_mode) (should be 0)   min_free_kbytes: $(cat /proc/sys/vm/min_free_kbytes)"

# 5. History
header="time\tuptime_h\tleftover_procs\tcgroups_dying\tsunreclaim_mb\tpercpu_mb\tcopy_fresh_ms\tcopy_reuse_ms\tiommu_slab_mb\tmemfree_gb\tcached_gb\tfree_2mb_gb\tcompact_stall\talloc_stall\tthp_fallback"
if [ ! -f "$HISTORY_FILE" ]; then
    printf "%b\n" "$header" > "$HISTORY_FILE"
elif ! head -1 "$HISTORY_FILE" | grep -q thp_fallback; then
    sed -i "1s/.*/$header/" "$HISTORY_FILE"  # older files lack the newest column
fi
printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$now" "$uptime_h" "$n_leftover" "$cgroups_dying" "$sunreclaim_mb" "$percpu_mb" "$copy_fresh" "$copy_reuse" "$iommu_slab_mb" "$memfree_gb" "$cached_gb" "$free_2mb_gb" "$compact_stall" "$alloc_stall" "$thp_fallback" >> "$HISTORY_FILE"
# keep the file owned by the lab user, so runs without sudo can still append to it
[ -n "${SUDO_USER:-}" ] && chown "$SUDO_USER": "$HISTORY_FILE"

echo
echo "--- recent history ($HISTORY_FILE) ---"
{ head -1 "$HISTORY_FILE"; tail -n +2 "$HISTORY_FILE" | tail -10; } | column -t -s $'\t'
