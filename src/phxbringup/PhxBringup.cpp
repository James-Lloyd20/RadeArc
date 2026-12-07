//
//  PhxBringup.cpp — Phoenix (Radeon 780M, 1002:1900) and Phoenix 2 (Radeon 740M, 1002:15C8) bring-up kext, step E1.
//  The chip is told from its IP discovery table (identifyChip, rdna3_chip_profile), not from the PCI id.
//
//  Publishes the service the RADV Darwin backend opens (class PhxBringup, user client type 'N48N')
//  and answers ABI v1 selectors 0..8 with the same rules as Mesa's in-process mock kext
//  (src/amd/common/darwin/ac_darwin_mock.c): buffers are kernel/user shared system memory,
//  GPU VA mappings are bookkeeping only, and Submit retires at once without touching the GPU.
//  E1 proves the IOKit transport end to end; E3/E4 put the GPU behind the same calls.
//
//  Boot-arg -phxbringupoff disables it; -phxoff disables it and the rest of the driver (PhxAccel, phxboot). ReadRegs (MMIO read) is root-only; nothing else touches hardware.
//

#include <IOKit/IOService.h>
#include <IOKit/IOUserClient.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/pci/IOPCIDevice.h>
#include <libkern/OSAtomic.h>
#include <pexpert/pexpert.h>
#include <sys/sysctl.h>
#include <sys/proc.h>
#include <kern/clock.h>

#include "PhxNativeABI.h"
#include "rdna3_chip_profile.h"
#include "phx_dcn_i2c.h"
#include "phx_kcopy_abi.h"   // build 49: kernelGpuCopy

#define PHX_KEXT_BUILD 51u

// debug.phxbos_flush: how a client's BOs are made coherent around each submission and each completed wait.
// 2 = clflush every line (the bring-up way), 1 = clflushopt (the same lines, pipelined), 0 = none (the GPU maps system
// memory snooped, kPteSysFlags). With clflush, WindowServer spent ~73% of its CPU here and composited ~13 fps; with
// none, 41 fps and no artifacts (2026-10-20), hence the default.
static int gBosFlush = 0;
// debug.phxbo_task_alloc (default 1): a BO's pages are allocated in the client's own address space and wired, as host
// imports are, instead of in the kernel's. WindowServer aborted after ~30 minutes with a kernel allocation refused for
// lack of space (KERN_NO_SPACE in vm_map_enter, 2026-11-04) while about 1 GiB of BOs (WindowServer, browser and
// Electron GPU processes, debug.phxbo_clients) each held a kernel mapping. The kernel reads none of a BO but a fence it
// writes, which gets a kernel mapping on first use (kernelView). 0 = the earlier kernel allocation, for new BOs.
static int gBoTaskAlloc = 1;
static volatile UInt32 gBoTaskAllocFail;
static volatile SInt64 gBosFlushBytes;
SYSCTL_INT(_debug, OID_AUTO, phxbos_flush, CTLFLAG_RW | CTLFLAG_LOCKED, &gBosFlush, 0,
           "BO cache maintenance per submit/wait: 0 none, 1 clflushopt, 2 clflush");
SYSCTL_QUAD(_debug, OID_AUTO, phxbos_flush_bytes, CTLFLAG_RD | CTLFLAG_LOCKED, (SInt64 *)&gBosFlushBytes,
            "bytes of BOs flushed from the CPU caches");
// debug.phxbo_*: why BO creation or mapping was refused, and the most handles/mappings one client has held, so a
// table that fills up shows here instead of only as "Failed to allocate MTLTexture" in WindowServer.
static volatile UInt32 gBoHandlesFull, gBoMapsFull, gBoNoMem, gBoPeakHandles, gBoPeakMaps;
SYSCTL_UINT(_debug, OID_AUTO, phxbo_handles_full, CTLFLAG_RD | CTLFLAG_LOCKED, (unsigned int *)&gBoHandlesFull, 0,
            "BO creations refused: all handles in use");
SYSCTL_UINT(_debug, OID_AUTO, phxbo_maps_full, CTLFLAG_RD | CTLFLAG_LOCKED, (unsigned int *)&gBoMapsFull, 0,
            "GPU VA mappings refused: mapping table full");
SYSCTL_UINT(_debug, OID_AUTO, phxbo_nomem, CTLFLAG_RD | CTLFLAG_LOCKED, (unsigned int *)&gBoNoMem, 0,
            "BO creations refused: pool budget or memory");
SYSCTL_INT(_debug, OID_AUTO, phxbo_task_alloc, CTLFLAG_RW | CTLFLAG_LOCKED, &gBoTaskAlloc, 0,
           "1 = BO pages in the client's address space, wired (no kernel mapping); 0 = in the kernel's");
SYSCTL_UINT(_debug, OID_AUTO, phxbo_task_alloc_fail, CTLFLAG_RD | CTLFLAG_LOCKED, (unsigned int *)&gBoTaskAllocFail, 0,
            "BOs that fell back to the kernel allocation (client-space allocation or wiring failed)");
SYSCTL_UINT(_debug, OID_AUTO, phxbo_peak_handles, CTLFLAG_RD | CTLFLAG_LOCKED, (unsigned int *)&gBoPeakHandles, 0,
            "most BO handles one client has held");
SYSCTL_UINT(_debug, OID_AUTO, phxbo_peak_maps, CTLFLAG_RD | CTLFLAG_LOCKED, (unsigned int *)&gBoPeakMaps, 0,
            "most GPU VA mappings one client has held");
static unsigned int gHostCapMb = 8192;
static volatile UInt32 gHostNoMem, gHostWireFail, gVmMapFail, gHostMbNow, gHostMbPeak;
static volatile SInt64 gHostBytes;
SYSCTL_UINT(_debug, OID_AUTO, phxbo_host_cap_mb, CTLFLAG_RW | CTLFLAG_LOCKED, &gHostCapMb, 0,
            "host-import budget per client, MiB");
SYSCTL_UINT(_debug, OID_AUTO, phxbo_host_nomem, CTLFLAG_RD | CTLFLAG_LOCKED, (unsigned int *)&gHostNoMem, 0,
            "host imports refused: over the per-client budget");
SYSCTL_UINT(_debug, OID_AUTO, phxbo_host_wire_fail, CTLFLAG_RD | CTLFLAG_LOCKED, (unsigned int *)&gHostWireFail, 0,
            "host imports refused: pages could not be wired");
SYSCTL_UINT(_debug, OID_AUTO, phxbo_vmmap_fail, CTLFLAG_RD | CTLFLAG_LOCKED, (unsigned int *)&gVmMapFail, 0,
            "GPU VA mappings that failed in the page tables");
SYSCTL_UINT(_debug, OID_AUTO, phxbo_host_mb, CTLFLAG_RD | CTLFLAG_LOCKED, (unsigned int *)&gHostMbNow, 0,
            "host-imported MiB now, all clients");
SYSCTL_UINT(_debug, OID_AUTO, phxbo_host_mb_peak, CTLFLAG_RD | CTLFLAG_LOCKED, (unsigned int *)&gHostMbPeak, 0,
            "most host-imported MiB at once, all clients");
// debug.phxbo_host_ro (default 0): the read-only fallback of build 40. With it WindowServer's GPU hung within a minute
// (watchdog: nvmtl.execution spinning in the kext's fence wait, 2026-11-02): those pages are not only read by the GPU.
// Off, a read-only IOSurface import fails as in build 39 and Metal copies it instead, which worked.
static unsigned int gHostRo = 0;
SYSCTL_UINT(_debug, OID_AUTO, phxbo_host_ro, CTLFLAG_RW | CTLFLAG_LOCKED, &gHostRo, 0,
            "1 = wire read-only host imports for device reads (experimental, hung the GPU)");
static volatile UInt32 gHostReadOnly, gHostWireErr, gHostWireErrRo;
SYSCTL_UINT(_debug, OID_AUTO, phxbo_host_readonly, CTLFLAG_RD | CTLFLAG_LOCKED, (unsigned int *)&gHostReadOnly, 0,
            "host imports wired read-only (the caller's pages are read-only)");
SYSCTL_UINT(_debug, OID_AUTO, phxbo_host_wire_err, CTLFLAG_RD | CTLFLAG_LOCKED, (unsigned int *)&gHostWireErr, 0,
            "IOReturn of the last read-write wiring that failed");
SYSCTL_UINT(_debug, OID_AUTO, phxbo_host_wire_err_ro, CTLFLAG_RD | CTLFLAG_LOCKED, (unsigned int *)&gHostWireErrRo, 0,
            "IOReturn of the last read-only wiring that failed");
// debug.phxbo_clients: who holds the BOs. WindowServer aborted after 30 minutes on a kernel mapping refused for lack of
// space, with IOBufferMemoryDescriptors (one per BO) growing by ~65 a minute (2026-11-04); this tells which process
// keeps them. One slot per open client: pid, name, live handles and bytes, BOs created and freed since it opened.
struct PhxClientStat { volatile SInt32 pid; char name[20]; volatile SInt32 handles; volatile SInt64 bytes; volatile SInt64 creates, frees; };
static PhxClientStat gClientStat[32];
static int phxClientSlotTake() {
    const int pid = proc_selfpid();
    for (int i = 0; i < 32; i++)
        if (OSCompareAndSwap(0, (UInt32)(pid ? pid : -1), (volatile UInt32 *)&gClientStat[i].pid)) {
            gClientStat[i].handles = 0; gClientStat[i].bytes = 0; gClientStat[i].creates = 0; gClientStat[i].frees = 0;
            proc_selfname(gClientStat[i].name, sizeof gClientStat[i].name);
            return i;
        }
    return -1;
}
static int phxboClientsSysctl SYSCTL_HANDLER_ARGS {
    char buf[1600];
    size_t n = 0;
    SInt64 th = 0, tb = 0;
    n += snprintf(buf + n, sizeof buf - n, "\n  pid name                 live   MiB    created      freed");
    for (int i = 0; i < 32 && n < sizeof buf - 80; i++) {
        const PhxClientStat &c = gClientStat[i];
        if (!c.pid) continue;
        th += c.handles; tb += c.bytes;
        n += snprintf(buf + n, sizeof buf - n, "\n%5d %-20s %5d %5lld %10lld %10lld", (int)c.pid, c.name, (int)c.handles,
                      (long long)(c.bytes >> 20), (long long)c.creates, (long long)c.frees);
    }
    if (n < sizeof buf - 60)
        n += snprintf(buf + n, sizeof buf - n, "\n  all clients: %lld live BOs, %lld MiB", (long long)th, (long long)(tb >> 20));
    return sysctl_handle_string(oidp, buf, n + 1, req);
}
SYSCTL_PROC(_debug, OID_AUTO, phxbo_clients, CTLTYPE_STRING | CTLFLAG_RD | CTLFLAG_LOCKED, nullptr, 0, phxboClientsSysctl, "A",
            "per open client: pid, name, live BOs, MiB, BOs created and freed");

static void notePeak(volatile UInt32 *peak, UInt32 v);
static void hostBytes(SInt64 delta) {
    const SInt64 now = OSAddAtomic64(delta, &gHostBytes) + delta;
    gHostMbNow = (UInt32)(now > 0 ? now >> 20 : 0);
    notePeak(&gHostMbPeak, gHostMbNow);
}
static void notePeak(volatile UInt32 *peak, UInt32 v) {
    UInt32 old = *peak;
    while (v > old && !OSCompareAndSwap(old, v, peak))
        old = *peak;
}
// VCN 4.0.2 (video decode). debug.phxvcn=1 adopts the VCN0 unified ring a user-space bring-up left running (ring and
// fence in VRAM: the fence page follows the 4 KiB ring), 2 runs a ring test from the kext, 0 forgets the ring.
// debug.phxmmvm=1 turns MMHUB VM translation on with the values Linux programs on this chip (the firmware leaves MMHUB
// physical-only, MX_L1_TLB_CNTL 0x501), so that VCN can reach a client's virtual addresses: contexts 8..15 get the same
// page-table roots as the GC hub when vmBind lends a VMID. 0 puts the firmware values back. Ported from Vermilion's
// phx_vcn_mmhub.cpp (MIT); MMHUB 3.0.1 has the register offsets of MMHUB 3.0.0, VCN 4.0.2 those of VCN 4.0.0.
class PhxBringup;
static PhxBringup *gPhx;
static constexpr uint32_t kVcnPowerStatus = 0x7e02, kVcnStatus = 0x7f43, kVcnRbBaseLo = 0x7eea, kVcnRbBaseHi = 0x7eeb,
                          kVcnRbSize = 0x7eec, kVcnRbEnable = 0x7e85, kVcnRbRptr = 0x7eac, kVcnRbWptr = 0x7ead;
static constexpr uint32_t kVcnRingDw = 0x400;
static constexpr uint32_t kMmL2Cntl = 0x1A700, kMmL2Cntl2 = 0x1A701, kMmL2Cntl3 = 0x1A702, kMmL2Status = 0x1A703,
                          kMmFaultCntl2 = 0x1A709, kMmFaultStatus = 0x1A70C, kMmFaultAddrLo = 0x1A70D, kMmFaultAddrHi = 0x1A70E,
                          kMmFaultDefLo = 0x1A70F, kMmFaultDefHi = 0x1A710, kMmIdApLowLo = 0x1A712, kMmL2Cntl4 = 0x1A718,
                          kMmBankSel = 0x1A71B, kMmL2Cntl5 = 0x1A71E, kMmCtx0Cntl = 0x1A740, kMmEng0Sem = 0x1A751,
                          kMmEng17Sem = 0x1A762, kMmEng17Req = 0x1A774, kMmEng17Ack = 0x1A786, kMmEng0RangeLo = 0x1A787,
                          kMmCtx0BaseLo = 0x1A7AB, kMmCtx0StartLo = 0x1A7CB, kMmCtx0EndLo = 0x1A7EB, kMmSysapDefLsb = 0x1A8D8,
                          kMmSysapDefMsb = 0x1A8D9, kMmMxL1TlbCntl = 0x1A8F3;
static int gVcnOn = 0, gMmvmOn = 0;
static uint32_t gVcnWptr, gVcnTestsOk, gVcnTestsFail, gVcnLastUs, gVcnLastErr;
static IOLock *gVcnLock;
static uint32_t gMmvmSaved[10], gMmvmBad, gMmvmFlushTimeouts, gMmvmFlushMaxUs, gMmvmFlushes;
static uint32_t gMmvmFlushSkipped;
// debug.phx_mmflush_all=1: MMHUB is invalidated with every GC invalidation again (builds 38 to 45)
static int gMmFlushAll = 0;
SYSCTL_INT(_debug, OID_AUTO, phx_mmflush_all, CTLFLAG_RW | CTLFLAG_LOCKED, &gMmFlushAll, 0,
           "1: invalidate MMHUB for every context, not only those VCN has run in");
static IOBufferMemoryDescriptor *gMmDummy;
static volatile SInt64 gVcnSubmits;
static uint64_t gVcnSubAbs[64];                     // when each VCN ring entry was queued
static volatile SInt32 gVcnStuck, gVcnStuckCount;   // a VCN job older than 2 s: it stops holding the GFX waits back
// A VCN submission whose fence never appeared although the ring went idle (RPTR == WPTR): seen twice on 2026-11-25
// about a minute into an AV1 stream. The queue is then taken as finished up to gVcnForced, so the client's wait ends
// and decoding goes on, instead of the queue being marked stuck for good.
static uint64_t gVcnForced, gVcnLostSeq;
static uint32_t gVcnLostFence, gVcnLostFences, gVcnLostAgeMs;
static uint32_t gVcnMaxPendMs;   // the longest a VCN submission was seen unfinished
// debug.phx_faultdef (default 1): when the gfx queue is adopted, the GFX hub gets what Linux gives it
// (gfxhub_v3_0_3_init_system_aperture_regs + set_fault_enable_default): a wired, zeroed 4 KiB system page as
// GCVM_L2_PROTECTION_FAULT_DEFAULT_ADDR and the eleven *_ENABLE_DEFAULT bits. The bring-up leaves FAULT_CNTL at 0x2:
// an access that faults in a user VMID is then redirected nowhere and never completes, which stops the whole GFX
// engine (2026-11-25: one client's unmapped IB froze WindowServer behind it; Vermilion b126 saw the same on Navi 31).
// debug.phx_gcfault_stat shows the registers and the last fault.
static constexpr uint32_t kRegFaultCntl = 0x2824, kRegFaultStatus = 0x2828, kRegFaultAddrLo = 0x2829, kRegFaultAddrHi = 0x282A,
                          kRegFaultDefLo = 0x282B, kRegFaultDefHi = 0x282C;
static constexpr uint32_t kFaultEnableDefault = 0x00001FFCu;
static int gFaultDef = 1;
// debug.phx_wait_us: how long a WAITSEQ sleeps between two looks at the fences (0 = spin, the old first millisecond)
static int gWaitUs = 250;
static IOLock *gWaitLock;
static char gWaitEvent;
SYSCTL_INT(_debug, OID_AUTO, phx_wait_us, CTLFLAG_RW | CTLFLAG_LOCKED, &gWaitUs, 0,
           "microseconds a fence wait sleeps between polls (0: spin 50 us at a time)");
// GC TLB invalidation (engine 17): how often the ack bit was already set when the request was written, how often it
// did not come within the bound, and the longest wait
static volatile SInt32 gInvCount, gInvStaleAck, gInvTimeouts, gRingFlushes;
// debug.phx_ringflush (default 1): compute submissions flush their VMID in the ring when its tables changed
static int gRingFlush = 1;
SYSCTL_INT(_debug, OID_AUTO, phx_ringflush, CTLFLAG_RW | CTLFLAG_LOCKED, &gRingFlush, 0,
           "1: in-ring VM flush on the compute queue (gfx_v11_0_ring_emit_vm_flush)");
static uint32_t gInvMaxUs;
static IOBufferMemoryDescriptor *gFaultPage;
static uint32_t gFaultDefApplied;
SYSCTL_INT(_debug, OID_AUTO, phx_faultdef, CTLFLAG_RW | CTLFLAG_LOCKED, &gFaultDef, 0,
           "1: give the GFX hub a protection-fault default page when the gfx queue is adopted");
// debug.phx_vmwalk: the kext's own page-table walk for (debug.phx_vmwalk_vmid, debug.phx_vmwalk_va), next to what the
// hub has for that VMID: tells a missing mapping (software) from a translation the hardware does not see
static int gWalkVmid = 0;
static SInt64 gWalkVa = 0;
SYSCTL_INT(_debug, OID_AUTO, phx_vmwalk_vmid, CTLFLAG_RW | CTLFLAG_LOCKED, &gWalkVmid, 0, "hardware VMID for debug.phx_vmwalk");
SYSCTL_QUAD(_debug, OID_AUTO, phx_vmwalk_va, CTLFLAG_RW | CTLFLAG_LOCKED, &gWalkVa, "GPU VA for debug.phx_vmwalk");
static int phxVmWalkSysctl SYSCTL_HANDLER_ARGS;
SYSCTL_PROC(_debug, OID_AUTO, phx_vmwalk, CTLTYPE_STRING | CTLFLAG_RD | CTLFLAG_LOCKED, nullptr, 0, phxVmWalkSysctl, "A",
            "page-table walk of debug.phx_vmwalk_va in the context bound to debug.phx_vmwalk_vmid");
static int phxGcFaultStatSysctl SYSCTL_HANDLER_ARGS;
SYSCTL_PROC(_debug, OID_AUTO, phx_gcfault_stat, CTLTYPE_STRING | CTLFLAG_RD | CTLFLAG_LOCKED, nullptr, 0, phxGcFaultStatSysctl, "A",
            "GFX hub protection fault registers");
static int phxVcnSysctl SYSCTL_HANDLER_ARGS;
static int phxVcnStatSysctl SYSCTL_HANDLER_ARGS;
static int phxMmvmSysctl SYSCTL_HANDLER_ARGS;
static int phxMmvmStatSysctl SYSCTL_HANDLER_ARGS;
SYSCTL_PROC(_debug, OID_AUTO, phxvcn, CTLTYPE_INT | CTLFLAG_RW | CTLFLAG_LOCKED, nullptr, 0, phxVcnSysctl, "I",
            "1 adopts the VCN0 ring a user-space bring-up left running, 2 runs a ring test, 0 forgets it");
SYSCTL_PROC(_debug, OID_AUTO, phxvcn_stat, CTLTYPE_STRING | CTLFLAG_RD | CTLFLAG_LOCKED, nullptr, 0, phxVcnStatSysctl, "A",
            "VCN0 ring state");
SYSCTL_PROC(_debug, OID_AUTO, phxmmvm, CTLTYPE_INT | CTLFLAG_RW | CTLFLAG_LOCKED, nullptr, 0, phxMmvmSysctl, "I",
            "1 turns MMHUB VM translation on for VCN, 0 restores the firmware's physical-only mode");
SYSCTL_PROC(_debug, OID_AUTO, phxmmvm_stat, CTLTYPE_STRING | CTLFLAG_RD | CTLFLAG_LOCKED, nullptr, 0, phxMmvmStatSysctl, "A",
            "MMHUB VM state (never reads the semaphore registers)");
static volatile UInt32 gSysctlUp;

// psp_gfx_rb_frame (64 B) — the ring entry the PSP reads. Only 5 fields are set; the rest stay zero
// (Linux amdgpu_psp.c:3485: a non-zero cmd_buf_size makes the PSP silently drop the frame).
struct PhxGfxRbFrame {
    uint32_t cmd_buf_addr_lo, cmd_buf_addr_hi, cmd_buf_size;
    uint32_t fence_addr_lo, fence_addr_hi, fence_value;
    uint32_t sid_lo, sid_hi;
    uint8_t vmid, frame_type, reserved1[2];
    uint32_t reserved2[7];
} __attribute__((packed));
static_assert(sizeof(PhxGfxRbFrame) == 64, "PhxGfxRbFrame must be 64 B");

// GB_ADDR_CONFIG RADV is told before the GPU runs (once it runs, the register is read: Linux gfx_v11_0_gpu_early_init
// reads it too). Phoenix: Mesa amdgpu_devices.c canned "phoenix" table (upstream's constant). Phoenix 2: measured on the
// Ryzen 5 8500G (RADV GB_ADDR_CONFIG, hardware/dumps/b650m_8500g/radv-info.txt).
static uint32_t gbAddrConfigBeforeBringup(rdna3::PhxChip c) { return c == rdna3::PhxChip::Phoenix1 ? 0x242u : 0x142u; }

// Pools reported to RADV. E1 backs every BO with system memory, so these are budgets, not hardware:
// BAR0 is 256 MiB on this machine, the UMA carve-out 6 GiB.
// build 47: 1 GiB (was 256 MiB). WindowServer hit the 256 MiB wall with a 4K video wallpaper + App Store + Safari:
// "colour image: VRAM full" -> "Failed to allocate MTLTexture" ~26/s, then CoreDisplay abort (Victus 740M, 2026-12-02).
static constexpr uint64_t kVisTotal = 1024ull << 20;
static constexpr uint64_t kHiTotal = 1536ull << 20;
static constexpr uint64_t kGttCap = 1024ull << 20;   // build 47: was 512 MiB
static constexpr uint64_t kGttMaxBo = 256ull << 20;
static constexpr uint64_t kHostMaxBo = 1024ull << 20;   // one host import
// host imports per client: debug.phxbo_host_cap_mb (default 8 GiB). WindowServer imports its IOSurfaces this way; the
// fixed 4 GiB of builds <= 38 was the likely wall behind its "Failed to allocate MTLTexture" floods (2026-11-01).
static constexpr uint64_t kVaMask = (1ull << 48) - 1;
// GPU VA mappings per client. WindowServer on the 740M ran out of the earlier 4096 (with the 4095 BO handles): every
// MTLTexture allocation failed, 64x64 included, the desktop flickered and WindowServer crashed (2026-11-01).
static constexpr int kMaxMaps = 16384;

static bool vaCanonical(uint64_t va) {
    uint64_t top = va >> 47;
    return top == 0 || top == 0x1FFFF;
}

class PhxBringup : public IOService {
    OSDeclareDefaultStructors(PhxBringup)
public:
    bool start(IOService *provider) override;
    void stop(IOService *provider) override;
    IOReturn setPowerState(unsigned long state, IOService *whatDevice) override;
    IOReturn newUserClient(task_t owningTask, void *securityID, UInt32 type, IOUserClient **handler) override;

    bool claimSession();
    void releaseSession();
    IOReturn readRegs(uint32_t first, uint32_t count, uint32_t *out);
    IOReturn vramRead(uint32_t byteOff, uint32_t count, uint32_t *out);
    IOReturn writeReg(uint32_t reg, uint32_t value, uint32_t *readback, bool noReadback = false);
    // The monitor's EDID over DDC1 (phx_dcn_i2c.h). Thread context only (polls with IODelay, every wait bounded).
    IOReturn readEdid(uint8_t out[256], uint32_t *len, uint32_t *result);
    IOReturn vramWrite(uint32_t byteOff, uint32_t value);
    IOReturn doorbellWrite(uint64_t byteOff, uint64_t value);
    IOReturn sysMem(uint64_t op, uint64_t a, uint64_t b, uint64_t *out0, uint64_t *out1);
    IOReturn smuMessage(uint32_t msg, uint32_t arg, uint32_t *resp, uint32_t *argAfter);
    IOReturn pspRing(uint32_t op, uint64_t carveOffset, uint64_t out[4]);
    IOReturn pspSubmit(uint32_t cmdId, uint64_t out[4]);
    IOReturn fwStage(uint32_t dstOffset, const void *bytes, uint32_t len);
    IOReturn loadIpFw(uint32_t fwType, uint32_t fwBufOffset, uint32_t size, uint64_t out[4]);
    IOReturn pspCtl(uint32_t op, uint32_t arg, uint64_t out[4]);
    IOReturn pspRaw(uint32_t cmdId, const uint32_t words[6], uint64_t out[4]);
    bool debugEnabled() const { return debug; }
    // The chip, from the IP discovery table (rdna3_chip_profile): nullptr = unknown, nothing but reads is allowed.
    const rdna3::ChipProfile *chipProfile() const { return chip; }
    // Commands that write the GPU (PSP, SMU, registers, VRAM, doorbells, queues, the claim) are refused unless the chip
    // is known. Phoenix 2 bring-up (phxfw firmware plan, TOC/TMR as Linux, mesboot layout from the carve-out) has not run
    // on hardware yet, so it is opt-in: the boot-arg -phxp2 enables it, without it Phoenix 2 stays read-only.
    bool hwWritesAllowed() const {
        return chip && (chip->chip == rdna3::PhxChip::Phoenix1 || (chip->chip == rdna3::PhxChip::Phoenix2 && p2OptIn));
    }
    uint32_t gbAddrConfig() const;
    uint32_t gcVersion() const {
        return chip ? (uint32_t(chip->gc.major) << 16) | (uint32_t(chip->gc.minor) << 8) | chip->gc.revision : 0;
    }
    // E8: GPU execution. The userspace bring-up maps MES queues (compute = 0, gfx = 1) and hands them over (adoptQueue);
    // user BOs are then mapped into the VMID 8 page table and SUBMIT writes INDIRECT_BUFFERs into the queue's ring.
    IOReturn adoptQueue(const uint64_t in[6]);
    IOReturn claimAccel();
    bool gpuReady() const { return gq[0].ready || gq[1].ready; }
    // one GPUVM context (VMID 8..15) per client process: RADV instances allocate VAs independently
    uint32_t vmidAlloc();
    void vmidFree(uint32_t vmid, uint64_t lastSeq);
    IOReturn vmMap(uint32_t vmid, uint64_t va, IOMemoryDescriptor *md, uint64_t off, uint64_t size, bool writable = true);
    IOReturn vmUnmap(uint32_t vmid, uint64_t va, uint64_t size);
    IOReturn gpuSubmit(uint32_t vmid, bool gfx, const uint64_t *ibVa, const uint32_t *ibDw, uint32_t n, uint64_t *seq);
    uint64_t gpuRetired() const { return gpuRetiredMask(7); }
    // the same over a subset of the queues (bit 0 compute, 1 gfx, 2 VCN): a client waits only on queues it used, so
    // a slow video job no longer holds WindowServer's waits back
    uint64_t gpuRetiredMask(uint32_t qmask) const;
    void faultDefaultOn();
    int gcFaultStat(char *b, size_t n);
    int vmWalk(char *b, size_t n);
    int vcnCtl(int v);
    int vcnStat(char *b, size_t n);
    int mmvmCtl(int v);
    int mmvmStat(char *b, size_t n);
    IOReturn gpuSubmitVcn(uint32_t vmid, const uint64_t *ibVa, const uint32_t *ibDw, uint32_t n, uint64_t *seq);
    bool vcnSubmitReady() const;
    bool vcnPowered() const { return mmio && rreg(kVcnPowerStatus) != 0xFFFFFFFFu; }
    // build 49: a frame copied into the scan-out by the GPU for PhxAMDFB (phx_kcopy_abi.h)
    using IOService::callPlatformFunction;
    IOReturn callPlatformFunction(const OSSymbol *fn, bool wait, void *p1, void *p2, void *p3, void *p4) override;
    IOReturn kernelGpuCopy(PhxKCopyReq *r);

private:
    IOReturn vmMapPhys(uint32_t vmid, uint64_t va, uint64_t phys, uint64_t size, uint64_t flags);
    // kernelGpuCopy's own GPU context: one IB page, the scan-out (mapped once), the source frame (mapped per call)
    IOLock *kcLock{nullptr};
    uint32_t kcCtx{0};
    IOBufferMemoryDescriptor *kcIb{nullptr};
    uint64_t kcDstOff{~0ull}, kcDstLen{0};
    bool kcBroken{false};
    uint32_t kcLogs{0};
    uint32_t rreg(uint32_t reg) const;
    void wreg(uint32_t reg, uint32_t value) const;
    uint32_t smuPoll() const;
    bool pspWaitTos(uint32_t timeoutMs) const;
    IOReturn pspRunCmd(uint32_t cmdId, const uint32_t *unionWords, uint32_t nWords, uint64_t out[4]);
    void hdpFlush() const;
    void mmhubFlush(uint32_t vmid) const;
    void vcnForget();
    void readFbLayout();
    void identifyChip();
    void clearRing();

    IOPCIDevice *pci{nullptr};
    IOMemoryMap *mmio{nullptr};
    const rdna3::ChipProfile *chip{nullptr};
    bool pmJoined{false};   // PMinit/joinPMtree done (Phoenix 2): the PCI device is held on
    rdna3::ChipRegs cr{};   // valid when chip is set
    IOLock *smuLock{nullptr};
    // UMA carve-out ("VRAM"): GPU MC address range and the system physical address behind it.
    uint64_t fbMcBase{0}, fbSize{0}, fbPhys{0};
    // BAR0 framebuffer aperture: the CPU window into the first fbAperLen bytes of VRAM. It is an MMIO
    // region above system RAM (phys 0x8_2040_0000 here, 256 MiB), so CPU writes through it reach the
    // GPU's local memory and never the macOS heap. This is how the PSP ring is initialised.
    IOMemoryMap *fbAper{nullptr};
    IOMemoryMap *doorbellMap{nullptr}; // BAR2: doorbell aperture (2 MiB)
    IOBufferMemoryDescriptor *sysBuf{nullptr}; // debug: physically contiguous system memory for GPU VM experiments
    uint64_t fbAperPhys{0}, fbAperLen{0};
    // MMIO dword to write 0 to for an HDP flush (0 if the NBIO remap register was implausible).
    uint32_t hdpFlushDword{0};
    // PSP KM ring (debug selector 101): MC address once created, else 0. The GPCOM command + fence buffers
    // (selector 103) live just above the ring in VRAM; offsets are VRAM byte offsets, Mc the matching MC address.
    uint64_t ringMc{0}, ringOff{0};
    uint64_t cmdOff{0}, cmdMc{0}, fenceOff{0}, fenceMc{0};
    uint32_t fenceCounter{0};
    // Firmware bring-up regions (set when the ring is created): TMR the PSP copies firmware into, and fw_buf
    // where the CPU stages ucode for LOAD_IP_FW. Offsets are VRAM byte offsets, Mc the matching MC addresses.
    uint64_t tmrOff{0}, tmrMc{0}, tmrSize{0};
    uint64_t fwBufOff{0}, fwBufMc{0}, fwBufSize{0};
    bool tmrSetUp{false};
    // E8 state: the adopted queues (ring/wb/fence are VRAM byte offsets reached through BAR0) and the VMID 8
    // page-table pool (physically contiguous system memory; page 0 is the root). Sequence numbers are global across
    // the queues; each queue's fence holds the last sequence it finished, and fseq/fend keep its outstanding
    // submissions in order (sequence, ring position after it).
    struct GpuQueue {
        bool ready, gfx, vcn;
        uint32_t ringOff, ringDw, wbOff, fenceOff;
        uint64_t dbByte, wptr, doneEnd;
        uint64_t fseq[64], fend[64];
        volatile uint32_t head, tail;
        // compute queue: the context and table generation each hardware VMID last ran with on this queue; a
        // submission that finds them changed flushes the VMID in the ring first (gpuSubmit)
        uint32_t seenCtx[8], seenGen[8];
    };
    GpuQueue gq[3]{};   // compute, gfx, VCN0 (unified ring)
    uint64_t gSeq{0};
    // The newest sequence whose queue entry is in place. gpuRetiredMask reads without the lock and used to start from
    // gSeq, which a submitter raises before it writes the entry and moves the tail: a wait that polled in between
    // saw empty queues and reported the new sequence as retired. The client then took the job for finished while it
    // had not started (video: FFmpeg reused the bitstream and command buffers of a queued decode; build 47).
    volatile uint64_t gSeqPub{0};
    uint64_t queueFence(const GpuQueue &q) const;
    IOLock *gpuLock{nullptr};
    // One GPUVM context (page tables) per client, and the eight hardware VMIDs lent to contexts at submission time,
    // as amdgpu does: a fixed VMID per client capped Metal at eight processes, and with every app allowed Metal the
    // ninth got no device (2026-10-20). A context's handle is its index + 1.
    // A context's page tables, in physically contiguous 64 KiB chunks allocated as it maps (most contexts need one or
    // two): a single 4 MiB contiguous pool per context failed once memory was fragmented. Table i is page i % 16 of
    // chunk i / 16; table 0 is the root.
    static constexpr uint32_t kPtChunkBytes = 64u << 10, kPtChunkPages = kPtChunkBytes / 4096, kPtChunks = 64;
    struct VmCtx {
        IOBufferMemoryDescriptor *chunk[kPtChunks];
        uint64_t chunkPhys[kPtChunks];
        uint64_t phys;                    // the root table
        uint32_t pages, used;
        bool busy;
        uint32_t hw;                      // the hardware VMID pointed at these tables, 0 = none
        uint32_t gen;                     // bumped whenever the tables or the VMID binding change (in-ring flush)
        bool usedVcn;                     // has submitted to VCN since it was bound: only then MMHUB needs its flushes
    };
    static constexpr uint32_t kMaxCtx = 96;
    VmCtx vm[kMaxCtx]{};
    struct HwVmid {
        uint32_t ctx;                     // handle of the context it points at, 0 = free
        uint64_t lastSeq, lastUse;        // its newest submission; when it was last bound or used
    };
    HwVmid hwv[8]{};
    uint64_t hwTick{0};
    uint32_t vmBind(uint32_t handle);
    VmCtx *vmCtx(uint32_t handle) { return handle && handle <= kMaxCtx && vm[handle - 1].busy ? &vm[handle - 1] : nullptr; }
    uint64_t *ptTable(const VmCtx &c, uint64_t phys) const;
    uint64_t ptTablePhys(VmCtx &c, uint32_t i);
    uint64_t *vmPte(VmCtx &c, uint64_t va, bool alloc);
    void vmFlushTlb(uint32_t vmid) const;
    void ringPut(GpuQueue &q, uint32_t idx, uint32_t value);
    bool debug{false};
    bool p2OptIn{false};   // boot-arg -phxp2
    bool smuUsed{false};
    volatile SInt32 sessionOpen{0};
};

OSDefineMetaClassAndStructors(PhxBringup, IOService)

class IOAccelPhxNativeClient : public IOUserClient {
    OSDeclareDefaultStructors(IOAccelPhxNativeClient)
public:
    bool initWithTask(task_t owningTask, void *securityID, UInt32 type) override;
    bool start(IOService *provider) override;
    IOReturn clientClose() override;
    void free() override;
    IOReturn externalMethod(uint32_t selector, IOExternalMethodArguments *args, IOExternalMethodDispatch *dispatch,
                            OSObject *target, void *reference) override;
    IOReturn clientMemoryForType(UInt32 type, IOOptionBits *options, IOMemoryDescriptor **memory) override;

private:
    struct Bo {
        IOMemoryDescriptor *md;   // an IOBufferMemoryDescriptor, or the caller's own pages (host, prepared)
        uint64_t size;
        uint32_t domain;
        uint32_t bits;
        uint8_t *kva;             // the kernel's view of the BO; NULL for host imports, which the kernel never reads
        bool host;
        bool readOnly;            // a host import wired for device reads only (the caller maps those pages read-only)
        bool taskAlloc;           // pages in the client's own address space, wired (prepare) while the BO lives
        IOMemoryMap *kmap;        // taskAlloc: the kernel's view, made only when the kernel writes the BO (a fence)
    };
    struct Map {
        bool used;
        uint32_t handle;
        uint64_t va, size, off;
        uint32_t flags;
    };

    IOReturn doHello(IOExternalMethodArguments *a);
    IOReturn doQueryInfo(IOExternalMethodArguments *a);
    IOReturn doReadRegs(IOExternalMethodArguments *a);
    IOReturn doBoCreate(IOExternalMethodArguments *a);
    IOReturn doBoFree(IOExternalMethodArguments *a);
    IOReturn doBoImportHost(IOExternalMethodArguments *a);
    void boRelease(Bo &b);
    uint8_t *kernelView(Bo &b);
    IOReturn doGemVa(IOExternalMethodArguments *a);
    IOReturn doCtx(IOExternalMethodArguments *a);
    IOReturn doSubmit(IOExternalMethodArguments *a);
    IOReturn doWaitSeq(IOExternalMethodArguments *a);
    IOReturn doDbgSmu(IOExternalMethodArguments *a);
    IOReturn doDbgPspRing(IOExternalMethodArguments *a);
    IOReturn doDbgVramRead(IOExternalMethodArguments *a);
    IOReturn doDbgPspSubmit(IOExternalMethodArguments *a);
    IOReturn doDbgFwStage(IOExternalMethodArguments *a);
    IOReturn doDbgLoadIpFw(IOExternalMethodArguments *a);
    IOReturn doDbgPspCtl(IOExternalMethodArguments *a);
    IOReturn doDbgPspRaw(IOExternalMethodArguments *a);
    IOReturn doDbgWriteReg(IOExternalMethodArguments *a);
    IOReturn doDbgVramWrite(IOExternalMethodArguments *a);
    IOReturn doDbgDoorbell(IOExternalMethodArguments *a);
    IOReturn doDbgSysMem(IOExternalMethodArguments *a);
    IOReturn doDbgAdoptQueue(IOExternalMethodArguments *a);
    IOReturn doDbgClaim(IOExternalMethodArguments *a);
    IOReturn doDbgEdid(IOExternalMethodArguments *a);
    void flushBos();
    Bo *findBo(uint32_t h);
    bool ibCovered(uint64_t vaCanon, uint64_t bytes);
    void freeAll();

    PhxBringup *owner{nullptr};
    IOLock *lock{nullptr};
    bool privileged{false};
    bool hello{false};
    bool sessionClaimed{false};
    uint32_t vmid{0};        // this client's GPUVM context, taken on its first GPU mapping or submission
    uint64_t lastSeq{0};     // its newest submission: the context is released only once the GPU is past it
    uint32_t qUsed{0};       // queues it has submitted to (gpuRetiredMask bits): its waits look at these only
    bool ensureVmid() { return vmid || (vmid = owner->vmidAlloc()) != 0; }
    Bo *bos{nullptr};      // PHXN_MAX_BOS entries, index = handle
    Map *maps{nullptr};    // kMaxMaps entries
    bool ctx[PHXN_MAX_CTX + 1]{};
    uint64_t visUsed{0}, hiUsed{0}, gttUsed{0}, hostUsed{0};
    uint32_t handlesUsed{0}, mapsUsed{0}, handleHint{1};
    // a free BO handle (0 = none), searched from where the last one was found, so handing out thousands stays linear
    uint32_t takeHandle() {
        for (uint32_t n = 1; n < PHXN_MAX_BOS; n++) {
            const uint32_t h = 1 + (handleHint - 1 + n - 1) % (PHXN_MAX_BOS - 1);
            if (!bos[h].md) { handleHint = h + 1 >= PHXN_MAX_BOS ? 1 : h + 1; return h; }
        }
        return 0;
    }
    void handleTaken(uint64_t size) {
        notePeak(&gBoPeakHandles, ++handlesUsed);
        if (statSlot >= 0) {
            OSIncrementAtomic(&gClientStat[statSlot].handles);
            OSAddAtomic64((SInt64)size, &gClientStat[statSlot].bytes);
            OSAddAtomic64(1, &gClientStat[statSlot].creates);
        }
    }
    int statSlot{-1};   // gClientStat slot (debug.phxbo_clients), -1 = none free
    task_t task{nullptr};
    uint64_t emitted{0};
    uint32_t pendFenceHandle{0}, pendFenceOffset{0};
    uint64_t pendFenceSeq{0};
};

OSDefineMetaClassAndStructors(IOAccelPhxNativeClient, IOUserClient)

// ---- service ---------------------------------------------------------------------------------------------

bool PhxBringup::start(IOService *provider) {
    int dummy = 0;
    // -phxoff turns everything off (PhxBringup, PhxAMDFB, NMXAccel, the phxboot daemon); -phxbringupoff only this kext
    if (PE_parse_boot_argn("-phxbringupoff", &dummy, sizeof(dummy)) || PE_parse_boot_argn("-phxoff", &dummy, sizeof(dummy)))
        return false;
    if (!IOService::start(provider))
        return false;
    pci = OSDynamicCast(IOPCIDevice, provider);
    if (!pci)
        return false;
    pci->retain();
    {   // the GPU must be a bus master before it can DMA to/from system memory (page tables, user BOs)
        uint16_t cmd = pci->configRead16(kIOPCIConfigCommand);
        setProperty("phx-pci-cmd-before", cmd, 16);
        pci->setBusMasterEnable(true);
        pci->setMemoryEnable(true);
        setProperty("phx-pci-cmd-after", pci->configRead16(kIOPCIConfigCommand), 16);
    }
    mmio = pci->mapDeviceMemoryWithRegister(kIOPCIConfigBaseAddress5);
    fbAper = pci->mapDeviceMemoryWithRegister(kIOPCIConfigBaseAddress0);
    if (fbAper) {
        fbAperLen = fbAper->getLength();
        fbAperPhys = fbAper->getPhysicalAddress();
    }
    doorbellMap = pci->mapDeviceMemoryWithRegister(kIOPCIConfigBaseAddress2);
    smuLock = IOLockAlloc();
    gpuLock = IOLockAlloc();
    kcLock = IOLockAlloc();
    uint32_t dbg = 0;
    debug = PE_parse_boot_argn("phxdebug", &dbg, sizeof(dbg)) && dbg == 1;
    p2OptIn = PE_parse_boot_argn("-phxp2", &dummy, sizeof(dummy));
    if (mmio)
        identifyChip();
    // Power management: hold the GPU's PCI device on while this driver runs it. Without a power child, IOPCIFamily may
    // move the device to a low-power state; in an M2 (PhxAMDFB) boot the framebuffer that normally holds it is not
    // there, and the 8500G panicked 89 s after power-on with a CPU stuck in IOPCIBridge::saveDeviceState's config read
    // (setDevicePowerState) while phxboot was bringing the GPU up (Kernel-2026-11-01-122248.panic). Phoenix 2 only, as
    // that is where it was seen; the Phoenix 1 path stays as it was.
    if (chip && chip->chip == rdna3::PhxChip::Phoenix2) {
        static IOPMPowerState kPower[2] = {
            { kIOPMPowerStateVersion1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
            { kIOPMPowerStateVersion1, kIOPMPowerOn | kIOPMDeviceUsable, kIOPMPowerOn, kIOPMPowerOn, 0, 0, 0, 0, 0, 0, 0, 0 },
        };
        PMinit();
        provider->joinPMtree(this);
        pmJoined = registerPowerDriver(this, kPower, 2) == kIOReturnSuccess;
        if (pmJoined)
            changePowerStateTo(1);
        setProperty("phx-pm-hold", pmJoined);
    }
    if (chip) {
        readFbLayout();
        // HDP flush window: the NBIO remap register holds the BAR5 byte offset where writing 0 flushes the
        // host data path. Accept it only if it is a plausible dword offset inside our MMIO aperture.
        uint32_t remap = rreg(cr.nbio_remap_hdp_mem_flush_cntl);
        if (remap && remap != 0xFFFFFFFFu && (remap & 3) == 0 && remap + 4 <= mmio->getLength())
            hdpFlushDword = remap >> 2;
        setProperty("phx-hdp-flush-dword", hdpFlushDword, 32);
    }
    setProperty("phx-build", PHX_KEXT_BUILD, 32);
    setProperty("phx-stage", "E3");
    setProperty("phx-debug", debug);
    setProperty("phx-fb-aper-phys", fbAperPhys, 64);
    setProperty("phx-fb-aper-len", fbAperLen, 64);
    IOLog("PhxBringup: service up (mmio %s, bar0 %s %llu MiB, debug %d, chip %s%s)\n", mmio ? "mapped" : "unmapped",
          fbAper ? "mapped" : "unmapped", (unsigned long long)(fbAperLen >> 20), debug, chip ? chip->name : "unknown",
          chip && !hwWritesAllowed() ? ", read-only (boot-arg -phxp2 enables Phoenix 2 bring-up)" : "");
    registerService();
    return true;
}

// The power states only express "the PCI device must be on"; nothing in the GPU is switched here.
IOReturn PhxBringup::setPowerState(unsigned long, IOService *) {
    return kIOPMAckImplied;
}

void PhxBringup::stop(IOService *provider) {
    if (pmJoined) {
        PMstop();
        pmJoined = false;
    }
    if (gSysctlUp) {
        gPhx = nullptr;
        sysctl_unregister_oid(&sysctl__debug_phxbos_flush);
        sysctl_unregister_oid(&sysctl__debug_phxbos_flush_bytes);
        sysctl_unregister_oid(&sysctl__debug_phxbo_handles_full);
        sysctl_unregister_oid(&sysctl__debug_phxbo_maps_full);
        sysctl_unregister_oid(&sysctl__debug_phxbo_nomem);
        sysctl_unregister_oid(&sysctl__debug_phxbo_peak_handles);
        sysctl_unregister_oid(&sysctl__debug_phxbo_clients);
        sysctl_unregister_oid(&sysctl__debug_phxbo_task_alloc);
        sysctl_unregister_oid(&sysctl__debug_phxbo_task_alloc_fail);
        sysctl_unregister_oid(&sysctl__debug_phxbo_peak_maps);
        sysctl_unregister_oid(&sysctl__debug_phxbo_host_cap_mb);
        sysctl_unregister_oid(&sysctl__debug_phxbo_host_nomem);
        sysctl_unregister_oid(&sysctl__debug_phxbo_host_wire_fail);
        sysctl_unregister_oid(&sysctl__debug_phxbo_vmmap_fail);
        sysctl_unregister_oid(&sysctl__debug_phxbo_host_mb);
        sysctl_unregister_oid(&sysctl__debug_phxbo_host_mb_peak);
        sysctl_unregister_oid(&sysctl__debug_phxbo_host_ro);
        sysctl_unregister_oid(&sysctl__debug_phxbo_host_wire_err_ro);
        sysctl_unregister_oid(&sysctl__debug_phxbo_host_wire_err);
        sysctl_unregister_oid(&sysctl__debug_phxbo_host_readonly);
        sysctl_unregister_oid(&sysctl__debug_phx_mmflush_all);
        sysctl_unregister_oid(&sysctl__debug_phx_wait_us);
        sysctl_unregister_oid(&sysctl__debug_phx_ringflush);
        sysctl_unregister_oid(&sysctl__debug_phx_vmwalk_vmid);
        sysctl_unregister_oid(&sysctl__debug_phx_vmwalk_va);
        sysctl_unregister_oid(&sysctl__debug_phx_vmwalk);
        sysctl_unregister_oid(&sysctl__debug_phx_faultdef);
        sysctl_unregister_oid(&sysctl__debug_phx_gcfault_stat);
        sysctl_unregister_oid(&sysctl__debug_phxvcn);
        sysctl_unregister_oid(&sysctl__debug_phxvcn_stat);
        sysctl_unregister_oid(&sysctl__debug_phxmmvm);
        sysctl_unregister_oid(&sysctl__debug_phxmmvm_stat);
        gSysctlUp = 0;
    }
    clearRing();
    if (fbAper) {
        fbAper->release();
        fbAper = nullptr;
    }
    if (sysBuf) {
        sysBuf->release();
        sysBuf = nullptr;
    }
    gq[0].ready = gq[1].ready = gq[2].ready = false;
    if (kcLock) IOLockLock(kcLock);
    kcBroken = true;   // no copy past this point
    if (kcIb) {
        kcIb->complete();
        OSSafeReleaseNULL(kcIb);
    }
    kcCtx = 0;
    if (kcLock) {
        IOLockUnlock(kcLock);
        IOLockFree(kcLock);
        kcLock = nullptr;
    }
    for (VmCtx &c : vm) {
        for (IOBufferMemoryDescriptor *b : c.chunk)
            if (b)
                b->release();
        c = VmCtx{};
    }
    for (HwVmid &h : hwv)
        h = HwVmid{};
    if (gpuLock) {
        IOLockFree(gpuLock);
        gpuLock = nullptr;
    }
    if (doorbellMap) {
        doorbellMap->release();
        doorbellMap = nullptr;
    }
    if (mmio) {
        mmio->release();
        mmio = nullptr;
    }
    if (pci) {
        pci->release();
        pci = nullptr;
    }
    if (smuLock) {
        IOLockFree(smuLock);
        smuLock = nullptr;
    }
    IOService::stop(provider);
}

uint32_t PhxBringup::rreg(uint32_t reg) const {
    return reinterpret_cast<volatile uint32_t *>(mmio->getVirtualAddress())[reg];
}

void PhxBringup::wreg(uint32_t reg, uint32_t value) const {
    reinterpret_cast<volatile uint32_t *>(mmio->getVirtualAddress())[reg] = value;
}

// "AMD Radeon <model>" from the CPU brand string's "Radeon <model>", else "AMD Radeon Graphics".
static void cpuGpuName(char *out, size_t n) {
    char brand[49] = {0};
    for (uint32_t i = 0; i < 3; i++) {
        uint32_t a = 0x80000002u + i, b, c, d;
        __asm__ volatile("cpuid" : "+a"(a), "=b"(b), "=c"(c), "=d"(d));
        memcpy(brand + 16 * i, &a, 4); memcpy(brand + 16 * i + 4, &b, 4);
        memcpy(brand + 16 * i + 8, &c, 4); memcpy(brand + 16 * i + 12, &d, 4);
    }
    strlcpy(out, "AMD Radeon Graphics", n);
    for (const char *p = brand; *p; p++) {
        if (strncmp(p, "Radeon ", 7) != 0)
            continue;
        size_t len = 0;
        while (p[7 + len] && p[7 + len] != ' ' && len < 8)
            len++;
        if (len && p[7 + len - 1] == 'M') {   // a model like "740M", not "Graphics"
            strlcpy(out, "AMD Radeon ", n);
            strlcat(out, p + 7, n < 11 + len + 1 ? n : 11 + len + 1);
        }
        break;
    }
}

// Reads the IP discovery table the way Linux does before it knows the chip's register layout and picks the chip
// profile from it (amdgpu_discovery.c: amdgpu_discovery_get_tmr_info, amdgpu_discovery_read_binary_from_mem ->
// amdgpu_device.c amdgpu_device_mm_access): wait up to 2 s for the IFWI-init flag (bit 31) in MP0 C2PMSG_33, take the
// table at RCC_CONFIG_MEMSIZE MiB - DISCOVERY_TMR_OFFSET (64 KiB), DISCOVERY_TMR_SIZE (10 KiB), or where
// DRIVER_SCRATCH_0..2 point, and read it through the MM_INDEX/MM_DATA window. MM_INDEX/MM_INDEX_HI are the only
// registers written. These fixed offsets are the ones Linux uses before discovery, for every chip.
void PhxBringup::identifyChip() {
    constexpr uint32_t mmMM_INDEX = 0x0, mmMM_DATA = 0x1, mmMM_INDEX_HI = 0x6;
    constexpr uint32_t mmDRIVER_SCRATCH_0 = 0x94, mmDRIVER_SCRATCH_1 = 0x95, mmDRIVER_SCRATCH_2 = 0x96;
    constexpr uint32_t mmRCC_CONFIG_MEMSIZE = 0xde3, mmMP0_SMN_C2PMSG_33 = 0x16061;
    constexpr uint64_t kTmrOffset = 64u << 10;
    constexpr uint32_t kTmrSize = 10u << 10, kMaxSize = 64u << 10, kBinarySignature = 0x28211407;
    if ((static_cast<uint64_t>(mmMP0_SMN_C2PMSG_33) + 1) * 4 > mmio->getLength()) {
        setProperty("phx-chip", "unknown (BAR5 too small)");
        return;
    }
    uint32_t ms = 0;
    while (!(rreg(mmMP0_SMN_C2PMSG_33) & 0x80000000u) && ms < 2000) {
        IOSleep(1);
        ms++;
    }
    auto vram32 = [this](uint64_t pos) {
        wreg(mmMM_INDEX, static_cast<uint32_t>(pos) | 0x80000000u);
        wreg(mmMM_INDEX_HI, static_cast<uint32_t>(pos >> 31));
        return rreg(mmMM_DATA);
    };
    const uint32_t memsizeMb = rreg(mmRCC_CONFIG_MEMSIZE);
    uint64_t off = 0;
    uint32_t size = kTmrSize, sig = 0;
    if (memsizeMb && memsizeMb != 0xFFFFFFFFu) {
        off = (static_cast<uint64_t>(memsizeMb) << 20) - kTmrOffset;
        sig = vram32(off);
    }
    if (sig != kBinarySignature && rreg(mmDRIVER_SCRATCH_2)) {
        size = rreg(mmDRIVER_SCRATCH_2);
        off = (static_cast<uint64_t>(rreg(mmDRIVER_SCRATCH_1)) << 32) | rreg(mmDRIVER_SCRATCH_0);
        sig = vram32(off);
    }
    setProperty("phx-discovery-offset", off, 64);
    if (sig != kBinarySignature) {
        setProperty("phx-chip", "unknown (no discovery table)");
        return;
    }
    size = (size > kMaxSize ? kMaxSize : size) & ~3u;
    uint32_t *buf = static_cast<uint32_t *>(IOMalloc(size));
    if (!buf) {
        setProperty("phx-chip", "unknown (no memory)");
        return;
    }
    for (uint32_t i = 0; i < size / 4; i++)
        buf[i] = vram32(off + static_cast<uint64_t>(i) * 4);
    rdna3::IpDiscoveryParser disc;
    const rdna3::ChipProfile *p = nullptr;
    if (disc.init(reinterpret_cast<const uint8_t *>(buf), size) && (p = rdna3::chip_profile(disc)) &&
        rdna3::chip_regs(disc, *p, cr))
        chip = p;
    if (OSData *bin = OSData::withBytes(buf, size)) {
        setProperty("phx-discovery-bin", bin);   // tools/parse_discovery.py reads this
        bin->release();
    }
    IOFree(buf, size);
    setProperty("phx-chip", chip ? chip->name : "unknown (IP versions not supported)");
    if (chip)
        setProperty("phx-gc-version", gcVersion(), 32);
}

// FB location (MC, 16 MiB units, FB_BASE bits 23:0) and the system physical address of the carve-out (FB_OFFSET << 24).
void PhxBringup::readFbLayout() {
    uint32_t base = rreg(cr.mmhub_fb_location_base) & 0x00FFFFFF;
    uint32_t top = rreg(cr.mmhub_fb_location_top) & 0x00FFFFFF;
    fbMcBase = static_cast<uint64_t>(base) << 24;
    fbSize = top >= base ? (static_cast<uint64_t>(top - base) + 1) << 24 : 0;
    fbPhys = static_cast<uint64_t>(rreg(cr.mmhub_fb_offset)) << 24;
    setProperty("phx-fb-mc-base", fbMcBase, 64);
    setProperty("phx-fb-size", fbSize, 64);
    setProperty("phx-fb-phys", fbPhys, 64);
    // About This Mac / System Information name the GPU from the PCI device's "model" and size its memory from
    // "VRAM,totalMB"; without them the 780M read "Display, 15 MB" (the boot framebuffer). Phoenix 2 parts are named
    // after the CPU brand string ("AMD Ryzen 5 8500G w/ Radeon 740M Graphics" on the 8500G).
    char kModel[40] = "AMD Radeon 780M";
    if (chip->chip == rdna3::PhxChip::Phoenix2)
        cpuGpuName(kModel, sizeof kModel);
    if (OSData *m = OSData::withBytes(kModel, strlen(kModel) + 1)) {
        pci->setProperty("model", m);
        m->release();
    }
    if (fbSize)
        pci->setProperty("VRAM,totalMB", fbSize >> 20, 32);
}

void PhxBringup::clearRing() {
    ringMc = ringOff = 0;
    cmdOff = cmdMc = fenceOff = fenceMc = 0;
    fenceCounter = 0;
    tmrOff = tmrMc = tmrSize = 0;
    fwBufOff = fwBufMc = fwBufSize = 0;
    tmrSetUp = false;
}

// Drain the host data path so the PSP sees our VRAM writes before we ring the doorbell (C2PMSG_67).
void PhxBringup::hdpFlush() const {
    if (hdpFlushDword)
        wreg(hdpFlushDword, 0);
    (void)rreg(0x0DE3);   // read-back barrier (RCC_CONFIG_MEMSIZE, amdgpu_discovery.c; any read does), as in the reference
}

// Read-only: count dwords from VRAM at byteOff, through the BAR0 aperture. Used by debug selector 102 to
// find the live console framebuffer and a free (all-zero) VRAM region for the PSP structures.
IOReturn PhxBringup::vramRead(uint32_t byteOff, uint32_t count, uint32_t *out) {
    if (!fbAper)
        return kIOReturnNotReady;
    if ((byteOff & 3) || (static_cast<uint64_t>(byteOff) + static_cast<uint64_t>(count) * 4) > fbAperLen)
        return kIOReturnBadArgument;
    volatile uint32_t *v = reinterpret_cast<volatile uint32_t *>(fbAper->getVirtualAddress() + byteOff);
    for (uint32_t i = 0; i < count; i++)
        out[i] = v[i];
    return kIOReturnSuccess;
}

// Write one MMIO dword (bring-up experimentation; root + phxdebug only). Returns the readback.
IOReturn PhxBringup::writeReg(uint32_t reg, uint32_t value, uint32_t *readback, bool noReadback) {
    if (!mmio)
        return kIOReturnNotReady;
    if ((static_cast<uint64_t>(reg) + 1) * 4 > mmio->getLength())
        return kIOReturnBadArgument;
    wreg(reg, value);
    __asm__ __volatile__("mfence" ::: "memory");
    // The read-back is wrong for registers whose index moves on every access (DCN's VPG_GENERIC_PACKET_DATA, LUT and
    // coefficient RAM data, DC_I2C_DATA): it shifted the following writes, and an AVI InfoFrame replayed that way came
    // out scrambled (a monitor that checks it blanked). A third input of 1 skips it.
    *readback = noReadback ? 0 : rreg(reg);
    return kIOReturnSuccess;
}

// The monitor's EDID with the display engine's hardware I2C engine on DDC1, as Linux dce_i2c_hw.c drives it
// (phx_dcn_i2c.h). MMIO through rreg/wreg; every poll bounded (the I2C transaction timeout Linux computes, at most
// ~0.4 s per 128-byte block at 100 kHz). The pad and the engine are only used when GOP left them in hardware I2C mode.
IOReturn PhxBringup::readEdid(uint8_t out[256], uint32_t *len, uint32_t *result) {
    *len = 0;
    *result = phxi2c::kEngineUnavailable;
    if (!mmio)
        return kIOReturnNotReady;
    if ((static_cast<uint64_t>(phxi2c::kHighestReg) + 1) * 4 > mmio->getLength())
        return kIOReturnBadArgument;
    struct Hw {
        const PhxBringup *b;
        uint32_t rd(uint32_t reg) { return b->rreg(reg); }
        void wr(uint32_t reg, uint32_t v) { b->wreg(reg, v); }
        void delayUs(uint32_t us) { IODelay(us); }
    } hw{this};
    *result = phxi2c::readEdid(hw, out, len);
    if (debug)
        IOLog("PhxBringup: EDID over DDC1: %s, %u bytes\n", phxi2c::resultName(*result), *len);
    return kIOReturnSuccess;
}

// Write one dword into VRAM at byteOff through the BAR0 aperture.
// op 1: allocate a physically contiguous buffer of a bytes (replaces any previous), out0 = physical address
// op 2: read dword at byte offset a -> out1;  op 3: write dword b at byte offset a;  op 4: free
IOReturn PhxBringup::sysMem(uint64_t op, uint64_t a, uint64_t b, uint64_t *out0, uint64_t *out1) {
    *out0 = *out1 = 0;
    if (op == 1) {
        if (sysBuf) {
            sysBuf->release();
            sysBuf = nullptr;
        }
        if (a == 0 || a > (64ull << 20))
            return kIOReturnBadArgument;
        sysBuf = IOBufferMemoryDescriptor::inTaskWithPhysicalMask(
            kernel_task, kIODirectionInOut | kIOMemoryPhysicallyContiguous, a, 0x00007FFFFFFFF000ull);
        if (!sysBuf)
            return kIOReturnNoMemory;
        bzero(sysBuf->getBytesNoCopy(), a);
        *out0 = sysBuf->getPhysicalAddress();
        *out1 = sysBuf->getLength();
        return kIOReturnSuccess;
    }
    if (!sysBuf)
        return kIOReturnNotReady;
    if (op == 4) {
        sysBuf->release();
        sysBuf = nullptr;
        return kIOReturnSuccess;
    }
    if ((a & 3) || a + 4 > sysBuf->getLength())
        return kIOReturnBadArgument;
    volatile uint32_t *p = reinterpret_cast<volatile uint32_t *>(static_cast<uint8_t *>(sysBuf->getBytesNoCopy()) + a);
    if (op == 2) {
        __asm__ __volatile__("clflush (%0)\n\tmfence" ::"r"(p) : "memory");
        *out1 = *p;
        *out0 = sysBuf->getPhysicalAddress();
        return kIOReturnSuccess;
    }
    if (op == 3) {
        *p = static_cast<uint32_t>(b);
        __asm__ __volatile__("clflush (%0)\n\tmfence" ::"r"(p) : "memory"); // GPU walker may not snoop CPU caches
        return kIOReturnSuccess;
    }
    return kIOReturnBadArgument;
}

// ---- E8: GPU execution ------------------------------------------------------------------------------------
// Everything here reproduces what tools/phxctl/mesboot.c proved on the 780M: VMID 8 with a 4-level table in
// system memory (PDE = next|VALID|SYSTEM|SNOOPED, no BFS/TF since gmc_v11 has translate_further off), system-page
// PTEs with MTYPE 4, invalidation on engine 17, and an ACQUIRE/RELEASE_MEM GL2 writeback after each IB.
static constexpr uint32_t kFirstUserVmid = 8, kNumUserVmids = 8;   // VMIDs 8..15, lent to client contexts (vmBind)
static constexpr uint64_t kPteSysFlags = 0x77ull | (4ull << 48);  // VALID SYSTEM SNOOPED EXEC READ WRITE, MTYPE 4
static constexpr uint64_t kPtAddrMask = 0x0000FFFFFFFFF000ull;
// GC registers (absolute dword index, GC base 0x1260): context n = context 0 + n (CNTL) / + 2n (address pairs),
// invalidation engine 17
static constexpr uint32_t kRegCtx0Cntl = 0x28E8, kRegCtx0BaseLo = 0x2953, kRegCtx0StartLo = 0x2973, kRegCtx0EndLo = 0x2993;
static constexpr uint32_t kRegInvEng17Req = 0x291C, kRegInvEng17Ack = 0x292E;
static constexpr uint32_t kRegInvEng1Req = 0x290C, kRegInvEng1Ack = 0x291E;   // engine 1: the compute queue's own

static inline void flushLine(const volatile void *p) {
    __asm__ __volatile__("clflush (%0)" ::"r"(p) : "memory");
}

uint64_t *PhxBringup::ptTable(const VmCtx &c, uint64_t phys) const {
    for (uint32_t i = 0; i < kPtChunks && c.chunk[i]; i++)
        if (phys - c.chunkPhys[i] < kPtChunkBytes)
            return reinterpret_cast<uint64_t *>(static_cast<uint8_t *>(c.chunk[i]->getBytesNoCopy()) + (phys - c.chunkPhys[i]));
    return nullptr;
}

// The physical address of table i, allocating (zeroed, flushed) the chunk it lives in; 0 when that fails.
uint64_t PhxBringup::ptTablePhys(VmCtx &c, uint32_t i) {
    const uint32_t k = i / kPtChunkPages;
    if (k >= kPtChunks)
        return 0;
    if (!c.chunk[k]) {
        IOBufferMemoryDescriptor *b = IOBufferMemoryDescriptor::inTaskWithPhysicalMask(
            kernel_task, kIODirectionInOut | kIOMemoryPhysicallyContiguous, kPtChunkBytes, kPtAddrMask);
        if (!b)
            return 0;
        uint8_t *p = static_cast<uint8_t *>(b->getBytesNoCopy());
        bzero(p, kPtChunkBytes);
        for (uint32_t o = 0; o < kPtChunkBytes; o += 64)
            flushLine(p + o);
        c.chunk[k] = b;
        c.chunkPhys[k] = b->getPhysicalAddress();
    }
    return c.chunkPhys[k] + static_cast<uint64_t>(i % kPtChunkPages) * 4096;
}

uint64_t *PhxBringup::vmPte(VmCtx &c, uint64_t va, bool alloc) {
    uint64_t tbl = c.phys;
    for (int shift = 39; shift >= 21; shift -= 9) {
        uint64_t *t = ptTable(c, tbl);
        if (!t)
            return nullptr;
        uint64_t *e = t + ((va >> shift) & 511);
        if (!(*e & 1)) {
            if (!alloc || c.used >= c.pages)
                return nullptr;
            const uint64_t child = ptTablePhys(c, c.used);
            if (!child)
                return nullptr;
            c.used++;
            *e = child | 7;
            flushLine(e);
        }
        tbl = *e & kPtAddrMask;
    }
    uint64_t *t = ptTable(c, tbl);
    return t ? t + ((va >> 12) & 511) : nullptr;
}

void PhxBringup::vmFlushTlb(uint32_t vmid) const {
    __asm__ __volatile__("mfence" ::: "memory");
    if (rreg(kRegInvEng17Ack) & (1u << vmid))
        OSIncrementAtomic(&gInvStaleAck);
    wreg(kRegInvEng17Req, 0x00F80000u | (1u << vmid) | 1u);
    // up to 100 ms (was 1 ms, and a missing ack went unnoticed): a submission must not run on stale translations
    uint32_t us = 0;
    while (!(rreg(kRegInvEng17Ack) & (1u << vmid))) {
        if (us >= 100000) { OSIncrementAtomic(&gInvTimeouts); break; }
        IODelay(us < 1000 ? 1 : 10);
        us += us < 1000 ? 1 : 10;
    }
    OSIncrementAtomic(&gInvCount);
    if (us > gInvMaxUs)
        gInvMaxUs = us;
    // MMHUB holds translations only for contexts VCN has run in. Every map and unmap of every process used to
    // invalidate it too (several thousand times a minute, most of them WindowServer's), next to a running decode.
    if (gMmvmOn && vmid >= kFirstUserVmid && vmid < kFirstUserVmid + kNumUserVmids) {
        const uint32_t h = hwv[vmid - kFirstUserVmid].ctx;
        if (gMmFlushAll || (h && vm[h - 1].usedVcn))
            mmhubFlush(vmid);
        else
            gMmvmFlushSkipped++;
    }
}

// gmc_v11_0_flush_gpu_tlb on MMHUB (engine 17, with its semaphore: a read that returns 1 takes it)
void PhxBringup::mmhubFlush(uint32_t vmid) const {
    uint32_t us = 0;
    while (!(rreg(kMmEng17Sem) & 1)) {
        if (++us > 100000) { gMmvmFlushTimeouts++; return; }
        IODelay(1);
    }
    wreg(kMmEng17Req, 0x00F80000u | (1u << vmid));
    uint32_t t = 0;
    while (!(rreg(kMmEng17Ack) & (1u << vmid))) {
        if (++t > 100000) { gMmvmFlushTimeouts++; break; }
        IODelay(1);
    }
    wreg(kMmEng17Sem, 0);
    wreg(kMmBankSel, rreg(kMmBankSel) | 1u << 25);
    (void)rreg(kMmBankSel);
    gMmvmFlushes++;
    if (t > gMmvmFlushMaxUs)
        gMmvmFlushMaxUs = t;
}

// Takes a free context: empty tables (root only), no hardware VMID until its first submission. Returns its handle,
// 0 when all kMaxCtx are in use.
uint32_t PhxBringup::vmidAlloc() {
    if (!gpuReady())
        return 0;
    IOLockLock(gpuLock);
    for (uint32_t i = 0; i < kMaxCtx; i++) {
        VmCtx &c = vm[i];
        if (c.busy)
            continue;
        if (!c.chunk[0]) {
            c.phys = ptTablePhys(c, 0);
            if (!c.phys)
                break;
            c.pages = kPtChunks * kPtChunkPages;
        }
        c.used = 1;
        c.busy = true;
        c.hw = 0;
        IOLockUnlock(gpuLock);
        return i + 1;
    }
    IOLockUnlock(gpuLock);
    return 0;
}

// Points a hardware VMID at the context's tables for a submission (gpuLock held): the one it already has, a free one,
// or the least recently used one whose submissions the GPU has all finished (waits for one, bounded ~2 s). 0 on timeout.
uint32_t PhxBringup::vmBind(uint32_t handle) {
    VmCtx &c = vm[handle - 1];
    const uint64_t now = ++hwTick;
    if (c.hw) {
        hwv[c.hw - kFirstUserVmid].lastUse = now;
        return c.hw;
    }
    int pick = -1;
    for (int spin = 0; pick < 0; spin++) {
        const uint64_t done = gpuRetired();
        uint64_t oldest = ~0ull;
        for (uint32_t i = 0; i < kNumUserVmids; i++) {
            if (!hwv[i].ctx) {
                pick = static_cast<int>(i);
                break;
            }
            if (hwv[i].lastSeq <= done && hwv[i].lastUse < oldest) {
                oldest = hwv[i].lastUse;
                pick = static_cast<int>(i);
            }
        }
        if (pick >= 0)
            break;
        if (spin > 40000)
            return 0;
        IODelay(50);
    }
    HwVmid &h = hwv[pick];
    if (h.ctx)
        vm[h.ctx - 1].hw = 0;
    h.ctx = handle;
    h.lastSeq = 0;
    h.lastUse = now;
    const uint32_t vmid = kFirstUserVmid + static_cast<uint32_t>(pick);
    c.hw = vmid;
    c.gen++;
    c.usedVcn = false;
    wreg(kRegCtx0BaseLo + 2 * vmid, static_cast<uint32_t>(c.phys | 3));
    wreg(kRegCtx0BaseLo + 2 * vmid + 1, static_cast<uint32_t>(c.phys >> 32));
    wreg(kRegCtx0Cntl + vmid, 0x01fffe07);
    wreg(kRegCtx0StartLo + 2 * vmid, 0);
    wreg(kRegCtx0StartLo + 2 * vmid + 1, 0);
    wreg(kRegCtx0EndLo + 2 * vmid, 0xffffffff);
    wreg(kRegCtx0EndLo + 2 * vmid + 1, 0xf);
    if (gMmvmOn) {   // the same tables for VCN on MMHUB
        wreg(kMmCtx0BaseLo + 2 * vmid, static_cast<uint32_t>(c.phys | 1));
        wreg(kMmCtx0BaseLo + 2 * vmid + 1, static_cast<uint32_t>(c.phys >> 32));
        wreg(kMmCtx0StartLo + 2 * vmid, 0);
        wreg(kMmCtx0StartLo + 2 * vmid + 1, 0);
        wreg(kMmCtx0EndLo + 2 * vmid, 0xffffffff);
        wreg(kMmCtx0EndLo + 2 * vmid + 1, 0xf);
        wreg(kMmCtx0Cntl + vmid, 0x01fffe07);
        mmhubFlush(vmid);   // whatever the VMID's last owner left there
    }
    vmFlushTlb(vmid);
    return vmid;
}

// Returns a context once the GPU is past the client's last submission (bounded wait): the tables used so far are
// cleared, so nothing the client mapped stays reachable, and its hardware VMID (if any) is freed.
void PhxBringup::vmidFree(uint32_t handle, uint64_t lastSeq) {
    if (!vmCtx(handle))
        return;
    for (int i = 0; i < 2000 && gpuRetired() < lastSeq; i++)
        IOSleep(1);
    IOLockLock(gpuLock);
    VmCtx &c = vm[handle - 1];
    for (uint32_t k = 0; k < kPtChunks && c.chunk[k] && k * kPtChunkPages < c.used; k++) {
        const uint32_t n = c.used - k * kPtChunkPages < kPtChunkPages ? c.used - k * kPtChunkPages : kPtChunkPages;
        uint8_t *p = static_cast<uint8_t *>(c.chunk[k]->getBytesNoCopy());
        bzero(p, static_cast<size_t>(n) * 4096);
        for (uint32_t o = 0; o < n * 4096u; o += 64)
            flushLine(p + o);
    }
    if (c.hw) {
        vmFlushTlb(c.hw);
        hwv[c.hw - kFirstUserVmid].ctx = 0;
        c.hw = 0;
    }
    c.used = 1;
    c.busy = false;
    IOLockUnlock(gpuLock);
}

IOReturn PhxBringup::adoptQueue(const uint64_t in[6]) {
    if (!fbAper || !doorbellMap || !mmio || !fbMcBase || !gpuLock)
        return kIOReturnNotReady;
    // in[5] = fence offset | queue index (0 compute, 1 gfx): the fence is 8-byte aligned, so bit 0 is free
    const uint64_t ringOff = in[0], ringDw = in[1], wbOff = in[2], dbByte = in[3], wptr = in[4], fenceOff = in[5] & ~1ull;
    const uint32_t qi = static_cast<uint32_t>(in[5] & 1);
    if (ringDw < 256 || ringDw > 65536 || (ringDw & (ringDw - 1)) || (ringOff & 0xFF) ||
        ringOff + ringDw * 4 > fbAperLen || (wbOff & 7) || wbOff + 32 > fbAperLen || (fenceOff & 7) ||
        fenceOff + 8 > fbAperLen || (dbByte & 7) || dbByte + 8 > doorbellMap->getLength())
        return kIOReturnBadArgument;
    IOLockLock(gpuLock);
    GpuQueue &q = gq[qi];
    bzero(&q, sizeof(q));
    if (qi == 0)
        vcnForget();   // a fresh bring-up: VCN and the MMHUB translation setup are gone
    q.gfx = qi == 1;
    q.ringOff = static_cast<uint32_t>(ringOff);
    q.ringDw = static_cast<uint32_t>(ringDw);
    q.wbOff = static_cast<uint32_t>(wbOff);
    q.fenceOff = static_cast<uint32_t>(fenceOff);
    q.dbByte = dbByte;
    q.wptr = q.doneEnd = wptr;
    volatile uint32_t *fence = reinterpret_cast<volatile uint32_t *>(fbAper->getVirtualAddress() + fenceOff);
    fence[0] = static_cast<uint32_t>(gSeq);
    fence[1] = static_cast<uint32_t>(gSeq >> 32);
    hdpFlush();
    q.ready = true;
    if (qi == 1 && gFaultDef)
        faultDefaultOn();
    IOLockUnlock(gpuLock);
    IOLog("PhxBringup: adopted %s queue ring=+0x%llx (%llu dw) wptr=%llu doorbell=+0x%llx\n",
          qi ? "gfx" : "compute", ringOff, ringDw, wptr, dbByte);
    return kIOReturnSuccess;
}

// PhxAccel (the NullMoth accelerator in its AMD configuration) starts only on a GPU marked as driven; matching is
// re-run so the accelerator personality, refused at boot, is offered the device again.
IOReturn PhxBringup::claimAccel() {
    if (!pci || !gpuReady())
        return kIOReturnNotReady;
    pci->setProperty("nmxgpu-claimed", kOSBooleanTrue);
    pci->registerService();
    IOLog("PhxBringup: GPU claimed for PhxAccel, matching re-run\n");
    return kIOReturnSuccess;
}

IOReturn PhxBringup::vmMap(uint32_t handle, uint64_t va, IOMemoryDescriptor *md, uint64_t off, uint64_t size, bool writable) {
    // a read-only host import gets no AMDGPU_PTE_WRITEABLE (bit 6, amdgpu_vm.h): the GPU may read it, never write it
    const uint64_t flags = writable ? kPteSysFlags : (kPteSysFlags & ~(1ull << 6));
    if (!vmCtx(handle))
        return kIOReturnNotReady;
    VmCtx &c = vm[handle - 1];
    IOReturn r = kIOReturnSuccess;
    IOLockLock(gpuLock);
    for (uint64_t p = 0; p < size; p += 4096) {
        IOByteCount segLen = 0;
        const addr64_t pa = md->getPhysicalSegment(off + p, &segLen, kIOMemoryMapperNone);
        uint64_t *pte = pa ? vmPte(c, va + p, true) : nullptr;
        if (!pte) {
            r = pa ? kIOReturnNoMemory : kIOReturnVMError;
            break;
        }
        *pte = (pa & kPtAddrMask) | flags;
        flushLine(pte);
    }
    c.gen++;
    if (c.hw)   // an unbound context is flushed when it is next bound
        vmFlushTlb(c.hw);
    IOLockUnlock(gpuLock);
    return r;
}

IOReturn PhxBringup::vmUnmap(uint32_t handle, uint64_t va, uint64_t size) {
    if (!vmCtx(handle))
        return kIOReturnNotReady;
    VmCtx &c = vm[handle - 1];
    IOLockLock(gpuLock);
    for (uint64_t p = 0; p < size; p += 4096) {
        uint64_t *pte = vmPte(c, va + p, false);
        if (pte) {
            *pte = 0;
            flushLine(pte);
        }
    }
    c.gen++;
    if (c.hw)
        vmFlushTlb(c.hw);
    IOLockUnlock(gpuLock);
    return kIOReturnSuccess;
}

void PhxBringup::ringPut(GpuQueue &q, uint32_t idx, uint32_t value) {
    const uint64_t slot = (q.wptr + idx) & (q.ringDw - 1);
    *reinterpret_cast<volatile uint32_t *>(fbAper->getVirtualAddress() + q.ringOff + slot * 4) = value;
}

uint64_t PhxBringup::queueFence(const GpuQueue &q) const {
    const volatile uint32_t *f = reinterpret_cast<const volatile uint32_t *>(fbAper->getVirtualAddress() + q.fenceOff);
    if (q.vcn) {   // VCN_ENC_CMD_FENCE writes the low 32 bits of the sequence only
        const uint64_t cur = gSeq;
        uint64_t v = (cur & ~0xFFFFFFFFull) | f[0];
        if (v > cur)
            v -= 1ull << 32;
        return v > gVcnForced ? v : gVcnForced;
    }
    return static_cast<uint64_t>(f[0]) | (static_cast<uint64_t>(f[1]) << 32);
}

// Everything up to the returned sequence has finished: the oldest submission still running on any queue, minus one.
// Lock-free reader: an entry is written before `tail` moves past it.
uint64_t PhxBringup::gpuRetiredMask(uint32_t qmask) const {
    uint64_t r = gSeqPub;   // read before the queues: every entry up to it is visible below
    for (uint32_t qi = 0; qi < 3; qi++) {
        const GpuQueue &q = gq[qi];
        if (!q.ready || !(qmask & (1u << qi)))
            continue;
        const uint64_t done = queueFence(q);
        const uint32_t tail = q.tail;
        for (uint32_t i = q.head; i != tail; i++) {
            if (q.fseq[i & 63] > done && q.vcn) {
                uint64_t ns;
                absolutetime_to_nanoseconds(mach_absolute_time() - gVcnSubAbs[i & 63], &ns);
                // the ring has been consumed but the fence did not move: the fence write was lost, not the job
                if (ns > 500000000ull && rreg(kVcnRbRptr) == static_cast<uint32_t>(q.wptr & (q.ringDw - 1)) &&
                    rreg(kVcnRbWptr) == static_cast<uint32_t>(q.wptr & (q.ringDw - 1))) {
                    const uint64_t last = q.fseq[(tail - 1) & 63];
                    if (last > gVcnForced) {
                        gVcnLostSeq = q.fseq[i & 63];
                        gVcnLostFence = static_cast<uint32_t>(done);
                        gVcnLostAgeMs = static_cast<uint32_t>(ns / 1000000);
                        gVcnLostFences++;
                        gVcnForced = last;
                    }
                    gVcnStuck = 0;
                    break;   // everything on this queue counts as finished
                }
                // a hung VCN must not stall the GFX waits: past 2 s the entry stops counting
                if (gVcnStuck)
                    break;
                if (ns / 1000000 > gVcnMaxPendMs)
                    gVcnMaxPendMs = static_cast<uint32_t>(ns / 1000000);
                if (ns > 10000000000ull) {   // 10 s (waits are per client now, so this holds back the video client only)
                    if (OSCompareAndSwap(0, 1, reinterpret_cast<volatile UInt32 *>(&gVcnStuck)))
                        OSIncrementAtomic(&gVcnStuckCount);
                    break;
                }
            }
            if (q.fseq[i & 63] > done) {
                if (q.fseq[i & 63] - 1 < r)
                    r = q.fseq[i & 63] - 1;
                break;
            }
        }
    }
    return r;
}

IOReturn PhxBringup::gpuSubmit(uint32_t handle, bool gfx, const uint64_t *ibVa, const uint32_t *ibDw, uint32_t n, uint64_t *seqOut) {
    // graphics IBs go to the gfx queue and compute IBs to the compute queue; with one of them missing, the other runs both
    GpuQueue *qp = gfx ? (gq[1].ready ? &gq[1] : &gq[0]) : (gq[0].ready ? &gq[0] : &gq[1]);
    if (!qp->ready || !vmCtx(handle))
        return kIOReturnNotReady;
    GpuQueue &q = *qp;
    // + 17: the in-ring VM flush a compute submission may need (below)
    const uint32_t need = n * 4 + 8 + (q.gfx ? 0u : 17u);
    if (need + 16 > q.ringDw)
        return kIOReturnBadArgument;
    IOLockLock(gpuLock);
    // Ring space and the 64-entry history: retire finished entries, wait for the oldest one if needed (bounded, ~2 s).
    for (int spin = 0;; spin++) {
        const uint64_t done = queueFence(q);
        while (q.head != q.tail && q.fseq[q.head & 63] <= done) {
            q.doneEnd = q.fend[q.head & 63];
            q.head++;
        }
        if (q.tail - q.head < 63 && q.wptr + need - q.doneEnd <= q.ringDw - 16)
            break;
        if (spin > 40000) {
            IOLockUnlock(gpuLock);
            return kIOReturnBusy;
        }
        IODelay(50);
    }
    const uint32_t vmid = vmBind(handle);
    if (!vmid) {
        IOLockUnlock(gpuLock);
        return kIOReturnBusy;
    }
    uint32_t k = 0;
    if (!q.gfx && gRingFlush) {
        // gfx_v11_0_ring_emit_vm_flush on the compute queue: the page-table base and a TLB invalidation of this VMID,
        // executed by the compute pipe itself (invalidation engine 1) right before the IBs. The MMIO invalidation
        // (engine 17, vmFlushTlb) did not reach that pipe reliably: the second process to use a VMID faulted on an IB
        // that was mapped (2026-11-25: kext walk valid, hub fault at the same VA), and the queue then stopped.
        VmCtx &c = vm[handle - 1];
        const uint32_t vi = vmid - kFirstUserVmid;
        if (q.seenCtx[vi] != handle || q.seenGen[vi] != c.gen) {
            const uint64_t base = c.phys | 3;
            ringPut(q, k++, 0xC0033700);                           // WRITE_DATA, dst register, engine ME
            ringPut(q, k++, 0);
            ringPut(q, k++, kRegCtx0BaseLo + 2 * vmid);
            ringPut(q, k++, 0);
            ringPut(q, k++, static_cast<uint32_t>(base));
            ringPut(q, k++, 0xC0033700);
            ringPut(q, k++, 0);
            ringPut(q, k++, kRegCtx0BaseLo + 2 * vmid + 1);
            ringPut(q, k++, 0);
            ringPut(q, k++, static_cast<uint32_t>(base >> 32));
            ringPut(q, k++, 0xC0053C00);                           // WAIT_REG_MEM: write reg0, wait (reg1 & mask) == ref
            ringPut(q, k++, 0x00000043);                           // register space, operation 1, function 3 (equal)
            ringPut(q, k++, kRegInvEng1Req);
            ringPut(q, k++, kRegInvEng1Ack);
            ringPut(q, k++, 0x00F80000u | (1u << vmid));
            ringPut(q, k++, 1u << vmid);
            ringPut(q, k++, 0x20);                                 // poll interval
            q.seenCtx[vi] = handle;
            q.seenGen[vi] = c.gen;
            OSIncrementAtomic(&gRingFlushes);
        }
    }
    for (uint32_t i = 0; i < n; i++) {
        ringPut(q, k++, 0xC0023F00);                               // INDIRECT_BUFFER
        // the CP wants the canonical (sign-extended) address: an upper-half IB (bit 47, where RADV puts them) with a
        // bare 16-bit high word silently wedges the queue
        const uint64_t cva = (ibVa[i] & (1ull << 47)) ? (ibVa[i] | 0xFFFF000000000000ull) : ibVa[i];
        ringPut(q, k++, static_cast<uint32_t>(cva) & ~3u);
        ringPut(q, k++, static_cast<uint32_t>(cva >> 32));
        // size | VMID, plus VALID on compute (gfx_v11_0_ring_emit_ib_compute; the gfx variant has no VALID bit)
        ringPut(q, k++, ibDw[i] | (q.gfx ? 0u : (1u << 23)) | (vmid << 24));
    }
    const uint64_t seq = ++gSeq;
    hwv[vmid - kFirstUserVmid].lastSeq = seq;
    const uint64_t fenceMc = fbMcBase + q.fenceOff;
    ringPut(q, k++, 0xC0064900);                                   // RELEASE_MEM, as gfx_v11_0_ring_emit_fence
    ringPut(q, k++, 0x06603514);                                   // GCR SEQ|GL2_WB|GLM_INV|GLM_WB, CP 3, CACHE_FLUSH_AND_INV_TS, idx 5
    ringPut(q, k++, 0x40000000);                                   // DATA_SEL 2 (64-bit), no interrupt
    ringPut(q, k++, static_cast<uint32_t>(fenceMc));
    ringPut(q, k++, static_cast<uint32_t>(fenceMc >> 32));
    ringPut(q, k++, static_cast<uint32_t>(seq));
    ringPut(q, k++, static_cast<uint32_t>(seq >> 32));
    ringPut(q, k++, 0);
    q.wptr += k;
    q.fseq[q.tail & 63] = seq;
    q.fend[q.tail & 63] = q.wptr;
    __asm__ __volatile__("" ::: "memory");
    q.tail = q.tail + 1;
    __asm__ __volatile__("" ::: "memory");
    gSeqPub = seq;
    // BAR0 is write-combined: drain the WC buffers so the packets are in VRAM before the CP is told about them
    __asm__ __volatile__("sfence" ::: "memory");
    (void)*reinterpret_cast<volatile uint32_t *>(fbAper->getVirtualAddress() + q.ringOff);
    hdpFlush();
    volatile uint32_t *wb = reinterpret_cast<volatile uint32_t *>(fbAper->getVirtualAddress() + q.wbOff + 16);
    wb[0] = static_cast<uint32_t>(q.wptr);
    wb[1] = static_cast<uint32_t>(q.wptr >> 32);
    __asm__ __volatile__("sfence" ::: "memory");
    (void)wb[0];
    hdpFlush();
    __asm__ __volatile__("mfence" ::: "memory");
    *reinterpret_cast<volatile uint64_t *>(doorbellMap->getVirtualAddress() + q.dbByte) = q.wptr;
    IOLockUnlock(gpuLock);
    *seqOut = seq;
    return kIOReturnSuccess;
}

// --- VCN 4.0.2 unified ring and MMHUB VM translation (ported from Vermilion's phx_vcn_mmhub.cpp, MIT) ---------------

static uint64_t phxNowNs() {
    uint64_t ns;
    absolutetime_to_nanoseconds(mach_absolute_time(), &ns);
    return ns;
}

// gpuLock held, GPU up: the GFX hub's protection-fault default page (see debug.phx_faultdef)
void PhxBringup::faultDefaultOn() {
    if (!gFaultPage) {
        gFaultPage = IOBufferMemoryDescriptor::inTaskWithPhysicalMask(kernel_task, kIODirectionInOut | kIOMemoryPhysicallyContiguous,
                                                                      4096, 0x00007FFFFFFFF000ull);
        if (!gFaultPage || gFaultPage->prepare() != kIOReturnSuccess) {
            OSSafeReleaseNULL(gFaultPage);
            IOLog("PhxBringup: no page for the GFX fault default\n");
            return;
        }
        bzero(gFaultPage->getBytesNoCopy(), 4096);
    }
    const uint64_t pa = gFaultPage->getPhysicalSegment(0, nullptr, kIOMemoryMapperNone);
    wreg(kRegFaultDefLo, static_cast<uint32_t>(pa >> 12));
    wreg(kRegFaultDefHi, static_cast<uint32_t>(pa >> 44));
    wreg(kRegFaultCntl, rreg(kRegFaultCntl) | kFaultEnableDefault);
    wreg(kRegInvEng17Req, 0x00F80001u);   // VMID 0, every flush type
    for (int i = 0; i < 1000 && !(rreg(kRegInvEng17Ack) & 1u); i++)
        IODelay(1);
    gFaultDefApplied++;
    IOLog("PhxBringup: GFX fault default page 0x%llx, FAULT_CNTL 0x%x\n", pa, rreg(kRegFaultCntl));
}

int PhxBringup::vmWalk(char *b, size_t n) {
    const uint32_t vmid = static_cast<uint32_t>(gWalkVmid);
    const uint64_t va = static_cast<uint64_t>(gWalkVa) & 0x0000FFFFFFFFFFFFull;
    if (!mmio || !gpuLock || vmid < kFirstUserVmid || vmid >= kFirstUserVmid + kNumUserVmids)
        return snprintf(b, n, "set debug.phx_vmwalk_vmid (8..15) and debug.phx_vmwalk_va");
    IOLockLock(gpuLock);
    const uint32_t handle = hwv[vmid - kFirstUserVmid].ctx;
    int o = snprintf(b, n, "vmid %u ctx %u va 0x%llx;", vmid, handle, va);
    if (handle) {
        const VmCtx &c = vm[handle - 1];
        uint32_t regLo, regHi;
        regLo = rreg(kRegCtx0BaseLo + 2 * vmid); regHi = rreg(kRegCtx0BaseLo + 2 * vmid + 1);
        o += snprintf(b + o, n - static_cast<size_t>(o), " root 0x%llx (hub base 0x%x_%08x, mm 0x%08x) used %u/%u;", c.phys, regHi, regLo,
                      rreg(kMmCtx0BaseLo + 2 * vmid), c.used, c.pages);
        uint64_t tbl = c.phys;
        for (int shift = 39; shift >= 12 && static_cast<size_t>(o) < n; shift -= 9) {
            const uint64_t *t = ptTable(c, tbl);
            if (!t) { o += snprintf(b + o, n - static_cast<size_t>(o), " L%d table 0x%llx not ours", shift, tbl); break; }
            const uint64_t e = t[(va >> shift) & 511];
            o += snprintf(b + o, n - static_cast<size_t>(o), " L%d[%llu]=0x%llx", shift, (va >> shift) & 511, e);
            if (!(e & 1))
                break;
            tbl = e & kPtAddrMask;
        }
    }
    IOLockUnlock(gpuLock);
    return o;
}

int PhxBringup::gcFaultStat(char *b, size_t n) {
    if (!mmio || !gpuReady())
        return snprintf(b, n, "gpu not ready");
    const uint32_t st = rreg(kRegFaultStatus);
    return snprintf(b, n, "applied %u; FAULT_CNTL 0x%08x DEFAULT 0x%x_%08x; STATUS 0x%08x (vmid %u cid %u rw %u) ADDR 0x%x_%08x (page); tlb flushes %d stale-ack %d timeouts %d max %u us; ring flushes %d",
                    gFaultDefApplied, rreg(kRegFaultCntl), rreg(kRegFaultDefHi), rreg(kRegFaultDefLo), st, (st >> 20) & 15,
                    (st >> 9) & 0x1ff, (st >> 18) & 1, rreg(kRegFaultAddrHi), rreg(kRegFaultAddrLo), (int)gInvCount, (int)gInvStaleAck,
                    (int)gInvTimeouts, gInvMaxUs, (int)gRingFlushes);
}

// gpuLock held (or no submitter left): the hardware state behind the VCN queue and the MMHUB setup is gone
void PhxBringup::vcnForget() {
    gq[2].ready = false;
    gVcnOn = 0;
    gMmvmOn = 0;
    gVcnStuck = 0;
}

int PhxBringup::vcnCtl(int v) {
    if (!mmio || !fbAper || !fbMcBase)
        return ENXIO;
    if (!gVcnLock && !(gVcnLock = IOLockAlloc()))
        return ENOMEM;
    IOLockLock(gVcnLock);
    int r = 0;
    if (v == 0) {
        if (gpuLock && gq[2].ready) {
            IOLockLock(gpuLock);
            const bool idle = gVcnStuck || queueFence(gq[2]) >= (gq[2].head != gq[2].tail ? gq[2].fseq[(gq[2].tail - 1) & 63] : 0);
            if (idle && !gMmvmOn)
                gq[2].ready = false;
            else
                r = EBUSY;   // pending VCN work or MMHUB VM still on
            IOLockUnlock(gpuLock);
        }
        if (!r)
            gVcnOn = 0;
    } else if (v == 1) {
        const uint32_t ps = rreg(kVcnPowerStatus);
        if (ps == 0xFFFFFFFFu || (ps & 3) != 1) {
            gVcnLastErr = 1; r = ENODEV;   // VCN0 not powered up (no bring-up in this boot)
        } else {
            const uint64_t mc = static_cast<uint64_t>(rreg(kVcnRbBaseLo)) | (static_cast<uint64_t>(rreg(kVcnRbBaseHi)) << 32);
            const uint32_t rp = rreg(kVcnRbRptr), wp = rreg(kVcnRbWptr);
            const uint64_t off = mc - fbMcBase;
            // the ring must be 4 KiB of VRAM the CPU reaches through BAR0, with the fence page right behind it
            if (mc < fbMcBase || (off & 0xFFF) || off + 0x2000 > fbAperLen || rreg(kVcnRbSize) != kVcnRingDw ||
                (rreg(kVcnRbEnable) & 1) == 0) {
                gVcnLastErr = 2; r = EINVAL;
            } else if (rp != wp || (wp & 63) || wp >= kVcnRingDw) {
                gVcnLastErr = 3; r = EBUSY;    // not idle
            } else if (!gpuLock) {
                r = ENXIO;
            } else {
                IOLockLock(gpuLock);   // the ring is the third queue on the global sequence
                GpuQueue &q = gq[2];
                bzero(&q, sizeof(q));
                q.vcn = true;
                q.ringOff = static_cast<uint32_t>(off);
                q.ringDw = kVcnRingDw;
                q.fenceOff = static_cast<uint32_t>(off + 0x1000);
                q.wptr = q.doneEnd = wp;
                gVcnStuck = 0;
                gVcnForced = 0;
                *reinterpret_cast<volatile uint32_t *>(fbAper->getVirtualAddress() + q.fenceOff) = static_cast<uint32_t>(gSeq);
                __asm__ __volatile__("sfence" ::: "memory");
                hdpFlush();
                q.ready = true;
                IOLockUnlock(gpuLock);
                gVcnWptr = wp;
                gVcnOn = 1;
                gVcnLastErr = 0;
                IOLog("PhxBringup: adopted VCN0 ring=+0x%llx wptr=0x%x\n", off, wp);
            }
        }
    } else if (v == 2) {
        if (!gVcnOn || !gq[2].ready || queueFence(gq[2]) < (gq[2].head != gq[2].tail ? gq[2].fseq[(gq[2].tail - 1) & 63] : 0)) {
            r = gVcnOn ? EBUSY : EINVAL;
        } else {
            IOLockLock(gpuLock);
            GpuQueue &q = gq[2];
            for (uint32_t i = 0; i < 64; i++)
                ringPut(q, i, i ? 0u : 0x00000001u);   // VCN_ENC_CMD_END + 63 VCN_ENC_CMD_NO_OP
            q.wptr += 64;
            q.doneEnd = q.wptr;   // nothing to retire: a ring test carries no fence
            const uint32_t nw = static_cast<uint32_t>(q.wptr & (kVcnRingDw - 1));
            __asm__ __volatile__("sfence" ::: "memory");
            hdpFlush();
            const uint64_t t0 = phxNowNs();
            wreg(kVcnRbWptr, nw);
            uint32_t rp = 0;
            for (int i = 0; i < 2000 && (rp = rreg(kVcnRbRptr)) != nw; i++)
                IODelay(10);
            IOLockUnlock(gpuLock);
            gVcnLastUs = static_cast<uint32_t>((phxNowNs() - t0) / 1000);
            gVcnWptr = nw;
            if (rp == nw) {
                gVcnTestsOk++;
            } else {
                gVcnTestsFail++;
                gVcnLastErr = 4;
                gVcnOn = 0;   // stuck: stop using it
                r = ETIMEDOUT;
            }
        }
    } else {
        r = EINVAL;
    }
    IOLockUnlock(gVcnLock);
    return r;
}

int PhxBringup::vcnStat(char *b, size_t n) {
    const bool up = vcnPowered();   // registers of an unpowered VCN read 0xffffffff; do not touch them then
    const volatile uint32_t *fence = fbAper && gq[2].ready ? reinterpret_cast<const volatile uint32_t *>(fbAper->getVirtualAddress() + gq[2].fenceOff) : nullptr;
    return snprintf(b, n, "vcn %d stuck %d (times %d) queue %d; wptr 0x%x; tests ok %u fail %u last %u us; last err %u; submits %lld; lost fences %u (last: seq 0x%llx fence 0x%x after %u ms); longest pending %u ms; UVD_POWER_STATUS 0x%08x UVD_STATUS 0x%08x RB_ENABLE 0x%08x RB_BASE 0x%x_%08x RB_SIZE 0x%x RPTR 0x%x WPTR 0x%x; fence 0x%x seq 0x%llx",
                    gVcnOn, (int)gVcnStuck, (int)gVcnStuckCount, gq[2].ready ? 1 : 0, gVcnWptr, gVcnTestsOk, gVcnTestsFail, gVcnLastUs, gVcnLastErr,
                    (long long)gVcnSubmits, gVcnLostFences, (unsigned long long)gVcnLostSeq, gVcnLostFence, gVcnLostAgeMs,
                    gVcnMaxPendMs, mmio ? rreg(kVcnPowerStatus) : 0, up ? rreg(kVcnStatus) : 0, up ? rreg(kVcnRbEnable) : 0,
                    up ? rreg(kVcnRbBaseHi) : 0, up ? rreg(kVcnRbBaseLo) : 0, up ? rreg(kVcnRbSize) : 0,
                    up ? rreg(kVcnRbRptr) : 0, up ? rreg(kVcnRbWptr) : 0, fence ? fence[0] : 0, (unsigned long long)gSeq);
}

int PhxBringup::mmvmCtl(int v) {
    if (!mmio || !gpuLock)
        return ENXIO;
    if (v != 0 && v != 1)
        return EINVAL;
    IOLockLock(gpuLock);
    int r = 0;
    if (v == 1 && !gMmvmOn) {
        if (gq[2].ready && rreg(kVcnRbRptr) != rreg(kVcnRbWptr)) {
            IOLockUnlock(gpuLock);
            return EBUSY;   // VCN must be idle while its hub changes mode
        }
        if (!gMmDummy) {
            gMmDummy = IOBufferMemoryDescriptor::inTaskWithPhysicalMask(kernel_task, kIODirectionInOut | kIOMemoryPhysicallyContiguous,
                                                                        4096, 0x00007FFFFFFFF000ull);
            if (!gMmDummy || gMmDummy->prepare() != kIOReturnSuccess) {
                OSSafeReleaseNULL(gMmDummy);
                IOLockUnlock(gpuLock);
                return ENOMEM;
            }
            bzero(gMmDummy->getBytesNoCopy(), 4096);
        }
        const uint64_t dpa = gMmDummy->getPhysicalSegment(0, nullptr, kIOMemoryMapperNone);
        gMmvmSaved[0] = rreg(kMmL2Cntl); gMmvmSaved[1] = rreg(kMmL2Cntl3); gMmvmSaved[2] = rreg(kMmL2Cntl4);
        gMmvmSaved[3] = rreg(kMmL2Cntl5); gMmvmSaved[4] = rreg(kMmMxL1TlbCntl); gMmvmSaved[5] = rreg(kMmFaultCntl2);
        gMmvmSaved[6] = rreg(kMmSysapDefLsb); gMmvmSaved[7] = rreg(kMmFaultDefLo);
        gMmvmSaved[8] = rreg(kMmSysapDefMsb); gMmvmSaved[9] = rreg(kMmFaultDefHi);
        gMmvmBad = 0;
        // mmhub_v3_0_1_gart_enable, without context 0 (VMID 0 = display, the VCN ring and fence, IH: all inside the
        // system aperture, which stays as the firmware set it)
        for (uint32_t n = 0; n < 18; n++)
            wreg(kMmEng0Sem + n, 0);
        for (uint32_t n = 0; n < 18; n++) {
            wreg(kMmEng0RangeLo + 2 * n, 0xFFFFFFFFu);
            wreg(kMmEng0RangeLo + 2 * n + 1, 0x1F);
        }
        wreg(kMmSysapDefLsb, static_cast<uint32_t>(dpa >> 12));
        wreg(kMmSysapDefMsb, static_cast<uint32_t>(dpa >> 44));
        wreg(kMmFaultDefLo, static_cast<uint32_t>(dpa >> 12));
        wreg(kMmFaultDefHi, static_cast<uint32_t>(dpa >> 44));
        wreg(kMmIdApLowLo, 0xFFFFFFFFu);
        wreg(kMmIdApLowLo + 1, 0xF);
        for (uint32_t i = 2; i < 6; i++)
            wreg(kMmIdApLowLo + i, 0);
        wreg(kMmFaultCntl2, 0x000E0000);
        for (uint32_t vmid = kFirstUserVmid; vmid < kFirstUserVmid + kNumUserVmids; vmid++) {
            wreg(kMmCtx0StartLo + 2 * vmid, 0);
            wreg(kMmCtx0StartLo + 2 * vmid + 1, 0);
            wreg(kMmCtx0EndLo + 2 * vmid, 0xffffffff);
            wreg(kMmCtx0EndLo + 2 * vmid + 1, 0xf);
        }
        wreg(kMmL2Cntl3, 0x80130009);
        wreg(kMmL2Cntl4, 0x00000001);
        wreg(kMmL2Cntl5, 0x00003FE0);
        wreg(kMmL2Cntl, 0x00080E01);
        wreg(kMmL2Cntl2, 0x00000003);
        wreg(kMmMxL1TlbCntl, 0x00001859);
        if (rreg(kMmMxL1TlbCntl) != 0x1859) gMmvmBad |= 1;
        if (rreg(kMmL2Cntl) != 0x00080E01) gMmvmBad |= 2;
        if (rreg(kMmL2Cntl3) != 0x80130009) gMmvmBad |= 4;
        gMmvmOn = 1;
        for (uint32_t i = 0; i < kNumUserVmids; i++) {   // contexts already holding a VMID: mirror their roots now
            if (!hwv[i].ctx)
                continue;
            const uint32_t vmid = kFirstUserVmid + i;
            const VmCtx &c = vm[hwv[i].ctx - 1];
            wreg(kMmCtx0BaseLo + 2 * vmid, static_cast<uint32_t>(c.phys | 1));
            wreg(kMmCtx0BaseLo + 2 * vmid + 1, static_cast<uint32_t>(c.phys >> 32));
            wreg(kMmCtx0Cntl + vmid, 0x01fffe07);
        }
        mmhubFlush(0);
        for (uint32_t i = 0; i < kNumUserVmids; i++)
            if (hwv[i].ctx)
                mmhubFlush(kFirstUserVmid + i);
        IOLog("PhxBringup: MMHUB VM on (bad 0x%x)\n", gMmvmBad);
    } else if (v == 0 && gMmvmOn) {
        if (gq[2].ready && !gVcnStuck && rreg(kVcnRbRptr) != rreg(kVcnRbWptr)) {
            IOLockUnlock(gpuLock);
            return EBUSY;
        }
        for (uint32_t vmid = kFirstUserVmid; vmid < kFirstUserVmid + kNumUserVmids; vmid++)
            wreg(kMmCtx0Cntl + vmid, 0x01fffe00);
        wreg(kMmMxL1TlbCntl, gMmvmSaved[4]);
        wreg(kMmL2Cntl, gMmvmSaved[0]);
        wreg(kMmL2Cntl3, gMmvmSaved[1]);
        wreg(kMmL2Cntl4, gMmvmSaved[2]);
        wreg(kMmL2Cntl5, gMmvmSaved[3]);
        wreg(kMmFaultCntl2, gMmvmSaved[5]);
        wreg(kMmSysapDefLsb, gMmvmSaved[6]);
        wreg(kMmSysapDefMsb, gMmvmSaved[8]);
        wreg(kMmFaultDefLo, gMmvmSaved[7]);
        wreg(kMmFaultDefHi, gMmvmSaved[9]);
        wreg(kMmL2Cntl2, 0x00000003);
        gMmvmOn = 0;
        IOLog("PhxBringup: MMHUB VM off\n");
    }
    IOLockUnlock(gpuLock);
    return r;
}

int PhxBringup::mmvmStat(char *b, size_t n) {
    if (!mmio)
        return snprintf(b, n, "no mmio");
    int o = snprintf(b, n, "mmvm %d bad 0x%x; MX_L1_TLB_CNTL 0x%08x L2_CNTL 0x%08x L2_CNTL3 0x%08x L2_STATUS 0x%08x; fault status 0x%08x addr 0x%x_%08x; flushes %u (skipped %u) timeouts %u max %u us; vcn submits %lld; ctx:",
                     gMmvmOn, gMmvmBad, rreg(kMmMxL1TlbCntl), rreg(kMmL2Cntl), rreg(kMmL2Cntl3), rreg(kMmL2Status),
                     rreg(kMmFaultStatus), rreg(kMmFaultAddrHi), rreg(kMmFaultAddrLo), gMmvmFlushes, gMmvmFlushSkipped, gMmvmFlushTimeouts,
                     gMmvmFlushMaxUs, (long long)gVcnSubmits);
    for (uint32_t vmid = kFirstUserVmid; vmid < kFirstUserVmid + kNumUserVmids && o > 0 && static_cast<size_t>(o) < n; vmid++)
        o += snprintf(b + o, n - static_cast<size_t>(o), " %u:%08x/%08x", vmid, rreg(kMmCtx0Cntl + vmid),
                      rreg(kMmCtx0BaseLo + 2 * vmid));
    return o;
}

bool PhxBringup::vcnSubmitReady() const {
    if (gVcnStuck && gq[2].ready) {   // the slow job did finish: the queue is usable again
        const GpuQueue &q = gq[2];
        if (q.head == q.tail || queueFence(q) >= q.fseq[(q.tail - 1) & 63])
            gVcnStuck = 0;
    }
    return gq[2].ready && !gVcnStuck && gMmvmOn && !gMmvmBad;
}

// A VCN unified-ring frame as Linux writes it (vcn_v2_0_enc_ring_emit_ib, emit_fence, insert_end, NOP pad to 64 dw):
// IB {2, vmid, va_lo, va_hi, len} per IB, FENCE {3, addr_lo, addr_hi, seq, TRAP} into VRAM (VMID 0), END {1}
IOReturn PhxBringup::gpuSubmitVcn(uint32_t handle, const uint64_t *ibVa, const uint32_t *ibDw, uint32_t n, uint64_t *seqOut) {
    if (!vcnSubmitReady() || !vmCtx(handle))
        return kIOReturnNotReady;
    GpuQueue &q = gq[2];
    const uint32_t need = (n * 5 + 6 + 63) & ~63u;
    if (need + 64 > q.ringDw)
        return kIOReturnBadArgument;
    IOLockLock(gpuLock);
    for (int spin = 0;; spin++) {
        if (!q.ready) {   // went away while this thread waited for the lock
            IOLockUnlock(gpuLock);
            return kIOReturnNotReady;
        }
        const uint64_t done = queueFence(q);
        while (q.head != q.tail && q.fseq[q.head & 63] <= done) {
            q.doneEnd = q.fend[q.head & 63];
            q.head++;
        }
        if (q.tail - q.head < 63 && q.wptr + need - q.doneEnd <= q.ringDw - 64)
            break;
        if (spin > 40000) {
            IOLockUnlock(gpuLock);
            return kIOReturnBusy;
        }
        IODelay(50);
    }
    const uint32_t vmid = vmBind(handle);
    if (!vmid) {
        IOLockUnlock(gpuLock);
        return kIOReturnBusy;
    }
    if (!vm[handle - 1].usedVcn) {   // from here on this context's maps and unmaps invalidate MMHUB too
        vm[handle - 1].usedVcn = true;
        mmhubFlush(vmid);
    }
    uint32_t k = 0;
    for (uint32_t i = 0; i < n; i++) {
        ringPut(q, k++, 0x00000002);   // VCN_ENC_CMD_IB
        ringPut(q, k++, vmid);
        ringPut(q, k++, static_cast<uint32_t>(ibVa[i]) & ~3u);
        ringPut(q, k++, static_cast<uint32_t>(ibVa[i] >> 32) & 0xFFFF);
        ringPut(q, k++, ibDw[i]);
    }
    const uint64_t seq = ++gSeq;
    hwv[vmid - kFirstUserVmid].lastSeq = seq;
    const uint64_t fenceMc = fbMcBase + q.fenceOff;
    ringPut(q, k++, 0x00000003);       // VCN_ENC_CMD_FENCE
    ringPut(q, k++, static_cast<uint32_t>(fenceMc));
    ringPut(q, k++, static_cast<uint32_t>(fenceMc >> 32));
    ringPut(q, k++, static_cast<uint32_t>(seq));
    ringPut(q, k++, 0x00000004);       // VCN_ENC_CMD_TRAP
    ringPut(q, k++, 0x00000001);       // VCN_ENC_CMD_END
    while (k < need)
        ringPut(q, k++, 0);            // VCN_ENC_CMD_NO_OP
    q.wptr += k;
    q.fseq[q.tail & 63] = seq;
    q.fend[q.tail & 63] = q.wptr;
    gVcnSubAbs[q.tail & 63] = mach_absolute_time();
    __asm__ __volatile__("" ::: "memory");
    q.tail = q.tail + 1;
    __asm__ __volatile__("" ::: "memory");
    gSeqPub = seq;
    __asm__ __volatile__("sfence" ::: "memory");
    (void)*reinterpret_cast<volatile uint32_t *>(fbAper->getVirtualAddress() + q.ringOff);
    hdpFlush();
    wreg(kVcnRbWptr, static_cast<uint32_t>(q.wptr & (q.ringDw - 1)));
    gVcnWptr = static_cast<uint32_t>(q.wptr & (q.ringDw - 1));
    OSIncrementAtomic64(&gVcnSubmits);
    IOLockUnlock(gpuLock);
    *seqOut = seq;
    return kIOReturnSuccess;
}

static int phxVmWalkSysctl SYSCTL_HANDLER_ARGS {
    char b[512];
    const int len = gPhx ? gPhx->vmWalk(b, sizeof b) : snprintf(b, sizeof b, "no PhxBringup");
    return SYSCTL_OUT(req, b, static_cast<size_t>(len) + 1);
}
static int phxGcFaultStatSysctl SYSCTL_HANDLER_ARGS {
    char b[384];
    const int len = gPhx ? gPhx->gcFaultStat(b, sizeof b) : snprintf(b, sizeof b, "no PhxBringup");
    return SYSCTL_OUT(req, b, static_cast<size_t>(len) + 1);
}
static int phxVcnSysctl SYSCTL_HANDLER_ARGS {
    int v = gVcnOn;
    const int err = sysctl_handle_int(oidp, &v, 0, req);
    if (err || !req->newptr)
        return err;
    return gPhx ? gPhx->vcnCtl(v) : ENXIO;
}
static int phxVcnStatSysctl SYSCTL_HANDLER_ARGS {
    char b[640];
    const int len = gPhx ? gPhx->vcnStat(b, sizeof b) : snprintf(b, sizeof b, "no PhxBringup");
    return SYSCTL_OUT(req, b, static_cast<size_t>(len) + 1);
}
static int phxMmvmSysctl SYSCTL_HANDLER_ARGS {
    int v = gMmvmOn;
    const int err = sysctl_handle_int(oidp, &v, 0, req);
    if (err || !req->newptr)
        return err;
    return gPhx ? gPhx->mmvmCtl(v) : ENXIO;
}
static int phxMmvmStatSysctl SYSCTL_HANDLER_ARGS {
    char b[768];
    const int len = gPhx ? gPhx->mmvmStat(b, sizeof b) : snprintf(b, sizeof b, "no PhxBringup");
    return SYSCTL_OUT(req, b, static_cast<size_t>(len) + 1);
}

// ---- build 49: frames copied into the scan-out by the GPU (phx_kcopy_abi.h) -------------------------------------
// The display pipe copied each finished frame IOSurface -> scan-out with the CPU: ~8.6 ms per 1080p frame at ~100
// frames/s, 99 % of WindowServer's CPU during a YouTube video (hack wsprof, Victus 740M, 2026-12-03). Here the gfx queue
// copies it with CP DMA_DATA in a context of the kernel's own. Its page tables hold only: the IB page (read-only), the
// scan-out (the carve-out range PhxAMDFB names, nothing else of it), and the source frame (read-only, re-mapped on every
// call). A wrong packet can therefore only ever write the scan-out.
static constexpr uint64_t kKcIbVa = 0x40000000ull, kKcDstVa = 0x80000000ull, kKcSrcVa = 0x100000000ull;
static constexpr uint32_t kKcIbBytes = 64u << 10;
static constexpr uint64_t kKcMaxBytes = 64ull << 20;   // the VA gaps above; a 4K frame is 33 MB
static constexpr uint32_t kKcChunk = 16u << 20;        // BYTE_COUNT is 26 bits; 16 MiB per packet

IOReturn PhxBringup::vmMapPhys(uint32_t handle, uint64_t va, uint64_t phys, uint64_t size, uint64_t flags) {
    if (!vmCtx(handle))
        return kIOReturnNotReady;
    VmCtx &c = vm[handle - 1];
    IOReturn r = kIOReturnSuccess;
    IOLockLock(gpuLock);
    for (uint64_t p = 0; p < size; p += 4096) {
        uint64_t *pte = vmPte(c, va + p, true);
        if (!pte) {
            r = kIOReturnNoMemory;
            break;
        }
        *pte = ((phys + p) & kPtAddrMask) | flags;
        flushLine(pte);
    }
    if (c.hw)
        vmFlushTlb(c.hw);
    IOLockUnlock(gpuLock);
    return r;
}

IOReturn PhxBringup::callPlatformFunction(const OSSymbol *fn, bool wait, void *p1, void *p2, void *p3, void *p4) {
    if (fn && fn->isEqualTo(PHX_KCOPY_FN_GPU))
        return kernelGpuCopy(static_cast<PhxKCopyReq *>(p1));
    return IOService::callPlatformFunction(fn, wait, p1, p2, p3, p4);
}

IOReturn PhxBringup::kernelGpuCopy(PhxKCopyReq *r) {
    if (!r || r->version != PHX_KCOPY_VERSION)
        return kIOReturnBadArgument;
    r->status = PHX_KCOPY_ST_OFF;
    r->gpuUs = 0;
    IOMemoryDescriptor *src = static_cast<IOMemoryDescriptor *>(r->src);
    if (kcBroken || !kcLock || !gpuReady() || !fbPhys || !fbSize || !src)
        return kIOReturnNotReady;
    if (!r->rows || !r->rowBytes || (r->rowBytes & 3) || (r->srcPitch & 3) || (r->dstPitch & 3) || (r->srcOff & 3) ||
        r->rowBytes > r->srcPitch || r->rowBytes > r->dstPitch) {
        r->status = PHX_KCOPY_ST_BADARG;
        return kIOReturnBadArgument;
    }
    const uint64_t srcBytes = static_cast<uint64_t>(r->srcPitch) * (r->rows - 1) + r->rowBytes;
    const uint64_t dstBytes = static_cast<uint64_t>(r->dstPitch) * (r->rows - 1) + r->rowBytes;
    const bool linear = r->srcPitch == r->dstPitch;   // one run (padding included) instead of a packet per row
    const uint32_t packets = linear ? static_cast<uint32_t>((srcBytes + kKcChunk - 1) / kKcChunk) : r->rows;
    if (srcBytes > kKcMaxBytes || dstBytes > kKcMaxBytes || r->srcOff + srcBytes > src->getLength() ||
        r->dstOff > fbSize || dstBytes > fbSize - r->dstOff || packets * 7u > kKcIbBytes / 4) {
        r->status = PHX_KCOPY_ST_BADARG;
        return kIOReturnBadArgument;
    }
    IOLockLock(kcLock);
    IOReturn ret = kIOReturnSuccess;
    if (!kcBroken && !kcCtx) {   // first call: the context and its IB page
        kcCtx = vmidAlloc();
        if (kcCtx)
            kcIb = IOBufferMemoryDescriptor::inTaskWithOptions(kernel_task, kIODirectionInOut, kKcIbBytes, 4096);
        if (kcIb && kcIb->prepare() != kIOReturnSuccess)
            OSSafeReleaseNULL(kcIb);
        if (!kcIb || vmMap(kcCtx, kKcIbVa, kcIb, 0, kKcIbBytes, false) != kIOReturnSuccess) {
            kcBroken = true;   // not retried: the CPU copies every frame, as before
            IOLog("PhxBringup: GPU frame copy unavailable (context %u, IB %p)\n", kcCtx, kcIb);
        }
    }
    if (kcBroken) {
        IOLockUnlock(kcLock);
        return kIOReturnNotReady;
    }
    // the scan-out: system-page PTEs (as every mapping here) at the carve-out's own physical address, which PhxAMDFB
    // checked against the BAR before naming it (aliasMap); mapped once, again only if the scan-out moves
    const uint64_t dMap = r->dstOff & ~4095ull, dLen = ((r->dstOff + dstBytes + 4095) & ~4095ull) - dMap;
    if (dMap != kcDstOff || dLen != kcDstLen) {
        kcDstOff = ~0ull;
        if (vmMapPhys(kcCtx, kKcDstVa, fbPhys + dMap, dLen, kPteSysFlags) != kIOReturnSuccess) {
            IOLockUnlock(kcLock);
            r->status = PHX_KCOPY_ST_MAP;
            return kIOReturnNoMemory;
        }
        kcDstOff = dMap;
        kcDstLen = dLen;
    }
    // the source frame, read-only; the caller keeps it wired until this returns
    const uint64_t sMap = r->srcOff & ~4095ull;
    if (vmMap(kcCtx, kKcSrcVa, src, sMap, r->srcOff + srcBytes - sMap, false) != kIOReturnSuccess) {
        IOLockUnlock(kcLock);
        r->status = PHX_KCOPY_ST_MAP;
        return kIOReturnNoMemory;
    }
    // DMA_DATA (PM4 type 3, opcode 0x50), as Mesa's radv_cs_emit_cp_dma on GFX9+: SRC_SEL and DST_SEL 3 (TC_L2), ME;
    // BYTE_COUNT in COMMAND [25:0]. CP_SYNC on the last packet holds the CP until the copy is done, so gpuSubmit's
    // RELEASE_MEM (GL2 writeback, then the fence) comes after the pixels are in memory.
    uint32_t *ib = static_cast<uint32_t *>(kcIb->getBytesNoCopy());
    uint32_t n = 0;
    const uint64_t s0 = kKcSrcVa + (r->srcOff - sMap), d0 = kKcDstVa + (r->dstOff - dMap);
    for (uint32_t i = 0; i < packets; i++) {
        uint64_t s, d;
        uint32_t bytes;
        if (linear) {
            s = s0 + static_cast<uint64_t>(i) * kKcChunk;
            d = d0 + static_cast<uint64_t>(i) * kKcChunk;
            bytes = static_cast<uint32_t>(srcBytes - static_cast<uint64_t>(i) * kKcChunk < kKcChunk
                                              ? srcBytes - static_cast<uint64_t>(i) * kKcChunk : kKcChunk);
        } else {
            s = s0 + static_cast<uint64_t>(i) * r->srcPitch;
            d = d0 + static_cast<uint64_t>(i) * r->dstPitch;
            bytes = r->rowBytes;
        }
        ib[n++] = 0xC0055000u;                                                   // PACKET3(DMA_DATA, 5)
        ib[n++] = (3u << 20) | (3u << 29) | (i + 1 == packets ? (1u << 31) : 0u);   // DST/SRC_SEL TC_L2, CP_SYNC last
        ib[n++] = static_cast<uint32_t>(s);
        ib[n++] = static_cast<uint32_t>(s >> 32);
        ib[n++] = static_cast<uint32_t>(d);
        ib[n++] = static_cast<uint32_t>(d >> 32);
        ib[n++] = bytes;
    }
    __asm__ __volatile__("mfence" ::: "memory");   // the IB page is snooped system memory: in memory before the doorbell
    const uint64_t ibVa = kKcIbVa;
    const uint32_t ibDw = n;
    uint64_t seq = 0;
    const uint64_t t0 = mach_absolute_time();
    ret = gpuSubmit(kcCtx, true, &ibVa, &ibDw, 1, &seq);
    if (ret != kIOReturnSuccess) {
        IOLockUnlock(kcLock);
        r->status = PHX_KCOPY_ST_SUBMIT;
        return ret;
    }
    // this queue's own fence (gpuRetired would also wait for older work on the other queue): spin ~2 ms, then sleep,
    // 200 ms in all
    const GpuQueue &q = gq[1].ready ? gq[1] : gq[0];
    bool done = false;
    for (int i = 0; i < 200 && !(done = queueFence(q) >= seq); i++)
        IODelay(10);
    for (int i = 0; i < 200 && !done; i++) {
        IOSleep(1);
        done = queueFence(q) >= seq;
    }
    uint64_t ns = 0;
    absolutetime_to_nanoseconds(mach_absolute_time() - t0, &ns);
    r->gpuUs = ns / 1000;
    if (!done) {
        kcBroken = true;
        r->status = PHX_KCOPY_ST_TIMEOUT;
        ret = kIOReturnTimeout;
        IOLog("PhxBringup: GPU frame copy: fence %llu not back after %llu us -- path off for this boot\n", seq, r->gpuUs);
    } else {
        r->status = PHX_KCOPY_ST_OK;
        if (kcLogs < 4 || (kcLogs & 0x3fff) == 0)
            IOLog("PhxBringup: GPU frame copy #%u: %u rows x %u B (%s, %u packets) in %llu us\n", kcLogs + 1, r->rows,
                  r->rowBytes, linear ? "one run" : "per row", packets, r->gpuUs);
        kcLogs++;
    }
    IOLockUnlock(kcLock);
    return ret;
}

IOReturn PhxBringup::doorbellWrite(uint64_t byteOff, uint64_t value) {
    if (!doorbellMap)
        return kIOReturnNotReady;
    if ((byteOff & 7) || byteOff + 8 > doorbellMap->getLength())
        return kIOReturnBadArgument;
    *reinterpret_cast<volatile uint64_t *>(doorbellMap->getVirtualAddress() + byteOff) = value;
    return kIOReturnSuccess;
}

IOReturn PhxBringup::vramWrite(uint32_t byteOff, uint32_t value) {
    if (!fbAper)
        return kIOReturnNotReady;
    if ((byteOff & 3) || static_cast<uint64_t>(byteOff) + 4 > fbAperLen)
        return kIOReturnBadArgument;
    *reinterpret_cast<volatile uint32_t *>(fbAper->getVirtualAddress() + byteOff) = value;
    __asm__ __volatile__("sfence" ::: "memory");
    return kIOReturnSuccess;
}

// psp_wait_for(C2PMSG_64, MBOX_TOS_RESP_FLAG, MBOX_TOS_RESP_MASK): response flag set and status 0.
bool PhxBringup::pspWaitTos(uint32_t timeoutMs) const {
    for (uint32_t i = 0; i < timeoutMs * 10; i++) {
        if ((rreg(cr.psp_c2pmsg_64) & PHX_MBOX_TOS_MASK) == PHX_MBOX_TOS_READY)
            return true;
        IODelay(100);
    }
    return false;
}

// Debug selector 101: create / destroy the PSP 13.0.4 KM ring the way Linux psp_v13_0_ring_create / _stop and
// Cobalt64 psp_v14_0.cpp do. The ring lives in VRAM at carveOffset; the CPU writes it through the BAR0
// framebuffer aperture, which is MMIO above system RAM — so the PSP sees the bytes and the macOS heap is never
// touched. The MC address handed to the PSP is fbMcBase + carveOffset.
IOReturn PhxBringup::pspRing(uint32_t op, uint64_t carveOffset, uint64_t out[4]) {
    if (!hwWritesAllowed())
        return kIOReturnUnsupported;
    if (!mmio || !fbAper || !fbMcBase)
        return kIOReturnNotReady;
    IOReturn r = kIOReturnSuccess;
    IOLockLock(smuLock);
    if (op == 1) {
        if (ringMc) {
            r = kIOReturnExclusiveAccess;   // a ring is already live; destroy it first
        } else if ((carveOffset & 0xFFF) || carveOffset + PHX_PSP_FENCE_REL + 0x1000 > PHX_VRAM_TMR_OFF ||
                   PHX_VRAM_FWBUF_OFF + PHX_VRAM_FWBUF_SIZE > fbAperLen) {
            r = kIOReturnBadArgument;        // ring+cmd+fence must sit below the TMR; fw_buf must fit the aperture
        } else {
            volatile uint32_t *ring = reinterpret_cast<volatile uint32_t *>(fbAper->getVirtualAddress() + carveOffset);
            uint32_t nonzero = 0;
            for (uint32_t i = 0; i < PHX_PSP_RING_BUF_SIZE / 4; i++)
                nonzero |= ring[i];
            out[2] = nonzero == 0;           // report whether the VRAM region was already clear (informational)
            for (uint32_t i = 0; i < PHX_PSP_RING_BUF_SIZE / 4; i++)
                ring[i] = 0;                 // zero the ring buffer (Linux memsets ring_mem; safe via BAR0)
            if (!pspWaitTos(2000)) {
                r = kIOReturnNotReady;       // SOS not ready to accept the ring
            } else {
                ringMc = fbMcBase + carveOffset;
                wreg(cr.psp_c2pmsg_69, static_cast<uint32_t>(ringMc));
                wreg(cr.psp_c2pmsg_70, static_cast<uint32_t>(ringMc >> 32));
                wreg(cr.psp_c2pmsg_71, PHX_PSP_RING_SIZE);
                wreg(cr.psp_c2pmsg_64, PHX_PSP_RING_TYPE_KM << 16);
                IOSleep(20);
                if (!pspWaitTos(2000)) {
                    r = kIOReturnTimeout;    // raw C2PMSG_64 (with PSP status in bits 15:0) returned in out[0]
                    ringMc = 0;              // not established: allow destroy + retry
                } else {
                    // Ring is live. Lay the GPCOM command + fence buffers just above it and zero them,
                    // then reset the doorbell so wptr agrees with our slot 0 (Linux psp_v13_0_ring_create).
                    ringOff = carveOffset;
                    cmdOff = carveOffset + PHX_PSP_CMD_REL;
                    fenceOff = carveOffset + PHX_PSP_FENCE_REL;
                    cmdMc = fbMcBase + cmdOff;
                    fenceMc = fbMcBase + fenceOff;
                    fenceCounter = 0;
                    tmrOff = PHX_VRAM_TMR_OFF;
                    tmrMc = fbMcBase + tmrOff;
                    tmrSize = 0;
                    tmrSetUp = false;
                    fwBufOff = PHX_VRAM_FWBUF_OFF;
                    fwBufMc = fbMcBase + fwBufOff;
                    fwBufSize = PHX_VRAM_FWBUF_SIZE;
                    volatile uint32_t *cmd = reinterpret_cast<volatile uint32_t *>(fbAper->getVirtualAddress() + cmdOff);
                    volatile uint32_t *fen = reinterpret_cast<volatile uint32_t *>(fbAper->getVirtualAddress() + fenceOff);
                    for (uint32_t i = 0; i < 0x1000 / 4; i++) {
                        cmd[i] = 0;
                        fen[i] = 0;
                    }
                    wreg(cr.psp_c2pmsg_67, 0);
                }
            }
        }
    } else if (op == 2) {
        wreg(cr.psp_c2pmsg_64, PHX_GFX_CTRL_CMD_ID_DESTROY_RINGS);
        IOSleep(20);
        if (!pspWaitTos(2000))
            r = kIOReturnTimeout;
        clearRing();
    } else if (op != 3) {
        r = kIOReturnBadArgument;
    }
    out[0] = rreg(cr.psp_c2pmsg_64);
    out[1] = ringMc;
    out[3] = rreg(cr.psp_c2pmsg_67);
    IOLockUnlock(smuLock);
    return r;
}

// Core GPCOM submit (caller holds smuLock and a ring exists): write a prepared command — cmd_id plus up to
// nWords union dwords at +28 — into the VRAM command buffer, ring the doorbell, wait for the PSP's fence and
// read the response. Ports Linux psp_cmd_submit_buf / Cobalt64 psp_ring_cmd_submit.
IOReturn PhxBringup::pspRunCmd(uint32_t cmdId, const uint32_t *unionWords, uint32_t nWords, uint64_t out[4]) {
    volatile uint8_t *base = reinterpret_cast<volatile uint8_t *>(fbAper->getVirtualAddress());
    volatile uint32_t *cmd = reinterpret_cast<volatile uint32_t *>(base + cmdOff);
    volatile uint32_t *fen = reinterpret_cast<volatile uint32_t *>(base + fenceOff);

    // Command buffer: zero it, set cmd_id (buf_size/buf_version stay 0, as upstream does), then the union.
    for (uint32_t i = 0; i < PHX_PSP_CMD_BUF_SIZE / 4; i++)
        cmd[i] = 0;
    cmd[PHX_PSP_CMD_HDR_CMD_ID_OFFSET / 4] = cmdId;
    for (uint32_t i = 0; i < nWords && i < 14; i++)
        cmd[PHX_PSP_GFX_CMD_UNION_OFFSET / 4 + i] = unionWords[i];

    uint32_t fence = ++fenceCounter;
    fen[0] = 0;

    // Ring frame at the slot the current wptr points to.
    uint32_t wptr = rreg(cr.psp_c2pmsg_67);
    const uint32_t ringSizeDw = PHX_PSP_RING_SIZE / 4;         // 1024
    const uint32_t frameSizeDw = PHX_PSP_GFX_FRAME_SIZE / 4;   // 16
    uint32_t slot = (wptr % ringSizeDw == 0) ? 0 : wptr / frameSizeDw;
    if (slot >= PHX_PSP_RING_SIZE / PHX_PSP_GFX_FRAME_SIZE)
        return kIOReturnInternalError;
    PhxGfxRbFrame frame;
    bzero(&frame, sizeof(frame));
    frame.cmd_buf_addr_lo = static_cast<uint32_t>(cmdMc);
    frame.cmd_buf_addr_hi = static_cast<uint32_t>(cmdMc >> 32);
    frame.fence_addr_lo = static_cast<uint32_t>(fenceMc);
    frame.fence_addr_hi = static_cast<uint32_t>(fenceMc >> 32);
    frame.fence_value = fence;
    volatile uint32_t *slotp =
        reinterpret_cast<volatile uint32_t *>(base + ringOff + static_cast<uint64_t>(slot) * PHX_PSP_GFX_FRAME_SIZE);
    const uint32_t *src = reinterpret_cast<const uint32_t *>(&frame);
    for (uint32_t i = 0; i < PHX_PSP_GFX_FRAME_SIZE / 4; i++)
        slotp[i] = src[i];

    // Drain CPU write buffers, flush the host data path, then ring the doorbell.
    __asm__ __volatile__("sfence" ::: "memory");
    hdpFlush();
    wptr = (wptr + frameSizeDw) % ringSizeDw;
    wreg(cr.psp_c2pmsg_67, wptr);

    // Wait for the PSP to write the fence value into VRAM (BAR0 read bypasses the CPU cache).
    uint32_t observed = 0, us = 0;
    const uint32_t budgetUs = 5000000;
    while (us < budgetUs) {
        observed = fen[0];
        if (observed == fence)
            break;
        IOSleep(1);
        us += 1000;
    }
    uint32_t status = cmd[PHX_PSP_GFX_RESP_OFFSET / 4];
    // Always succeed at the transport level so IOKit delivers the outputs; the PSP result is in out[].
    // out[1] = elapsed us (≈budget on a fence timeout), so userspace distinguishes timeout from a status code.
    out[0] = (observed == fence) ? status : 0xFFFFFFFFu;  // 0xFFFFFFFF = fence never arrived
    out[1] = us;
    out[2] = cmd[(PHX_PSP_GFX_RESP_OFFSET + 8) / 4];   // resp.fw_addr_lo / session_id
    out[3] = cmd[(PHX_PSP_GFX_RESP_OFFSET + 12) / 4];  // resp.fw_addr_hi
    return kIOReturnSuccess;
}

// Selector 103: no-payload query command (FB_FW_RESERV_ADDR/EXT only) — validates the ring without touching GPU power.
IOReturn PhxBringup::pspSubmit(uint32_t cmdId, uint64_t out[4]) {
    if (!hwWritesAllowed())
        return kIOReturnUnsupported;
    if (!mmio || !fbAper)
        return kIOReturnNotReady;
    if (cmdId != PHX_PSP_GFX_CMD_FB_FW_RESERV_ADDR && cmdId != PHX_PSP_GFX_CMD_FB_FW_RESERV_EXT_ADDR)
        return kIOReturnNotPermitted;
    IOLockLock(smuLock);
    IOReturn r = ringMc ? pspRunCmd(cmdId, nullptr, 0, out) : kIOReturnNotReady;
    IOLockUnlock(smuLock);
    return r;
}

// Selector 104: stage a chunk of firmware bytes into the VRAM fw_buf through BAR0 (no submit).
IOReturn PhxBringup::fwStage(uint32_t dstOffset, const void *bytes, uint32_t len) {
    if (!fbAper || !fwBufSize)
        return kIOReturnNotReady;
    if ((dstOffset & 3) || static_cast<uint64_t>(dstOffset) + len > fwBufSize)
        return kIOReturnBadArgument;
    IOLockLock(smuLock);
    volatile uint8_t *dst = reinterpret_cast<volatile uint8_t *>(fbAper->getVirtualAddress() + fwBufOff + dstOffset);
    const uint8_t *s = static_cast<const uint8_t *>(bytes);
    uint32_t i = 0;
    for (; i + 4 <= len; i += 4) {
        uint32_t v;
        memcpy(&v, s + i, 4);
        *reinterpret_cast<volatile uint32_t *>(dst + i) = v;
    }
    if (i < len) {
        uint32_t v = 0;
        memcpy(&v, s + i, len - i);
        *reinterpret_cast<volatile uint32_t *>(dst + i) = v;
    }
    __asm__ __volatile__("sfence" ::: "memory");
    IOLockUnlock(smuLock);
    return kIOReturnSuccess;
}

// Selector 105: submit GFX_CMD_ID_LOAD_IP_FW for the firmware already staged in fw_buf at fwBufOffset.
IOReturn PhxBringup::loadIpFw(uint32_t fwType, uint32_t fwBufOffset, uint32_t size, uint64_t out[4]) {
    if (!hwWritesAllowed())
        return kIOReturnUnsupported;
    if (!mmio || !fbAper)
        return kIOReturnNotReady;
    if ((fwBufOffset & 3) || size == 0 || static_cast<uint64_t>(fwBufOffset) + size > fwBufSize)
        return kIOReturnBadArgument;
    IOLockLock(smuLock);
    IOReturn r;
    if (!ringMc) {
        r = kIOReturnNotReady;
    } else {
        uint64_t mc = fwBufMc + fwBufOffset;
        uint32_t u[4] = {static_cast<uint32_t>(mc), static_cast<uint32_t>(mc >> 32), size, fwType};
        r = pspRunCmd(PHX_PSP_GFX_CMD_LOAD_IP_FW, u, 4, out);
    }
    IOLockUnlock(smuLock);
    return r;
}

// Selector 106: op 1 = SETUP_TMR (driver-managed TMR, Phoenix psp_13_0_4 is not in psp_skip_tmr), op 2 = AUTOLOAD_RLC.
IOReturn PhxBringup::pspCtl(uint32_t op, uint32_t arg, uint64_t out[4]) {
    if (!hwWritesAllowed())
        return kIOReturnUnsupported;
    if (!mmio || !fbAper)
        return kIOReturnNotReady;
    IOLockLock(smuLock);
    IOReturn r;
    if (!ringMc) {
        r = kIOReturnNotReady;
    } else if (op == 1) {
        uint32_t size = arg ? arg : 0x400000u;
        if (size > PHX_VRAM_TMR_CAP)
            size = PHX_VRAM_TMR_CAP;
        tmrSize = size;
        // psp_gfx_cmd_setup_tmr (Linux psp_prep_tmr_cmd_buf): buf_phy_addr = TMR MC address, buf_size,
        // bitfield(virt_phy_addr=1 => 0x2), system_phy_addr = the REAL system-physical address of the TMR
        // (amdgpu_gmc_vram_pa = mc - vram_start + vram_base_offset = fbPhys + tmrOff on this UMA part).
        uint64_t tmrPa = fbPhys + tmrOff;
        uint32_t u[6] = {static_cast<uint32_t>(tmrMc), static_cast<uint32_t>(tmrMc >> 32), size, 0x2u,
                         static_cast<uint32_t>(tmrPa), static_cast<uint32_t>(tmrPa >> 32)};
        r = pspRunCmd(PHX_PSP_GFX_CMD_SETUP_TMR, u, 6, out);
        if (r == kIOReturnSuccess)
            tmrSetUp = true;
    } else if (op == 2) {
        r = pspRunCmd(PHX_PSP_GFX_CMD_AUTOLOAD_RLC, nullptr, 0, out);
    } else if (op == 3) {
        // LOAD_TOC (amdgpu_psp.c psp_load_toc, psp_prep_load_toc_cmd_buf): the TOC staged at fw_buf offset 0 (selector
        // 104), arg = its size. out[2] = resp.tmr_size (psp_gfx_if.h psp_gfx_resp +16): the TMR this chip's firmware
        // needs (psp_tmr_init uses it instead of PSP_TMR_SIZE).
        if (!arg || arg > fwBufSize) {
            r = kIOReturnBadArgument;
        } else {
            uint32_t u[3] = {static_cast<uint32_t>(fwBufMc), static_cast<uint32_t>(fwBufMc >> 32), arg};
            r = pspRunCmd(PHX_PSP_GFX_CMD_LOAD_TOC, u, 3, out);
            if (r == kIOReturnSuccess && out[0] != 0xFFFFFFFFu) {
                volatile uint32_t *cmd = reinterpret_cast<volatile uint32_t *>(fbAper->getVirtualAddress() + cmdOff);
                out[2] = cmd[(PHX_PSP_GFX_RESP_OFFSET + 16) / 4];
            }
        }
    } else if (op == 4) {
        // SETUP_TMR the way Linux sets it up: size from LOAD_TOC rounded to PSP_TMR_ALIGNMENT (1 MiB, amdgpu_psp.h;
        // psp_tmr_init); psp_prep_tmr_cmd_buf: TMR MC address, size, virt_phy_addr = 1, and the TMR's system physical
        // address (amdgpu_gmc_vram_pa = fbPhys + offset on this UMA part). The TMR sits at 128 MiB of VRAM, where
        // bringup5.sh puts the 780M's, clear of the firmware framebuffer at 0 and of the ring, fw_buf, GART and queue
        // regions below 80 MiB. Op 1 and the 780M's raw command are unchanged.
        const uint64_t size = (static_cast<uint64_t>(arg) + 0xFFFFFull) & ~0xFFFFFull;
        if (!arg || size > PHX_VRAM_TMR_TOC_CAP || PHX_VRAM_TMR_TOC_OFF + size > fbSize) {
            r = kIOReturnBadArgument;
        } else {
            const uint64_t mc = fbMcBase + PHX_VRAM_TMR_TOC_OFF, pa = fbPhys + PHX_VRAM_TMR_TOC_OFF;
            uint32_t u[6] = {static_cast<uint32_t>(mc), static_cast<uint32_t>(mc >> 32), static_cast<uint32_t>(size),
                             0x2u, static_cast<uint32_t>(pa), static_cast<uint32_t>(pa >> 32)};
            r = pspRunCmd(PHX_PSP_GFX_CMD_SETUP_TMR, u, 6, out);
            if (r == kIOReturnSuccess && out[0] == 0) {
                tmrOff = PHX_VRAM_TMR_TOC_OFF;
                tmrMc = mc;
                tmrSize = size;
                tmrSetUp = true;
            }
            out[3] = size;   // what was asked for (after rounding)
        }
    } else {
        r = kIOReturnBadArgument;
    }
    IOLockUnlock(smuLock);
    return r;
}

// Selector 107: submit an arbitrary GPCOM command with six caller-supplied union dwords. For bring-up
// experiments (SETUP_TMR / LOAD_TOC parameter sweeps) without rebuilding the kext.
IOReturn PhxBringup::pspRaw(uint32_t cmdId, const uint32_t words[6], uint64_t out[4]) {
    if (!hwWritesAllowed())
        return kIOReturnUnsupported;
    if (!mmio || !fbAper)
        return kIOReturnNotReady;
    IOLockLock(smuLock);
    IOReturn r = ringMc ? pspRunCmd(cmdId, words, 6, out) : kIOReturnNotReady;
    IOLockUnlock(smuLock);
    return r;
}

// Polls the SMU response register for up to 2 s (Linux: usec_timeout * 20); 0 means no answer.
uint32_t PhxBringup::smuPoll() const {
    for (uint32_t i = 0; i < 200000; i++) {
        uint32_t r = rreg(cr.smu_resp);
        if (r)
            return r;
        IODelay(10);
    }
    return 0;
}

// One SMU 13.0.4 mailbox transaction, the sequence of Linux smu_msg_v1_send_msg().
IOReturn PhxBringup::smuMessage(uint32_t msg, uint32_t arg, uint32_t *resp, uint32_t *argAfter) {
    if (!hwWritesAllowed())
        return kIOReturnUnsupported;
    if (!mmio || !smuLock)
        return kIOReturnNotReady;
    IOLockLock(smuLock);
    // The first message of the boot skips the pre-poll (Linux SMU_FW_INIT): nothing may have been sent yet.
    if (smuUsed && smuPoll() == 0) {
        IOLockUnlock(smuLock);
        return kIOReturnBusy;
    }
    smuUsed = true;
    wreg(cr.smu_resp, 0);
    wreg(cr.smu_arg, arg);
    wreg(cr.smu_msg, msg);
    uint32_t r = smuPoll();
    *resp = r;
    *argAfter = rreg(cr.smu_arg);
    IOLockUnlock(smuLock);
    return r ? kIOReturnSuccess : kIOReturnTimeout;
}

// Once the GPU runs, GB_ADDR_CONFIG is read from the hardware (Linux: gfx_v11_0.c gfx_v11_0_gpu_early_init); before,
// the profile's value. 0 on an unknown chip.
uint32_t PhxBringup::gbAddrConfig() const {
    if (!chip)
        return 0;
    if (gpuReady()) {
        uint32_t v = rreg(cr.gb_addr_config);
        if (v && v != 0xFFFFFFFFu)
            return v;
    }
    return gbAddrConfigBeforeBringup(chip->chip);
}

bool PhxBringup::claimSession() { return OSCompareAndSwap(0, 1, &sessionOpen); }

void PhxBringup::releaseSession() { OSCompareAndSwap(1, 0, &sessionOpen); }

IOReturn PhxBringup::readRegs(uint32_t first, uint32_t count, uint32_t *out) {
    if (!mmio)
        return kIOReturnNotReady;
    uint64_t len = mmio->getLength();
    if ((static_cast<uint64_t>(first) + count) * 4 > len)
        return kIOReturnBadArgument;
    volatile uint32_t *r = reinterpret_cast<volatile uint32_t *>(mmio->getVirtualAddress());
    for (uint32_t i = 0; i < count; i++)
        out[i] = r[first + i];
    return kIOReturnSuccess;
}

IOReturn PhxBringup::newUserClient(task_t owningTask, void *securityID, UInt32 type, IOUserClient **handler) {
    // the sysctls go up with the first client, from user space, rather than in start(): the bootloader injects this
    // kext into the boot collection, and it starts long before the rest of BSD
    if (!gSysctlUp && OSCompareAndSwap(0, 1, &gSysctlUp)) {
        sysctl_register_oid(&sysctl__debug_phxbos_flush);
        sysctl_register_oid(&sysctl__debug_phxbos_flush_bytes);
        sysctl_register_oid(&sysctl__debug_phxbo_handles_full);
        sysctl_register_oid(&sysctl__debug_phxbo_maps_full);
        sysctl_register_oid(&sysctl__debug_phxbo_nomem);
        sysctl_register_oid(&sysctl__debug_phxbo_peak_handles);
        sysctl_register_oid(&sysctl__debug_phxbo_clients);
        sysctl_register_oid(&sysctl__debug_phxbo_task_alloc);
        sysctl_register_oid(&sysctl__debug_phxbo_task_alloc_fail);
        sysctl_register_oid(&sysctl__debug_phxbo_peak_maps);
        sysctl_register_oid(&sysctl__debug_phxbo_host_cap_mb);
        sysctl_register_oid(&sysctl__debug_phxbo_host_nomem);
        sysctl_register_oid(&sysctl__debug_phxbo_host_wire_fail);
        sysctl_register_oid(&sysctl__debug_phxbo_vmmap_fail);
        sysctl_register_oid(&sysctl__debug_phxbo_host_mb);
        sysctl_register_oid(&sysctl__debug_phxbo_host_mb_peak);
        sysctl_register_oid(&sysctl__debug_phxbo_host_ro);
        sysctl_register_oid(&sysctl__debug_phxbo_host_wire_err_ro);
        sysctl_register_oid(&sysctl__debug_phxbo_host_wire_err);
        sysctl_register_oid(&sysctl__debug_phxbo_host_readonly);
        sysctl_register_oid(&sysctl__debug_phx_mmflush_all);
        sysctl_register_oid(&sysctl__debug_phx_wait_us);
        if (!gWaitLock)
            gWaitLock = IOLockAlloc();
        sysctl_register_oid(&sysctl__debug_phx_ringflush);
        sysctl_register_oid(&sysctl__debug_phx_vmwalk_vmid);
        sysctl_register_oid(&sysctl__debug_phx_vmwalk_va);
        sysctl_register_oid(&sysctl__debug_phx_vmwalk);
        sysctl_register_oid(&sysctl__debug_phx_faultdef);
        sysctl_register_oid(&sysctl__debug_phx_gcfault_stat);
        sysctl_register_oid(&sysctl__debug_phxvcn);
        sysctl_register_oid(&sysctl__debug_phxvcn_stat);
        sysctl_register_oid(&sysctl__debug_phxmmvm);
        sysctl_register_oid(&sysctl__debug_phxmmvm_stat);
        gPhx = this;
    }
    if (type != PHXN_UC_TYPE)
        return kIOReturnBadArgument;
    IOAccelPhxNativeClient *client = OSTypeAlloc(IOAccelPhxNativeClient);
    if (!client)
        return kIOReturnNoMemory;
    if (!client->initWithTask(owningTask, securityID, type) || !client->attach(this)) {
        client->release();
        return kIOReturnNoMemory;
    }
    if (!client->start(this)) {
        client->detach(this);
        client->release();
        return kIOReturnExclusiveAccess;
    }
    *handler = client;
    return kIOReturnSuccess;
}

// ---- user client ----------------------------------------------------------------------------------------

bool IOAccelPhxNativeClient::initWithTask(task_t owningTask, void *securityID, UInt32 type) {
    if (!IOUserClient::initWithTask(owningTask, securityID, type))
        return false;
    privileged = clientHasPrivilege(owningTask, kIOClientPrivilegeAdministrator) == kIOReturnSuccess;
    task = owningTask;
    statSlot = phxClientSlotTake();   // initWithTask runs in the opening process (IOServiceOpen)
    lock = IOLockAlloc();
    bos = static_cast<Bo *>(IOMallocZero(sizeof(Bo) * PHXN_MAX_BOS));
    maps = static_cast<Map *>(IOMallocZero(sizeof(Map) * kMaxMaps));
    return lock && bos && maps;
}

bool IOAccelPhxNativeClient::start(IOService *provider) {
    owner = OSDynamicCast(PhxBringup, provider);
    if (!owner)
        return false;
    // E9: several processes at once, each in its own GPUVM context (vmidAlloc); the first one still marks the session
    if (owner->claimSession())
        sessionClaimed = true;
    return IOUserClient::start(provider);
}

void IOAccelPhxNativeClient::freeAll() {
    if (!bos)
        return;
    for (uint32_t h = 1; h < PHXN_MAX_BOS; h++)
        if (bos[h].md)
            boRelease(bos[h]);
}

IOReturn IOAccelPhxNativeClient::clientClose() {
    if (lock)
        IOLockLock(lock);
    freeAll();
    if (lock)
        IOLockUnlock(lock);
    if (vmid && owner) {
        owner->vmidFree(vmid, lastSeq);
        vmid = 0;
    }
    if (sessionClaimed && owner) {
        owner->releaseSession();
        sessionClaimed = false;
    }
    terminate();
    return kIOReturnSuccess;
}

void IOAccelPhxNativeClient::free() {
    if (vmid && owner) {
        owner->vmidFree(vmid, lastSeq);
        vmid = 0;
    }
    freeAll();
    if (sessionClaimed && owner)
        owner->releaseSession();
    if (bos)
        IOFree(bos, sizeof(Bo) * PHXN_MAX_BOS);
    if (maps)
        IOFree(maps, sizeof(Map) * kMaxMaps);
    if (lock)
        IOLockFree(lock);
    if (statSlot >= 0) { gClientStat[statSlot].pid = 0; statSlot = -1; }
    IOUserClient::free();
}

IOAccelPhxNativeClient::Bo *IOAccelPhxNativeClient::findBo(uint32_t h) {
    if (h == 0 || h >= PHXN_MAX_BOS || !bos[h].md)
        return nullptr;
    return &bos[h];
}

IOReturn IOAccelPhxNativeClient::clientMemoryForType(UInt32 type, IOOptionBits *options, IOMemoryDescriptor **memory) {
    IOLockLock(lock);
    Bo *b = findBo(type);
    if (!b) {
        IOLockUnlock(lock);
        return kIOReturnNotFound;
    }
    b->md->retain();
    *memory = b->md;
    *options = 0;
    IOLockUnlock(lock);
    return kIOReturnSuccess;
}

// Exact shape check, as in the contract: scalar counts and struct sizes must match.
static bool shape(const IOExternalMethodArguments *a, uint32_t sin, uint32_t sout, uint32_t stin, uint32_t stout) {
    return a->scalarInputCount == sin && a->scalarOutputCount == sout && a->structureInputSize == stin &&
           a->structureOutputSize == stout && !a->structureInputDescriptor && !a->structureOutputDescriptor;
}

// Debug selectors that write the GPU: PSP, SMU, registers, VRAM, doorbells, firmware staging, queue adoption, the claim.
static bool writesGpu(uint32_t sel) {
    switch (sel) {
    case PHXN_SEL_DBG_SMU: case PHXN_SEL_DBG_PSP_RING: case PHXN_SEL_DBG_PSP_SUBMIT: case PHXN_SEL_DBG_FW_STAGE:
    case PHXN_SEL_DBG_PSP_LOADIPFW: case PHXN_SEL_DBG_PSP_CTL: case PHXN_SEL_DBG_PSP_RAW: case PHXN_SEL_DBG_WRITE_REG:
    case PHXN_SEL_DBG_VRAM_WRITE: case PHXN_SEL_DBG_DOORBELL: case PHXN_SEL_DBG_ADOPTQ: case PHXN_SEL_DBG_CLAIM:
    case PHXN_SEL_DBG_EDID:   // drives the display engine's I2C engine
        return true;
    default:
        return false;
    }
}

IOReturn IOAccelPhxNativeClient::externalMethod(uint32_t selector, IOExternalMethodArguments *a,
                                                IOExternalMethodDispatch *, OSObject *, void *) {
    if (selector == PHXN_SEL_WAITSEQ)
        return doWaitSeq(a);

    IOLockLock(lock);
    IOReturn r;
    if (selector != PHXN_SEL_HELLO && !hello) {
        r = kIOReturnNotReady;
    } else if (writesGpu(selector) && !owner->hwWritesAllowed()) {
        r = kIOReturnUnsupported;   // unknown chip, or one whose bring-up is not implemented yet: reads only
    } else {
        switch (selector) {
        case PHXN_SEL_HELLO:     r = doHello(a); break;
        case PHXN_SEL_QUERYINFO: r = doQueryInfo(a); break;
        case PHXN_SEL_READREGS:  r = doReadRegs(a); break;
        case PHXN_SEL_BOCREATE:  r = doBoCreate(a); break;
        case PHXN_SEL_BOFREE:    r = doBoFree(a); break;
        case PHXN_SEL_BOIMPORTHOST: r = doBoImportHost(a); break;
        case PHXN_SEL_GEMVA:     r = doGemVa(a); break;
        case PHXN_SEL_CTX:       r = doCtx(a); break;
        case PHXN_SEL_SUBMIT:    r = doSubmit(a); break;
        case PHXN_SEL_DBG_SMU:   r = doDbgSmu(a); break;
        case PHXN_SEL_DBG_PSP_RING: r = doDbgPspRing(a); break;
        case PHXN_SEL_DBG_VRAM_READ: r = doDbgVramRead(a); break;
        case PHXN_SEL_DBG_PSP_SUBMIT: r = doDbgPspSubmit(a); break;
        case PHXN_SEL_DBG_FW_STAGE: r = doDbgFwStage(a); break;
        case PHXN_SEL_DBG_PSP_LOADIPFW: r = doDbgLoadIpFw(a); break;
        case PHXN_SEL_DBG_PSP_CTL: r = doDbgPspCtl(a); break;
        case PHXN_SEL_DBG_PSP_RAW: r = doDbgPspRaw(a); break;
        case PHXN_SEL_DBG_WRITE_REG: r = doDbgWriteReg(a); break;
        case PHXN_SEL_DBG_VRAM_WRITE: r = doDbgVramWrite(a); break;
        case PHXN_SEL_DBG_DOORBELL: r = doDbgDoorbell(a); break;
        case PHXN_SEL_DBG_SYSMEM: r = doDbgSysMem(a); break;
        case PHXN_SEL_DBG_ADOPTQ: r = doDbgAdoptQueue(a); break;
        case PHXN_SEL_DBG_CLAIM: r = doDbgClaim(a); break;
        case PHXN_SEL_DBG_EDID: r = doDbgEdid(a); break;
        default:                 r = kIOReturnBadArgument; break;
        }
    }
    IOLockUnlock(lock);
    return r;
}

IOReturn IOAccelPhxNativeClient::doHello(IOExternalMethodArguments *a) {
    if (!shape(a, 2, 4, 0, 0))
        return kIOReturnBadArgument;
    if (a->scalarInput[1] != 0 && a->scalarInput[1] != PHXN_HELLO_F_MINOR)
        return kIOReturnBadArgument;
    if (a->scalarInput[0] != PHXN_ABI_VERSION)
        return kIOReturnUnsupported;
    hello = true;
    a->scalarOutput[0] = PHXN_ABI_VERSION | (a->scalarInput[1] ? static_cast<uint64_t>(PHXN_ABI_MINOR) << 16 : 0);
    a->scalarOutput[1] = PHX_KEXT_BUILD;
    a->scalarOutput[2] = PHXN_MAX_IBS;
    a->scalarOutput[3] = PHXN_VMID;
    return kIOReturnSuccess;
}

IOReturn IOAccelPhxNativeClient::doQueryInfo(IOExternalMethodArguments *a) {
    if (!shape(a, 0, 0, 0, sizeof(phxn_info)))
        return kIOReturnBadArgument;
    phxn_info inf;
    bzero(&inf, sizeof(inf));
    inf.abi_version = PHXN_ABI_VERSION;
    inf.kext_build = PHX_KEXT_BUILD;
    inf.reserved[2] = PHXN_ABI_MINOR;
    inf.flags = PHXN_INFO_S1B_POSITIVE | PHXN_INFO_NATIVE_BOOT | (owner->vcnSubmitReady() ? PHXN_INFO_VCN : 0u);
    inf.vmid = PHXN_VMID;
    inf.gb_addr_config = owner->gbAddrConfig();   // 0 on an unknown chip: RADV then refuses the device
    inf.gc_version = owner->gcVersion();
    inf.ring_size_dw = 4096;
    inf.max_ibs = PHXN_MAX_IBS;
    inf.vram_vis_total = kVisTotal;
    inf.vram_vis_free = kVisTotal - visUsed;
    inf.vram_hi_total = kHiTotal;
    inf.vram_hi_free = kHiTotal - hiUsed;
    inf.gtt_cap = kGttCap;
    inf.gtt_used = gttUsed;
    inf.gtt_max_bo = kGttMaxBo;
    inf.seq_emitted = emitted;
    inf.seq_retired = owner->gpuReady() ? owner->gpuRetired() : emitted;
    inf.va_low_first = 0x10000;
    inf.va_low_last = 0x7FFFFFFFFFFFull;
    inf.va_high_first = 0xFFFF800000000000ull;
    inf.va_high_last = 0xFFFFFFFFFFFFFFFFull;
    inf.max_bos = PHXN_MAX_BOS;
    inf.fence_slots = PHXN_FENCE_SLOTS;
    bcopy(&inf, a->structureOutput, sizeof(inf));
    return kIOReturnSuccess;
}

static constexpr uint64_t kGoldenTscUpper = 0x16a2d;
IOReturn IOAccelPhxNativeClient::doReadRegs(IOExternalMethodArguments *a) {
    if (a->scalarInputCount != 3 || a->scalarOutputCount != 0 || a->structureInputSize != 0)
        return kIOReturnBadArgument;
    uint64_t count = a->scalarInput[1];
    if (count < 1 || count > 16 || a->scalarInput[2] != 0xFFFFFFFFull || a->structureOutputSize != count * 4 ||
        a->scalarInput[0] > 0xFFFFFFFFull)
        return kIOReturnBadArgument;
    // SMUIO's GOLDEN_TSC (upper 0x16a2d, lower 0x16a2e on Phoenix, SMUIO 13.0.7 base 0x16a00) is the 100 MHz counter the
    // CP stamps command buffers with: every client may read it (Mesa's AMDGPU_INFO_TIMESTAMP, which calibrates GPU
    // times against the host's; without it Metal's GPUStartTime/GPUEndTime were 0 in every app).
    const uint64_t first = a->scalarInput[0];
    const bool tsc = first >= kGoldenTscUpper && first + count <= kGoldenTscUpper + 2;
    if (!privileged && !tsc)
        return kIOReturnNotPrivileged;
    return owner->readRegs(static_cast<uint32_t>(a->scalarInput[0]), static_cast<uint32_t>(count),
                           static_cast<uint32_t *>(a->structureOutput));
}

IOReturn IOAccelPhxNativeClient::doBoCreate(IOExternalMethodArguments *a) {
    if (!shape(a, 0, 4, sizeof(phxn_gem_create_in), 0))
        return kIOReturnBadArgument;
    const phxn_gem_create_in *in = static_cast<const phxn_gem_create_in *>(a->structureInput);
    uint64_t size = in->bo_size;
    if (size == 0)
        return kIOReturnBadArgument;
    size = (size + 4095) & ~4095ull;
    uint64_t align = in->alignment;
    if (align && ((align & (align - 1)) || align > (2ull << 20)))
        return kIOReturnBadArgument;
    if (align < 4096)
        align = 4096;
    const uint64_t d = in->domains, f = in->domain_flags;
    if (d == 0 || (d & ~static_cast<uint64_t>(PHX_AMDGPU_GEM_DOMAIN_GTT | PHX_AMDGPU_GEM_DOMAIN_VRAM)))
        return kIOReturnUnsupported;
    if (f & (PHX_AMDGPU_GEM_CREATE_ENCRYPTED | PHX_AMDGPU_GEM_CREATE_CP_MQD_GFX9 | PHX_AMDGPU_GEM_CREATE_PREEMPTIBLE))
        return kIOReturnUnsupported;

    uint32_t domain, bits;
    uint64_t *pool;
    if (d & PHX_AMDGPU_GEM_DOMAIN_VRAM) {
        if (visUsed + size <= kVisTotal) {
            domain = 4;
            bits = PHXN_PLACED_CPU_MAPPABLE | PHXN_PLACED_ZEROED;
            pool = &visUsed;
        } else if ((f & PHX_AMDGPU_GEM_CREATE_NO_CPU_ACCESS) && !(f & PHX_AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED) &&
                   hiUsed + size <= kHiTotal) {
            domain = 4;
            bits = PHXN_PLACED_HI_POOL | PHXN_PLACED_ZEROED;
            pool = &hiUsed;
        } else {
            OSIncrementAtomic(&gBoNoMem);
            return kIOReturnNoMemory;
        }
    } else {
        if (size > kGttMaxBo || gttUsed + size > kGttCap) {
            OSIncrementAtomic(&gBoNoMem);
            return kIOReturnNoMemory;
        }
        domain = 2;
        bits = PHXN_PLACED_ZEROED;
        pool = &gttUsed;
    }

    const uint32_t h = takeHandle();
    if (!h) {
        OSIncrementAtomic(&gBoHandlesFull);
        return kIOReturnNoResources;
    }

    // Page alignment only: the GPU maps BOs page by page, and the client picks the VA (GEMVA) with its own alignment.
    // Handed to IOBufferMemoryDescriptor, RADV's 64 KiB..2 MiB alignment made every allocation PHYSICALLY CONTIGUOUS
    // (XNU allocates an alignment above the page size with kmem_alloc_contig): once memory was fragmented, every
    // buffer of 8 MiB or more failed after a 400 ms search, and each Metal app spent ~0.8 s at launch (2026-10-21).
    (void)align;
    if (gBoTaskAlloc && task) {
        // Pageable memory in the client's map (fresh anonymous pages read as zero), wired for the GPU here; freed with
        // the BO or when the client goes away (freeAll). See gBoTaskAlloc.
        IOBufferMemoryDescriptor *tm = IOBufferMemoryDescriptor::inTaskWithOptions(
            task, kIODirectionInOut | kIOMemoryPageable, size, PAGE_SIZE);
        if (tm && tm->prepare() == kIOReturnSuccess) {
            *pool += size;
            bos[h] = Bo{tm, size, domain, bits, nullptr, false, false, true, nullptr};
            handleTaken(size);
            a->scalarOutput[0] = h;
            a->scalarOutput[1] = size;
            a->scalarOutput[2] = domain;
            a->scalarOutput[3] = bits;
            return kIOReturnSuccess;
        }
        if (tm)
            tm->release();
        OSIncrementAtomic(&gBoTaskAllocFail);
    }
    IOBufferMemoryDescriptor *md = IOBufferMemoryDescriptor::inTaskWithOptions(
        kernel_task, kIODirectionInOut | kIOMemoryKernelUserShared, size, PAGE_SIZE);
    if (!md)
        return kIOReturnNoMemory;
    bzero(md->getBytesNoCopy(), size);
    *pool += size;
    bos[h] = Bo{md, size, domain, bits, static_cast<uint8_t *>(md->getBytesNoCopy()), false, false, false, nullptr};
    handleTaken(size);
    a->scalarOutput[0] = h;
    a->scalarOutput[1] = size;
    a->scalarOutput[2] = domain;
    a->scalarOutput[3] = bits;
    return kIOReturnSuccess;
}

IOReturn IOAccelPhxNativeClient::doBoFree(IOExternalMethodArguments *a) {
    if (!shape(a, 1, 0, 0, 0))
        return kIOReturnBadArgument;
    uint32_t h = static_cast<uint32_t>(a->scalarInput[0]);
    Bo *b = findBo(h);
    if (!b)
        return kIOReturnNotFound;
    for (int i = 0; i < kMaxMaps; i++)
        if (maps[i].used && maps[i].handle == h) {
            maps[i].used = false;
            mapsUsed--;
        }
    if (b->host)
        hostUsed -= b->size;
    else if (b->domain == 2)
        gttUsed -= b->size;
    else if (b->bits & PHXN_PLACED_HI_POOL)
        hiUsed -= b->size;
    else
        visUsed -= b->size;
    boRelease(*b);
    return kIOReturnSuccess;
}

// The kernel's view of a BO, for the fence it writes: a client-space BO gets a kernel mapping on first use, kept until
// the BO is freed (a fence BO is small and reused). Host imports: none, the kernel never writes into those.
uint8_t *IOAccelPhxNativeClient::kernelView(Bo &b) {
    if (b.kva || b.host || !b.taskAlloc)
        return b.kva;
    b.kmap = b.md->map();
    if (b.kmap)
        b.kva = reinterpret_cast<uint8_t *>(b.kmap->getVirtualAddress());
    return b.kva;
}

void IOAccelPhxNativeClient::boRelease(Bo &b) {
    if (statSlot >= 0) {
        OSDecrementAtomic(&gClientStat[statSlot].handles);
        OSAddAtomic64(-(SInt64)b.size, &gClientStat[statSlot].bytes);
        OSAddAtomic64(1, &gClientStat[statSlot].frees);
    }
    if (b.kmap)
        b.kmap->release();
    if (b.host) {
        b.md->complete();
        hostBytes(-(SInt64)b.size);
    } else if (b.taskAlloc) {
        b.md->complete();
    }
    b.md->release();
    b = Bo{};
    if (handlesUsed)
        handlesUsed--;
}

// PHXN_SEL_BOIMPORTHOST (ABI 1.9, VK_EXT_external_memory_host): a BO over the caller's own pages, wired for as long as
// it lives, GPU-mapped later through GemVa like any other. The kext reported ABI 1.12 without it, so every import
// RADV made (no-copy buffers, IOSurface textures over their surfaces' pages) failed and fell back to copies
// (2026-10-20). in: [0] host VA [1] size (both page-aligned) [2] flags 0 [3] GPU VA 0; out: [0] handle [1] size
// [2] GPU VA 0 [3] placement bits.
IOReturn IOAccelPhxNativeClient::doBoImportHost(IOExternalMethodArguments *a) {
    if (!shape(a, 4, 4, 0, 0))
        return kIOReturnBadArgument;
    const uint64_t va = a->scalarInput[0], size = a->scalarInput[1];
    if (!va || !size || (va & 4095) || (size & 4095) || a->scalarInput[2] || a->scalarInput[3] || !task)
        return kIOReturnBadArgument;
    if (size > kHostMaxBo || hostUsed + size > ((uint64_t)gHostCapMb << 20)) {
        OSIncrementAtomic(&gHostNoMem);
        return kIOReturnNoMemory;
    }
    const uint32_t h = takeHandle();
    if (!h) {
        OSIncrementAtomic(&gBoHandlesFull);
        return kIOReturnNoResources;
    }
    // WindowServer maps other processes' IOSurfaces read-only: wiring those for device writes (InOut) fails, which
    // build 39 counted 323 times (debug.phxbo_host_wire_fail) as its IOSurface textures failed (2026-11-01). Such
    // pages are wired for device reads (kIODirectionOut: memory -> device) and GPU-mapped without write permission.
    bool readOnly = false;
    IOMemoryDescriptor *md = IOMemoryDescriptor::withAddressRange(va, size, kIODirectionInOut, task);
    if (!md)
        return kIOReturnNoMemory;
    IOReturn r = md->prepare();
    if (r != kIOReturnSuccess) {
        gHostWireErr = (UInt32)r;
        md->release();
        if (!gHostRo) {
            OSIncrementAtomic(&gHostWireFail);
            return r;
        }
        md = IOMemoryDescriptor::withAddressRange(va, size, kIODirectionOut, task);
        if (!md)
            return kIOReturnNoMemory;
        r = md->prepare();
        if (r != kIOReturnSuccess) {
            OSIncrementAtomic(&gHostWireFail);
            gHostWireErrRo = (UInt32)r;
            md->release();
            return r;
        }
        readOnly = true;
        OSIncrementAtomic(&gHostReadOnly);
    }
    hostUsed += size;
    hostBytes((SInt64)size);
    bos[h] = Bo{md, size, 2, 0, nullptr, true, readOnly, false, nullptr};
    handleTaken(size);
    a->scalarOutput[0] = h;
    a->scalarOutput[1] = size;
    a->scalarOutput[2] = 0;
    a->scalarOutput[3] = 0;
    return kIOReturnSuccess;
}

IOReturn IOAccelPhxNativeClient::doGemVa(IOExternalMethodArguments *a) {
    if (!shape(a, 0, 0, sizeof(phxn_gem_va), 0))
        return kIOReturnBadArgument;
    const phxn_gem_va *v = static_cast<const phxn_gem_va *>(a->structureInput);
    if (v->_pad || v->vm_timeline_point || v->vm_timeline_syncobj_out || v->num_syncobj_handles ||
        v->input_fence_syncobj_handles)
        return kIOReturnBadArgument;
    if (v->handle == 0 || (v->flags & PHX_AMDGPU_VM_PAGE_PRT))
        return kIOReturnUnsupported;
    if (v->operation == PHX_AMDGPU_VA_OP_CLEAR || v->operation == PHX_AMDGPU_VA_OP_REPLACE)
        return kIOReturnUnsupported;
    if (v->operation != PHX_AMDGPU_VA_OP_MAP && v->operation != PHX_AMDGPU_VA_OP_UNMAP)
        return kIOReturnBadArgument;
    Bo *b = findBo(v->handle);
    if (!b)
        return kIOReturnNotFound;
    if (!vaCanonical(v->va_address))
        return kIOReturnBadArgument;
    const uint64_t va = v->va_address & kVaMask;
    if (((v->va_address | v->offset_in_bo | v->map_size) & 4095) || v->map_size == 0)
        return kIOReturnBadArgument;
    if (va < 0x10000 || va + v->map_size > (1ull << 48))
        return kIOReturnBadArgument;
    if (v->offset_in_bo + v->map_size > b->size)
        return kIOReturnBadArgument;

    if (v->operation == PHX_AMDGPU_VA_OP_MAP) {
        int freei = -1;
        for (int i = 0; i < kMaxMaps; i++) {
            if (!maps[i].used) {
                if (freei < 0)
                    freei = i;
                continue;
            }
            if (va < maps[i].va + maps[i].size && maps[i].va < va + v->map_size)
                return kIOReturnBadArgument;
        }
        if (freei < 0) {
            OSIncrementAtomic(&gBoMapsFull);
            return kIOReturnNoMemory;
        }
        maps[freei] = Map{true, v->handle, va, v->map_size, v->offset_in_bo, v->flags};
        notePeak(&gBoPeakMaps, ++mapsUsed);
        if (owner->gpuReady()) {
            const IOReturn r = ensureVmid() ? owner->vmMap(vmid, va, b->md, v->offset_in_bo, v->map_size, !b->readOnly) : kIOReturnNoResources;
            if (r != kIOReturnSuccess) {
                OSIncrementAtomic(&gVmMapFail);
                maps[freei].used = false;
                mapsUsed--;
                return r;
            }
        }
        return kIOReturnSuccess;
    }
    for (int i = 0; i < kMaxMaps; i++) {
        if (maps[i].used && maps[i].handle == v->handle && maps[i].va == va && maps[i].size == v->map_size) {
            maps[i].used = false;
            mapsUsed--;
            if (vmid)
                owner->vmUnmap(vmid, va, v->map_size);
            return kIOReturnSuccess;
        }
    }
    return kIOReturnBadArgument;
}

IOReturn IOAccelPhxNativeClient::doCtx(IOExternalMethodArguments *a) {
    if (!shape(a, 0, 0, sizeof(phxn_ctx), sizeof(phxn_ctx)))
        return kIOReturnBadArgument;
    phxn_ctx in, out;
    bcopy(a->structureInput, &in, sizeof(in));
    bzero(&out, sizeof(out));
    if (in.op == PHX_AMDGPU_CTX_OP_ALLOC_CTX) {
        uint32_t id = 1;
        while (id <= PHXN_MAX_CTX && ctx[id])
            id++;
        if (id > PHXN_MAX_CTX)
            return kIOReturnNoResources;
        ctx[id] = true;
        out.op = id;
    } else if (in.op == PHX_AMDGPU_CTX_OP_FREE_CTX) {
        if (in.ctx_id == 0 || in.ctx_id > PHXN_MAX_CTX || !ctx[in.ctx_id])
            return kIOReturnNotFound;
        ctx[in.ctx_id] = false;
    } else if (in.op != PHX_AMDGPU_CTX_OP_QUERY_STATE2) {
        return kIOReturnBadArgument;
    }
    bcopy(&out, a->structureOutput, sizeof(out));
    return kIOReturnSuccess;
}

bool IOAccelPhxNativeClient::ibCovered(uint64_t vaCanon, uint64_t bytes) {
    uint64_t cur = vaCanon & kVaMask;
    const uint64_t end = cur + bytes;
    while (cur < end) {
        bool ok = false;
        for (int i = 0; i < kMaxMaps; i++) {
            const Map &mp = maps[i];
            if (mp.used && (mp.flags & PHX_AMDGPU_VM_PAGE_EXECUTABLE) && cur >= mp.va && cur < mp.va + mp.size) {
                cur = mp.va + mp.size < end ? mp.va + mp.size : end;
                ok = true;
                break;
            }
        }
        if (!ok)
            return false;
    }
    return true;
}

IOReturn IOAccelPhxNativeClient::doSubmit(IOExternalMethodArguments *a) {
    if (a->scalarInputCount != 0 || a->scalarOutputCount != 1 || a->structureOutputSize != 0 ||
        a->structureInputDescriptor || a->structureInputSize < 64 ||
        a->structureInputSize > 32 + 32 * PHXN_MAX_IBS)
        return kIOReturnBadArgument;
    const uint8_t *in = static_cast<const uint8_t *>(a->structureInput);
    phxn_cs_in h;
    bcopy(in, &h, sizeof(h));
    if (h.abi != PHXN_ABI_VERSION || h.num_ibs < 1 || h.num_ibs > PHXN_MAX_IBS ||
        a->structureInputSize != sizeof(h) + h.num_ibs * sizeof(phxn_cs_ib) || h.reserved != 0 ||
        (h.flags & ~PHXN_CS_HAS_FENCE))
        return kIOReturnBadArgument;
    if (h.ctx_id == 0 || h.ctx_id > PHXN_MAX_CTX || !ctx[h.ctx_id])
        return kIOReturnNotFound;

    for (uint32_t i = 0; i < h.num_ibs; i++) {
        phxn_cs_ib ib;
        bcopy(in + sizeof(h) + i * sizeof(ib), &ib, sizeof(ib));
        if (ib._pad || (ib.ip_type != PHX_AMDGPU_HW_IP_GFX && ib.ip_type != PHX_AMDGPU_HW_IP_COMPUTE &&
                        ib.ip_type != PHX_AMDGPU_HW_IP_VCN_ENC) || ib.ip_instance != 0 || ib.ring != 0)
            return kIOReturnBadArgument;
        if (ib.ip_type == PHX_AMDGPU_HW_IP_VCN_ENC && !owner->vcnSubmitReady())
            return kIOReturnNotReady;   // VCN IBs need debug.phxvcn=1 and debug.phxmmvm=1
        if (ib.ib_bytes == 0 || (ib.ib_bytes & 3) || ib.ib_bytes > 0xFFFFFu * 4)
            return kIOReturnBadArgument;
        if (!vaCanonical(ib.va_start) || (ib.va_start & 3))
            return kIOReturnBadArgument;
        if (ib.flags & (PHX_AMDGPU_IB_FLAG_CE | PHX_AMDGPU_IB_FLAG_RESET_GDS_MAX_WAVE_ID | PHX_AMDGPU_IB_FLAGS_SECURE |
                        PHX_AMDGPU_IB_FLAG_EMIT_MEM_SYNC))
            return kIOReturnUnsupported;
        if (ib.flags & ~static_cast<uint32_t>(PHX_AMDGPU_IB_FLAG_PREAMBLE | PHX_AMDGPU_IB_FLAG_PREEMPT |
                                              PHX_AMDGPU_IB_FLAG_TC_WB_NOT_INVALIDATE))
            return kIOReturnBadArgument;
        if (!ibCovered(ib.va_start, ib.ib_bytes))
            return kIOReturnBadArgument;
    }

    Bo *fb = nullptr;
    if (h.flags & PHXN_CS_HAS_FENCE) {
        fb = findBo(h.fence_handle);
        if (!fb)
            return kIOReturnNotFound;
        if (!kernelView(*fb) || (h.fence_offset & 7) || static_cast<uint64_t>(h.fence_offset) + 8 > fb->size)
            return kIOReturnBadArgument;   // the kernel writes the fence: not into a host import
    } else if (h.fence_handle || h.fence_offset) {
        return kIOReturnBadArgument;
    }

    if (owner->gpuReady()) {
        // E8: real execution on the adopted compute queue, IBs run in VMID 8
        uint64_t va[PHXN_MAX_IBS];
        uint32_t dw[PHXN_MAX_IBS];
        for (uint32_t i = 0; i < h.num_ibs; i++) {
            phxn_cs_ib ib;
            bcopy(in + sizeof(h) + i * sizeof(ib), &ib, sizeof(ib));
            va[i] = ib.va_start & kVaMask;
            dw[i] = ib.ib_bytes / 4;
        }
        // log the IBs RADV sends (first 96 dwords each) for bring-up: a client's first submissions only, as every
        // WindowServer frame dumped its IBs and the log held nothing else (2026-10-20)
        if (owner->debugEnabled() && emitted < 4) {
            for (uint32_t i = 0; i < h.num_ibs; i++) {
                for (int m = 0; m < kMaxMaps; m++) {
                    if (!maps[m].used || va[i] < maps[m].va || va[i] >= maps[m].va + maps[m].size)
                        continue;
                    Bo *bo = findBo(maps[m].handle);
                    if (!bo || !bo->kva)
                        break;
                    const uint32_t *d = reinterpret_cast<const uint32_t *>(bo->kva + maps[m].off + (va[i] - maps[m].va));
                    const uint32_t cnt = dw[i] < 96 ? dw[i] : 96;
                    for (uint32_t j = 0; j < cnt; j += 8)
                        IOLog("PhxIB %u.%u +%02x: %08x %08x %08x %08x %08x %08x %08x %08x\n", (unsigned)(emitted + 1), i, j,
                              d[j], j + 1 < cnt ? d[j + 1] : 0, j + 2 < cnt ? d[j + 2] : 0, j + 3 < cnt ? d[j + 3] : 0,
                              j + 4 < cnt ? d[j + 4] : 0, j + 5 < cnt ? d[j + 5] : 0, j + 6 < cnt ? d[j + 6] : 0,
                              j + 7 < cnt ? d[j + 7] : 0);
                    break;
                }
            }
        }
        flushBos();
        uint64_t seq = 0;
        phxn_cs_ib ib0;
        bcopy(in + sizeof(h), &ib0, sizeof(ib0));
        if (!ensureVmid())
            return kIOReturnNoResources;
        for (uint32_t i = 1; i < h.num_ibs; i++) {   // one engine per submission
            phxn_cs_ib ibi;
            bcopy(in + sizeof(h) + i * sizeof(ibi), &ibi, sizeof(ibi));
            if ((ibi.ip_type == PHX_AMDGPU_HW_IP_VCN_ENC) != (ib0.ip_type == PHX_AMDGPU_HW_IP_VCN_ENC))
                return kIOReturnBadArgument;
        }
        const IOReturn r = ib0.ip_type == PHX_AMDGPU_HW_IP_VCN_ENC
                               ? owner->gpuSubmitVcn(vmid, va, dw, h.num_ibs, &seq)
                               : owner->gpuSubmit(vmid, ib0.ip_type == PHX_AMDGPU_HW_IP_GFX, va, dw, h.num_ibs, &seq);
        if (r != kIOReturnSuccess)
            return r;
        qUsed |= ib0.ip_type == PHX_AMDGPU_HW_IP_VCN_ENC ? 4u : 3u;   // gfx and compute IBs may share a queue
        lastSeq = seq;
        emitted = seq;   // externalMethod already holds `lock`
        if (fb) {
            pendFenceHandle = h.fence_handle;
            pendFenceOffset = h.fence_offset;
            pendFenceSeq = seq;
        }
        a->scalarOutput[0] = seq;
        return kIOReturnSuccess;
    }
    // E1: no GPU behind the call; the submission retires at once, as in the mock.
    const uint64_t seq = ++emitted;
    if (fb)
        bcopy(&seq, fb->kva + h.fence_offset, sizeof(seq));
    a->scalarOutput[0] = seq;
    return kIOReturnSuccess;
}

IOReturn IOAccelPhxNativeClient::doDbgSmu(IOExternalMethodArguments *a) {
    if (!owner->debugEnabled())
        return kIOReturnUnsupported;
    if (!privileged)
        return kIOReturnNotPrivileged;
    if (!shape(a, 2, 2, 0, 0) || a->scalarInput[1] > 0xFFFFFFFFull)
        return kIOReturnBadArgument;
    switch (a->scalarInput[0]) {
    case PHX_PPSMC_TestMessage:
    case PHX_PPSMC_GetPmfwVersion:
    case PHX_PPSMC_GetDriverIfVersion:
    case PHX_PPSMC_GetEnabledSmuFeatures:
    case PHX_PPSMC_AllowGfxOff:
    case PHX_PPSMC_DisallowGfxOff:
    case PHX_PPSMC_EnableGfxImu:
    case PHX_PPSMC_PowerDownJpeg:   // build 48: VCN bring-up from phxctl (hack vcn, Victus 740M)
    case PHX_PPSMC_PowerUpJpeg:
    case PHX_PPSMC_PowerUpVcn:
        break;
    case PHX_PPSMC_PowerDownVcn:   // only after a PowerUpVcn: a power-down of an engine that was never up hung the PMFW
        if (!owner->vcnPowered())
            return kIOReturnNotReady;
        break;
    default:
        return kIOReturnNotPermitted;
    }
    uint32_t resp = 0, after = 0;
    IOReturn r = owner->smuMessage(static_cast<uint32_t>(a->scalarInput[0]), static_cast<uint32_t>(a->scalarInput[1]),
                                   &resp, &after);
    a->scalarOutput[0] = resp;
    a->scalarOutput[1] = after;
    return r;
}

IOReturn IOAccelPhxNativeClient::doDbgPspRing(IOExternalMethodArguments *a) {
    if (!owner->debugEnabled())
        return kIOReturnUnsupported;
    if (!privileged)
        return kIOReturnNotPrivileged;
    if (!shape(a, 2, 4, 0, 0))
        return kIOReturnBadArgument;
    uint64_t out[4] = {0, 0, 0, 0};
    IOReturn r = owner->pspRing(static_cast<uint32_t>(a->scalarInput[0]), a->scalarInput[1], out);
    for (int i = 0; i < 4; i++)
        a->scalarOutput[i] = out[i];
    return r;
}

IOReturn IOAccelPhxNativeClient::doDbgVramRead(IOExternalMethodArguments *a) {
    if (!owner->debugEnabled())
        return kIOReturnUnsupported;
    if (!privileged)
        return kIOReturnNotPrivileged;
    if (a->scalarInputCount != 2 || a->scalarOutputCount != 0 || a->structureInputSize != 0)
        return kIOReturnBadArgument;
    uint64_t off = a->scalarInput[0], count = a->scalarInput[1];
    if (count < 1 || count > 256 || off > 0xFFFFFFFFull || a->structureOutputSize != count * 4)
        return kIOReturnBadArgument;
    return owner->vramRead(static_cast<uint32_t>(off), static_cast<uint32_t>(count),
                           static_cast<uint32_t *>(a->structureOutput));
}

IOReturn IOAccelPhxNativeClient::doDbgPspSubmit(IOExternalMethodArguments *a) {
    if (!owner->debugEnabled())
        return kIOReturnUnsupported;
    if (!privileged)
        return kIOReturnNotPrivileged;
    if (!shape(a, 1, 4, 0, 0) || a->scalarInput[0] > 0xFFFFFFFFull)
        return kIOReturnBadArgument;
    uint64_t out[4] = {0, 0, 0, 0};
    IOReturn r = owner->pspSubmit(static_cast<uint32_t>(a->scalarInput[0]), out);
    for (int i = 0; i < 4; i++)
        a->scalarOutput[i] = out[i];
    return r;
}

IOReturn IOAccelPhxNativeClient::doDbgFwStage(IOExternalMethodArguments *a) {
    if (!owner->debugEnabled())
        return kIOReturnUnsupported;
    if (!privileged)
        return kIOReturnNotPrivileged;
    if (a->scalarInputCount != 1 || a->scalarOutputCount != 0 || a->structureOutputSize != 0)
        return kIOReturnBadArgument;
    if (a->structureInputDescriptor || !a->structureInput || a->structureInputSize == 0 ||
        a->structureInputSize > 4096 || a->scalarInput[0] > 0xFFFFFFFFull)
        return kIOReturnBadArgument;
    return owner->fwStage(static_cast<uint32_t>(a->scalarInput[0]), a->structureInput, a->structureInputSize);
}

IOReturn IOAccelPhxNativeClient::doDbgLoadIpFw(IOExternalMethodArguments *a) {
    if (!owner->debugEnabled())
        return kIOReturnUnsupported;
    if (!privileged)
        return kIOReturnNotPrivileged;
    if (!shape(a, 3, 4, 0, 0) || a->scalarInput[0] > 0xFFFFFFFFull || a->scalarInput[1] > 0xFFFFFFFFull ||
        a->scalarInput[2] > 0xFFFFFFFFull)
        return kIOReturnBadArgument;
    uint64_t out[4] = {0, 0, 0, 0};
    IOReturn r = owner->loadIpFw(static_cast<uint32_t>(a->scalarInput[0]), static_cast<uint32_t>(a->scalarInput[1]),
                                 static_cast<uint32_t>(a->scalarInput[2]), out);
    for (int i = 0; i < 4; i++)
        a->scalarOutput[i] = out[i];
    return r;
}

IOReturn IOAccelPhxNativeClient::doDbgPspCtl(IOExternalMethodArguments *a) {
    if (!owner->debugEnabled())
        return kIOReturnUnsupported;
    if (!privileged)
        return kIOReturnNotPrivileged;
    if (!shape(a, 2, 4, 0, 0) || a->scalarInput[0] > 0xFFFFFFFFull || a->scalarInput[1] > 0xFFFFFFFFull)
        return kIOReturnBadArgument;
    uint64_t out[4] = {0, 0, 0, 0};
    IOReturn r = owner->pspCtl(static_cast<uint32_t>(a->scalarInput[0]), static_cast<uint32_t>(a->scalarInput[1]), out);
    for (int i = 0; i < 4; i++)
        a->scalarOutput[i] = out[i];
    return r;
}

IOReturn IOAccelPhxNativeClient::doDbgPspRaw(IOExternalMethodArguments *a) {
    if (!owner->debugEnabled())
        return kIOReturnUnsupported;
    if (!privileged)
        return kIOReturnNotPrivileged;
    if (!shape(a, 7, 4, 0, 0))
        return kIOReturnBadArgument;
    uint32_t w[6];
    for (int i = 0; i < 6; i++)
        w[i] = static_cast<uint32_t>(a->scalarInput[i + 1]);
    uint64_t out[4] = {0, 0, 0, 0};
    IOReturn r = owner->pspRaw(static_cast<uint32_t>(a->scalarInput[0]), w, out);
    for (int i = 0; i < 4; i++)
        a->scalarOutput[i] = out[i];
    return r;
}

IOReturn IOAccelPhxNativeClient::doDbgWriteReg(IOExternalMethodArguments *a) {
    if (!owner->debugEnabled())
        return kIOReturnUnsupported;
    if (!privileged)
        return kIOReturnNotPrivileged;
    if ((!shape(a, 2, 1, 0, 0) && !shape(a, 3, 1, 0, 0)) || a->scalarInput[0] > 0xFFFFFFFFull || a->scalarInput[1] > 0xFFFFFFFFull)
        return kIOReturnBadArgument;
    uint32_t rb = 0;
    const bool noRead = a->scalarInputCount == 3 && (a->scalarInput[2] & 1);
    IOReturn r = owner->writeReg(static_cast<uint32_t>(a->scalarInput[0]), static_cast<uint32_t>(a->scalarInput[1]), &rb, noRead);
    a->scalarOutput[0] = rb;
    return r;
}

IOReturn IOAccelPhxNativeClient::doDbgEdid(IOExternalMethodArguments *a) {
    if (!owner->debugEnabled())
        return kIOReturnUnsupported;
    if (!privileged)
        return kIOReturnNotPrivileged;
    if (!shape(a, 0, 2, 0, 256))
        return kIOReturnBadArgument;
    uint8_t edid[256];
    bzero(edid, sizeof(edid));
    uint32_t len = 0, result = 0;
    IOReturn r = owner->readEdid(edid, &len, &result);
    a->scalarOutput[0] = result;
    a->scalarOutput[1] = len;
    bcopy(edid, a->structureOutput, sizeof(edid));
    return r;
}

IOReturn IOAccelPhxNativeClient::doDbgVramWrite(IOExternalMethodArguments *a) {
    if (!owner->debugEnabled())
        return kIOReturnUnsupported;
    if (!privileged)
        return kIOReturnNotPrivileged;
    if (!shape(a, 2, 0, 0, 0) || a->scalarInput[0] > 0xFFFFFFFFull || a->scalarInput[1] > 0xFFFFFFFFull)
        return kIOReturnBadArgument;
    return owner->vramWrite(static_cast<uint32_t>(a->scalarInput[0]), static_cast<uint32_t>(a->scalarInput[1]));
}

IOReturn IOAccelPhxNativeClient::doDbgDoorbell(IOExternalMethodArguments *a) {
    if (!owner->debugEnabled())
        return kIOReturnUnsupported;
    if (!privileged)
        return kIOReturnNotPrivileged;
    if (!shape(a, 3, 0, 0, 0))
        return kIOReturnBadArgument;
    return owner->doorbellWrite(a->scalarInput[0], a->scalarInput[1] | (a->scalarInput[2] << 32));
}

IOReturn IOAccelPhxNativeClient::doDbgSysMem(IOExternalMethodArguments *a) {
    if (!owner->debugEnabled())
        return kIOReturnUnsupported;
    if (!privileged)
        return kIOReturnNotPrivileged;
    if (!shape(a, 3, 2, 0, 0))
        return kIOReturnBadArgument;
    return owner->sysMem(a->scalarInput[0], a->scalarInput[1], a->scalarInput[2], &a->scalarOutput[0], &a->scalarOutput[1]);
}

IOReturn IOAccelPhxNativeClient::doDbgAdoptQueue(IOExternalMethodArguments *a) {
    if (!owner->debugEnabled())
        return kIOReturnUnsupported;
    if (!privileged)
        return kIOReturnNotPrivileged;
    if (!shape(a, 6, 0, 0, 0))
        return kIOReturnBadArgument;
    return owner->adoptQueue(a->scalarInput);
}

IOReturn IOAccelPhxNativeClient::doDbgClaim(IOExternalMethodArguments *a) {
    if (!owner->debugEnabled())
        return kIOReturnUnsupported;
    if (!privileged)
        return kIOReturnNotPrivileged;
    if (!shape(a, 1, 0, 0, 0) || a->scalarInput[0] != 1)
        return kIOReturnBadArgument;
    return owner->claimAccel();
}

// Write back and invalidate the CPU caches over every BO: CPU-written data must be in memory before the GPU reads
// it, and the CPU must not read stale lines after the GPU wrote. Coarse: WindowServer's BOs (full-screen surfaces
// among them) made this its hottest loop, hence debug.phxbos_flush.
void IOAccelPhxNativeClient::flushBos() {
    const int mode = gBosFlush;
    if (!mode)
        return;
    uint64_t bytes = 0;
    for (uint32_t h = 1; h < PHXN_MAX_BOS; h++) {
        if (!bos[h].kva)   // host imports: the CPU's own pages, which the GPU reads and writes snooped
            continue;
        const uint8_t *p = bos[h].kva;
        if (mode == 1) {
            for (uint64_t o = 0; o < bos[h].size; o += 64)
                __asm__ __volatile__("clflushopt (%0)" ::"r"(p + o) : "memory");
        } else {
            for (uint64_t o = 0; o < bos[h].size; o += 64)
                __asm__ __volatile__("clflush (%0)" ::"r"(p + o) : "memory");
        }
        bytes += bos[h].size;
    }
    __asm__ __volatile__("mfence" ::: "memory");
    OSAddAtomic64((SInt64)bytes, &gBosFlushBytes);
}

IOReturn IOAccelPhxNativeClient::doWaitSeq(IOExternalMethodArguments *a) {
    if (!hello)
        return kIOReturnNotReady;
    if (!shape(a, 3, 3, 0, 0))
        return kIOReturnBadArgument;
    IOLockLock(lock);
    uint64_t target = a->scalarInput[0];
    const uint64_t em = emitted;
    IOLockUnlock(lock);
    if (target == PHXN_SEQ_LAST)
        target = em;
    if (target > em)
        return kIOReturnBadArgument;
    if (owner->gpuReady()) {
        // E8: poll the RELEASE_MEM fence the adopted queue writes after each submission
        uint64_t timeout = a->scalarInput[1];
        if (timeout > PHXN_WAIT_CAP_NS)
            timeout = PHXN_WAIT_CAP_NS;
        const uint32_t qm = qUsed ? qUsed : 7u;
        uint64_t retired = owner->gpuRetiredMask(qm);
        // There is no fence interrupt: the wait polls. Two 50 us spins catch a job that is all but done, then the
        // thread sleeps debug.phx_wait_us (default 250) between polls. It used to spin for the whole first millisecond
        // and then sleep 1 ms a time: a fifth of a core in WindowServer alone while a video played (2026-11-25).
        const uint64_t tw0 = mach_absolute_time();
        for (uint64_t waited = 0, polls = 0; retired < target && waited < timeout; polls++) {
            const int us = gWaitUs;
            if (polls < 2 || us <= 0) {
                IODelay(50);
            } else if (gWaitLock) {
                uint64_t dl;
                clock_interval_to_deadline(static_cast<uint32_t>(us > 2000 ? 2000 : us), kMicrosecondScale, &dl);
                IOLockLock(gWaitLock);
                IOLockSleepDeadline(gWaitLock, &gWaitEvent, *reinterpret_cast<AbsoluteTime *>(&dl), THREAD_UNINT);
                IOLockUnlock(gWaitLock);
            } else {
                IOSleep(1);
            }
            absolutetime_to_nanoseconds(mach_absolute_time() - tw0, &waited);
            retired = owner->gpuRetiredMask(qm);
        }
        if (retired >= target) {
            // drop CPU cache lines so the CPU sees what the GPU wrote; under the lock, as another thread of the same
            // client (WindowServer) freed a BO mid-flush and the walk dereferenced its NULL descriptor (panic 2026-10-20)
            IOLockLock(lock);
            flushBos();
            if (pendFenceSeq && pendFenceSeq <= retired) {
                Bo *fb = findBo(pendFenceHandle);
                if (fb && fb->kva && pendFenceOffset + 8 <= fb->size)
                    bcopy(&pendFenceSeq, fb->kva + pendFenceOffset, 8);
                pendFenceSeq = 0;
            }
            IOLockUnlock(lock);
        }
        a->scalarOutput[0] = retired < target;
        a->scalarOutput[1] = retired;
        a->scalarOutput[2] = em;
        return kIOReturnSuccess;
    }
    a->scalarOutput[0] = 0;   // not busy: E1 retires every submission at once
    a->scalarOutput[1] = em;
    a->scalarOutput[2] = em;
    return kIOReturnSuccess;
}
