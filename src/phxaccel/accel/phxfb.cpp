// PhxFB: the 780M's display as an IOFramebuffer that PhxAccel (NMXAccel) composites for WindowServer.
// Like NullMoth's NMIntelFB (phase 1), it takes over the mode the firmware (GOP) already lit, at boot in place of the
// firmware framebuffer (IONDRV), and writes nothing to the display engine: the scan-out surface is the boot console's
// (IOPlatformExpert::getConsoleInfo), the accelerator's display pipe copies each finished frame into a write-combined CPU
// mapping of it, and a timer at the panel's refresh (measured on the display engine, measureRefresh) stands in for the VBL
// interrupt WindowServer paces an accelerated display on.
#include <IOKit/IOLib.h>
#include <IOKit/pci/IOPCIDevice.h>
#include <IOKit/graphics/IOFramebuffer.h>
#include <IOKit/IODeviceMemory.h>
#include <IOKit/pwr_mgt/RootDomain.h>
#include <IOKit/IOPlatformExpert.h>
#include <IOKit/IODeviceTreeSupport.h>
#include <pexpert/pexpert.h>
#include <kern/thread_call.h>
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IORangeAllocator.h>
#include <IOKit/IOSubMemoryDescriptor.h>
#include <libkern/OSAtomic.h>
#include <sys/sysctl.h>
#include "nvrm_vram_abi.h"
#include "nvrm_gpuva_abi.h"
#include "phx_dcn_pipe.h"
#include "phx_dcn_i2c.h"
#include "phx_kcopy_abi.h"   // build 49: frames copied into the scan-out by the GPU (gpuCopy)

void phxAgdcInstall();   // phxagdc.cpp: the AppleGraphicsDeviceControl that reports this panel (debug.phxagdc)
void phxAgdcRemove();
void phxHoldInit(IOService *fb, unsigned bootHoldSec);   // phxagdc.cpp: debug.phxfb_hold keeps this framebuffer (and so the GPU) busy

#define PFBLOG(fmt, ...) IOLog("PhxFB: " fmt "\n", ##__VA_ARGS__)

static int gAlias = 1;
static bool gAliasSysctl;
SYSCTL_INT(_debug, OID_AUTO, phxfb_alias, CTLFLAG_RW | CTLFLAG_LOCKED, &gAlias, 0,
           "1 = frames go through whichever view of the scan-out stored faster when it was first mapped (phxfb_alias_faster), "
           "2 = always through its system-RAM address (the carve-out), 0 = always through the GPU's BAR");
// Which view took stores faster, measured once when the system-RAM view is first mapped: 1 = the system-RAM view,
// 0 = the BAR, -1 = not measured. The 780M stored through the carve-out much faster than through the BAR (2560x1600:
// ~110 ms through the BAR, 2026-10-20); the 8500G the other way round (1920x1080: 23 ms through the BAR, 126 ms through
// the carve-out, write-back or write-combined alike, debug.phxfb_wbench 2026-11-04). So it is measured, not assumed.
static int gAliasFaster = -1;
static SInt64 gAliasStoreUs[2];   // [0] BAR, [1] system-RAM view: microseconds for the measured block
SYSCTL_INT(_debug, OID_AUTO, phxfb_alias_faster, CTLFLAG_RD | CTLFLAG_LOCKED, &gAliasFaster, 0,
           "1 = the system-RAM view stored faster, 0 = the BAR did, -1 = not measured yet");
SYSCTL_QUAD(_debug, OID_AUTO, phxfb_alias_bar_us, CTLFLAG_RD | CTLFLAG_LOCKED, &gAliasStoreUs[0], "startup measure: storing the block through the BAR, us");
SYSCTL_QUAD(_debug, OID_AUTO, phxfb_alias_ram_us, CTLFLAG_RD | CTLFLAG_LOCKED, &gAliasStoreUs[1], "startup measure: storing the block through the system-RAM view, us");
static void phxStoreNt(void *dst, const void *src, size_t n);

// The VBL tick. XNU's timer coalescing moves a kernel deadline by up to an eighth of its delay, at most 1 ms, so a
// 120 Hz tick could land anywhere in the first millisecond after the vblank it stands for. The system-critical urgency
// that is never moved is not exported to kexts (thread_call_enter_delayed_with_leeway), so the tick is armed 1.5 ms
// early and re-armed for its deadline from there, each stage with an eighth of the previous slop, until less than
// 50 us remain (debug.phxfb_vbl_staged, 0 = one plain deadline). The lateness of each tick is summed for the
// measurements, and nvrm-accel.cpp times its presents against the last tick (gPhxVblLastAbs, gPhxFrameAbs).
static int gVblStaged = 1;
static SInt64 gVblN, gVblLateUsSum, gVblLateUsMax;
uint64_t gPhxVblLastAbs, gPhxFrameAbs;
volatile uint64_t gPhxVblSeq;   // ticks so far, counted before the handlers run: the display pipe completes on the next one
SYSCTL_INT(_debug, OID_AUTO, phxfb_vbl_staged, CTLFLAG_RW | CTLFLAG_LOCKED, &gVblStaged, 0,
           "1 = the VBL tick is armed early and re-armed until its deadline (little coalescing slop), 0 = one plain deadline");
SYSCTL_QUAD(_debug, OID_AUTO, phxfb_vbl_n, CTLFLAG_RD | CTLFLAG_LOCKED, &gVblN, "VBL ticks fired");
SYSCTL_QUAD(_debug, OID_AUTO, phxfb_vbl_late_us_sum, CTLFLAG_RW | CTLFLAG_LOCKED, &gVblLateUsSum, "microseconds the VBL ticks fired past their deadlines, summed");
SYSCTL_QUAD(_debug, OID_AUTO, phxfb_vbl_late_us_max, CTLFLAG_RW | CTLFLAG_LOCKED, &gVblLateUsMax, "the latest VBL tick, microseconds past its deadline (writable: 0 restarts it)");
// debug.phxfb_wbench=1: how fast the CPU stores to the scan-out, through each view, and why. Frames are copied in at
// ~190 MB/s on the 8500G (44 ms for 1920x1080, 2026-11-03), which is uncached speed, and a window drag still lags
// behind the damage-only copy. The bench reads the frame once through the BAR into a kernel buffer, then stores the
// same pixels back (movnti, nothing on the panel changes) through the system-RAM view PhxFB uses, through the BAR, and
// through a fresh write-back mapping of the system-RAM view; and it logs the CPU's memory-type MSRs (PAT, MTRRs,
// SYSCFG, TOP_MEM/TOM2) with the variable MTRR that covers the scan-out. Thread context (the sysctl), no locks held.
static SInt64 gWbReadUs, gWbAliasUs, gWbBarUs, gWbWbUs;
extern int gIopFull;   // nvrm-accel.cpp: the next copied frame rewrites every pixel (the bench raced a frame)
static int phxfbWbenchSysctl SYSCTL_HANDLER_ARGS;
SYSCTL_PROC(_debug, OID_AUTO, phxfb_wbench, CTLTYPE_INT | CTLFLAG_RW | CTLFLAG_LOCKED, nullptr, 0, phxfbWbenchSysctl, "I",
            "write 1: time stores to the scan-out through each view and log the memory-type MSRs (phxfb_wbench_*_us)");
SYSCTL_QUAD(_debug, OID_AUTO, phxfb_wbench_read_us, CTLFLAG_RD | CTLFLAG_LOCKED, &gWbReadUs, "bench: reading one frame through the BAR, us");
SYSCTL_QUAD(_debug, OID_AUTO, phxfb_wbench_alias_us, CTLFLAG_RD | CTLFLAG_LOCKED, &gWbAliasUs, "bench: storing one frame through the system-RAM view (the one frames use), us");
SYSCTL_QUAD(_debug, OID_AUTO, phxfb_wbench_bar_us, CTLFLAG_RD | CTLFLAG_LOCKED, &gWbBarUs, "bench: storing one frame through the BAR (write-combined), us");
SYSCTL_QUAD(_debug, OID_AUTO, phxfb_wbench_wb_us, CTLFLAG_RD | CTLFLAG_LOCKED, &gWbWbUs, "bench: storing one frame through a write-back mapping of the system-RAM view, us");
static struct sysctl_oid *const kFbOids[] = { &sysctl__debug_phxfb_alias, &sysctl__debug_phxfb_vbl_staged, &sysctl__debug_phxfb_vbl_n,
                                              &sysctl__debug_phxfb_vbl_late_us_sum, &sysctl__debug_phxfb_vbl_late_us_max,
                                              &sysctl__debug_phxfb_wbench, &sysctl__debug_phxfb_wbench_read_us,
                                              &sysctl__debug_phxfb_wbench_alias_us, &sysctl__debug_phxfb_wbench_bar_us,
                                              &sysctl__debug_phxfb_wbench_wb_us, &sysctl__debug_phxfb_alias_faster,
                                              &sysctl__debug_phxfb_alias_bar_us, &sysctl__debug_phxfb_alias_ram_us };

// The class name carries "AMD": CoreDisplay tells the GPU vendor from the framebuffer's class name (Intel, AMD, NVDA,
// AppleParavirt), and for any other name it turns IOPresentment off, which left the panel on the software compositor
// with the Metal compositor up for the accelerator (GetGPUVendorForFramebufferService -> 1, 2026-10-20).
class PhxAMDFB : public IOFramebuffer {
    OSDeclareDefaultStructors(PhxAMDFB)
    IOPCIDevice *fPCI = nullptr;
    IOMemoryMap *fSurfMap = nullptr;   // write-combined CPU view of the scan-out surface through the BAR
    // The same surface through its system-RAM address: the 780M's VRAM is a carve-out of system memory, and amdgpu maps
    // it there on APUs rather than through the BAR. Through the BAR a 2560x1600 frame took ~110 ms to copy (~7 fps, the
    // whole desktop lagged, 2026-10-20). This view comes out write-back although it asks for write-combined (frames
    // copied with plain stores stayed in the CPU cache: stripes), so the display pipe writes it with non-temporal stores.
    IOMemoryMap *fAliasMap = nullptr;
    uint64_t fAliasPhys = 0;   // system-RAM address of the scan-out behind fAliasMap (debug.phxfb_wbench)
    uint64_t fAliasBarOff = 0; // the scan-out's offset in the carve-out (= in BAR0), once the alias matched the BAR
    IOService *fBringup = nullptr;   // PhxBringup (the PCI child publishing phx-fb-phys): the GPU copies frames (gpuCopy)
    unsigned fAliasTries = 0;
    volatile UInt32 fAliasBusy = 0;
    struct Irq { IOFBInterruptProc proc = nullptr; OSObject *target = nullptr; void *ref = nullptr; };
    Irq fVbl[4], fConnect;   // IOFramebuffer itself and, when it asks, IOAccelDisplayPipe each register a VBL handler
    thread_call_t fVblTimer = nullptr;
    uint64_t fVblNext = 0;
    volatile bool fStopping = false;
    bool fBeside = false;   // another framebuffer (the firmware's IONDRV one) already drives this GPU: not the console
    IOPhysicalAddress fBase = 0;
    uint32_t fWidth = 0, fHeight = 0, fRowBytes = 0;
    static constexpr uint64_t kFrameNs = 16666667ull;   // 60 Hz, when the refresh cannot be measured
    uint64_t fFrameNs = kFrameNs;
    uint32_t fRefreshMilliHz = 60000, fHTotal = 0, fVTotal = 0;
    // The pipe the firmware lit (phx_dcn_pipe.h): its OTG, the DIG back end driving it and that DIG's signal. DVI/HDMI is
    // an external display; DP (eDP or an external port) keeps the built-in panel the 780M machines have.
    phxdcn::Pipe fPipe;
    // What WindowServer is told. A DVI/HDMI pipe is reported as an external display with its EDID: Test H on the 8500G
    // (2026-11-01) showed "MSI G255F" in System Information with WindowServer compositing on the GPU. (Test G's
    // CoreDisplay assert, display ID 0, was the unsigned Mesa dylib, not this.) Boot-arg -phxfbint presents any pipe the
    // upstream way (built-in, no EDID). DP/eDP pipes are always built-in, as on the 780M machines.
    bool fReportExternal = true, fReportEdid = true;
    bool external() const { return fReportExternal && fPipe.external(); }
    // The external monitor's EDID (phx_dcn_i2c.h: DDC1, the DCN hardware I2C engine as Linux drives it), read once at start
    // for an external pipe and handed to IODisplay through getDDCBlock. Empty: no DDC answer, IODisplay names a generic
    // display as before.
    uint8_t fEdid[256] = {};
    uint32_t fEdidLen = 0;
    static constexpr unsigned kBootHoldSec = 120;   // the boot daemon releases it sooner (debug.phxfb_hold=0)
    // The accelerator is NullMoth's, written against an NVIDIA RM: it backs each IOAccel surface with "VRAM" from the
    // framebuffer (nvAllocVram) and a GPU address from the RM (nvGpuVaAlloc/Map). On the 780M nothing on the GPU reads
    // those surfaces -- the display pipe copies finished frames by CPU, and RADV keeps its own GPU addresses in
    // PhxBringup -- so VRAM here is physically contiguous system memory (the 780M has no other kind) and a GPU address
    // is a number from a private range that never enters a page table. Without them every surface_flush WindowServer
    // makes failed ("failed to alloc GART space"), 30 times a second, and no frame reached the panel (2026-10-20).
    static constexpr uint64_t kVaBase = 0x100000000000ull, kVaSize = 1ull << 40, kVramCap = 1024ull << 20;
    IORangeAllocator *fVa = nullptr;
    volatile SInt64 fVramBytes = 0;
    volatile SInt32 fHandles = 0;
    unsigned fRmLogged = 0;
    // VRAM comes from one physically contiguous pool taken at start, while memory is still unfragmented: allocated one
    // by one, a 16 MB surface found no contiguous run hours into a session, and when WindowServer re-allocated its frame
    // on display wake the panel kept the frame from before the display slept (2026-10-21). An allocation is a
    // sub-descriptor of the pool (its handle); past the pool each one is contiguous memory of its own, as before.
    static constexpr uint64_t kPoolTry[3] = { 512ull << 20, 256ull << 20, 128ull << 20 };
    IOBufferMemoryDescriptor *fPool = nullptr;
    IORangeAllocator *fPoolRange = nullptr;
    uint8_t *fPoolKva = nullptr;
    uint64_t fPoolPhys = 0, fPoolBytes = 0;

    void poolInit() {
        for (uint64_t bytes : kPoolTry) {
            IOBufferMemoryDescriptor *b = IOBufferMemoryDescriptor::inTaskWithPhysicalMask(kernel_task,
                kIODirectionInOut | kIOMemoryPhysicallyContiguous, bytes, 0x0000FFFFFFFFF000ull);
            if (b && b->prepare() != kIOReturnSuccess) OSSafeReleaseNULL(b);
            if (!b) continue;
            fPoolRange = IORangeAllocator::withRange(bytes, PAGE_SIZE, 0, IORangeAllocator::kLocking);
            if (!fPoolRange) { b->complete(); b->release(); return; }
            fPool = b; fPoolKva = (uint8_t *)b->getBytesNoCopy(); fPoolBytes = bytes;
            fPoolPhys = b->getPhysicalSegment(0, nullptr, kIOMemoryMapperNone);
            PFBLOG("VRAM pool: %llu MB at phys 0x%llx", bytes >> 20, fPoolPhys);
            return;
        }
        PFBLOG("VRAM pool: no contiguous run of %llu MB or less, every allocation on its own", kPoolTry[2] >> 20);
    }
    void poolFree() {
        OSSafeReleaseNULL(fPoolRange);
        if (fPool) { fPool->complete(); OSSafeReleaseNULL(fPool); }
        fPoolKva = nullptr; fPoolPhys = fPoolBytes = 0;
    }
    bool poolAlloc(NVRMVramRequest *r, uint64_t bytes) {
        IORangeScalar off = 0;
        if (!fPoolRange || !fPoolRange->allocate(bytes, &off, PAGE_SIZE)) return false;
        IOSubMemoryDescriptor *s = IOSubMemoryDescriptor::withSubRange(fPool, off, bytes, kIODirectionInOut);
        if (!s) { fPoolRange->deallocate(off, bytes); return false; }
        bzero(fPoolKva + off, bytes);
        r->handle = s; r->kva = fPoolKva + off; r->actualSize = bytes; r->allocationCookie = 0;
        r->phys = fPoolPhys + off;
        return true;
    }

    IOReturn vramAlloc(NVRMVramRequest *r) {
        if (!r || r->version != NVRM_VRAM_ABI_VERSION || !r->size) return kIOReturnBadArgument;
        const uint64_t bytes = round_page_64(r->size);
        if ((uint64_t)OSAddAtomic64((SInt64)bytes, &fVramBytes) + bytes > kVramCap) {
            OSAddAtomic64(-(SInt64)bytes, &fVramBytes);
            if (fRmLogged++ < 16) PFBLOG("VRAM: %llu bytes refused, %lld already out (cap %llu)", bytes, fVramBytes, kVramCap);
            return kIOReturnNoMemory;
        }
        if (poolAlloc(r, bytes)) {
            r->mappedTotal = (uint64_t)fVramBytes;
            if (fRmLogged++ < 16) PFBLOG("VRAM: %llu bytes at phys 0x%llx from the pool (%lld out)", bytes, r->phys, fVramBytes);
            return kIOReturnSuccess;
        }
        IOBufferMemoryDescriptor *b = IOBufferMemoryDescriptor::inTaskWithPhysicalMask(kernel_task,
            kIODirectionInOut | kIOMemoryPhysicallyContiguous, bytes, 0x0000FFFFFFFFF000ull);
        if (b && b->prepare() != kIOReturnSuccess) OSSafeReleaseNULL(b);
        if (!b) {
            OSAddAtomic64(-(SInt64)bytes, &fVramBytes);
            if (fRmLogged++ < 16) PFBLOG("VRAM: no contiguous %llu bytes", bytes);
            return kIOReturnNoMemory;
        }
        bzero(b->getBytesNoCopy(), bytes);
        r->handle = b; r->kva = b->getBytesNoCopy(); r->actualSize = bytes; r->allocationCookie = 0;
        r->phys = b->getPhysicalSegment(0, nullptr, kIOMemoryMapperNone);
        r->mappedTotal = (uint64_t)fVramBytes;
        if (fRmLogged++ < 16) PFBLOG("VRAM: %llu bytes at phys 0x%llx (%lld out)", bytes, r->phys, fVramBytes);
        return kIOReturnSuccess;
    }
    IOReturn vramFree(NVRMVramRequest *r) {
        if (!r || r->version != NVRM_VRAM_ABI_VERSION) return kIOReturnBadArgument;
        if (IOSubMemoryDescriptor *s = OSDynamicCast(IOSubMemoryDescriptor, (OSObject *)r->handle)) {
            const uint64_t off = (uint64_t)((uint8_t *)r->kva - fPoolKva), len = s->getLength();
            if (!fPoolRange || (uint8_t *)r->kva < fPoolKva || off + len > fPoolBytes) return kIOReturnBadArgument;
            OSAddAtomic64(-(SInt64)len, &fVramBytes);
            fPoolRange->deallocate(off, len);
            s->release();
            return kIOReturnSuccess;
        }
        IOBufferMemoryDescriptor *b = OSDynamicCast(IOBufferMemoryDescriptor, (OSObject *)r->handle);
        if (!b) return kIOReturnBadArgument;
        OSAddAtomic64(-(SInt64)b->getLength(), &fVramBytes);
        b->complete(); b->release();
        return kIOReturnSuccess;
    }
    IOReturn rmCall(const OSSymbol *fn, void *p1) {
        if (fn->isEqualTo(NVRM_GPUVA_FN_HANDLES)) {
            NVRMRmHandles *h = (NVRMRmHandles *)p1;
            if (!h || h->version != NVRM_GPUVA_ABI_VERSION) return kIOReturnBadArgument;
            h->kapiDevice = this; h->hClient = 0x50480001; h->hDevice = 0x50480002; h->hSubDevice = 0x50480003;
            return kIOReturnSuccess;
        }
        NVRMGpuVaRequest *g = (NVRMGpuVaRequest *)p1;
        if (!g || g->version != NVRM_GPUVA_ABI_VERSION) return kIOReturnBadArgument;
        if (fn->isEqualTo(NVRM_GPUVA_FN_ALLOC)) {
            const uint64_t len = round_page_64(g->size);
            uint64_t align = g->align > PAGE_SIZE ? g->align : PAGE_SIZE;
            if (align & (align - 1)) align = PAGE_SIZE;
            IORangeScalar off = 0;
            if (!fVa || !len || !fVa->allocate(len, &off, align)) { g->status = 1; return kIOReturnNoSpace; }
            g->gpuva = kVaBase + off; g->hVirt = (unsigned)OSIncrementAtomic(&fHandles) + 1; g->status = 0;
            return kIOReturnSuccess;
        }
        if (fn->isEqualTo(NVRM_GPUVA_FN_MAP)) {   // nothing to map: no GPU work reaches these surfaces
            g->hMemory = (unsigned)OSIncrementAtomic(&fHandles) + 1; g->status = 0;
            return kIOReturnSuccess;
        }
        if (fn->isEqualTo(NVRM_GPUVA_FN_FREE)) {
            if (!(g->flags & NVRM_GPUVA_FLAG_UNMAP_ONLY) && fVa && g->gpuva >= kVaBase && g->gpuva - kVaBase < kVaSize)
                fVa->deallocate(g->gpuva - kVaBase, round_page_64(g->size));
            g->status = 0;
            return kIOReturnSuccess;
        }
        return kIOReturnUnsupported;
    }

    static void vblFire(thread_call_param_t p0, thread_call_param_t) {
        PhxAMDFB *me = (PhxAMDFB *)p0;
        if (me->fStopping) return;
        const uint64_t at = mach_absolute_time(), due = me->fVblNext;
        uint64_t near; nanoseconds_to_absolutetime(50000, &near);
        if (gVblStaged && due > at + near) { thread_call_enter_delayed(me->fVblTimer, due); return; }   // an early stage
        if (due && at > due) {
            uint64_t ns; absolutetime_to_nanoseconds(at - due, &ns);
            const SInt64 us = (SInt64)(ns / 1000);
            OSAddAtomic64(us, &gVblLateUsSum);
            if (us > gVblLateUsMax) gVblLateUsMax = us;
        }
        OSAddAtomic64(1, &gVblN);
        gPhxVblLastAbs = due ? due : at;   // the vblank this tick stands for
        __atomic_add_fetch(&gPhxVblSeq, 1, __ATOMIC_RELEASE);
        for (const Irq &q : me->fVbl) {
            const IOFBInterruptProc proc = __atomic_load_n(&q.proc, __ATOMIC_ACQUIRE);
            if (proc) proc(q.target, q.ref);
        }
        uint64_t period; nanoseconds_to_absolutetime(me->fFrameNs, &period);
        const uint64_t now = mach_absolute_time();
        me->fVblNext = (me->fVblNext && me->fVblNext + period > now) ? me->fVblNext + period : now + period;
        uint64_t lead; nanoseconds_to_absolutetime(1500000, &lead);
        thread_call_enter_delayed(me->fVblTimer, gVblStaged ? me->fVblNext - lead : me->fVblNext);
    }

    // Thread context (start): MMIO through the BAR5 view, every poll bounded (phx_dcn_i2c.h).
    void readEdid(volatile uint32_t *r) {
        struct Hw {
            volatile uint32_t *r;
            uint32_t rd(uint32_t reg) { return r[reg]; }
            void wr(uint32_t reg, uint32_t v) { r[reg] = v; }
            void delayUs(uint32_t us) { IODelay(us); }
        } hw{r};
        const uint32_t res = phxi2c::readEdid(hw, fEdid, &fEdidLen);
        if (res != phxi2c::kOk) { fEdidLen = 0; PFBLOG("EDID over DDC1: %s", phxi2c::resultName(res)); return; }
        const uint16_t mfg = (uint16_t)(fEdid[8] << 8 | fEdid[9]);
        char name[14] = {};
        for (int d = 54; d < 126; d += 18)
            if (!fEdid[d] && !fEdid[d + 1] && fEdid[d + 3] == 0xfc)
                for (int k = 0; k < 13 && fEdid[d + 5 + k] != 0x0a; k++) name[k] = (char)fEdid[d + 5 + k];
        PFBLOG("EDID over DDC1: %u bytes, %c%c%c product 0x%04x \"%s\"", fEdidLen, '@' + ((mfg >> 10) & 31),
               '@' + ((mfg >> 5) & 31), '@' + (mfg & 31), fEdid[10] | fEdid[11] << 8, name);
    }

    // The firmware lit the panel at its native refresh, which the VBL timer and the mode must report: they said 60 Hz while
    // the panel scanned at 120 (OTG frame counter: 392 frames in 3.28 s), and WindowServer composited at 60 fps (2026-10-20).
    // Read-only: the running OTG's H/V totals and its frame counter over ~200 ms, snapped to a standard rate when within
    // 2 %.
    void measureRefresh() {
        IOMemoryMap *mm = fPCI ? fPCI->mapDeviceMemoryWithRegister(kIOPCIConfigBaseAddress5) : nullptr;
        // BAR5 is 512 KiB; the highest register read is phxdcn::kHighestReg
        const uint64_t highest = phxdcn::kHighestReg > phxi2c::kHighestReg ? phxdcn::kHighestReg : phxi2c::kHighestReg;
        if (!mm || mm->getLength() < (highest + 1) * 4) { OSSafeReleaseNULL(mm); PFBLOG("refresh: no MMIO view, 60 Hz assumed"); return; }
        volatile uint32_t *r = (volatile uint32_t *)mm->getVirtualAddress();
        using namespace phxdcn;
        fPipe = pipe([r](uint32_t reg) { return r[reg]; });
        if (fPipe.otg < 0) { mm->release(); PFBLOG("pipe: no OTG running: built-in panel, 60 Hz assumed"); return; }
        if (fPipe.dig < 0) PFBLOG("pipe: OTG%d, no enabled DIG takes it: built-in panel assumed", fPipe.otg);
        else PFBLOG("pipe: OTG%d -> DIG%d, signal %s (DIG_MODE %u): %s, reported %s%s", fPipe.otg, fPipe.dig,
                    modeName(fPipe.digMode), fPipe.digMode, fPipe.external() ? "external display" : "built-in panel (eDP or DP)",
                    external() ? "external" : "built-in", fReportEdid ? " with EDID" : "");
        if (fPipe.external()) readEdid(r);
        const uint32_t o = (uint32_t)fPipe.otg;
        const uint32_t ht = r[otgReg(o, kOtgHTotal)] + 1, vt = r[otgReg(o, kOtgVTotal)] + 1;
        const uint32_t c0 = r[otgReg(o, kOtgFrameCount)] & 0xffffff; const uint64_t t0 = mach_absolute_time();
        IOSleep(200);
        const uint32_t c1 = r[otgReg(o, kOtgFrameCount)] & 0xffffff; const uint64_t t1 = mach_absolute_time();
        mm->release();
        uint64_t ns; absolutetime_to_nanoseconds(t1 - t0, &ns);
        const uint32_t frames = (c1 - c0) & 0xffffff;
        if (!ns || frames < 4 || ht < 100 || vt < 100) { PFBLOG("refresh: OTG%u not counting (%u frames), 60 Hz assumed", o, frames); return; }
        uint32_t mhz = (uint32_t)(((uint64_t)frames * 1000000000000ull) / ns);
        static const uint32_t kStd[] = { 48000, 50000, 60000, 75000, 90000, 100000, 120000, 144000, 165000, 180000, 240000 };
        for (uint32_t k : kStd) if (mhz > k * 49 / 50 && mhz < k * 51 / 50) { mhz = k; break; }
        if (mhz < 24000 || mhz > 360000) { PFBLOG("refresh: %u mHz measured, out of range - 60 Hz assumed", mhz); return; }
        fRefreshMilliHz = mhz; fHTotal = ht; fVTotal = vt;
        fFrameNs = 1000000000000ull / mhz;
        PFBLOG("refresh: OTG%u %ux%u totals, %u frames in %llu us -> %u.%03u Hz", o, ht, vt, frames, ns / 1000, mhz / 1000, mhz % 1000);
    }

public:
    bool start(IOService *provider) override;
    void stop(IOService *provider) override;
    IOReturn enableController() override { return kIOReturnSuccess; }
    bool isConsoleDevice() override { return !fBeside; }
    IODeviceMemory *getApertureRange(IOPixelAperture aperture) override {
        if (aperture != kIOFBSystemAperture) return nullptr;
        return IODeviceMemory::withRange(fBase, (IOPhysicalLength)fRowBytes * fHeight);
    }
    IODeviceMemory *getVRAMRange() override { return getApertureRange(kIOFBSystemAperture); }
    const char *getPixelFormats() override { return IO32BitDirectPixels "\0"; }
    IOItemCount getDisplayModeCount() override { return 1; }
    IOReturn getDisplayModes(IODisplayModeID *modes) override { modes[0] = 1; return kIOReturnSuccess; }
    IOReturn getInformationForDisplayMode(IODisplayModeID mode, IODisplayModeInformation *info) override {
        if (mode != 1 || !info) return kIOReturnBadArgument;
        bzero(info, sizeof(*info));
        info->maxDepthIndex = 0; info->nominalWidth = fWidth; info->nominalHeight = fHeight;
        info->refreshRate = (IOFixed1616)(((uint64_t)fRefreshMilliHz << 16) / 1000); info->flags = kDisplayModeValidFlag | kDisplayModeSafeFlag | kDisplayModeDefaultFlag;
        return kIOReturnSuccess;
    }
    UInt64 getPixelFormatsForDisplayMode(IODisplayModeID, IOIndex) override { return 0; }
    IOReturn getPixelInformation(IODisplayModeID mode, IOIndex depth, IOPixelAperture aperture, IOPixelInformation *pi) override {
        if (mode != 1 || depth != 0 || aperture != kIOFBSystemAperture || !pi) return kIOReturnUnsupportedMode;
        bzero(pi, sizeof(*pi));
        pi->bytesPerRow = fRowBytes; pi->bitsPerPixel = 32; pi->pixelType = kIORGBDirectPixels;
        pi->componentCount = 3; pi->bitsPerComponent = 8;
        pi->componentMasks[0] = 0x00FF0000; pi->componentMasks[1] = 0x0000FF00; pi->componentMasks[2] = 0x000000FF;
        strlcpy(pi->pixelFormat, IO32BitDirectPixels, sizeof(pi->pixelFormat));
        pi->activeWidth = fWidth; pi->activeHeight = fHeight;
        return kIOReturnSuccess;
    }
    IOReturn getCurrentDisplayMode(IODisplayModeID *mode, IOIndex *depth) override { *mode = 1; *depth = 0; return kIOReturnSuccess; }
    IOReturn getStartupDisplayMode(IODisplayModeID *mode, IOIndex *depth) override { return getCurrentDisplayMode(mode, depth); }
    IOReturn setDisplayMode(IODisplayModeID mode, IOIndex depth) override { return (mode == 1 && depth == 0) ? kIOReturnSuccess : kIOReturnUnsupported; }
    IOReturn getTimingInfoForDisplayMode(IODisplayModeID mode, IOTimingInformation *info) override {
        if (mode != 1 || !info) return kIOReturnUnsupportedMode;
        bzero(info, sizeof(*info));
        info->appleTimingID = kIOTimingIDInvalid;   // no detailed timing: the panel keeps the firmware's
        return kIOReturnSuccess;
    }
    IOItemCount getConnectionCount() override { return 1; }
    IOReturn registerForInterruptType(IOSelect type, IOFBInterruptProc proc, OSObject *target, void *ref, void **iref) override {
        if (type == kIOFBVBLInterruptType) {
            for (Irq &q : fVbl) if (!q.proc) {
                q.target = target; q.ref = ref; __atomic_store_n(&q.proc, proc, __ATOMIC_RELEASE);
                PFBLOG("VBL handler %u: %s", (unsigned)(&q - fVbl), target ? target->getMetaClass()->getClassName() : "(no target)");
                if (iref) *iref = &q;
                return kIOReturnSuccess;
            }
            PFBLOG("VBL handler refused: all %u taken", (unsigned)(sizeof fVbl / sizeof fVbl[0]));
            return kIOReturnNoResources;
        }
        if (type == kIOFBConnectInterruptType) { fConnect = { proc, target, ref }; if (iref) *iref = &fConnect; return kIOReturnSuccess; }
        return kIOReturnUnsupported;
    }
    IOReturn unregisterInterrupt(void *iref) override {
        for (Irq &q : fVbl) if (iref == &q) __atomic_store_n(&q.proc, (IOFBInterruptProc)nullptr, __ATOMIC_RELEASE);
        return kIOReturnSuccess;
    }
    IOReturn setInterruptState(void *, UInt32) override { return kIOReturnSuccess; }
    IOReturn setGammaTable(UInt32, UInt32, UInt32, void *) override { return kIOReturnSuccess; }
    IOReturn setGammaTable(UInt32, UInt32, UInt32, void *, bool) override { return kIOReturnSuccess; }
    IOReturn setCLUTWithEntries(IOColorEntry *, UInt32, UInt32, IOOptionBits) override { return kIOReturnSuccess; }
    IOReturn setApertureEnable(IOPixelAperture, IOOptionBits) override { return kIOReturnSuccess; }
    IOReturn setStartupDisplayMode(IODisplayModeID, IOIndex) override { return kIOReturnSuccess; }
    // power and connection answers as NullMoth's NMIntelFB/NVRMFB give them: acknowledge at once, never queue on the
    // controller thread (a base-class power change waited 45 s for an acknowledge and froze WindowServer restarts)
    IOReturn setPowerState(unsigned long ordinal, IOService *) override {
        handleEvent(ordinal ? kIOFBNotifyDidPowerOn : kIOFBNotifyWillPowerOff);
        return kIOPMAckImplied;
    }
    IOReturn setAttribute(IOSelect attribute, uintptr_t value) override {
        if (attribute == kIOWindowServerActiveAttribute) return kIOReturnSuccess;
        if (attribute == kIOPowerAttribute) {
            if (value) { IOReturn r = IOFramebuffer::setAttribute(attribute, value); handleEvent(kIOFBNotifyDidPowerOn);
                         return r == kIOReturnUnsupported ? kIOReturnSuccess : r; }
            handleEvent(kIOFBNotifyWillPowerOff);
            IOReturn r = IOFramebuffer::setAttribute(attribute, value);
            return r == kIOReturnUnsupported ? kIOReturnSuccess : r;
        }
        return IOFramebuffer::setAttribute(attribute, value);
    }
    IOReturn getAttribute(IOSelect attribute, uintptr_t *value) override {
        if (attribute == kIOWindowServerActiveAttribute) { if (value) *value = 1; return kIOReturnSuccess; }
        return IOFramebuffer::getAttribute(attribute, value);
    }
    IOReturn setAttributeForConnection(IOIndex idx, IOSelect attribute, uintptr_t value) override {
        switch (attribute) {
        case kConnectionPower: case kConnectionColorModesSupported: case kConnectionColorDepthsSupported:
        case kConnectionControllerColorDepth: case kConnectionControllerDepthsSupported: case kConnectionColorMode:
        case kConnectionDisplayFlags: case kConnectionFlags:
            return kIOReturnSuccess;
        default: return IOFramebuffer::setAttributeForConnection(idx, attribute, value);
        }
    }
    // EDID for IODisplay: block 1 = bytes 0..127, block 2 = the CEA extension (IOFramebuffer numbers blocks from 1)
    bool hasDDCConnect(IOIndex idx) override { return idx == 0 && fReportEdid && fEdidLen >= 128; }
    IOReturn getDDCBlock(IOIndex idx, UInt32 block, IOSelect type, IOOptionBits, UInt8 *data, IOByteCount *length) override {
        if (!fReportEdid || idx != 0 || type != kIODDCBlockTypeEDID || !data || !length || block < 1 || block * 128 > fEdidLen)
            return kIOReturnUnsupported;
        const IOByteCount n = *length < 128 ? *length : 128;
        bcopy(fEdid + (block - 1) * 128, data, n);
        *length = n;
        return kIOReturnSuccess;
    }
    IOReturn getAttributeForConnection(IOIndex idx, IOSelect attr, uintptr_t *value) override {
        if (idx == 0 && attr == kConnectionSupportsHLDDCSense)
            return (fReportEdid && fEdidLen >= 128) ? kIOReturnSuccess : kIOReturnUnsupported;
        if (idx != 0 || !value) return kIOReturnBadArgument;
        switch (attr) {
        case kConnectionEnable: case kConnectionCheckEnable: *value = 1; return kIOReturnSuccess;
        case kConnectionFlags: *value = external() ? 0 : kIOConnectionBuiltIn; return kIOReturnSuccess;
        case kConnectionColorModesSupported: case kConnectionColorMode: *value = 0x00000001; return kIOReturnSuccess;
        case kConnectionColorDepthsSupported: case kConnectionControllerColorDepth: case kConnectionControllerDepthsSupported:
            *value = 0x00000002; return kIOReturnSuccess;
        default: return IOFramebuffer::getAttributeForConnection(idx, attr, value);
        }
    }
    IOReturn connectFlags(IOIndex, IODisplayModeID, IOOptionBits *flags) override {
        if (flags) *flags = kDisplayModeValidFlag | kDisplayModeSafeFlag | kDisplayModeDefaultFlag;
        return kIOReturnSuccess;
    }
    // The accelerator's display pipe asks for the scan-out: its CPU mapping (frames are copied in) and its physical
    // address in the GPU's VRAM aperture. With no address the pipe got no framebuffer resource, and IOAcceleratorFamily
    // marks a display pipe active only once one exists (init_framebuffer_resource sets +0x298): every WindowServer
    // transaction ended kIOReturnNotReady and no frame reached the panel (2026-10-20).
    // The scan-out through the carve-out, once PhxBringup has published where the carve-out sits (phx-fb-phys) and only
    // if that view holds the pixels the BAR shows. NULL (copy through the BAR) until then.
    IOMemoryMap *aliasMap() {
        if (fAliasMap || fAliasTries >= 3) return fAliasMap;
        if (!OSCompareAndSwap(0, 1, &fAliasBusy)) return nullptr;
        if (!fAliasMap && fAliasTries < 3) {
            fAliasTries++;
            uint64_t fbPhys = 0, barOff = ~0ull;
            IOService *bringup = nullptr;
            if (OSIterator *it = fPCI->getChildIterator(gIOServicePlane)) {
                while (OSObject *o = it->getNextObject()) {
                    IORegistryEntry *e = OSDynamicCast(IORegistryEntry, o);
                    OSNumber *n = e ? OSDynamicCast(OSNumber, e->getProperty("phx-fb-phys")) : nullptr;
                    if (n) { fbPhys = n->unsigned64BitValue(); bringup = OSDynamicCast(IOService, e); break; }
                }
                it->release();
            }
            for (uint32_t i = 0; i < fPCI->getDeviceMemoryCount(); i++) {
                IODeviceMemory *dm = fPCI->getDeviceMemoryWithIndex(i);
                if (dm && fBase >= dm->getPhysicalAddress() && fBase - dm->getPhysicalAddress() < dm->getLength()) {
                    barOff = fBase - dm->getPhysicalAddress();
                    break;
                }
            }
            const uint64_t phys = fbPhys + barOff, bytes = (uint64_t)fRowBytes * fHeight;
            IOMemoryMap *m = nullptr;
            if (fbPhys && barOff != ~0ull)
                if (IODeviceMemory *dm = IODeviceMemory::withRange(phys, bytes)) { m = dm->map(kIOMapWriteCombineCache); dm->release(); }
            if (m) {
                const volatile uint32_t *a = (const volatile uint32_t *)m->getVirtualAddress();
                const volatile uint32_t *b = (const volatile uint32_t *)fSurfMap->getVirtualAddress();
                const uint64_t words = bytes / 4, step = words / 4096 ? words / 4096 : 1;
                unsigned same = 0, nz = 0, n = 0;
                for (uint64_t w = 0; w < words; w += step, n++) { const uint32_t x = a[w], y = b[w]; same += x == y; nz += y != 0; }
                PFBLOG("alias: scan-out at BAR offset 0x%llx = system RAM 0x%llx: %u of %u samples match the BAR (%u non-zero)",
                       barOff, phys, same, n, nz);
                if (same == n && nz) {
                    fAliasMap = m; fAliasPhys = phys; fAliasBarOff = barOff;
                    if (bringup && !fBringup) { bringup->retain(); fBringup = bringup; }
                    measureViews();
                } else m->release();
            } else {
                PFBLOG("alias: carve-out 0x%llx, scan-out BAR offset 0x%llx: no system-RAM view, copying through the BAR", fbPhys, barOff);
            }
        }
        fAliasBusy = 0;
        return fAliasMap;
    }
    void writeBench();
    // build 49: the display pipe's frame, copied into the scan-out by the GPU (PhxBringup::kernelGpuCopy). Only once the
    // carve-out alias matched the BAR, so the carve-out offset handed on is the one the panel scans.
    IOReturn gpuCopy(PhxKCopyReq *r) {
        if (!r || r->version != PHX_KCOPY_VERSION) return kIOReturnBadArgument;
        r->status = PHX_KCOPY_ST_OFF;
        if (!aliasMap() || !fBringup || !fRowBytes) return kIOReturnNotReady;
        if (r->rows > fHeight || r->rowBytes > fRowBytes) { r->status = PHX_KCOPY_ST_BADARG; return kIOReturnBadArgument; }
        r->dstOff = fAliasBarOff; r->dstPitch = fRowBytes;
        const OSSymbol *s = OSSymbol::withCStringNoCopy(PHX_KCOPY_FN_GPU);
        const IOReturn kr = s ? fBringup->callPlatformFunction(s, false, r, nullptr, nullptr, nullptr) : kIOReturnNoMemory;
        if (s) s->release();
        return kr;
    }
    // Once, right after the system-RAM view matched the BAR: time storing the same 1 MB (the top of the frame, read
    // through the system-RAM view, so the panel does not change) through each view, a few rounds each, best of each.
    // Thread context (the scan-out request), ~10-100 ms once. The result picks the view for debug.phxfb_alias=1.
    void measureViews() {
        const size_t bytes = 1u << 20;
        if (!fAliasMap || !fSurfMap || (uint64_t)fRowBytes * fHeight < bytes) return;
        void *buf = IOMallocAligned(bytes, 64);
        if (!buf) return;
        memcpy(buf, (const void *)fAliasMap->getVirtualAddress(), bytes);
        void *dst[2] = {(void *)fSurfMap->getVirtualAddress(), (void *)fAliasMap->getVirtualAddress()};
        uint64_t best[2] = {~0ull, ~0ull};
        for (unsigned round = 0; round < 3; round++)
            for (unsigned v = 0; v < 2; v++) {
                const uint64_t t = mach_absolute_time();
                phxStoreNt(dst[v], buf, bytes);
                uint64_t ns; absolutetime_to_nanoseconds(mach_absolute_time() - t, &ns);
                if (ns < best[v]) best[v] = ns;
            }
        IOFreeAligned(buf, bytes);
        gAliasStoreUs[0] = (SInt64)(best[0] / 1000); gAliasStoreUs[1] = (SInt64)(best[1] / 1000);
        gAliasFaster = best[1] <= best[0] ? 1 : 0;
        PFBLOG("alias: storing 1 MB took %lld us through the BAR, %lld us through system RAM: frames go through %s",
               gAliasStoreUs[0], gAliasStoreUs[1], gAliasFaster ? "system RAM" : "the BAR");
    }
    IOReturn callPlatformFunction(const OSSymbol *fn, bool wait, void *p1, void *p2, void *p3, void *p4) override {
        if (fn && fn->isEqualTo(NVRM_VRAM_FN_SCANOUT)) {
            NVRMVramRequest *r = (NVRMVramRequest *)p1;
            if (!r || r->version != NVRM_VRAM_ABI_VERSION) return kIOReturnBadArgument;
            if (!fSurfMap) return kIOReturnNotReady;
            IOMemoryMap *alias = gAlias ? aliasMap() : nullptr;
            if (alias && gAlias == 1 && gAliasFaster == 0) alias = nullptr;   // measured: the BAR stores faster
            r->kva = (void *)(alias ? alias : fSurfMap)->getVirtualAddress();
            r->phys = fBase; r->actualSize = round_page_64((uint64_t)fRowBytes * fHeight);
            r->width = fWidth; r->height = fHeight; r->pitch = fRowBytes;
            return kIOReturnSuccess;
        }
        if (fn && fn->isEqualTo(PHX_KCOPY_FN_FB)) return gpuCopy((PhxKCopyReq *)p1);
        if (fn && fn->isEqualTo(NVRM_VRAM_FN_ALLOC)) return vramAlloc((NVRMVramRequest *)p1);
        if (fn && fn->isEqualTo(NVRM_VRAM_FN_FREE)) return vramFree((NVRMVramRequest *)p1);
        if (fn && (fn->isEqualTo(NVRM_GPUVA_FN_HANDLES) || fn->isEqualTo(NVRM_GPUVA_FN_ALLOC) || fn->isEqualTo(NVRM_GPUVA_FN_MAP) ||
                   fn->isEqualTo(NVRM_GPUVA_FN_FREE)))
            return rmCall(fn, p1);
        return IOFramebuffer::callPlatformFunction(fn, wait, p1, p2, p3, p4);
    }
};

OSDefineMetaClassAndStructors(PhxAMDFB, IOFramebuffer)

static PhxAMDFB *gWbFb;   // the started framebuffer, for debug.phxfb_wbench

static inline uint64_t phxRdmsr(uint32_t msr) {
    uint32_t lo, hi;
    __asm__ __volatile__("rdmsr" : "=a"(lo), "=d"(hi) : "c"(msr));
    return (uint64_t)hi << 32 | lo;
}

static uint64_t phxUsSince(uint64_t t0) { uint64_t ns; absolutetime_to_nanoseconds(mach_absolute_time() - t0, &ns); return ns / 1000; }

// Store n bytes from src to dst with movnti (8 bytes at a time) and fence: the copy loop's store side.
static void phxStoreNt(void *dst, const void *src, size_t n) {
    uint64_t *d = (uint64_t *)dst;
    const uint64_t *s = (const uint64_t *)src;
    for (size_t i = 0; i < n / 8; i++) __asm__ __volatile__("movnti %1, %0" : "=m"(d[i]) : "r"(s[i]));
    __asm__ __volatile__("sfence" ::: "memory");
}

void PhxAMDFB::writeBench() {
    // The memory-type MSRs: architectural on AMD64 (APM vol. 2, 7.7 MTRRs and 7.8 PAT; SYSCFG / TOP_MEM / TOM2 in 7.9)
    const uint64_t pat = phxRdmsr(0x277), cap = phxRdmsr(0xFE), def = phxRdmsr(0x2FF), syscfg = phxRdmsr(0xC0010010);
    const uint64_t top = phxRdmsr(0xC001001A), tom2 = phxRdmsr(0xC001001D);
    PFBLOG("wbench: PAT 0x%016llx MTRRcap 0x%llx MTRRdefType 0x%llx SYSCFG 0x%llx TOP_MEM 0x%llx TOM2 0x%llx", pat, cap, def,
           syscfg, top, tom2);
    const uint64_t phys = fAliasPhys;
    const unsigned vcnt = (unsigned)(cap & 0xFF) > 16 ? 16 : (unsigned)(cap & 0xFF);
    for (unsigned i = 0; i < vcnt; i++) {
        const uint64_t b = phxRdmsr(0x200 + 2 * i), m = phxRdmsr(0x201 + 2 * i);
        if (!(m & 0x800)) continue;   // MTRRphysMask valid bit
        const uint64_t mask = m & 0x000FFFFFFFFFF000ull, base = b & 0x000FFFFFFFFFF000ull;
        const bool covers = phys && ((phys & mask) == (base & mask));
        PFBLOG("wbench: MTRR%u base 0x%llx type %llu mask 0x%llx%s", i, base, b & 0xFF, mask, covers ? "  <- covers the scan-out" : "");
    }
    const size_t bytes = (size_t)fRowBytes * fHeight & ~(size_t)63;
    void *buf = bytes ? IOMallocAligned(bytes, 64) : nullptr;
    if (!buf || !fSurfMap) { PFBLOG("wbench: no %s", buf ? "BAR mapping" : "buffer"); if (buf) IOFreeAligned(buf, bytes); return; }
    uint64_t t = mach_absolute_time();
    const volatile uint64_t *bar = (const volatile uint64_t *)fSurfMap->getVirtualAddress();
    uint64_t *b64 = (uint64_t *)buf;
    for (size_t i = 0; i < bytes / 8; i++) b64[i] = bar[i];
    gWbReadUs = (SInt64)phxUsSince(t);
    IOMemoryMap *alias = fAliasMap;
    if (alias) { t = mach_absolute_time(); phxStoreNt((void *)alias->getVirtualAddress(), buf, bytes); gWbAliasUs = (SInt64)phxUsSince(t); }
    t = mach_absolute_time(); phxStoreNt((void *)fSurfMap->getVirtualAddress(), buf, bytes); gWbBarUs = (SInt64)phxUsSince(t);
    gWbWbUs = -1;
    if (phys)
        if (IODeviceMemory *dm = IODeviceMemory::withRange(phys, bytes)) {
            if (IOMemoryMap *m = dm->map(kIOMapCopybackCache)) {
                t = mach_absolute_time(); phxStoreNt((void *)m->getVirtualAddress(), buf, bytes); gWbWbUs = (SInt64)phxUsSince(t);
                m->release();
            }
            dm->release();
        }
    IOFreeAligned(buf, bytes);
    gIopFull = 1;   // a frame copied while the bench ran may have been overwritten with the older pixels
    PFBLOG("wbench: %llu bytes: read via BAR %lld us; store via system-RAM view %lld us, via BAR %lld us, via write-back view %lld us",
           (unsigned long long)bytes, gWbReadUs, alias ? gWbAliasUs : -1ll, gWbBarUs, gWbWbUs);
}

static int phxfbWbenchSysctl SYSCTL_HANDLER_ARGS {
    int v = 0;
    const int err = sysctl_handle_int(oidp, &v, 0, req);
    if (err || !req->newptr) return err;
    if (v != 1) return EINVAL;
    PhxAMDFB *fb = gWbFb;
    if (!fb) return ENXIO;
    fb->writeBench();
    return 0;
}

// One boot per arming: `nvram phxfb-boot=1` lets the next start take the panel, and start removes the variable and
// commits NVRAM at once, so a boot that panics after this point comes back on the firmware framebuffer without hands.
static bool takeBootArming()
{
    IORegistryEntry *opts = IORegistryEntry::fromPath("/options", gIODTPlane);
    if (!opts) return false;
    OSObject *o = opts->copyProperty("phxfb-boot");
    const bool armed = o != nullptr;
    bool stuck = false;
    OSSafeReleaseNULL(o);
    if (armed) {
        opts->removeProperty("phxfb-boot");
        // the forced commit: the throttled one (IONVRAM-SYNCNOW) left the variable in flash once, and the boot after a
        // panic took the panel again (2026-10-20)
        if (OSString *why = OSString::withCString("phxfb")) { opts->setProperty("IONVRAM-FORCESYNCNOW-PROPERTY", why); why->release(); }
        o = opts->copyProperty("phxfb-boot");
        stuck = o != nullptr;
        PFBLOG("NVRAM phxfb-boot taken (%s)", stuck ? "STILL SET: removal refused, not taking the panel" : "removed and committed");
        OSSafeReleaseNULL(o);
    }
    opts->release();
    return armed && !stuck;
}

bool PhxAMDFB::start(IOService *provider)
{
    char arg[8];
    if (PE_parse_boot_argn("-phxfboff", arg, sizeof arg)) { PFBLOG("-phxfboff: leaving the firmware framebuffer"); return false; }
    if (PE_parse_boot_argn("-phxoff", arg, sizeof arg)) { PFBLOG("-phxoff: leaving the firmware framebuffer"); return false; }
    if (!takeBootArming()) { PFBLOG("NVRAM phxfb-boot not set: leaving the firmware framebuffer this boot"); return false; }
    fPCI = OSDynamicCast(IOPCIDevice, provider);
    if (!fPCI) return false;
    if (PE_parse_boot_argn("-phxfbint", arg, sizeof arg)) fReportExternal = fReportEdid = false;
    if (OSIterator *it = fPCI->getChildIterator(gIOServicePlane)) {
        while (OSObject *o = it->getNextObject())
            if (o != this && OSDynamicCast(IOFramebuffer, o)) fBeside = true;
        it->release();
    }
    PE_Video v;
    bzero(&v, sizeof(v));
    IOPlatformExpert *pe = getPlatform();
    if (!pe || pe->getConsoleInfo(&v) != kIOReturnSuccess || !v.v_baseAddr || v.v_depth != 32 || !v.v_width || !v.v_height ||
        v.v_rowBytes < v.v_width * 4 || v.v_width > 16384 || v.v_height > 16384) {
        PFBLOG("no usable boot console (base 0x%lx %lux%lu depth %lu row %lu): leaving the firmware framebuffer",
               v.v_baseAddr, v.v_width, v.v_height, v.v_depth, v.v_rowBytes);
        return false;
    }
    fWidth = (uint32_t)v.v_width; fHeight = (uint32_t)v.v_height; fRowBytes = (uint32_t)v.v_rowBytes;
    // once the video console is up, the platform expert hands out the console's kernel mapping, not the physical
    // address. The GOP surface sits in one of the GPU's BARs (VRAM aperture): find the BAR whose start holds the same
    // pixels as the console mapping. (A descriptor over the mapping would need prepare(): getPhysicalSegment on an
    // unwired one panicked, 2026-10-20.)
    uint64_t base = v.v_baseAddr;
    if (base >= 0xFFFF800000000000ull) {
        const volatile uint32_t *con = (const volatile uint32_t *)(uintptr_t)base;
        const uint32_t probeWords = 64u * 1024u / 4u;
        uint64_t found = 0;
        for (uint32_t i = 0; i < fPCI->getDeviceMemoryCount() && !found; i++) {
            IODeviceMemory *dm = fPCI->getDeviceMemoryWithIndex(i);
            if (!dm || dm->getLength() < (IOByteCount)fRowBytes * fHeight) continue;
            IODeviceMemory *sub = IODeviceMemory::withSubRange(dm, 0, 64u * 1024u);
            IOMemoryMap *m = sub ? sub->map(kIOMapInhibitCache) : nullptr;
            OSSafeReleaseNULL(sub);
            if (!m) continue;
            const volatile uint32_t *bar = (const volatile uint32_t *)m->getVirtualAddress();
            uint32_t same = 0, nz = 0;
            for (uint32_t w = 0; w < probeWords; w++) { const uint32_t a = con[w], b = bar[w]; same += a == b; nz += a != 0; }
            PFBLOG("BAR index %u at 0x%llx: %u of %u words match the console (%u non-zero)", i,
                   (unsigned long long)dm->getPhysicalAddress(), same, probeWords, nz);
            if (same == probeWords && nz) found = dm->getPhysicalAddress();
            m->release();
        }
        if (!found) { PFBLOG("the console surface is in none of the GPU's BARs: leaving the firmware framebuffer"); return false; }
        base = found;
    }
    // early in boot the platform expert hands out the physical address with a flag in its low bits (0x820000001): taken
    // as is, every row WindowServer drew landed one byte off and the panel showed swapped colours (2026-10-20)
    base &= ~(uint64_t)PAGE_MASK;
    fBase = (IOPhysicalAddress)base;
    PFBLOG("console: %ux%u row %u depth %lu at physical 0x%llx", fWidth, fHeight, fRowBytes, v.v_depth, (unsigned long long)fBase);
    if (IODeviceMemory *sm = IODeviceMemory::withRange(fBase, (IOPhysicalLength)fRowBytes * fHeight)) {
        fSurfMap = sm->map(kIOMapWriteCombineCache); sm->release();
    }
    if (!fSurfMap) { PFBLOG("the console surface at 0x%llx would not map write-combined", (unsigned long long)fBase); return false; }
    // IOFramebuffer::start makes the framebuffer's controller only from a dependent ID that is already set
    // (IOFBController::copyController(kDepIDCreate)); without one the controller stays NULL and the first power-change
    // callout dereferences it (IOFramebuffer::powerStateWillChangeTo, panic 2026-10-20)
    setProperty("IOFBDependentID", 0x50485846ull << 32 | 1, 64);   // 'PHXF'
    setProperty("IOFBDependentIndex", 0ull, 32);
    if (!IOFramebuffer::start(provider)) { OSSafeReleaseNULL(fSurfMap); return false; }
    fVa = IORangeAllocator::withRange(kVaSize - 1, PAGE_SIZE, 0, IORangeAllocator::kLocking);
    poolInit();
    setProperty("PhxFBWidth", fWidth, 32); setProperty("PhxFBHeight", fHeight, 32);   // the AGDC's panel timing reads these
    measureRefresh();   // also finds the pipe (phxdcn::pipe): built-in panel or external display
    setProperty("built-in", external() ? kOSBooleanFalse : kOSBooleanTrue);
    if (fPipe.dig >= 0) {
        setProperty("PhxFBOtg", (uint32_t)fPipe.otg, 32); setProperty("PhxFBDig", (uint32_t)fPipe.dig, 32);
        setProperty("PhxFBDigMode", fPipe.digMode, 32);
    }
    setProperty("PhxFBRefreshMilliHz", fRefreshMilliHz, 32);
    if (fHTotal) { setProperty("PhxFBHTotal", fHTotal, 32); setProperty("PhxFBVTotal", fVTotal, 32); }   // the AGDC's panel timing
    nanoseconds_to_absolutetime(fFrameNs, &gPhxFrameAbs);
    fVblTimer = thread_call_allocate(vblFire, this);
    if (fVblTimer) { uint64_t d; clock_interval_to_deadline((uint32_t)(fFrameNs / 1000), kMicrosecondScale, &d); fVblNext = d; thread_call_enter_delayed(fVblTimer, d); }
    static IOPMPowerState states[2] = {
        { 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
        { 1, kIOPMDeviceUsable, kIOPMPowerOn, kIOPMPowerOn, 0, 0, 0, 0, 0, 0, 0, 0 },
    };
    registerPowerDriver(this, states, 2);
    phxHoldInit(this, kBootHoldSec);
    phxAgdcInstall();
    if (!gAliasSysctl) { for (auto *o : kFbOids) sysctl_register_oid(o); gAliasSysctl = true; }
    gWbFb = this;
    PFBLOG("panel published: %ux%u row %u at 0x%llx (vbl timer %s)", fWidth, fHeight, fRowBytes,
           (unsigned long long)fBase, fVblTimer ? "running" : "MISSING");
    return true;
}

void PhxAMDFB::stop(IOService *provider)
{
    fStopping = true;
    phxAgdcRemove();
    if (fVblTimer) { thread_call_cancel(fVblTimer); while (!thread_call_free(fVblTimer)) { thread_call_cancel(fVblTimer); IOSleep(5); } fVblTimer = nullptr; }
    if (gAliasSysctl) { for (auto *o : kFbOids) sysctl_unregister_oid(o); gAliasSysctl = false; }
    gWbFb = nullptr;
    gPhxFrameAbs = 0;
    OSSafeReleaseNULL(fAliasMap);
    OSSafeReleaseNULL(fBringup);
    OSSafeReleaseNULL(fSurfMap);
    OSSafeReleaseNULL(fVa);
    poolFree();
    IOFramebuffer::stop(provider);
}
