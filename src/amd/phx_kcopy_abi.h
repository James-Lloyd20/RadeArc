// phx_kcopy_abi.h — kernel-to-kernel: a finished frame copied into the scan-out by the GPU instead of the CPU.
//
// The display pipe (PhxAccel, nvrm-accel.cpp performTransaction) copied every frame IOSurface -> scan-out with the CPU:
// ~8.6 ms per 1080p frame at ~100 frames/s, 99 % of WindowServer's CPU while a YouTube video played
// (hack wsprof, Victus 740M, 2026-12-03). With this ABI the pipe asks PhxAMDFB (PHX_KCOPY_FN_FB), which fills in where
// the scan-out sits in the carve-out and forwards to PhxBringup (PHX_KCOPY_FN_GPU); PhxBringup copies with CP DMA_DATA
// on the gfx queue and waits for the fence. Any failure leaves the frame to the CPU copy, as before.
#pragma once
#include <stdint.h>

#define PHX_KCOPY_FN_FB  "phxScanoutGpuCopy"   // PhxAMDFB::callPlatformFunction(p1 = PhxKCopyReq *)
#define PHX_KCOPY_FN_GPU "phxKernelGpuCopy"    // PhxBringup::callPlatformFunction(p1 = PhxKCopyReq *)
#define PHX_KCOPY_VERSION 1u

enum : uint32_t {
    PHX_KCOPY_ST_OK = 0,
    PHX_KCOPY_ST_OFF = 1,       // not attempted (no GPU queue, no scan-out alias, path turned off)
    PHX_KCOPY_ST_BADARG = 2,    // geometry the path does not take: the CPU copies it
    PHX_KCOPY_ST_MAP = 3,       // the GPU page tables could not map the frame
    PHX_KCOPY_ST_SUBMIT = 4,    // the queue refused the submission
    PHX_KCOPY_ST_TIMEOUT = 5,   // the fence did not come back in time: PhxBringup turns the path off for this boot
};

struct PhxKCopyReq {
    uint32_t version;     // PHX_KCOPY_VERSION
    uint32_t status;      // out: PHX_KCOPY_ST_*
    void    *src;         // IOMemoryDescriptor * of the source frame, prepared (wired) by the caller
    uint64_t srcOff;      // byte offset of row 0 in src
    uint32_t srcPitch;    // bytes between source rows
    uint32_t rowBytes;    // bytes copied per row (multiple of 4, <= both pitches)
    uint32_t rows;
    uint32_t dstPitch;    // filled by PhxAMDFB: the scan-out's row pitch
    uint64_t dstOff;      // filled by PhxAMDFB: the scan-out's byte offset in the carve-out
    uint64_t gpuUs;       // out: submission to fence, microseconds
};
