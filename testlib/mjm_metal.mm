// Runs the engine's Metal kernel: owns the device, the compiled kernel and the buffers.
// The buffers are shared memory, so the caller reads and writes worlds through plain pointers.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstring>

namespace {
struct Engine {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  id<MTLComputePipelineState> pipeline;
  id<MTLBuffer> buffers[7];  // mf, mi, wp, st, ws, wi, cfg
  int nworld;
  char error[512];
};

void fail(Engine *e, const char *what, NSError *err) {
  snprintf(e->error, sizeof(e->error), "%s: %s", what, err ? err.localizedDescription.UTF8String : "no detail");
}
}  // namespace

extern "C" {

// sizes are in bytes per world for wp, st, ws, wi and in total for the shared tables mf and mi
void *mjm_metal_create(const char *metallib, const void *mf, long mf_bytes, const void *mi, long mi_bytes, int nworld,
                       long wp_bytes, long st_bytes, long ws_bytes, long wi_bytes) {
  Engine *e = new Engine();
  e->nworld = nworld;
  e->error[0] = 0;
  @autoreleasepool {
    e->device = MTLCreateSystemDefaultDevice();
    if (!e->device) { fail(e, "no Metal device", nil); return e; }
    e->queue = [e->device newCommandQueue];
    NSError *err = nil;
    id<MTLLibrary> library = [e->device newLibraryWithURL:[NSURL fileURLWithPath:@(metallib)] error:&err];
    if (!library) { fail(e, "load the kernel library", err); return e; }
    id<MTLFunction> fn = [library newFunctionWithName:@"mjm_step_kernel"];
    if (!fn) { fail(e, "find mjm_step_kernel", nil); return e; }
    e->pipeline = [e->device newComputePipelineStateWithFunction:fn error:&err];
    if (!e->pipeline) { fail(e, "build the kernel", err); return e; }
    long sizes[7] = {mf_bytes, mi_bytes, wp_bytes * nworld, st_bytes * nworld, ws_bytes * nworld, wi_bytes * nworld, 16};
    for (int i = 0; i < 7; i++) {
      e->buffers[i] = [e->device newBufferWithLength:sizes[i] options:MTLResourceStorageModeShared];
      if (!e->buffers[i]) { fail(e, "allocate a buffer", nil); return e; }
      memset(e->buffers[i].contents, 0, sizes[i]);
    }
    memcpy(e->buffers[0].contents, mf, mf_bytes);
    memcpy(e->buffers[1].contents, mi, mi_bytes);
  }
  return e;
}

const char *mjm_metal_error(void *h) { return ((Engine *)h)->error; }

// 2 = world parameters, 3 = state, 4 = working floats, 5 = working ints
void *mjm_metal_buffer(void *h, int which) { return ((Engine *)h)->buffers[which].contents; }

// Runs `ticks` physics ticks for every world (each cut short after `stage`; 7 = whole ticks), `repeats` times
// in a row, and waits. `export_work` matters to a kernel built with MJM_WORLD_IN_THREAD_MEMORY only: with it
// the kernel copies every world's working memory out to the ws and wi buffers (tests); without it that
// kernel does not touch those two buffers and they may be small.
// Returns the GPU's own time for it in seconds, or a negative number on failure.
double mjm_metal_run(void *h, int ticks, int repeats, int stage, int export_work) {
  Engine *e = (Engine *)h;
  @autoreleasepool {
    unsigned *cfg = (unsigned *)e->buffers[6].contents;
    cfg[0] = (unsigned)e->nworld;
    cfg[1] = (unsigned)ticks;
    cfg[2] = (unsigned)stage;
    cfg[3] = (unsigned)(export_work != 0);
    id<MTLCommandBuffer> cb = [e->queue commandBuffer];
    NSUInteger width = e->pipeline.threadExecutionWidth;
    for (int r = 0; r < repeats; r++) {
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      [enc setComputePipelineState:e->pipeline];
      for (int i = 0; i < 7; i++) [enc setBuffer:e->buffers[i] offset:0 atIndex:i];
      [enc dispatchThreads:MTLSizeMake(e->nworld, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
      [enc endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) { fail(e, "run the kernel", cb.error); return -1; }
    return cb.GPUEndTime - cb.GPUStartTime;
  }
}

void mjm_metal_destroy(void *h) { delete (Engine *)h; }

}
