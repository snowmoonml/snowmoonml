// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

struct sm_metal {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> commands;
    id<MTLLibrary> library;
    NSMutableDictionary *pipelines;
    NSUInteger encoded;
    NSUInteger submissions;
    int failed;
    char error[1024];
};

static pthread_once_t load_once = PTHREAD_ONCE_INIT;
static id<MTLDevice> (*create_device)(void);
static const char *load_error;
static const NSUInteger commands_per_batch = 64;

static void load_frameworks(void) {
    const char *paths[] = {
        "/System/Library/Frameworks/Foundation.framework/Foundation",
        "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics",
        "/System/Library/Frameworks/Metal.framework/Metal",
        "/System/Library/Frameworks/MetalPerformanceShaders.framework/MetalPerformanceShaders",
    };
    for (size_t i = 0; i < sizeof(paths) / sizeof(paths[0]); ++i) {
        void *framework = dlopen(paths[i], RTLD_NOW | RTLD_LOCAL);
        if (!framework) {
            load_error = paths[i];
            return;
        }
        if (i == 2) create_device = dlsym(framework, "MTLCreateSystemDefaultDevice");
    }
}

static int fail(struct sm_metal *context, const char *message, NSError *error) {
    const char *details = error ? error.localizedDescription.UTF8String : NULL;
    snprintf(context->error, sizeof(context->error), "%s%s%s", message, details ? ": " : "",
        details ? details : "");
    return 0;
}

const char *sm_metal_error(struct sm_metal *context) {
    return context->error;
}

static int synchronize(struct sm_metal *context) {
    if (context->failed) return 0;
    id<MTLCommandBuffer> commands = context->commands;
    if (!commands) return 1;
    [commands commit];
    context->submissions++;
    [commands waitUntilCompleted];
    int ok = commands.status == MTLCommandBufferStatusCompleted;
    if (!ok) {
        context->failed = 1;
        fail(context, "Metal command buffer failed", commands.error);
    }
    [commands release];
    context->commands = nil;
    context->encoded = 0;
    return ok;
}

int sm_metal_synchronize(struct sm_metal *context) {
    @autoreleasepool { return synchronize(context); }
}

void sm_metal_close(struct sm_metal *context) {
    @autoreleasepool {
        // The runtime only commits in synchronize(), which waits for completion.
        // Any remaining batch is unsubmitted and can be discarded at shutdown.
        [context->commands release];
        [context->pipelines release];
        [context->library release];
        [context->queue release];
        [context->device release];
        free(context);
    }
}

struct sm_metal *sm_metal_open(char *error, size_t capacity) {
    pthread_once(&load_once, load_frameworks);
    if (load_error || !create_device) {
        snprintf(error, capacity, "could not load Metal frameworks%s%s",
            load_error ? ": " : "", load_error ? load_error : "");
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> device = create_device();
        if (!device || !device.hasUnifiedMemory) {
            snprintf(error, capacity, "%s", "Metal needs a visible GPU with unified memory");
            [device release];
            return NULL;
        }
        struct sm_metal *context = calloc(1, sizeof(*context));
        if (!context) {
            snprintf(error, capacity, "%s", "could not allocate the Metal runtime");
            [device release];
            return NULL;
        }
        context->device = device;
        context->queue = [device newCommandQueue];
        context->pipelines = [[objc_getClass("NSMutableDictionary") alloc] init];
        if (context->queue && context->pipelines) return context;
        snprintf(error, capacity, "%s", "could not create the Metal command queue");
        sm_metal_close(context);
        return NULL;
    }
}

size_t sm_metal_max_buffer(struct sm_metal *context) {
    return context->device.maxBufferLength;
}

size_t sm_metal_allocated(struct sm_metal *context) {
    return context->device.currentAllocatedSize;
}

size_t sm_metal_recommended_limit(struct sm_metal *context) {
    return context->device.recommendedMaxWorkingSetSize;
}

size_t sm_metal_submissions(struct sm_metal *context) {
    return context->submissions;
}

void *sm_metal_allocate(struct sm_metal *context, size_t length, void **contents) {
    if (context->failed) return NULL;
    @autoreleasepool {
        id<MTLBuffer> buffer = [context->device newBufferWithLength:length options:MTLResourceStorageModeShared];
        if (!buffer) {
            fail(context, "could not allocate a Metal buffer", nil);
            return NULL;
        }
        *contents = buffer.contents;
        return buffer;
    }
}

void sm_metal_release(void *handle) {
    [(id<MTLBuffer>)handle release];
}

int sm_metal_compile(struct sm_metal *context, const char *source) {
    if (context->failed) return 0;
    @autoreleasepool {
        NSString *text = [objc_getClass("NSString") stringWithUTF8String:source];
        MTLCompileOptions *options = [[objc_getClass("MTLCompileOptions") alloc] init];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            options.mathMode = MTLMathModeSafe;
            options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else
#endif
        {
            options.fastMathEnabled = NO;
        }
        NSError *error = nil;
        context->library = [context->device newLibraryWithSource:text options:options error:&error];
        [options release];
        return context->library != nil || fail(context, "Metal shader compilation failed", error);
    }
}

static id<MTLCommandBuffer> command_buffer(struct sm_metal *context) {
    if (context->failed) return nil;
    if (!context->commands) context->commands = [[context->queue commandBuffer] retain];
    if (!context->commands) fail(context, "could not create a Metal command buffer", nil);
    return context->commands;
}

static int encoded(struct sm_metal *context) {
    return ++context->encoded < commands_per_batch || synchronize(context);
}

int sm_metal_dispatch(struct sm_metal *context, const char *name, void *const *buffers,
    size_t buffer_count, const void *parameters, size_t parameter_bytes, size_t count, size_t width,
    int whole_groups) {
    if (context->failed) return 0;
    @autoreleasepool {
        NSString *key = [objc_getClass("NSString") stringWithUTF8String:name];
        id<MTLComputePipelineState> pipeline = [context->pipelines objectForKey:key];
        if (!pipeline) {
            id<MTLFunction> function = [context->library newFunctionWithName:key];
            if (!function) return fail(context, "Metal shader entry point is missing", nil);
            NSError *error = nil;
            pipeline = [context->device newComputePipelineStateWithFunction:function error:&error];
            [function release];
            if (!pipeline) return fail(context, "Metal pipeline creation failed", error);
            [context->pipelines setObject:pipeline forKey:key];
            [pipeline release];
        }
        if (width > pipeline.maxTotalThreadsPerThreadgroup)
            return fail(context, "Metal threadgroup exceeds the pipeline limit", nil);
        id<MTLCommandBuffer> commands = command_buffer(context);
        if (!commands) return 0;
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        if (!encoder) return fail(context, "could not create a Metal compute encoder", nil);
        [encoder setComputePipelineState:pipeline];
        for (size_t index = 0; index < buffer_count; ++index)
            [encoder setBuffer:(id<MTLBuffer>)buffers[index] offset:0 atIndex:index];
        [encoder setBytes:parameters length:parameter_bytes atIndex:buffer_count];
        MTLSize group = MTLSizeMake(width, 1, 1);
        MTLSize grid = MTLSizeMake(count, 1, 1);
        if (whole_groups) [encoder dispatchThreadgroups:grid threadsPerThreadgroup:group];
        else [encoder dispatchThreads:grid threadsPerThreadgroup:group];
        [encoder endEncoding];
        return encoded(context);
    }
}

int sm_metal_fill_zero(struct sm_metal *context, void *buffer, size_t length) {
    @autoreleasepool {
        id<MTLCommandBuffer> commands = command_buffer(context);
        if (!commands) return 0;
        id<MTLBlitCommandEncoder> encoder = [commands blitCommandEncoder];
        if (!encoder) return fail(context, "could not create a Metal blit encoder", nil);
        NSRange range = { 0, length };
        [encoder fillBuffer:(id<MTLBuffer>)buffer range:range value:0];
        [encoder endEncoding];
        return encoded(context);
    }
}

static MPSMatrix *matrix(void *buffer, size_t offset, size_t rows, size_t columns, size_t stride) {
    Class descriptor = objc_getClass("MPSMatrixDescriptor");
    MPSMatrixDescriptor *layout = [descriptor matrixDescriptorWithRows:rows columns:columns
        rowBytes:stride * sizeof(float) dataType:MPSDataTypeFloat32];
    return [[objc_getClass("MPSMatrix") alloc] initWithBuffer:(id<MTLBuffer>)buffer offset:offset descriptor:layout];
}

int sm_metal_matmul(struct sm_metal *context, void *left, void *right, void *output,
    size_t lhs_offset, size_t rhs_offset, size_t rows, size_t columns, size_t inner,
    size_t lhs_stride, size_t rhs_stride, int transpose_left, int transpose_right) {
    @autoreleasepool {
        id<MTLCommandBuffer> commands = command_buffer(context);
        if (!commands) return 0;
        MPSMatrix *a = nil, *b = nil, *c = nil;
        MPSMatrixMultiplication *multiply = nil;
        @try {
            a = matrix(left, lhs_offset, transpose_left ? inner : rows,
                transpose_left ? rows : inner, lhs_stride);
            b = matrix(right, rhs_offset, transpose_right ? columns : inner,
                transpose_right ? inner : columns, rhs_stride);
            c = matrix(output, 0, rows, columns, columns);
            multiply = [[objc_getClass("MPSMatrixMultiplication") alloc] initWithDevice:context->device
                transposeLeft:transpose_left transposeRight:transpose_right resultRows:rows resultColumns:columns
                interiorColumns:inner alpha:1 beta:0];
            if (!a || !b || !c || !multiply)
                return fail(context, "could not create MPS matrix descriptors", nil);
            [multiply encodeToCommandBuffer:commands leftMatrix:a rightMatrix:b resultMatrix:c];
        } @catch (id exception) {
            return fail(context, [[exception reason] UTF8String], nil);
        } @finally {
            [a release];
            [b release];
            [c release];
            [multiply release];
        }
        return encoded(context);
    }
}
