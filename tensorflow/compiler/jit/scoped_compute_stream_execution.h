/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef TENSORFLOW_COMPILER_JIT_SCOPED_COMPUTE_STREAM_EXECUTION_H_
#define TENSORFLOW_COMPILER_JIT_SCOPED_COMPUTE_STREAM_EXECUTION_H_

#include <optional>
#include <type_traits>
#include <utility>

#include "absl/functional/function_ref.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"

namespace tensorflow {

// Registers `stream` as a GPU compute stream, which gives it a process-wide
// lock (see RunWithComputeStreamLock). Registering a registered stream or
// nullptr is a no-op.
void RegisterComputeStream(const stream_executor::Stream* stream);

// Must be called before a registered stream is destroyed. It is safe to call
// while the lock of the stream is held. Unregistering a stream that is not
// registered is a no-op.
void UnregisterComputeStream(const stream_executor::Stream* stream);

namespace internal {
void RunWithComputeStreamLock(const stream_executor::Stream* stream,
                              bool should_lock, absl::FunctionRef<void()> fn);
void RunWithAllComputeStreamLocks(
    const stream_executor::StreamExecutor* executor,
    absl::FunctionRef<void()> fn);
}  // namespace internal

// Runs `fn` and returns its result, if any. `fn` runs while holding the lock of
// `stream` if `should_lock` and `stream` is a registered compute stream. The
// lock serializes host-side enqueueing on the stream. Hold it while
// synchronizing the device of the stream to keep the synchronize from
// overlapping a launch on the stream.
//
// The lock is not reentrant. Do not hold it for modules with cross-device
// collectives or host transfers that may block on work targeting the same
// stream, and do not acquire resource variable locks while holding it.
template <typename Fn>
auto RunWithComputeStreamLock(const stream_executor::Stream* stream,
                              bool should_lock, Fn&& fn) {
  if constexpr (std::is_void_v<std::invoke_result_t<Fn&>>) {
    internal::RunWithComputeStreamLock(stream, should_lock, fn);
  } else {
    std::optional<std::invoke_result_t<Fn&>> result;
    internal::RunWithComputeStreamLock(stream, should_lock,
                                       [&] { result.emplace(fn()); });
    return std::move(*result);
  }
}

// Runs `fn` and returns its result, if any. `fn` runs while holding the locks
// of all registered compute streams of `executor`. Hold them while
// synchronizing the device of `executor` to keep the synchronize from
// overlapping a launch on any of its compute streams. A stream that is
// registered after the locks are taken is not locked.
//
// The restrictions of RunWithComputeStreamLock apply to every lock taken.
template <typename Fn>
auto RunWithAllComputeStreamLocks(
    const stream_executor::StreamExecutor* executor, Fn&& fn) {
  if constexpr (std::is_void_v<std::invoke_result_t<Fn&>>) {
    internal::RunWithAllComputeStreamLocks(executor, fn);
  } else {
    std::optional<std::invoke_result_t<Fn&>> result;
    internal::RunWithAllComputeStreamLocks(executor,
                                           [&] { result.emplace(fn()); });
    return std::move(*result);
  }
}

}  // namespace tensorflow

#endif  // TENSORFLOW_COMPILER_JIT_SCOPED_COMPUTE_STREAM_EXECUTION_H_
