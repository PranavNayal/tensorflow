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

#include "tensorflow/compiler/jit/scoped_compute_stream_execution.h"

#include <algorithm>
#include <memory>
#include <vector>

#include "absl/base/no_destructor.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/functional/function_ref.h"
#include "absl/synchronization/mutex.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"

namespace tensorflow {
namespace {

struct Registry {
  absl::Mutex mu;
  // A mutex is shared with the scopes that lock it, so that it outlives its
  // entry if the stream is unregistered while it is locked.
  absl::flat_hash_map<const stream_executor::Stream*,
                      std::shared_ptr<absl::Mutex>>
      mutexes ABSL_GUARDED_BY(mu);
};

Registry& GetRegistry() {
  static absl::NoDestructor<Registry> registry;
  return *registry;
}

std::shared_ptr<absl::Mutex> FindMutex(const stream_executor::Stream* stream) {
  Registry& registry = GetRegistry();
  absl::MutexLock lock(registry.mu);
  auto it = registry.mutexes.find(stream);
  return it == registry.mutexes.end() ? nullptr : it->second;
}

// Holds the lock of a compute stream for its lifetime.
class ScopedComputeStreamExecution {
 public:
  // Locks only if `enabled` and `stream` is a registered compute stream.
  ScopedComputeStreamExecution(const stream_executor::Stream* stream,
                               bool enabled)
      : mu_(enabled ? FindMutex(stream) : nullptr), lock_(mu_.get()) {}

 private:
  std::shared_ptr<absl::Mutex> mu_;
  absl::MutexLockMaybe lock_;
};

}  // namespace

void RegisterComputeStream(const stream_executor::Stream* stream) {
  if (stream == nullptr) {
    return;
  }
  Registry& registry = GetRegistry();
  absl::MutexLock lock(registry.mu);
  std::shared_ptr<absl::Mutex>& mu = registry.mutexes[stream];
  if (mu == nullptr) {
    mu = std::make_shared<absl::Mutex>();
  }
}

void UnregisterComputeStream(const stream_executor::Stream* stream) {
  Registry& registry = GetRegistry();
  absl::MutexLock lock(registry.mu);
  registry.mutexes.erase(stream);
}

namespace internal {

void RunWithComputeStreamLock(const stream_executor::Stream* stream,
                              bool should_lock, absl::FunctionRef<void()> fn) {
  ScopedComputeStreamExecution scope(stream, should_lock);
  fn();
}

void RunWithAllComputeStreamLocks(
    const stream_executor::StreamExecutor* executor,
    absl::FunctionRef<void()> fn) {
  std::vector<std::shared_ptr<absl::Mutex>> mutexes;
  {
    Registry& registry = GetRegistry();
    absl::MutexLock lock(registry.mu);
    for (const auto& [stream, mu] : registry.mutexes) {
      if (stream->parent() == executor) {
        mutexes.push_back(mu);
      }
    }
  }
  // Lock in a fixed order, so that two callers cannot deadlock each other.
  std::sort(mutexes.begin(), mutexes.end());
  std::vector<std::unique_ptr<absl::MutexLock>> locks;
  locks.reserve(mutexes.size());
  for (const std::shared_ptr<absl::Mutex>& mu : mutexes) {
    locks.push_back(std::make_unique<absl::MutexLock>(*mu));
  }
  fn();
}

}  // namespace internal

}  // namespace tensorflow
