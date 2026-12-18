#ifndef BLOCKING_QUEUE_H_
#define BLOCKING_QUEUE_H_

#include <condition_variable>
#include <mutex>
#include <queue>

// Queue between two threads. Push() waits while the queue is full, Pop() while it is empty.
template <typename T>
class BlockingQueue {
 public:
  explicit BlockingQueue(size_t max_size) : max_size_(max_size) {}

  void Push(T item) {
    std::unique_lock<std::mutex> lock(mutex_);
    not_full_.wait(lock, [this] { return queue_.size() < max_size_ || closed_; });
    queue_.push(std::move(item));
    lock.unlock();
    not_empty_.notify_one();
  }

  // false: the queue is closed and empty
  bool Pop(T& item) {
    std::unique_lock<std::mutex> lock(mutex_);
    not_empty_.wait(lock, [this] { return !queue_.empty() || closed_; });
    if (queue_.empty()) return false;
    item = std::move(queue_.front());
    queue_.pop();
    lock.unlock();
    not_full_.notify_one();
    return true;
  }

  // no more items will come; the remaining ones can still be taken
  void Close() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      closed_ = true;
    }
    not_empty_.notify_all();
    not_full_.notify_all();
  }

 private:
  const size_t max_size_;
  bool closed_ = false;
  std::queue<T> queue_;
  std::mutex mutex_;
  std::condition_variable not_empty_, not_full_;
};

#endif  // BLOCKING_QUEUE_H_
