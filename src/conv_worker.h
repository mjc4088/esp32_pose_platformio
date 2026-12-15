#pragma once

#include <cstdint>
#ifdef ARDUINO_ARCH_ESP32
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/semphr.h>
#include <esp_timer.h>
#else
#include <chrono>
#include <thread>
#endif

// One worker belongs to one inference. The caller participates and joins
// every tile before its filter/input/output buffers are reused for TF I/O.
class ConvWorker {
 public:
  ConvWorker() {
#if defined(ARDUINO_ARCH_ESP32) && !CONFIG_FREERTOS_UNICORE
    done_ = xSemaphoreCreateBinary();
    if (done_ && xTaskCreatePinnedToCore(entry, "pose-conv", 3072, this, 1,
                                         &task_, 1 - xPortGetCoreID()) != pdPASS)
      task_ = nullptr;
#endif
  }
  ConvWorker(const ConvWorker &) = delete;
  ~ConvWorker() {
#ifdef ARDUINO_ARCH_ESP32
    if (task_) {
      call_ = nullptr;
      xTaskNotifyGive(task_);
      xSemaphoreTake(done_, portMAX_DELAY);
    }
    if (done_) vSemaphoreDelete(done_);
#endif
  }

  unsigned parallelTiles = 0;
  uint64_t mathUs = 0;

  template<class Kernel>
  void compute(int count, int macsPerItem, Kernel kernel) {
    const auto start = nowUs();
    const int mid = count / 2;
    bool parallel = mid && count * macsPerItem >= 8192;
#ifdef ARDUINO_ARCH_ESP32
    parallel = parallel && task_;
#endif
    if (parallel) {
      auto otherHalf = [&]() { kernel(mid, count); };
#ifdef ARDUINO_ARCH_ESP32
      context_ = &otherHalf;
      call_ = [](void *ctx) { (*static_cast<decltype(otherHalf)*>(ctx))(); };
      xTaskNotifyGive(task_);
      kernel(0, mid);
      xSemaphoreTake(done_, portMAX_DELAY);
#else
      std::thread other(otherHalf);
      kernel(0, mid);
      other.join();
#endif
      ++parallelTiles;
    } else kernel(0, count);
    mathUs += nowUs() - start;
  }

 private:
  static uint64_t nowUs() {
#ifdef ARDUINO_ARCH_ESP32
    return esp_timer_get_time();
#else
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
  }
#ifdef ARDUINO_ARCH_ESP32
  TaskHandle_t task_ = nullptr;
  SemaphoreHandle_t done_ = nullptr;
  void (*call_)(void *) = nullptr;
  void *context_ = nullptr;
  static void entry(void *context) {
    auto &w = *static_cast<ConvWorker*>(context);
    auto done = w.done_;
    for (;;) {
      ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
      if (!w.call_) break;
      w.call_(w.context_);
      xSemaphoreGive(done);
    }
    xSemaphoreGive(done);
    vTaskDelete(nullptr);
  }
#endif
};
