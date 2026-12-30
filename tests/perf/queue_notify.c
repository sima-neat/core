/* A single-process measurement fixture. No production binary is modified.
 * Arm only from the main thread during two empty PyNeat pulls. Retain the
 * one queue condition they both blocked on, and date signals to it only. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int (*timed_wait)(pthread_cond_t*, pthread_mutex_t*, clockid_t, const struct timespec*);
static int (*send_signal)(pthread_cond_t*);
static pthread_once_t resolve_once = PTHREAD_ONCE_INIT;
static _Thread_local int calibrating;
static _Thread_local int consumer;
static _Thread_local int waits;
static _Thread_local int invalid;
static _Atomic(pthread_cond_t*) selected;
static _Atomic uint64_t timestamp;
static _Atomic uint64_t signals;

static void resolve(void) {
  timed_wait = dlsym(RTLD_NEXT, "pthread_cond_clockwait");
  send_signal = dlsym(RTLD_NEXT, "pthread_cond_signal");
  if (!timed_wait || !send_signal)
    abort();
}

void queue_start(void) {
  pthread_once(&resolve_once, resolve);
  atomic_store(&selected, NULL);
  atomic_store(&timestamp, 0);
  atomic_store(&signals, 0);
  invalid = 0;
  waits = 0;
  consumer = 1;
  calibrating = 1;
}

int queue_matched(void) {
  int result = !invalid && waits > 0 && atomic_load(&selected) && !atomic_load(&signals);
  waits = 0;
  return result;
}

void queue_end(void) {
  calibrating = 0;
}

void queue_reset(void) {
  consumer = 0;
  calibrating = 0;
  atomic_store(&selected, NULL);
}

uint64_t queue_signals(void) {
  return atomic_load(&signals);
}
uint64_t queue_notification_ns(void) {
  return atomic_load(&timestamp);
}

int pthread_cond_clockwait(pthread_cond_t* cond, pthread_mutex_t* mutex, clockid_t clock_id,
                           const struct timespec* deadline) {
  pthread_once(&resolve_once, resolve);
  if (calibrating) {
    Dl_info caller;
    if (dladdr(__builtin_return_address(0), &caller) && caller.dli_fname &&
        strstr(caller.dli_fname, "libsima_neat.so")) {
      pthread_cond_t* previous = atomic_load(&selected);
      if (previous && previous != cond)
        invalid = 1;
      else {
        ++waits;
        atomic_store(&selected, cond);
      }
    }
  }
  return timed_wait(cond, mutex, clock_id, deadline);
}

int pthread_cond_signal(pthread_cond_t* cond) {
  pthread_once(&resolve_once, resolve);
  /* The consumer signals this same CV to release producer space on a linear pull. */
  if (!consumer && atomic_load(&selected) == cond) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now))
      abort();
    atomic_store(&timestamp, (uint64_t)now.tv_sec * 1000000000 + now.tv_nsec);
    atomic_fetch_add(&signals, 1);
  }
  return send_signal(cond);
}
