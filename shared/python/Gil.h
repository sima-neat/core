#pragma once

#include <nanobind/nanobind.h>

#include <optional>
#include <utility>

#if defined(__GLIBC__) && defined(__GLIBCXX__)
#include <cxxabi.h>
#include <unistd.h>
#endif

namespace simaai::neat::python_internal {

inline bool interpreter_finalizing() {
#if PY_VERSION_HEX >= 0x030D0000
  return Py_IsFinalizing() != 0;
#else
  return _Py_IsFinalizing() != 0;
#endif
}

// CPython 3.13 and earlier end a thread that asks for the GIL while Python exits; glibc unwinds
// its stack and a noexcept frame aborts. Here the thread stays blocked instead, as on 3.14.
template <typename F> decltype(auto) call_python(F&& request) {
#if defined(__GLIBC__) && defined(__GLIBCXX__)
  try {
    return std::forward<F>(request)();
  } catch (abi::__forced_unwind&) {
    for (;;) {
      pause(); // a forced unwind must not leave its handler
    }
  }
#else
  return std::forward<F>(request)();
#endif
}

// Releases the GIL for a scope, also in nb::call_guard<>. Use it instead of nanobind's guard,
// which aborts the process when Python exits during the call.
class ReleaseGil {
public:
  ReleaseGil() noexcept : state_(PyEval_SaveThread()) {}
  ~ReleaseGil() {
    call_python([&] { PyEval_RestoreThread(state_); });
  }
  ReleaseGil(const ReleaseGil&) = delete;
  ReleaseGil& operator=(const ReleaseGil&) = delete;

private:
  PyThreadState* state_;
};

// False when C++ code must not ask for the GIL on this thread: Python is gone, or it is exiting
// and this is not a Python thread (CPython would end or block the thread).
inline bool can_enter_python() {
  return nanobind::is_alive() &&
         !(interpreter_finalizing() && PyGILState_GetThisThreadState() == nullptr);
}

// Takes the GIL for C++ code that runs Python. Test it: false means skip the Python work.
class AcquireGil {
public:
  AcquireGil() {
    if (can_enter_python()) {
      state_ = call_python([] { return PyGILState_Ensure(); });
    }
  }
  ~AcquireGil() {
    if (state_) {
      call_python([&] { PyGILState_Release(*state_); }); // can run thread-local finalizers
    }
  }
  AcquireGil(const AcquireGil&) = delete;
  AcquireGil& operator=(const AcquireGil&) = delete;
  explicit operator bool() const {
    return state_.has_value();
  }

private:
  std::optional<PyGILState_STATE> state_;
};

// One Python reference owned by C++ code that can release it on any thread.
struct PythonObjectHolder {
  explicit PythonObjectHolder(PyObject* object) : object(object) {
    Py_XINCREF(object);
  }
  ~PythonObjectHolder() {
    AcquireGil gil;
    if (object && gil) {
      call_python([&] { Py_DECREF(object); });
    }
  }
  PythonObjectHolder(const PythonObjectHolder&) = delete;
  PythonObjectHolder& operator=(const PythonObjectHolder&) = delete;

  PyObject* object = nullptr;
};

} // namespace simaai::neat::python_internal
