/**
 * @file
 * @brief Private helpers for querying typed, read-only GStreamer capabilities.
 */
#pragma once

#include <glib-object.h>

#include <optional>
#include <string>

namespace simaai::neat::internal {

/**
 * Read a boolean element property without changing element state.
 *
 * `std::nullopt` means the factory/property is absent or is not boolean.  This
 * distinction lets callers safely reject old plugins instead of assuming a
 * capability from the plugin version string.
 */
std::optional<bool> element_boolean_capability(const char* factory, const char* property);

/**
 * One reference to the element class of a factory, without creating an element.
 *
 * The plugin feature is loaded first, so every caller sees the same properties whatever the
 * call order. `get()` is null when the factory is not registered.
 */
class ElementClassRef final {
public:
  explicit ElementClassRef(const char* factory);
  ~ElementClassRef();
  ElementClassRef(const ElementClassRef&) = delete;
  ElementClassRef& operator=(const ElementClassRef&) = delete;

  GObjectClass* get() const noexcept {
    return klass_;
  }

private:
  GObjectClass* klass_ = nullptr;
};

/**
 * Why `property` of `klass` cannot be set to `value` when the element is created, or an empty
 * string when it can: the property must exist, be writable, have exactly the value's type and
 * accept the value within its declared bounds (for an array, each element's type and bounds).
 */
std::string property_assignment_problem(GObjectClass* klass, const char* property,
                                        const GValue& value);

} // namespace simaai::neat::internal
