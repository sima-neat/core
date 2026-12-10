#pragma once

#include <nanobind/nanobind.h>

namespace simaai::neat::python {

inline constexpr char resize_width_deprecation[] =
    "preprocess.resize.width is deprecated in 0.7 and will be removed in 1.0. Core uses the "
    "compiled model's input width.";
inline constexpr char resize_height_deprecation[] =
    "preprocess.resize.height is deprecated in 0.7 and will be removed in 1.0. Core uses the "
    "compiled model's input height.";
inline constexpr char resize_scaling_type_deprecation[] =
    "preprocess.resize.scaling_type is deprecated in 0.7 and will be removed in 1.0. Use "
    "resize.interpolation for resampling. NO_SCALING remains available in 0.7.";
inline constexpr char color_convert_enable_deprecation[] =
    "preprocess.color_convert.enable is deprecated in 0.7 and will be removed in 1.0. Set the "
    "input and output color formats.";
inline constexpr char normalize_enable_deprecation[] =
    "preprocess.normalize.enable is deprecated in 0.7 and will be removed in 1.0. Set "
    "normalization statistics or a preset.";
inline constexpr char layout_convert_deprecation[] =
    "preprocess.layout_convert is deprecated in 0.7 and will be removed in 1.0. Supply the layout "
    "required by the model.";
inline constexpr char quantize_deprecation[] =
    "preprocess.quantize is deprecated in 0.7 and will be removed in 1.0. Use the model package's "
    "quantization.";
inline constexpr char tessellate_deprecation[] =
    "preprocess.tessellate is deprecated in 0.7 and will be removed in 1.0. Use the model "
    "package's tile geometry.";
inline constexpr char transforms_deprecation[] =
    "preprocess.transforms is deprecated in 0.7 and will be removed in 1.0. Configure resize, "
    "color conversion and normalization directly.";

inline void warn_deprecated(const char* message) {
  if (PyErr_WarnEx(PyExc_DeprecationWarning, message, 1) < 0)
    throw nanobind::python_error();
}

template <class Owner, class Value>
void deprecated_field(nanobind::class_<Owner>& cls, const char* name, Value Owner::*field,
                      const char* message) {
  cls.def_prop_rw(
      name, [field](const Owner& obj) -> const Value& { return obj.*field; },
      [field, message](Owner& obj, const Value& value) {
        warn_deprecated(message);
        obj.*field = value;
      },
      message);
}

} // namespace simaai::neat::python
