#include "gst/internal/ElementCapability.h"

#include "gst/GstInit.h"

#include <gst/gst.h>

namespace simaai::neat::internal {

std::optional<bool> element_boolean_capability(const char* factory, const char* property) {
  if (!factory || !*factory || !property || !*property) {
    return std::nullopt;
  }

  gst_init_once();
  GstElement* element = gst_element_factory_make(factory, nullptr);
  if (!element) {
    return std::nullopt;
  }

  GParamSpec* spec = g_object_class_find_property(G_OBJECT_GET_CLASS(element), property);
  if (!spec || G_PARAM_SPEC_VALUE_TYPE(spec) != G_TYPE_BOOLEAN ||
      (spec->flags & G_PARAM_READABLE) == 0) {
    gst_object_unref(element);
    return std::nullopt;
  }

  gboolean value = FALSE;
  g_object_get(G_OBJECT(element), property, &value, nullptr);
  gst_object_unref(element);
  return value != FALSE;
}

ElementClassRef::ElementClassRef(const char* factory) {
  if (!factory || !*factory) {
    return;
  }
  gst_init_once();
  GstElementFactory* f = gst_element_factory_find(factory);
  if (!f) {
    return;
  }
  // A registry factory has no valid element type until its plugin feature is loaded; without
  // the load, the properties a caller sees would depend on call order.
  GstPluginFeature* loaded_feature = gst_plugin_feature_load(GST_PLUGIN_FEATURE(f));
  GstElementFactory* loaded_factory = loaded_feature ? GST_ELEMENT_FACTORY(loaded_feature) : f;
  const GType element_type = gst_element_factory_get_element_type(loaded_factory);
  if (element_type != G_TYPE_INVALID) {
    klass_ = G_OBJECT_CLASS(g_type_class_ref(element_type));
  }
  if (loaded_feature) {
    gst_object_unref(loaded_feature);
  }
  gst_object_unref(f);
}

ElementClassRef::~ElementClassRef() {
  if (klass_) {
    g_type_class_unref(klass_);
  }
}

std::string property_assignment_problem(GObjectClass* klass, const char* property,
                                        const GValue& value) {
  GParamSpec* spec = klass && property ? g_object_class_find_property(klass, property) : nullptr;
  if (!spec) {
    return "no such property";
  }
  if ((spec->flags & G_PARAM_WRITABLE) == 0) {
    return "the property is read-only";
  }
  const GType expected = G_PARAM_SPEC_VALUE_TYPE(spec);
  if (expected != G_VALUE_TYPE(&value)) {
    return std::string("the property takes ") + g_type_name(expected) + ", not " +
           g_type_name(G_VALUE_TYPE(&value));
  }
  // g_object_set only warns about a value the property spec would change; check it on a copy.
  GValue checked = G_VALUE_INIT;
  g_value_init(&checked, expected);
  g_value_copy(&value, &checked);
  const bool changed = g_param_value_validate(spec, &checked) != FALSE;
  g_value_unset(&checked);
  return changed ? "the value is outside the property's range or element type" : std::string{};
}

} // namespace simaai::neat::internal
