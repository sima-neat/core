import ctypes
import gc
import pytest
import numpy as np

import pyneat as pn


def test_output_placement_options():
  options = pn.OutputOptions.latest()
  assert options.placement == pn.OutputPlacement.Auto
  options.placement = pn.OutputPlacement.DSP
  route = pn.ModelRouteOptions()
  assert route.output.placement == pn.OutputPlacement.Auto
  route.output = options
  assert route.output.placement == pn.OutputPlacement.DSP
  assert route.output.max_buffers == 1 and route.output.drop
  route.output.max_buffers = 7
  route.output.placement = pn.OutputPlacement.Auto
  assert route.output.max_buffers == 7
  assert route.output.placement == pn.OutputPlacement.Auto
  assert options.max_buffers == 1
  assert options.placement == pn.OutputPlacement.DSP


def test_tensor_from_numpy_cpu_zero_copy_roundtrip():
  arr = np.arange(12, dtype=np.float32).reshape(3, 4)
  tensor = pn.Tensor.from_numpy(arr, copy=False, memory=pn.TensorMemory.CPU)
  host = tensor.cpu()
  assert host.device.type == pn.DeviceType.CPU
  assert host.storage is tensor.storage

  out = tensor.to_numpy(copy=False)
  assert out.shape == (3, 4)
  assert out.dtype == np.float32
  np.testing.assert_array_equal(out, arr)

  arr[0, 0] = 123.0
  out2 = tensor.to_numpy(copy=False)
  assert float(out2[0, 0]) == 123.0
  assert float(host.to_numpy(copy=False)[0, 0]) == 123.0


@pytest.mark.parametrize("memory,device", [
    (pn.TensorMemory.DSP, pn.DeviceType.DSP),
    (pn.TensorMemory.MLA, pn.DeviceType.MLA),
], ids=["dsp", "mla"])
def test_tensor_cpu_copies_a_device_tensor_into_host_memory(memory, device):
  source = np.arange(24, dtype=np.uint8).reshape(4, 6)
  tensor = pn.Tensor.from_numpy(source, copy=True, memory=memory)
  assert tensor.device.type == device
  host = tensor.cpu()
  assert host.device.type == pn.DeviceType.CPU
  assert host.storage is not tensor.storage
  np.testing.assert_array_equal(host.to_numpy(copy=True), source)
  assert tensor.device.type == device
  np.testing.assert_array_equal(tensor.to_numpy(copy=True), source)


@pytest.mark.parametrize("copy", [False, True])
def test_bfloat16_numpy_expansion(copy):
  words = np.array([0x3f80, 0xc020, 0x8000, 0x7f80, 0x7fc1, 0x0001], dtype=np.uint16)
  source = np.zeros((3, 4), dtype=np.uint16)
  view = source[:, ::2]
  view[:] = words.reshape(3, 2)
  tensor = pn.Tensor.from_numpy(view, copy=False, memory=pn.TensorMemory.CPU)
  tensor.dtype = pn.TensorDType.BFloat16
  result = tensor.to_numpy(copy=copy)
  assert result.dtype == np.float32
  assert result.shape == view.shape
  source.fill(0)
  np.testing.assert_array_equal(result.view(np.uint32), (words.astype(np.uint32) << 16).reshape(3, 2))


def test_tensor_from_numpy_copy_isolation():
  arr = np.arange(6, dtype=np.int32).reshape(2, 3)
  tensor = pn.Tensor.from_numpy(arr, copy=True)

  assert tensor.device.type == pn.DeviceType.DSP

  arr[0, 0] = -999
  out = tensor.to_numpy(copy=False)
  assert int(out[0, 0]) != -999


def test_tensor_from_dlpack_generic():
  arr = np.arange(8, dtype=np.uint8).reshape(2, 4)
  tensor = pn.Tensor.from_dlpack(arr, copy=False, memory=pn.TensorMemory.CPU)
  out = tensor.to_numpy(copy=False)
  np.testing.assert_array_equal(out, arr)


@pytest.mark.parametrize("dtype", [np.int32, np.float32, np.float64])
@pytest.mark.parametrize("copy", [False, True])
def test_rank_zero_dlpack_copy_and_lifetime(dtype, copy):
  source = np.array(37, dtype=dtype)
  tensor = pn.Tensor.from_dlpack(source, copy=copy, memory=pn.TensorMemory.CPU)
  cloned = tensor.clone()
  expected = source.tobytes()
  assert bytes(tensor.copy_dense_bytes_tight()) == expected
  assert bytes(tensor.copy_payload_bytes()) == expected
  assert bytes(cloned.copy_dense_bytes_tight()) == expected
  source[...] = 91
  assert tensor.to_numpy(copy=False).shape == ()
  assert tensor.to_numpy(copy=False).item() == (37 if copy else 91)
  exported = cloned.to_numpy(copy=False)
  del tensor, cloned, source
  gc.collect()
  assert exported.shape == ()
  assert exported.dtype == dtype
  assert exported.item() == 37


@pytest.mark.parametrize("memory", [pn.TensorMemory.CPU, pn.TensorMemory["A65"],
                                   pn.TensorMemory.DSP, pn.TensorMemory.MLA])
def test_tensor_copy_placement_isolates_strided_source(memory):
  source = np.arange(120, dtype=np.float32).reshape(10, 12)
  view = source[1:9:2, 2:12:2]
  expected = view.copy()
  tensor = pn.Tensor.from_numpy(view, copy=True, memory=memory)
  source.fill(-99)
  del view, source
  gc.collect()
  np.testing.assert_array_equal(tensor.to_numpy(copy=False), expected)
  assert not tensor.read_only


def test_dsp_transfer_and_deprecated_cvu_reuse_storage():
  source = np.arange(8, dtype=np.uint8).reshape(2, 4)
  cpu = pn.Tensor.from_numpy(source, copy=True, memory="cpu")
  dsp = cpu.dsp()
  assert dsp.device.type == pn.DeviceType.DSP
  np.testing.assert_array_equal(dsp.to_numpy(copy=True), source)
  with pytest.warns(DeprecationWarning, match=r"Use Tensor\.dsp\(\)"):
    legacy = dsp.cvu()
  assert legacy.storage is dsp.storage
  assert dsp.dsp().storage is dsp.storage


@pytest.mark.parametrize("old,new,device", [
    ("a65", "cpu", pn.DeviceType.CPU),
    ("ev74", "dsp", pn.DeviceType.DSP),
    ("cvu", "dsp", pn.DeviceType.DSP),
])
def test_deprecated_tensor_memory_strings(old, new, device):
  data = np.arange(4, dtype=np.int32)
  with pytest.warns(DeprecationWarning, match=f"Use '{new}'"):
    legacy = pn.Tensor.from_numpy(data, copy=True, memory=old)
  canonical = pn.Tensor.from_numpy(data, copy=True, memory=new)
  assert canonical.device.type == legacy.device.type == device
  np.testing.assert_array_equal(legacy.to_numpy(copy=True), canonical.to_numpy(copy=True))


@pytest.mark.parametrize("memory", [pn.TensorMemory.CPU, pn.TensorMemory.DSP])
def test_tensor_from_numpy_accepts_zero_stride_on_added_axis(memory):
  source = np.arange(96, dtype=np.float32).reshape(4, 4, 6)
  view = source[:, :, ::2][None]
  assert view.strides[0] == 0
  expected = view.copy()
  tensor = pn.Tensor.from_numpy(view, copy=True, memory=memory)
  assert list(tensor.shape) == [1, 4, 4, 3]
  np.testing.assert_array_equal(tensor.to_numpy(copy=True), expected)


def _read_only_frame():
  frame = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
  frame.flags.writeable = False
  return frame


def _read_only_bytes():
  return np.frombuffer(bytes(range(64)), dtype=np.uint8)


_REVERSED_VIEWS = {
    "channels": lambda image: image[..., ::-1],
    "columns": lambda image: image[:, ::-1],
    "rows": lambda image: image[::-1],
}


@pytest.mark.parametrize("memory", [pn.TensorMemory.CPU, pn.TensorMemory.DSP])
@pytest.mark.parametrize("make_source", [_read_only_frame, _read_only_bytes])
def test_tensor_from_numpy_copies_read_only_array(make_source, memory):
  source = make_source()
  tensor = pn.Tensor.from_numpy(source, copy=True, memory=memory)
  assert not tensor.read_only
  np.testing.assert_array_equal(tensor.to_numpy(copy=True), source)


@pytest.mark.parametrize("memory", [pn.TensorMemory.CPU, pn.TensorMemory.DSP])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("view", sorted(_REVERSED_VIEWS))
def test_tensor_from_numpy_copies_reversed_view(view, dtype, memory):
  source = np.arange(4 * 6 * 3, dtype=dtype).reshape(4, 6, 3)
  reversed_view = _REVERSED_VIEWS[view](source)
  expected = reversed_view.copy()
  tensor = pn.Tensor.from_numpy(reversed_view, copy=True, memory=memory,
                                image_format=pn.PixelFormat.RGB)
  source.fill(0)
  assert list(tensor.shape) == [4, 6, 3]
  assert not tensor.read_only
  np.testing.assert_array_equal(tensor.to_numpy(copy=True), expected)


@pytest.mark.parametrize("memory", [pn.TensorMemory.CPU, pn.TensorMemory.DSP])
def test_import_without_copy_refuses_read_only_and_reversed_arrays(memory):
  image = np.zeros((4, 6, 3), dtype=np.uint8)
  cases = [(_read_only_frame(), "read-only"), (_read_only_bytes(), "read-only"),
           *((view(image), "negative stride") for view in _REVERSED_VIEWS.values())]
  for source, cause in cases:
    for call in (lambda: pn.Tensor.from_numpy(source, copy=False, memory=memory),
                 lambda: pn.Tensor.from_dlpack(source, copy=False, memory=memory),
                 lambda: pn.Run().push([source], copy=False)):
      with pytest.raises(pn.NeatError, match=cause) as error:
        call()
      assert "copy=True" in str(error.value)
      assert error.value.error_code == pn.ERROR_INPUT_SHAPE


@pytest.mark.parametrize("shape, axis", [((4, 6, 1), 2), ((1, 6, 3), 0)])
def test_import_without_copy_accepts_reversed_size_one_axis(shape, axis):
  view = np.flip(np.zeros(shape, dtype=np.uint8), axis)
  assert view.strides[axis] < 0
  tensor = pn.Tensor.from_numpy(view, copy=False, memory=pn.TensorMemory.CPU)
  view.fill(7)
  np.testing.assert_array_equal(tensor.to_numpy(copy=True), view)


def test_run_push_copies_read_only_and_reversed_arrays():
  image = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
  graph = pn.Graph()
  graph.add(pn.nodes.input("in"))
  graph.add(pn.nodes.output())
  run = graph.build([pn.Tensor.from_numpy(image, copy=True, image_format=pn.PixelFormat.RGB)])
  try:
    for source in (_read_only_frame(), *(view(image) for view in _REVERSED_VIEWS.values())):
      assert run.push([source], copy=True, image_format=pn.PixelFormat.RGB)
      result, = run.pull_tensors(5000)
      np.testing.assert_array_equal(result.to_numpy(copy=True), source)
  finally:
    run.close()


class _DLDevice(ctypes.Structure):
  _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
  _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
  _fields_ = [("data", ctypes.c_void_p), ("device", _DLDevice), ("ndim", ctypes.c_int32),
              ("dtype", _DLDataType), ("shape", ctypes.POINTER(ctypes.c_int64)),
              ("strides", ctypes.POINTER(ctypes.c_int64)), ("byte_offset", ctypes.c_uint64)]


class _DLManagedTensor(ctypes.Structure):
  _fields_ = [("dl_tensor", _DLTensor), ("manager_ctx", ctypes.c_void_p),
              ("deleter", ctypes.c_void_p)]


class _StridedUint8Producer:
  """Exports a uint8 view of `buffer` with the given shape and element strides over DLPack."""

  def __init__(self, buffer, shape, strides):
    self._buffer = buffer
    self._shape = (ctypes.c_int64 * len(shape))(*shape)
    self._strides = (ctypes.c_int64 * len(strides))(*strides)
    self._managed = _DLManagedTensor()
    tensor = self._managed.dl_tensor
    tensor.data = buffer.ctypes.data
    tensor.device = _DLDevice(1, 0)  # kDLCPU
    tensor.ndim = len(shape)
    tensor.dtype = _DLDataType(1, 8, 1)  # kDLUInt, 8 bits
    tensor.shape = self._shape
    tensor.strides = self._strides

  def __dlpack__(self, **_):
    new_capsule = ctypes.pythonapi.PyCapsule_New
    new_capsule.restype = ctypes.py_object
    new_capsule.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    return new_capsule(ctypes.addressof(self._managed), b"dltensor", None)

  def __dlpack_device__(self):
    return (1, 0)


def test_tensor_from_dlpack_accepts_huge_overlapping_view():
  size = 3_000_000
  buffer = np.zeros(3 * size, dtype=np.uint8)
  producer = _StridedUint8Producer(buffer, (size, size, size), (1, 1, 1))
  tensor = pn.Tensor.from_dlpack(producer, copy=False, memory=pn.TensorMemory.CPU)
  assert list(tensor.shape) == [size, size, size]


@pytest.mark.parametrize("memory", [pn.TensorMemory.CPU, pn.TensorMemory.DSP,
                                   pn.TensorMemory.MLA])
def test_numpy_export_outlives_tensor_and_source(memory):
  source = np.arange(64, dtype=np.float32).reshape(8, 8)
  expected = source.copy()
  tensor = pn.Tensor.from_numpy(source, copy=True, memory=memory)
  exported = tensor.to_numpy(copy=False)
  del tensor, source
  gc.collect()
  np.testing.assert_array_equal(exported, expected)


def test_concurrent_device_import_and_export_keep_owners():
  from concurrent.futures import ThreadPoolExecutor

  def roundtrip(seed):
    for offset in range(16):
      source = np.arange(2048, dtype=np.float32) + seed + offset
      expected = source.copy()
      tensor = pn.Tensor.from_numpy(source, copy=True, memory=pn.TensorMemory.DSP)
      source.fill(-1)
      exported = tensor.to_numpy(copy=False)
      del tensor, source
      np.testing.assert_array_equal(exported, expected)

  with ThreadPoolExecutor(max_workers=4) as executor:
    list(executor.map(roundtrip, range(4)))


def test_explicit_tiled_storage_rejects_dense_exports():
  stored = np.arange(32, dtype=np.uint8).reshape(1, 1, 2, 16)
  tensor = pn.Tensor.from_numpy(stored, copy=False, memory=pn.TensorMemory.CPU)
  tess = pn.TessSpec()
  tess.format = "MLA_TILED_UINT8_PAD16"
  tess.slice_shape = [1, 1, 1, 16]
  tess.axes = [0, 1, 2, 3]
  tess.storage_bytes = stored.nbytes
  semantic = tensor.semantic
  semantic.tess = tess
  tensor.semantic = semantic

  assert tensor.has_tiled_storage()
  assert not tensor.is_contiguous()
  for export in (tensor.__dlpack__, tensor.contiguous,
                 tensor.copy_dense_bytes_tight, lambda: tensor.to_numpy(copy=False)):
    with pytest.raises(RuntimeError, match="tiled storage"):
      export()
  clone = tensor.clone()
  assert clone.has_tiled_storage()
  assert clone.semantic.tess.axes == tess.axes
  assert bytes(clone.copy_payload_bytes()) == stored.tobytes()

  # Historical dtype-format annotations alone are not physical tile metadata.
  tess.storage_bytes = 0
  semantic.tess = tess
  tensor.semantic = semantic
  assert not tensor.has_tiled_storage()
  np.testing.assert_array_equal(tensor.to_numpy(copy=False), stored)


# --- Dense geometry that does not fit the storage -------------------------------------------
#
# The tensor wraps the first 16 bytes of a larger NumPy buffer, so a read past the 16-byte
# storage stays inside memory that is valid for the test.


def _cpu_tensor_over_prefix():
  backing = np.arange(1024, dtype=np.uint8) % 251
  tensor = pn.Tensor.from_numpy(backing[:16].reshape(4, 4), copy=False, memory=pn.TensorMemory.CPU)
  assert tensor.storage.size_bytes == 16
  return backing, tensor


def _grow_shape_keep_strides(t):
  t.shape = [8, 8]


def _wide_row_stride(t):
  t.strides_bytes = [100, 1]


def _offset_far_past_end(t):
  t.byte_offset = 1000


def _stride_rank_mismatch(t):
  t.shape = [2, 2, 4]


def _negative_dimension(t):
  t.shape = [4, -4]


_BAD_GEOMETRY = [
    _grow_shape_keep_strides, _wide_row_stride, _offset_far_past_end, _stride_rank_mismatch,
    _negative_dimension
]
_BAD_GEOMETRY_IDS = [f.__name__.lstrip("_") for f in _BAD_GEOMETRY]


@pytest.mark.parametrize("edit", _BAD_GEOMETRY, ids=_BAD_GEOMETRY_IDS)
def test_validate_rejects_dense_geometry_outside_storage(edit):
  _, tensor = _cpu_tensor_over_prefix()
  ok, message = tensor.validate()
  assert ok, message
  edit(tensor)
  ok, message = tensor.validate()
  assert not ok
  assert message


@pytest.mark.parametrize("edit", _BAD_GEOMETRY, ids=_BAD_GEOMETRY_IDS)
def test_to_numpy_refuses_dense_geometry_outside_storage(edit):
  _, tensor = _cpu_tensor_over_prefix()
  edit(tensor)
  with pytest.raises(RuntimeError):
    tensor.to_numpy(copy=False)
  with pytest.raises(RuntimeError):
    tensor.to_numpy(copy=True)
  with pytest.raises(RuntimeError):
    np.from_dlpack(tensor)


@pytest.mark.parametrize("copy", [False, True])
def test_to_numpy_exports_sub_view_inside_storage(copy):
  backing, tensor = _cpu_tensor_over_prefix()
  tensor.shape = [2, 4]
  tensor.byte_offset = 8
  assert tensor.validate()[0]
  np.testing.assert_array_equal(tensor.to_numpy(copy=copy), backing[8:16].reshape(2, 4))


@pytest.mark.parametrize("copy", [False, True])
def test_to_numpy_exports_strided_view_with_gaps(copy):
  view = np.arange(24, dtype=np.int16).reshape(3, 8)[:, ::2]
  tensor = pn.Tensor.from_numpy(view, copy=False, memory=pn.TensorMemory.CPU)
  assert tensor.validate()[0]
  np.testing.assert_array_equal(tensor.to_numpy(copy=copy), view)


def test_zero_element_tensor_validates_and_exports():
  _, tensor = _cpu_tensor_over_prefix()
  tensor.shape = [0, 6]
  tensor.strides_bytes = []
  ok, message = tensor.validate()
  assert ok, message
  assert tensor.to_numpy(copy=False).shape == (0, 6)


def test_rank_zero_scalar_validates_and_exports():
  backing = np.arange(8, dtype=np.uint8)
  tensor = pn.Tensor.from_numpy(backing.view(np.int32).reshape(2), copy=False,
                                memory=pn.TensorMemory.CPU)
  tensor.shape = []
  tensor.strides_bytes = []
  tensor.byte_offset = 4
  ok, message = tensor.validate()
  assert ok, message
  assert tensor.to_numpy(copy=False).item() == backing.view(np.int32)[1]


# A stacked NV12 frame: H rows of Y, then H/2 rows of interleaved UV, as OpenCV and cameras give it.
_NV12_HEIGHT, _NV12_WIDTH = 6, 16


def _stacked_nv12(base=0):
  rows = _NV12_HEIGHT * 3 // 2
  return ((np.arange(rows * _NV12_WIDTH) + base) % 251).astype(np.uint8).reshape(rows, _NV12_WIDTH)


def _nv12_rows(tensor):
  """The visible Y and UV rows of an NV12 tensor, read with its plane offsets and strides."""
  data = np.frombuffer(tensor.copy_payload_bytes(), np.uint8)
  rows = []
  for plane in tensor.planes:
    height, width = plane.shape
    for row in range(height):
      start = plane.byte_offset + row * plane.strides_bytes[0]
      rows.append(data[start:start + width])
  return np.stack(rows)


@pytest.mark.parametrize("memory", [pn.TensorMemory.CPU, pn.TensorMemory.DSP, pn.TensorMemory.MLA])
@pytest.mark.parametrize("copy", [False, True])
def test_stacked_nv12_import_describes_y_and_uv_planes(memory, copy):
  stacked = _stacked_nv12()
  tensor = pn.Tensor.from_numpy(stacked, copy=copy, image_format=pn.PixelFormat.NV12,
                                memory=memory)
  assert tensor.validate()[0]
  assert tensor.is_nv12()
  assert list(tensor.shape) == [_NV12_HEIGHT, _NV12_WIDTH]
  assert [p.role for p in tensor.planes] == [pn.PlaneRole.Y, pn.PlaneRole.UV]
  assert [list(p.shape) for p in tensor.planes] == [[6, 16], [3, 16]]
  assert tensor.planes[1].byte_offset == _NV12_HEIGHT * tensor.planes[1].strides_bytes[0]
  np.testing.assert_array_equal(_nv12_rows(tensor), stacked)


@pytest.mark.parametrize("memory", [pn.TensorMemory.CPU, pn.TensorMemory.DSP, pn.TensorMemory.MLA])
def test_stacked_nv12_tensor_has_no_numpy_or_dlpack_export(memory):
  tensor = pn.Tensor.from_numpy(_stacked_nv12(), image_format=pn.PixelFormat.NV12, memory=memory)
  for export in (tensor.__dlpack__, lambda: tensor.to_numpy(copy=False)):
    with pytest.raises(RuntimeError, match="only supports dense tensors"):
      export()


def test_borrowed_padded_nv12_view_keeps_its_owner_and_aliases_it():
  parent = np.full((9, 24), 238, np.uint8)
  view = parent[:, 8:]
  view[:] = _stacked_nv12()
  tensor = pn.Tensor.from_numpy(view, copy=False, image_format=pn.PixelFormat.NV12,
                                memory=pn.TensorMemory.CPU)
  assert [list(p.strides_bytes) for p in tensor.planes] == [[24, 1], [24, 1]]
  assert tensor.planes[1].byte_offset == _NV12_HEIGHT * 24
  view[6, 0] = 7
  expected = view.copy()
  del parent, view
  gc.collect()
  np.testing.assert_array_equal(_nv12_rows(tensor), expected)


def test_nv12_cpu_copy_is_independent_of_its_source():
  stacked = _stacked_nv12()
  tensor = pn.Tensor.from_numpy(stacked, copy=True, image_format=pn.PixelFormat.NV12,
                                memory=pn.TensorMemory.CPU)
  expected = stacked.copy()
  stacked[:] = 0
  np.testing.assert_array_equal(_nv12_rows(tensor), expected)


@pytest.mark.parametrize("array", [
    np.zeros((9, 32), np.uint8)[:, ::2],  # skips every other byte
    np.zeros((9, 16), np.float32),
    np.zeros((8, 16), np.uint8),  # rows not divisible by 3
    np.zeros((9, 15), np.uint8),  # odd width
    np.zeros((0, 16), np.uint8),  # no rows
    np.zeros((9, 0), np.uint8),  # no columns
], ids=["column-stride", "float32", "rows", "odd-width", "zero-rows", "zero-columns"])
def test_stacked_nv12_import_refuses_other_arrays(array):
  with pytest.raises(pn.NeatError) as error:
    pn.Tensor.from_numpy(array, copy=False, image_format=pn.PixelFormat.NV12,
                         memory=pn.TensorMemory.CPU)
  assert error.value.error_code == pn.ERROR_INPUT_SHAPE
  assert "image_format=NV12" in str(error.value)


def _skipped_byte_nv12(writeable):
  """Every other byte of a stacked NV12 frame: chroma rows alternate U=11 and V=240."""
  source = np.zeros((9, 32), np.uint8)
  source[6:, 0::2] = 11
  source[6:, 1::2] = 240
  view = source[:, ::2]
  view.flags.writeable = writeable
  return view


def _import_stacked(entry, array, copy, image_format):
  if entry == "graph.build":
    graph = pn.Graph()
    graph.add(pn.nodes.input("in"))
    graph.add(pn.nodes.output())
    graph.build([array], copy=copy, image_format=image_format).close()
    return None
  return getattr(pn.Tensor, entry)(array, copy=copy, image_format=image_format,
                                   memory=pn.TensorMemory.CPU)


def _import_nv12(entry, array, copy):
  return _import_stacked(entry, array, copy, pn.PixelFormat.NV12)


@pytest.mark.parametrize("copy", [True, False], ids=["copy", "no-copy"])
@pytest.mark.parametrize("writeable", [True, False], ids=["writeable", "read-only"])
@pytest.mark.parametrize("entry", ["from_numpy", "from_dlpack", "graph.build"])
def test_stacked_nv12_import_refuses_a_skipped_byte_view_before_copying(writeable, entry, copy):
  view = _skipped_byte_nv12(writeable)
  with pytest.raises(pn.NeatError) as error:
    _import_nv12(entry, view, copy)
  assert error.value.error_code == pn.ERROR_INPUT_SHAPE
  assert "image_format=NV12" in str(error.value)
  assert "strides_bytes=[32, 2]" in str(error.value)


@pytest.mark.parametrize("writeable", [True, False], ids=["writeable", "read-only"])
@pytest.mark.parametrize("entry", ["from_numpy", "from_dlpack"])
def test_reversed_rows_of_a_stacked_nv12_frame_are_copied_in_order(writeable, entry):
  view = _stacked_nv12()[::-1].copy()[::-1]
  view.flags.writeable = writeable
  assert view.strides == (-_NV12_WIDTH, 1)
  tensor = _import_nv12(entry, view, copy=True)
  assert tensor.validate()[0] and tensor.is_nv12()
  np.testing.assert_array_equal(_nv12_rows(tensor), _stacked_nv12())


@pytest.mark.parametrize("copy", [True, False], ids=["copy", "no-copy"])
def test_one_row_nv12_view_with_the_minimum_row_stride_is_refused(copy):
  base = np.zeros((1, _NV12_WIDTH), np.uint8)
  minimum = np.iinfo(np.int64).min
  view = np.lib.stride_tricks.as_strided(base, shape=(1, _NV12_WIDTH), strides=(minimum, 1),
                                         writeable=False)
  with pytest.raises(pn.NeatError) as error:
    _import_nv12("from_numpy", view, copy)
  assert error.value.error_code == pn.ERROR_INPUT_SHAPE
  assert f"strides_bytes=[{minimum}, 1]" in str(error.value)


@pytest.mark.parametrize("copy", [True, False], ids=["copy", "no-copy"])
def test_reversed_skipped_byte_nv12_view_is_refused_for_its_skipped_bytes(copy):
  view = _skipped_byte_nv12(True)[::-1]
  with pytest.raises(pn.NeatError) as error:
    _import_nv12("from_numpy", view, copy)
  assert error.value.error_code == pn.ERROR_INPUT_SHAPE
  assert "strides_bytes=[-32, 2]" in str(error.value)


def test_read_only_padded_nv12_crop_is_copied_with_its_rows():
  parent = np.full((9, 24), 238, np.uint8)
  view = parent[:, 8:]
  view[:] = _stacked_nv12()
  view.flags.writeable = False
  tensor = pn.Tensor.from_numpy(view, copy=True, image_format=pn.PixelFormat.NV12,
                                memory=pn.TensorMemory.CPU)
  assert tensor.validate()[0] and tensor.is_nv12()
  np.testing.assert_array_equal(_nv12_rows(tensor), _stacked_nv12())


@pytest.mark.parametrize("image_format", [pn.PixelFormat.NV12, pn.PixelFormat.I420],
                         ids=["nv12", "i420"])
def test_flat_nv12_and_i420_imports_remain_dense(image_format):
  flat = _stacked_nv12().reshape(-1)
  tensor = pn.Tensor.from_numpy(flat, image_format=image_format, memory=pn.TensorMemory.CPU)
  assert list(tensor.shape) == [flat.size] and not tensor.planes


@pytest.mark.parametrize("seed_kind", ["array", "tensor"])
def test_graph_builds_and_pushes_stacked_nv12_arrays_and_tensors(seed_kind):
  graph = pn.Graph()
  options = pn.InputOptions()
  options.payload_type = pn.PayloadType.Image
  options.format = pn.Format.NV12
  graph.add(pn.nodes.input("in", options))
  graph.add(pn.nodes.output())
  # Arrays and existing dense tensors take the NV12 meaning from image_format.
  seed = _stacked_nv12(base=3)
  if seed_kind == "tensor":
    seed = pn.Tensor.from_numpy(seed)
  run = graph.build([seed], image_format=pn.PixelFormat.NV12)
  try:
    frames = [(_stacked_nv12(base=11), 11), (pn.Tensor.from_numpy(_stacked_nv12(base=29)), 29)]
    for frame, base in frames:
      expected = _stacked_nv12(base=base)
      assert run.push([frame], image_format=pn.PixelFormat.NV12)
      result, = run.pull_tensors(10000)
      assert result.is_nv12()
      np.testing.assert_array_equal(_nv12_rows(result), expected)
  finally:
    run.close()


# A stacked I420 frame: H rows of Y, then the U plane, then the V plane. Each chroma plane has H/2
# rows of W/2 bytes, so here V starts halfway through a stored array row.
_I420_HEIGHT, _I420_WIDTH = 6, 16
_I420_PLANES = [
    (pn.PlaneRole.Y, [6, 16], [16, 1], 0),
    (pn.PlaneRole.U, [3, 8], [8, 1], 96),
    (pn.PlaneRole.V, [3, 8], [8, 1], 120),
]


def _stacked_i420(base=0):
  """96 Y bytes, 24 U bytes and 24 V bytes, all different."""
  size = _I420_HEIGHT * _I420_WIDTH * 3 // 2
  return ((np.arange(size) + base) % 251).astype(np.uint8).reshape(-1, _I420_WIDTH)


def _plane_records(tensor):
  return [(p.role, list(p.shape), list(p.strides_bytes), p.byte_offset) for p in tensor.planes]


def _i420_bytes(tensor):
  """The visible Y, U and V bytes of an I420 tensor, read with its plane offsets and strides."""
  data = tensor.copy_payload_bytes()
  rows = []
  for plane in tensor.planes:
    height, width = plane.shape
    for row in range(height):
      start = plane.byte_offset + row * plane.strides_bytes[0]
      rows.append(data[start:start + width])
  return b"".join(rows)


@pytest.mark.parametrize("memory,device", [
    (pn.TensorMemory.CPU, pn.DeviceType.CPU),
    (pn.TensorMemory.DSP, pn.DeviceType.DSP),
    (pn.TensorMemory.MLA, pn.DeviceType.MLA),
], ids=["cpu", "dsp", "mla"])
@pytest.mark.parametrize("copy", [False, True], ids=["no-copy", "copy"])
def test_stacked_i420_import_describes_y_u_and_v_planes(memory, device, copy):
  stacked = _stacked_i420()
  tensor = pn.Tensor.from_numpy(stacked, copy=copy, image_format=pn.PixelFormat.I420,
                                memory=memory)
  assert _plane_records(tensor) == _I420_PLANES
  assert tensor.validate()[0]
  assert tensor.is_i420() and tensor.is_composite()
  assert tensor.layout == pn.TensorLayout.HW
  assert list(tensor.shape) == [_I420_HEIGHT, _I420_WIDTH]
  assert list(tensor.strides_bytes) == [_I420_WIDTH, 1]
  assert tensor.byte_offset == 0
  assert tensor.device.type == device
  assert _i420_bytes(tensor) == stacked.tobytes()


@pytest.mark.parametrize("writeable", [True, False], ids=["writeable", "read-only"])
@pytest.mark.parametrize("shape,dtype,reason", [
    ((9, 16), np.float32, "I420 needs UInt8 data"),
    ((8, 16), np.uint8, "I420 needs H*3/2 rows"),
    ((9, 15), np.uint8, "I420 needs H*3/2 rows"),
    ((0, 16), np.uint8, "I420 needs H*3/2 rows"),
    ((9, 0), np.uint8, "I420 needs H*3/2 rows"),
], ids=["float32", "rows", "odd-width", "zero-rows", "zero-columns"])
def test_stacked_i420_import_refuses_other_arrays(shape, dtype, reason, writeable):
  array = np.zeros(shape, dtype)
  array.flags.writeable = writeable
  with pytest.raises(pn.NeatError) as error:
    pn.Tensor.from_numpy(array, copy=True, image_format=pn.PixelFormat.I420,
                         memory=pn.TensorMemory.CPU)
  assert error.value.error_code == pn.ERROR_INPUT_SHAPE
  assert f"image_format=I420 cannot use this array; {reason}" in str(error.value)
  assert f"shape={list(shape)}" in str(error.value)


@pytest.mark.parametrize("copy", [True, False], ids=["copy", "no-copy"])
@pytest.mark.parametrize("writeable", [True, False], ids=["writeable", "read-only"])
@pytest.mark.parametrize("entry", ["from_numpy", "from_dlpack", "graph.build"])
@pytest.mark.parametrize("columns,strides", [
    (np.s_[:, 8:24], [24, 1]),
    (np.s_[:, ::2], [32, 2]),
], ids=["padded-rows", "skipped-columns"])
def test_stacked_i420_import_refuses_strided_views_before_copying(
    columns, strides, entry, writeable, copy):
  view = np.zeros((9, strides[0]), np.uint8)[columns]
  view.flags.writeable = writeable
  assert view.shape == (9, 16)
  with pytest.raises(pn.NeatError) as error:
    _import_stacked(entry, view, copy, pn.PixelFormat.I420)
  assert error.value.error_code == pn.ERROR_INPUT_SHAPE
  assert "I420 needs tightly packed rows" in str(error.value)
  assert f"strides_bytes={strides}" in str(error.value)


@pytest.mark.parametrize("writeable", [True, False], ids=["writeable", "read-only"])
@pytest.mark.parametrize("entry", ["from_numpy", "from_dlpack"])
def test_reversed_rows_of_a_stacked_i420_frame_are_copied_in_order(writeable, entry):
  view = _stacked_i420()[::-1].copy()[::-1]
  view.flags.writeable = writeable
  assert view.strides == (-_I420_WIDTH, 1)
  tensor = _import_stacked(entry, view, True, pn.PixelFormat.I420)
  assert tensor.validate()[0]
  assert _plane_records(tensor) == _I420_PLANES
  assert _i420_bytes(tensor) == _stacked_i420().tobytes()


def _explicit_i420(stacked):
  """A CPU tensor whose I420 planes the caller describes."""
  tensor = pn.Tensor.from_numpy(stacked.reshape(-1), copy=True, image_format=pn.PixelFormat.I420,
                                memory=pn.TensorMemory.CPU)
  tensor.shape = [_I420_HEIGHT, _I420_WIDTH]
  tensor.strides_bytes = []
  tensor.layout = pn.TensorLayout.HW
  planes = []
  for role, shape, strides, offset in _I420_PLANES:
    plane = pn.Plane()
    plane.role = role
    plane.shape = shape
    plane.strides_bytes = strides
    plane.byte_offset = offset
    planes.append(plane)
  tensor.planes = planes
  return tensor


@pytest.mark.parametrize("case", ["imported", "dense", "explicit", "array"])
def test_graph_builds_and_pushes_stacked_i420_arrays_and_tensors(case):
  def graph_input(stacked):
    if case == "imported":
      return pn.Tensor.from_numpy(stacked, image_format=pn.PixelFormat.I420,
                                  memory=pn.TensorMemory.CPU)
    if case == "dense":
      return pn.Tensor.from_numpy(stacked, memory=pn.TensorMemory.CPU)
    if case == "explicit":
      return _explicit_i420(stacked)
    return stacked

  def metadata(tensor):
    return (list(tensor.shape), list(tensor.strides_bytes), tensor.layout, tensor.byte_offset,
            tensor.is_i420(), _plane_records(tensor))

  graph = pn.Graph()
  options = pn.InputOptions()
  options.payload_type = pn.PayloadType.Image
  options.format = pn.Format.I420
  graph.add(pn.nodes.input("in", options))
  graph.add(pn.nodes.output())
  expected = _stacked_i420(base=11)
  seed, frame = graph_input(_stacked_i420(base=3)), graph_input(expected)
  tensors = [] if case == "array" else [seed, frame]
  before = [metadata(tensor) for tensor in tensors]
  # Arrays and existing dense tensors take the I420 meaning from image_format.
  hint = {"image_format": pn.PixelFormat.I420} if case in ("dense", "array") else {}
  run = graph.build([seed], **hint)
  try:
    assert run.push([frame], **hint)
    result, = run.pull_tensors(10000)
    assert result.is_i420()
    assert _plane_records(result) == _I420_PLANES
    assert result.contiguous().copy_payload_bytes() == expected.tobytes()
  finally:
    run.close()
  assert [metadata(tensor) for tensor in tensors] == before
