"""Tensor.has_plane is True only for the plane roles its plane records carry.

Each case sets the plane records of a Tensor by hand, with no records, the NV12 roles Y and UV,
the I420 roles Y, U and V, or one Unknown record. has_plane is then asked about all five
PlaneRole members and must be True for the roles in the records and False for the others.

Needs no fixtures.
"""

import pytest

import pyneat as pn

ALL_ROLES = (
    pn.PlaneRole.Unknown,
    pn.PlaneRole.Y,
    pn.PlaneRole.U,
    pn.PlaneRole.V,
    pn.PlaneRole.UV,
)
NO_ROLES = ()
NV12_ROLES = (pn.PlaneRole.Y, pn.PlaneRole.UV)
I420_ROLES = (pn.PlaneRole.Y, pn.PlaneRole.U, pn.PlaneRole.V)
UNKNOWN_ROLES = (pn.PlaneRole.Unknown,)


def _tensor_with_planes(roles):
  planes = []
  for role in roles:
    plane = pn.Plane()
    plane.role = role
    planes.append(plane)
  tensor = pn.Tensor()
  tensor.planes = planes
  return tensor


@pytest.mark.parametrize(
    "roles",
    [NO_ROLES, NV12_ROLES, I420_ROLES, UNKNOWN_ROLES],
    ids=["no_planes", "nv12", "i420", "unknown"],
)
def test_has_plane_is_true_only_for_roles_the_records_carry(roles):
  tensor = _tensor_with_planes(roles)
  for role in ALL_ROLES:
    assert tensor.has_plane(role) is (role in roles), role.name
