// shim.cpp -- C ABI wrapper around scikit-fmm's travelTimeMarcher so the Rust
// solver can call it without Python/numpy.
//
// Replicates skfmm.pfmm.travel_time with speed == 1 (mode TRAVEL_TIME),
// self_test = false, narrow = 0, periodic = 0.
//
//   phi      : initial condition (e.g. signed distance to the goal), len n
//   flag     : per-cell flag, len n; Mask(3) = masked, Far(0) otherwise
//   speed    : per-cell speed, len n (all 1.0 for distance-like travel time)
//   distance : output buffer, len n (filled in place; unfrozen = DBL_MAX)
//   shape    : grid dimensions (row-major, C order), length ndim
//   dx       : cell size per dimension, length ndim
//   order    : 1 or 2 (skfmm default 2)
//
// Returns the marcher error code (0 ok, 1 unknown, 2 no zero contour), or -1
// on an exception.

#include "base_marcher.h"
#include "travel_time_marcher.h"

extern "C" int arm4r_travel_time(double *phi,
                                 long long *flag,
                                 double *speed,
                                 double *distance,
                                 int ndim,
                                 const int *shape,
                                 const double *dx,
                                 int order)
{
  if (ndim < 1 || ndim > (int)MaximumDimension)
    return 1;

  int sh[MaximumDimension];
  double dxa[MaximumDimension];
  for (int i = 0; i < ndim; ++i)
  {
    sh[i]  = shape[i];
    dxa[i] = dx[i];
  }

  try
  {
    travelTimeMarcher marcher(phi, dxa, flag, distance, ndim, sh,
                              false /*self_test*/, order,
                              speed, 0.0 /*narrow*/, 0 /*periodic*/);
    marcher.march();
    return marcher.getError();
  }
  catch (...)
  {
    return -1;
  }
}
