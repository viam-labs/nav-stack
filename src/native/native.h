/* Shared by SLAM's C routines, which build into one library (build.sh). */
#ifndef NAV_NATIVE_H
#define NAV_NATIVE_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/* Bumped whenever a function is added or removed, or a signature or the
 * meaning of a parameter changes. The Python loader refuses a library that
 * reports another number. (A test builds one with -DNAV_NATIVE_ABI=99.) */
#ifndef NAV_NATIVE_ABI
#define NAV_NATIVE_ABI 3
#endif

#endif
