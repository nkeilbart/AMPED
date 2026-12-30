// SPDX-License-Identifier: Apache-2.0
//
// The exchange-correlation module (src/amped/xc), set up so that its functions
// can be called from loops on the device.
//
// The module itself knows nothing about the device layer. Inside AMPED it is
// always included through this header, never directly, so that every file sees
// the same definitions.
#pragma once

#include "amped/device/parallel.hpp"

#ifdef AMPED_XC_FUNCTION
#error "include potential/device_xc.hpp, not the headers of amped/xc"
#endif
#define AMPED_XC_FUNCTION AMPED_DEVICE_FUNCTION

#include "amped/xc/evaluate.hpp"
