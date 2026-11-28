/*
 * Copyright (c) 2021, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at aomedia.org/license/software-license/bsd-3-c-c/.  If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the LICENSE file, you can obtain it at
 * aomedia.org/license/patent-license/.
 */

#ifndef AVM_AVM_GPU_HOOK_LIVE_H_
#define AVM_AVM_GPU_HOOK_LIVE_H_

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Nonzero when the process was started with at least one seam variable set
 * (hook_live.c reads them in a constructor, before any encoding starts).
 *
 * Every seam call site tests this inline. Without it, an inert build paid a
 * cross-translation-unit call on ~20 hot paths (sad, variance, reconstruction,
 * transforms, loop filters): 0.5 s of an 18 s 640x360 encode, measured against
 * a pristine AVM built from the same tree with the hooks compiled out.
 *
 * It is deliberately a *may be enabled* test, not a "this seam is on" test: a
 * call site that skipped the hook would also skip the seam's lazy init, which
 * is what makes the hook run at all. A seam whose own gate declines still pays
 * one call, which its break-even logic is designed for.
 */
extern int avm_gpu_hooks_live;

#if defined(__GNUC__) || defined(__clang__)
#define AVM_GPU_HOOKS_LIVE() (__builtin_expect(avm_gpu_hooks_live != 0, 0))
#else
#define AVM_GPU_HOOKS_LIVE() (avm_gpu_hooks_live != 0)
#endif

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif  // AVM_AVM_GPU_HOOK_LIVE_H_
