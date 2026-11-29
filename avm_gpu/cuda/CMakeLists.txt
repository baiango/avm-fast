#
# Copyright (c) 2021, Alliance for Open Media. All rights reserved
#
# This source code is subject to the terms of the BSD 3-Clause Clear License and
# the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
# License was not distributed with this source code in the LICENSE file, you
# can obtain it at aomedia.org/license/software-license/bsd-3-c-c/.  If the
# Alliance for Open Media Patent License 1.0 was not distributed with this
# source code in the PATENTS file, you can obtain it at
# aomedia.org/license/patent-license/.
#
if(NOT AV2_ENABLE_CUDA)
  return()
endif()

# The host side is C11 and talks to the CUDA *Driver* API, so the kernels are
# compiled ahead of time to PTX by nvcc and loaded by path, exactly like the
# Vulkan backend loads SPIR-V. PTX (not cubin) so the driver picks the right
# translation for whichever card runs it.
find_program(
  AVM_GPU_NVCC
  NAMES nvcc
  HINTS "${CUDA_HOME}/bin" /usr/local/cuda/bin
  REQUIRED)
find_path(AVM_GPU_CUDA_INCLUDE_DIR cuda.h HINTS "${CUDA_HOME}/include"
          /usr/local/cuda/include REQUIRED)
find_library(AVM_GPU_CUDA_LIBRARY NAMES cuda REQUIRED)
# CUDA 13 supports compute_75 and newer; PTX for a virtual architecture is
# JIT-compiled by the driver, so one build covers Ampere and later.
set(AVM_GPU_CUDA_ARCH
    "compute_75"
    CACHE STRING "Virtual architecture the kernels are compiled for (PTX)")

set(AVM_GPU_CUDA_PTX_DIR "${CMAKE_CURRENT_BINARY_DIR}")
set(AVM_GPU_KERNEL_NAMES sad variance cdef deblock ccso intra inter blend itxfm txfm pcwiener pcwcls warp motion_field field)
set(AVM_GPU_CUDA_PTX_ALL "")
foreach(name ${AVM_GPU_KERNEL_NAMES})
  set(ptx "${AVM_GPU_CUDA_PTX_DIR}/${name}.ptx")
  add_custom_command(
    OUTPUT "${ptx}"
    COMMAND
      "${AVM_GPU_NVCC}" -ptx -std=c++17 -arch=${AVM_GPU_CUDA_ARCH}
      "${CMAKE_CURRENT_SOURCE_DIR}/kernels/${name}.cu" -o "${ptx}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/${name}.cu"
    COMMENT "avm_gpu cuda: ${name}.cu -> ${name}.ptx"
    VERBATIM)
  list(APPEND AVM_GPU_CUDA_PTX_ALL "${ptx}")
  set(AVM_GPU_CUDA_${name}_PTX "${ptx}")
endforeach()
add_custom_target(avm_gpu_cuda_kernels DEPENDS ${AVM_GPU_CUDA_PTX_ALL})

add_library(
  avm_gpu_cuda STATIC "${CMAKE_CURRENT_SOURCE_DIR}/cuda_ctx.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/cuda_sad.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/cuda_var.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/cuda_cdef.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/cuda_deblock.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/cuda_ccso.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/cuda_intra.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/../intra_edges.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/../hook_live.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/cuda_inter.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/cuda_itxfm.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/../txfm_common.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/cuda_txfm.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/cuda_pcwiener.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/cuda_warp.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/hook_sad.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/hook_field.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/hook_var.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/hook_intra.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/hook_ccso.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/hook_cdef.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/hook_deblock.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/hook_itxfm.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/hook_lr.c"
                      "${CMAKE_CURRENT_SOURCE_DIR}/hook_inter.c")
target_include_directories(
  avm_gpu_cuda PUBLIC "${AVM_ROOT}" "${AVM_GPU_CUDA_INCLUDE_DIR}"
                      "${CMAKE_CURRENT_SOURCE_DIR}/../include")
target_compile_definitions(
  avm_gpu_cuda
  PRIVATE AVM_GPU_CUDA_SAD_PTX_PATH="${AVM_GPU_CUDA_sad_PTX}"
          AVM_GPU_CUDA_VARIANCE_PTX_PATH="${AVM_GPU_CUDA_variance_PTX}"
          AVM_GPU_CUDA_CDEF_PTX_PATH="${AVM_GPU_CUDA_cdef_PTX}"
          AVM_GPU_CUDA_DEBLOCK_PTX_PATH="${AVM_GPU_CUDA_deblock_PTX}"
          AVM_GPU_CUDA_CCSO_PTX_PATH="${AVM_GPU_CUDA_ccso_PTX}"
          AVM_GPU_CUDA_INTRA_PTX_PATH="${AVM_GPU_CUDA_intra_PTX}"
          AVM_GPU_CUDA_INTER_PTX_PATH="${AVM_GPU_CUDA_inter_PTX}"
          AVM_GPU_CUDA_BLEND_PTX_PATH="${AVM_GPU_CUDA_blend_PTX}"
          AVM_GPU_CUDA_ITXFM_PTX_PATH="${AVM_GPU_CUDA_itxfm_PTX}"
          AVM_GPU_CUDA_TXFM_PTX_PATH="${AVM_GPU_CUDA_txfm_PTX}"
          AVM_GPU_CUDA_PCWIENER_PTX_PATH="${AVM_GPU_CUDA_pcwiener_PTX}"
          AVM_GPU_CUDA_PCWCLS_PTX_PATH="${AVM_GPU_CUDA_pcwcls_PTX}"
          AVM_GPU_CUDA_WARP_PTX_PATH="${AVM_GPU_CUDA_warp_PTX}"
          AVM_GPU_CUDA_FIELD_PTX_PATH="${AVM_GPU_CUDA_field_PTX}")
target_link_libraries(avm_gpu_cuda PUBLIC "${AVM_GPU_CUDA_LIBRARY}")
add_dependencies(avm_gpu_cuda avm_gpu_cuda_kernels)

if(TARGET avm)
  target_link_libraries(avm PUBLIC avm_gpu_cuda)
endif()

# Core AVM files call the avm_gpu_hook_*() seams when built with AVM_GPU_HOOKS.
# Only the targets whose call sites have a CUDA seam are listed: everything else
# stays on the CPU until its seam is ported (avm_dsp carries SAD and variance
# today; the av2 targets are added back as the remaining seams land).
foreach (avm_gpu_hook_target avm_dsp_common avm_dsp_encoder
                             avm_av2_common avm_av2_encoder avm_av2_decoder
                             avm_rtcd)
  if(TARGET ${avm_gpu_hook_target})
    target_compile_definitions(${avm_gpu_hook_target} PRIVATE AVM_GPU_HOOKS=1)
    if(avm_gpu_hook_target STREQUAL "avm_rtcd")
      # Only lower variance entries to C when the seam may actually take them
      # (see gpu_variance_rtcd_internal).
      target_compile_definitions(${avm_gpu_hook_target}
                                 PRIVATE AVM_GPU_CUDA_BACKEND=1)
    endif()
    target_include_directories(${avm_gpu_hook_target} PRIVATE
                               "${CMAKE_CURRENT_SOURCE_DIR}/../include")
  endif()
endforeach()

# The SAD and variance seams live in avm_dsp/sad.c and avm_dsp/variance.c, and a
# target-level definition did not reach them (they are compiled by more than one
# archive), so the flag goes on the files themselves.
set_source_files_properties(
  "${AVM_ROOT}/avm_dsp/sad.c" "${AVM_ROOT}/avm_dsp/variance.c"
  PROPERTIES COMPILE_DEFINITIONS AVM_GPU_HOOKS=1)

if(ENABLE_TESTS)
  add_executable(avm_gpu_cuda_sad_test
                 "${CMAKE_CURRENT_SOURCE_DIR}/test/cuda_sad_test.c")
  target_link_libraries(avm_gpu_cuda_sad_test PRIVATE avm_gpu_cuda avm)
  add_test(NAME avm_gpu_cuda_sad_test COMMAND avm_gpu_cuda_sad_test)
  set_tests_properties(avm_gpu_cuda_sad_test PROPERTIES SKIP_RETURN_CODE 77)

  # M2 prototype: N independent diamond searches in one dispatch.
  add_executable(avm_gpu_cuda_diamond_test
                 "${CMAKE_CURRENT_SOURCE_DIR}/test/cuda_diamond_test.c")
  target_link_libraries(avm_gpu_cuda_diamond_test PRIVATE avm_gpu_cuda avm)
  target_compile_definitions(
    avm_gpu_cuda_diamond_test
    PRIVATE AVM_GPU_CUDA_SAD_PTX_PATH="${AVM_GPU_CUDA_sad_PTX}")
  add_test(NAME avm_gpu_cuda_diamond_test COMMAND avm_gpu_cuda_diamond_test)
  set_tests_properties(avm_gpu_cuda_diamond_test PROPERTIES
                       SKIP_RETURN_CODE 77)

  # M2 measurement: a whole frame's integer-pel motion field in one dispatch
  # (or one per 128x128 superblock), timed against the CPU's own SAD loop.
  add_executable(avm_gpu_cuda_motion_field_test
                 "${CMAKE_CURRENT_SOURCE_DIR}/test/cuda_motion_field_test.c")
  target_link_libraries(avm_gpu_cuda_motion_field_test PRIVATE avm_gpu_cuda avm)
  target_compile_definitions(
    avm_gpu_cuda_motion_field_test
    PRIVATE AVM_GPU_CUDA_MF_PTX_PATH="${AVM_GPU_CUDA_motion_field_PTX}")
  add_test(NAME avm_gpu_cuda_motion_field_test
           COMMAND avm_gpu_cuda_motion_field_test)
  set_tests_properties(avm_gpu_cuda_motion_field_test PROPERTIES
                       SKIP_RETURN_CODE 77)

  add_executable(avm_gpu_cuda_var_test
                 "${CMAKE_CURRENT_SOURCE_DIR}/test/cuda_var_test.c")
  target_link_libraries(avm_gpu_cuda_var_test PRIVATE avm_gpu_cuda avm)
  add_test(NAME avm_gpu_cuda_var_test COMMAND avm_gpu_cuda_var_test)
  set_tests_properties(avm_gpu_cuda_var_test PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(avm_gpu_cuda_cdef_test
                 "${CMAKE_CURRENT_SOURCE_DIR}/test/cuda_cdef_test.c")
  target_link_libraries(avm_gpu_cuda_cdef_test PRIVATE avm_gpu_cuda avm)
  add_test(NAME avm_gpu_cuda_cdef_test COMMAND avm_gpu_cuda_cdef_test)
  set_tests_properties(avm_gpu_cuda_cdef_test PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(avm_gpu_cuda_deblock_test
                 "${CMAKE_CURRENT_SOURCE_DIR}/test/cuda_deblock_test.c")
  target_link_libraries(avm_gpu_cuda_deblock_test PRIVATE avm_gpu_cuda avm)
  add_test(NAME avm_gpu_cuda_deblock_test COMMAND avm_gpu_cuda_deblock_test)
  set_tests_properties(avm_gpu_cuda_deblock_test PROPERTIES SKIP_RETURN_CODE
                                                        77)

  add_executable(avm_gpu_cuda_ccso_test
                 "${CMAKE_CURRENT_SOURCE_DIR}/test/cuda_ccso_test.c")
  target_link_libraries(avm_gpu_cuda_ccso_test PRIVATE avm_gpu_cuda avm)
  add_test(NAME avm_gpu_cuda_ccso_test COMMAND avm_gpu_cuda_ccso_test)
  set_tests_properties(avm_gpu_cuda_ccso_test PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(avm_gpu_cuda_intra_test
                 "${CMAKE_CURRENT_SOURCE_DIR}/test/cuda_intra_test.c")
  target_link_libraries(avm_gpu_cuda_intra_test PRIVATE avm_gpu_cuda avm)
  add_test(NAME avm_gpu_cuda_intra_test COMMAND avm_gpu_cuda_intra_test)
  set_tests_properties(avm_gpu_cuda_intra_test PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(avm_gpu_cuda_inter_test
                 "${CMAKE_CURRENT_SOURCE_DIR}/test/cuda_inter_test.c")
  target_link_libraries(avm_gpu_cuda_inter_test PRIVATE avm_gpu_cuda avm)
  add_test(NAME avm_gpu_cuda_inter_test COMMAND avm_gpu_cuda_inter_test)
  set_tests_properties(avm_gpu_cuda_inter_test PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(avm_gpu_cuda_itxfm_test
                 "${CMAKE_CURRENT_SOURCE_DIR}/test/cuda_itxfm_test.c")
  target_link_libraries(avm_gpu_cuda_itxfm_test PRIVATE avm_gpu_cuda avm)
  add_test(NAME avm_gpu_cuda_itxfm_test COMMAND avm_gpu_cuda_itxfm_test)
  set_tests_properties(avm_gpu_cuda_itxfm_test PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(avm_gpu_cuda_txfm_test
                 "${CMAKE_CURRENT_SOURCE_DIR}/test/cuda_txfm_test.c")
  target_link_libraries(avm_gpu_cuda_txfm_test PRIVATE avm_gpu_cuda avm)
  add_test(NAME avm_gpu_cuda_txfm_test COMMAND avm_gpu_cuda_txfm_test)
  set_tests_properties(avm_gpu_cuda_txfm_test PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(avm_gpu_cuda_warp_test
                 "${CMAKE_CURRENT_SOURCE_DIR}/test/cuda_warp_test.c")
  target_link_libraries(avm_gpu_cuda_warp_test PRIVATE avm_gpu_cuda avm)
  add_test(NAME avm_gpu_cuda_warp_test COMMAND avm_gpu_cuda_warp_test)
  set_tests_properties(avm_gpu_cuda_warp_test PROPERTIES SKIP_RETURN_CODE 77)

  foreach(name pcwiener_test pcwiener_filter_test)
    add_executable(avm_gpu_cuda_${name}
                   "${CMAKE_CURRENT_SOURCE_DIR}/test/cuda_${name}.c")
    target_link_libraries(avm_gpu_cuda_${name} PRIVATE avm_gpu_cuda avm)
    add_test(NAME avm_gpu_cuda_${name} COMMAND avm_gpu_cuda_${name})
    set_tests_properties(avm_gpu_cuda_${name} PROPERTIES SKIP_RETURN_CODE 77)
  endforeach()
endif()
