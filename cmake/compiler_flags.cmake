#
# Copyright (c) 2021, Alliance for Open Media. All rights reserved
#
# This source code is subject to the terms of the BSD 3-Clause Clear License and
# the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
# License was not distributed with this source code in the LICENSE file, you can
# obtain it at aomedia.org/license/software-license/bsd-3-c-c/.  If the Alliance
# for Open Media Patent License 1.0 was not distributed with this source code in
# the PATENTS file, you can obtain it at aomedia.org/license/patent-license/.
#
if(AVM_BUILD_CMAKE_COMPILER_FLAGS_CMAKE_)
  return()
endif() # AVM_BUILD_CMAKE_COMPILER_FLAGS_CMAKE_
set(AVM_BUILD_CMAKE_COMPILER_FLAGS_CMAKE_ 1)

include(CheckCCompilerFlag)
include(CheckCXXCompilerFlag)
include("${AVM_ROOT}/cmake/compiler_tests.cmake")

# Strings used to cache flags.
set(AVM_C_FLAGS)
set(AVM_CXX_FLAGS)
set(AVM_EXE_LINKER_FLAGS)
set(AVM_FAILED_C_FLAGS)
set(AVM_FAILED_CXX_FLAGS)

# Sets variable named by $out_is_present to YES in the caller's scope when $flag
# is found in the string variable named by $flag_cache. Sets the var to NO
# otherwise.
function(is_flag_present flag_cache flag out_is_present)
  string(FIND "${${flag_cache}}" "${flag}" flag_pos)
  if(${flag_pos} EQUAL -1)
    set(${out_is_present}
        NO
        PARENT_SCOPE)
  else()
    set(${out_is_present}
        YES
        PARENT_SCOPE)
  endif()
endfunction()

# Appends $flag to $flags. Ignores scope via use of FORCE with set() call.
function(append_flag flags flag)
  string(FIND "${${flags}}" "${flag}" found)
  if(${found} EQUAL -1)
    set(${flags}
        "${${flags}} ${flag}"
        CACHE STRING "" FORCE)
  endif()
endfunction()

# Checks C compiler for support of $c_flag. Adds $c_flag to all
# $CMAKE_C_FLAGS_<CONFIG>s stored in AVM_C_CONFIGS when the compile test passes.
# Caches $c_flag in $AVM_C_FLAGS or $AVM_FAILED_C_FLAGS depending on test
# outcome.
function(add_c_flag_if_supported c_flag)
  if(DEBUG_CMAKE_DISABLE_COMPILER_TESTS)
    return()
  endif()

  is_flag_present(AVM_C_FLAGS "${c_flag}" flag_ok)
  is_flag_present(AVM_FAILED_C_FLAGS "${c_flag}" flag_failed)
  if(${flag_ok} OR ${flag_failed})
    return()
  endif()

  unset(C_FLAG_SUPPORTED CACHE)
  message("Checking C compiler flag support for: " ${c_flag})
  check_c_compiler_flag("${c_flag}" C_FLAG_SUPPORTED)

  if(${C_FLAG_SUPPORTED})
    append_flag(AVM_C_FLAGS "${c_flag}")
    foreach(config ${AVM_C_CONFIGS})
      unset(C_FLAG_FOUND)
      append_flag("${config}" "${c_flag}")
    endforeach()
  else()
    append_flag(AVM_FAILED_C_FLAGS "${c_flag}")
  endif()
endfunction()

# Checks C++ compiler for support of $cxx_flag. Adds $cxx_flag to all
# $CMAKE_CXX_FLAGS_<CONFIG>s stored in AVM_CXX_CONFIGS when the compile test
# passes. Caches $cxx_flag in $AVM_CXX_FLAGS or $AVM_FAILED_CXX_FLAGS depending
# on test outcome.
function(add_cxx_flag_if_supported cxx_flag)
  if(DEBUG_CMAKE_DISABLE_COMPILER_TESTS)
    return()
  endif()

  is_flag_present(AVM_CXX_FLAGS "${cxx_flag}" flag_ok)
  is_flag_present(AVM_FAILED_CXX_FLAGS "${cxx_flag}" flag_failed)
  if(${flag_ok} OR ${flag_failed})
    return()
  endif()

  unset(CXX_FLAG_SUPPORTED CACHE)
  message("Checking C++ compiler flag support for: " ${cxx_flag})
  check_cxx_compiler_flag("${cxx_flag}" CXX_FLAG_SUPPORTED)

  if(${CXX_FLAG_SUPPORTED})
    append_flag(AVM_CXX_FLAGS "${cxx_flag}")
    foreach(config ${AVM_CXX_CONFIGS})
      unset(CXX_FLAG_FOUND)
      append_flag("${config}" "${cxx_flag}")
    endforeach()
  else()
    append_flag(AVM_FAILED_CXX_FLAGS "${cxx_flag}")
  endif()
endfunction()

# Convenience method for adding a flag to both the C and C++ compiler command
# lines.
function(add_compiler_flag_if_supported flag)
  add_c_flag_if_supported(${flag})
  add_cxx_flag_if_supported(${flag})
endfunction()

# Checks C compiler for support of $c_flag and terminates generation when
# support is not present.
function(require_c_flag c_flag update_c_flags)
  if(DEBUG_CMAKE_DISABLE_COMPILER_TESTS)
    return()
  endif()

  is_flag_present(AVM_C_FLAGS "${c_flag}" flag_ok)
  if(${flag_ok})
    return()
  endif()

  if(NOT "${AVM_EXE_LINKER_FLAGS}" STREQUAL "")
    avm_push_var(CMAKE_EXE_LINKER_FLAGS "${AVM_EXE_LINKER_FLAGS}")
  endif()

  unset(HAVE_C_FLAG CACHE)
  message("Checking C compiler flag support for: " ${c_flag})
  check_c_compiler_flag("${c_flag}" HAVE_C_FLAG)
  if(NOT HAVE_C_FLAG)
    message(
      FATAL_ERROR "${PROJECT_NAME} requires support for C flag: ${c_flag}.")
  endif()

  if(NOT "${AVM_EXE_LINKER_FLAGS}" STREQUAL "")
    avm_pop_var(CMAKE_EXE_LINKER_FLAGS)
  endif()

  append_flag(AVM_C_FLAGS "${c_flag}")
  if(update_c_flags)
    foreach(config ${AVM_C_CONFIGS})
      set(${config}
          "${${config}} ${c_flag}"
          CACHE STRING "" FORCE)
    endforeach()
  endif()
endfunction()

# Checks CXX compiler for support of $cxx_flag and terminates generation when
# support is not present.
function(require_cxx_flag cxx_flag update_cxx_flags)
  if(DEBUG_CMAKE_DISABLE_COMPILER_TESTS)
    return()
  endif()

  is_flag_present(AVM_CXX_FLAGS "${cxx_flag}" flag_ok)
  if(${flag_ok})
    return()
  endif()

  if(NOT "${AVM_EXE_LINKER_FLAGS}" STREQUAL "")
    avm_push_var(CMAKE_EXE_LINKER_FLAGS "${AVM_EXE_LINKER_FLAGS}")
  endif()

  unset(HAVE_CXX_FLAG CACHE)
  message("Checking C compiler flag support for: " ${cxx_flag})
  check_cxx_compiler_flag("${cxx_flag}" HAVE_CXX_FLAG)
  if(NOT HAVE_CXX_FLAG)
    message(
      FATAL_ERROR "${PROJECT_NAME} requires support for C flag: ${cxx_flag}.")
  endif()

  if(NOT "${AVM_EXE_LINKER_FLAGS}" STREQUAL "")
    avm_pop_var(CMAKE_EXE_LINKER_FLAGS)
  endif()

  append_flag(AVM_CXX_FLAGS "${cxx_flag}")
  if(update_cxx_flags)
    foreach(config ${AVM_CXX_CONFIGS})
      set(${config}
          "${${config}} ${cxx_flag}"
          CACHE STRING "" FORCE)
    endforeach()
  endif()
endfunction()

# Checks for support of $flag by both the C and CXX compilers. Terminates
# generation when support is not present in both compilers.
function(require_compiler_flag flag update_cmake_flags)
  require_c_flag(${flag} ${update_cmake_flags})
  require_cxx_flag(${flag} ${update_cmake_flags})
endfunction()

# Checks only non-MSVC targets for support of $c_flag and terminates generation
# when support is not present.
function(require_c_flag_nomsvc c_flag update_c_flags)
  if(NOT MSVC)
    require_c_flag(${c_flag} ${update_c_flags})
  endif()
endfunction()

# Checks only non-MSVC targets for support of $cxx_flag and terminates
# generation when support is not present.
function(require_cxx_flag_nomsvc cxx_flag update_cxx_flags)
  if(NOT MSVC)
    require_cxx_flag(${cxx_flag} ${update_cxx_flags})
  endif()
endfunction()

# Checks only non-MSVC targets for support of $flag by both the C and CXX
# compilers. Terminates generation when support is not present in both
# compilers.
function(require_compiler_flag_nomsvc flag update_cmake_flags)
  require_c_flag_nomsvc(${flag} ${update_cmake_flags})
  require_cxx_flag_nomsvc(${flag} ${update_cmake_flags})
endfunction()

# Adds $preproc_def to C compiler command line (as -D$preproc_def) if not
# already present.
function(add_c_preproc_definition preproc_def)
  set(preproc_def "-D${preproc_def}")
  is_flag_present(AVM_C_FLAGS "${preproc_def}" flag_cached)
  if(${flag_cached})
    return()
  endif()

  foreach(config ${AVM_C_CONFIGS})
    set(${config}
        "${${config}} ${preproc_def}"
        CACHE STRING "" FORCE)
  endforeach()
endfunction()

# Adds $preproc_def to CXX compiler command line (as -D$preproc_def) if not
# already present.
function(add_cxx_preproc_definition preproc_def)
  set(preproc_def "-D${preproc_def}")
  is_flag_present(AVM_CXX_FLAGS "${preproc_def}" flag_cached)
  if(${flag_cached})
    return()
  endif()

  foreach(config ${AVM_CXX_CONFIGS})
    set(${config}
        "${${config}} ${preproc_def}"
        CACHE STRING "" FORCE)
  endforeach()
endfunction()

# Adds $preproc_def to C and CXX compiler command line (as -D$preproc_def) if
# not already present.
function(add_preproc_definition preproc_def)
  add_c_preproc_definition(${preproc_def})
  add_cxx_preproc_definition(${preproc_def})
endfunction()

# Adds $flag to assembler command line.
function(append_as_flag flag)
  is_flag_present(AVM_AS_FLAGS "${flag}" flag_cached)
  if(${flag_cached})
    return()
  endif()
  append_flag(AVM_AS_FLAGS "${flag}")
endfunction()

# Adds $flag to the C compiler command line.
function(append_c_flag flag)
  is_flag_present(AVM_C_FLAGS "${flag}" flag_cached)
  if(${flag_cached})
    return()
  endif()

  foreach(config ${AVM_C_CONFIGS})
    append_flag(${config} "${flag}")
  endforeach()
endfunction()

# Adds $flag to the CXX compiler command line.
function(append_cxx_flag flag)
  is_flag_present(AVM_CXX_FLAGS "${flag}" flag_cached)
  if(${flag_cached})
    return()
  endif()

  foreach(config ${AVM_CXX_CONFIGS})
    append_flag(${config} "${flag}")
  endforeach()
endfunction()

# Adds $flag to the C and CXX compiler command lines.
function(append_compiler_flag flag)
  append_c_flag(${flag})
  append_cxx_flag(${flag})
endfunction()

# Adds $flag to the executable linker command line when not present.
function(append_exe_linker_flag flag)
  is_flag_present(AVM_EXE_LINKER_FLAGS "${flag}" flag_cached)
  if(${flag_cached})
    return()
  endif()

  append_flag(AVM_EXE_LINKER_FLAGS "${flag}")
  foreach(config ${AVM_EXE_LINKER_CONFIGS})
    append_flag(${config} "${flag}")
  endforeach()
endfunction()

# Adds $flag to the link flags for $target.
function(append_link_flag_to_target target flag)
  unset(target_link_flags)
  get_target_property(target_link_flags ${target} LINK_FLAGS)

  if(target_link_flags)
    is_flag_present(target_link_flags "${flag}" flag_found)
    if(${flag_found})
      return()
    endif()
    set(target_link_flags "${target_link_flags} ${flag}")
  else()
    set(target_link_flags "${flag}")
  endif()

  set_target_properties(${target} PROPERTIES LINK_FLAGS ${target_link_flags})
endfunction()

# Adds $flag to executable linker flags, and makes sure C/CXX builds still work.
function(require_linker_flag flag)
  if(DEBUG_CMAKE_DISABLE_COMPILER_TESTS)
    return()
  endif()

  append_exe_linker_flag(${flag})

  unset(c_passed)
  avm_check_c_compiles("LINKER_FLAG_C_TEST(${flag})" "" c_passed)
  unset(cxx_passed)
  avm_check_cxx_compiles("LINKER_FLAG_CXX_TEST(${flag})" "" cxx_passed)

  if(NOT c_passed OR NOT cxx_passed)
    message(FATAL_ERROR "Linker flag test for ${flag} failed.")
  endif()
endfunction()

# Optional compiler/linker optimization for the AVM libraries.
#
# AVM_SAMPLE_PROFILE points to a symbolized LLVM sample profile consumed with
# -fprofile-sample-use on the AVM targets only (measurement knob; empty=off).
# ThinLTO needs the profile at link codegen as well, so the option is also
# propagated through avm/avm_static PUBLIC link options.
set(AVM_SAMPLE_PROFILE
    ""
    CACHE STRING
          "Optional LLVM sample profile for -fprofile-sample-use (empty=off).")

# AVM_PGO_ATOMIC_UPDATE selects atomic IR PGO counter updates for
# ENABLE_PGO_GENERATE builds (measurement knob; off by default).
set(AVM_PGO_ATOMIC_UPDATE
    OFF
    CACHE BOOL
          "Use -fprofile-update=atomic for ENABLE_PGO_GENERATE builds.")

# ENABLE_THIN_LTO adds -flto=thin to the AVM object libraries (avm_av2_*,
# avm_dsp_*, avm_scale, avm_rtcd, ...) and to the AVM library link, so
# ThinLTO runs when avmenc/avmdec/tests link libavm. The flag is deliberately
# not added to global CMAKE_*_FLAGS: third-party static libraries (TFLite,
# XNNPACK, libyuv, ...) are compiled with their upstream non-LTO flags and
# are linked as native objects into the ThinLTO link (mixed native/bitcode
# links are supported by ld64). C/C++ compilers and the final link are
# probed before enabling; FP flags are untouched so the bitstream is
# unchanged.
function(configure_avm_target_options)
  if(ENABLE_THIN_LTO)
    if(MSVC)
      message(FATAL_ERROR "ENABLE_THIN_LTO is not supported with MSVC.")
    endif()
    check_c_compiler_flag("-flto=thin" AVM_HAVE_C_FLTO_THIN)
    check_cxx_compiler_flag("-flto=thin" AVM_HAVE_CXX_FLTO_THIN)
    if(NOT AVM_HAVE_C_FLTO_THIN OR NOT AVM_HAVE_CXX_FLTO_THIN)
      message(
        FATAL_ERROR
          "ENABLE_THIN_LTO=1 requires C and C++ compilers supporting -flto=thin."
      )
    endif()

    foreach(tgt IN LISTS AVM_LIB_TARGETS)
      if(TARGET ${tgt})
        target_compile_options(
          ${tgt} PRIVATE "$<$<COMPILE_LANGUAGE:C,CXX>:-flto=thin>")
      endif()
    endforeach()

    # PUBLIC propagates the LTO link flag to avmenc, avmdec, tests and examples
    # that link avm/avm_static.
    foreach(tgt avm avm_static)
      if(TARGET ${tgt})
        target_link_options(${tgt} PUBLIC "-flto=thin")
      endif()
    endforeach()
  endif()

  if(NOT "${AVM_SAMPLE_PROFILE}" STREQUAL "")
    if(MSVC OR NOT CMAKE_C_COMPILER_ID MATCHES "Clang")
      message(
        FATAL_ERROR "AVM_SAMPLE_PROFILE requires Clang sample-profile use.")
    endif()
    if(NOT EXISTS "${AVM_SAMPLE_PROFILE}" OR IS_DIRECTORY
                                                 "${AVM_SAMPLE_PROFILE}")
      message(
        FATAL_ERROR
          "AVM_SAMPLE_PROFILE does not exist: ${AVM_SAMPLE_PROFILE}.")
    endif()
    message(STATUS "AVM sample-use profile: ${AVM_SAMPLE_PROFILE}")
    foreach(tgt IN LISTS AVM_LIB_TARGETS)
      if(TARGET ${tgt})
        target_compile_options(
          ${tgt} PRIVATE
          "$<$<COMPILE_LANGUAGE:C,CXX>:-fprofile-sample-use=${AVM_SAMPLE_PROFILE}>"
        )
      endif()
    endforeach()
    foreach(tgt avm avm_static)
      if(TARGET ${tgt})
        target_link_options(
          ${tgt} PUBLIC "-fprofile-sample-use=${AVM_SAMPLE_PROFILE}")
      endif()
    endforeach()
  endif()

  if(ENABLE_PGO_GENERATE AND ENABLE_PGO_USE)
    message(
      FATAL_ERROR
        "ENABLE_PGO_GENERATE and ENABLE_PGO_USE are mutually exclusive.")
  endif()
  if(ENABLE_PGO_GENERATE OR ENABLE_PGO_USE)
    if(MSVC OR NOT CMAKE_C_COMPILER_ID MATCHES "Clang")
      message(
        FATAL_ERROR
          "ENABLE_PGO_GENERATE/ENABLE_PGO_USE require Clang with IR PGO.")
    endif()
    unset(AVM_HAVE_C_PGO CACHE)
    unset(AVM_HAVE_CXX_PGO CACHE)
    set(CMAKE_REQUIRED_LINK_OPTIONS "-fprofile-generate")
    check_c_compiler_flag("-fprofile-generate" AVM_HAVE_C_PGO)
    check_cxx_compiler_flag("-fprofile-generate" AVM_HAVE_CXX_PGO)
    unset(CMAKE_REQUIRED_LINK_OPTIONS)
    if(NOT AVM_HAVE_C_PGO OR NOT AVM_HAVE_CXX_PGO)
      message(
        FATAL_ERROR
          "ENABLE_PGO_GENERATE/ENABLE_PGO_USE require -fprofile-generate.")
    endif()

    set(avm_pgo_extra_flag "")
    if(ENABLE_PGO_GENERATE)
      if(AVM_PGO_ATOMIC_UPDATE)
        unset(AVM_HAVE_C_PGO_ATOMIC CACHE)
        check_c_compiler_flag("-fprofile-update=atomic"
                              AVM_HAVE_C_PGO_ATOMIC)
        if(NOT AVM_HAVE_C_PGO_ATOMIC)
          message(
            FATAL_ERROR
              "AVM_PGO_ATOMIC_UPDATE requires -fprofile-update=atomic.")
        endif()
        set(avm_pgo_extra_flag "-fprofile-update=atomic")
        message(STATUS "AVM PGO generate uses atomic counter updates")
      endif()
      if("${AVM_PGO_DIR}" STREQUAL "")
        set(avm_pgo_dir "${CMAKE_BINARY_DIR}/pgo")
      else()
        set(avm_pgo_dir "${AVM_PGO_DIR}")
      endif()
      file(MAKE_DIRECTORY "${avm_pgo_dir}")
      set(avm_pgo_compile_flag "-fprofile-generate=${avm_pgo_dir}")
      set(avm_pgo_link_flag "-fprofile-generate=${avm_pgo_dir}")
      message(STATUS "AVM PGO generate profile directory: ${avm_pgo_dir}")
    else()
      if("${AVM_PGO_PROFILE}" STREQUAL "")
        if("${AVM_PGO_DIR}" STREQUAL "")
          set(avm_pgo_profile "${CMAKE_BINARY_DIR}/pgo/default.profdata")
        else()
          set(avm_pgo_profile "${AVM_PGO_DIR}/default.profdata")
        endif()
      else()
        set(avm_pgo_profile "${AVM_PGO_PROFILE}")
      endif()
      if(NOT EXISTS "${avm_pgo_profile}" OR IS_DIRECTORY
                                                   "${avm_pgo_profile}")
        message(
          FATAL_ERROR
            "ENABLE_PGO_USE=1 requires a merged llvm-profdata profile at "
            "AVM_PGO_PROFILE (${avm_pgo_profile}).")
      endif()
      set(avm_pgo_compile_flag "-fprofile-use=${avm_pgo_profile}")
      set(avm_pgo_link_flag "")
      message(STATUS "AVM PGO use profile: ${avm_pgo_profile}")
    endif()

    foreach(tgt IN LISTS AVM_LIB_TARGETS)
      if(TARGET ${tgt})
        target_compile_options(
          ${tgt} PRIVATE
          "$<$<COMPILE_LANGUAGE:C,CXX>:${avm_pgo_compile_flag}>")
        if(NOT "${avm_pgo_extra_flag}" STREQUAL "")
          target_compile_options(
            ${tgt} PRIVATE
            "$<$<COMPILE_LANGUAGE:C,CXX>:${avm_pgo_extra_flag}>")
        endif()
        if(ENABLE_PGO_USE)
          # Reject profiles whose control-flow hashes no longer match the
          # sources (emitted by the IR PGO frontend on changed hot functions).
          target_compile_options(
            ${tgt} PRIVATE "$<$<COMPILE_LANGUAGE:C,CXX>:-Werror=backend-plugin>"
          )
        endif()
      endif()
    endforeach()

    # PUBLIC propagates the profile runtime link flag to avmenc/avmdec/tests.
    foreach(tgt avm avm_static)
      if(TARGET ${tgt} AND NOT "${avm_pgo_link_flag}" STREQUAL "")
        target_link_options(${tgt} PUBLIC "${avm_pgo_link_flag}")
      endif()
    endforeach()
  endif()
endfunction()

# Appends flags in $AVM_EXTRA_<TYPE>_FLAGS variables to the flags used at build
# time.
function(set_user_flags)

  # Linker flags are handled first because some C/CXX flags require that a
  # linker flag is present at link time.
  if(AVM_EXTRA_EXE_LINKER_FLAGS)
    is_flag_present(AVM_EXE_LINKER_FLAGS "${AVM_EXTRA_EXE_LINKER_FLAGS}"
                    extra_present)
    if(NOT ${extra_present})
      require_linker_flag("${AVM_EXTRA_EXE_LINKER_FLAGS}")
    endif()
  endif()
  if(AVM_EXTRA_AS_FLAGS)

    # TODO(tomfinegan): assembler flag testing would be a good thing to have.
    is_flag_present(AVM_AS_FLAGS "${AVM_EXTRA_AS_FLAGS}" extra_present)
    if(NOT ${extra_present})
      append_flag(AVM_AS_FLAGS "${AVM_EXTRA_AS_FLAGS}")
    endif()
  endif()
  if(AVM_EXTRA_C_FLAGS)
    is_flag_present(AVM_C_FLAGS "${AVM_EXTRA_C_FLAGS}" extra_present)
    if(NOT ${extra_present})
      require_c_flag("${AVM_EXTRA_C_FLAGS}" YES)
    endif()
  endif()
  if(AVM_EXTRA_CXX_FLAGS)
    is_flag_present(AVM_CXX_FLAGS "${AVM_EXTRA_CXX_FLAGS}" extra_present)
    if(NOT ${extra_present})
      require_cxx_flag("${AVM_EXTRA_CXX_FLAGS}" YES)
    endif()
  endif()

  configure_avm_target_options()
endfunction()
