# avm-fast

This is a speed-oriented fork of the AVM reference encoder.

**What it is.** Upstream AVM, unmodified in behaviour, plus measured encoder-speed
work. The goal is fewer seconds per encode at equal quality, not a different
bitstream unless a change pays for itself in rate.

**Branch layout.**

| branch | contents |
|---|---|
| `cpu` (current) | upstream AVM at `1cfda4fa48`, plus CPU-side speed work |
| `vulkan` (tag `gpu-port-end`) | the completed GPU port and every GPU measurement, parked |

**What already measured out, so nobody repeats it.**

- A discrete GPU does not speed this encoder up. Batched prediction is 1.6x
  faster than the CPU at 1080p but is ~1% of that encode; at 640x360 the GPU is
  slower per tuple than the CPU's SIMD convolve. Full measurements are in
  `avm_gpu/cuda/README.md` on the `vulkan` branch.
- Speed tables saturate: cpu-used 7-9 are byte-identical to 6 here.
- CPU threading is the one measured win: at 1080p `--threads=16 --row-mt=1
  --tile-columns=1` gives **1.55x** for +2.8% rate (4 tiles: 1.93x for +13.2%).

**Where the time goes** (1080p, 3 frames, cpu-used 8, single thread, 57 s):

```
av2_rd_pick_intra_mode_sb   36.3 s   98.5% of partition time (155,671 picks @ 233 us)
av2_rd_pick_inter_mode_sb    0.5 s    1.3%
loop restoration search      3.6 s
```

So the next target is intra mode RD, profiled before it is touched.

**Measured wins so far.**

| change | speed-up | rate cost | bitstream |
|---|---|---|---|
| hardware CRC-32C in the transform-search cache (`__crc32cd`, arm64) | **+20 %** (17.6-21.0 %, 3 interleaved pairs) | 0 | identical |
| CCSO parameter search: fold `edge_clf` 1 into 0, fuse class derivation into the statistics pass, one finest-band BO histogram per plane (`av2/encoder/pickccso.c`) | **+12.6 %** (12.4-12.8 %, 3 interleaved pairs) | 0 | identical |

That one came from a real function profile (`xctrace`): `av2_tx_cache_hash_c` was
7.8 % of the encode, hashing every residual block with a bit-by-bit software
CRC-32C (64 iterations per 8 bytes). ARMv8.1-A has the same CRC in hardware, as
x86 does in SSE4.2.

The CCSO one came from counters rather than sampling. Per plane per frame the
parameter search evaluates all 116 candidates (4 `scale_idx` x [1 BO + 7
`ext_filter_support` x 4 `quant_idx`], no early exit fires on the 720p clip) and
the search re-read the picture **462 times** (217 class passes for `edge_clf` 0,
217 for `edge_clf` 1, 28 for BO - the BO path recomputed once per
`max_band_log2`): `ccso_derive_src_info` 69 ms + `ccso_pre_compute_class_err`
112 ms + `ccso_pre_compute_class_err_bo` 13 ms = 194 ms per plane-frame, of
~425 ms of CCSO search time. Almost none of that is candidate-dependent work:
`edge_clf` 1 is a folding of `edge_clf` 0 (class 0 stays 0, classes 1 and 2 both
become 1, in each dimension), so its classes and statistics are derived from
the `edge_clf` 0 histogram, the sample-class pass is fused into the statistics
pass, and BO keeps one finest-band (64-band) histogram per plane and sums it
down. 462 -> 113 picture traversals per plane per frame, 194 -> 55 ms, same
bitstream. What is left of CCSO is the filtered-reconstruction loop inside the
training iterations (`ccso_try_chroma_filter`, 185 ms/plane-frame): that is
where the next CCSO win is, not in the statistics.

**Profile after the fix** (720p, 4 frames, 13,088 samples - flat, no hotspot):

```
2.8% fwd_txfm_dct2_size32_c      2.1% av2_convolve_symmetric_highbd_c
2.1% _platform_memmove           1.9% av2_ccso_param_search
1.8% ccso_pre_compute_class_err  1.7% av2_highbd_dr_prediction_z2_idif_c
1.3% av2_highbd_quantize_fp_facade  1.2% cal_filter_support
```

Rejected on measurement (do not retry): NEON 8-bit intra predictors (0.5 % wall,
store-bound), allocator arena (2 %), transform-tool pruning (IST off: +2 %
BD-rate and slower in QP mode), and forcing all SIMD off changes nothing -
the encoder is not bound by vectorisable kernels.

**Build (CPU only, no GPU needed):**

```
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DAV2_ENABLE_CUDA=0
cmake --build build-cpu -j $(nproc) --target avmenc
```


## Building

### Prerequisites

 1. [CMake](https://cmake.org) version 3.16 or higher.
 2. [Git](https://git-scm.com/).
 3. [Perl](https://www.perl.org/).
 4. For x86 targets, [yasm](https://www.tortall.net/projects/yasm/releases/), which is preferred, or a
    recent version of [nasm](http://www.nasm.us/). If you download yasm with
    the intention to work with Visual Studio, please download win32.exe or
    win64.exe and rename it into yasm.exe. DO NOT download or use vsyasm.exe.
 5. Building the documentation requires
   [doxygen version 1.8.10 or newer](http://doxygen.org).
 6. Building the unit tests requires [Python](https://www.python.org/).

### Get the code

The AVM project source code is stored in the Alliance of Open Media’s Github [repository](https://github.com/AOMediaCodec/avm.git). To get the code,
~~~
    $ git clone https://github.com/AOMediaCodec/avm.git
    # By default, the above command stores the source in the avm directory:
    $ cd avm
~~~

### Basic build

CMake replaces the configure step typical of many projects. Running CMake will
produce configuration and build files for the currently selected CMake
generator. For most systems the default generator is Unix Makefiles. The basic
form of a makefile build is the following:

~~~
    $ cmake path/to/avm
    $ make
~~~

The above will generate a makefile build that produces the AVM library and
applications for the current host system after the make step completes
successfully. The compiler chosen varies by host platform, but a general rule
applies: On systems where cc and c++ are present in $PATH at the time CMake is
run the generated build will use cc and c++ by default.

### Configuration options

The AVM codec library has a great many configuration options. These come in two
varieties:

 1. Build system configuration options. These have the form `ENABLE_FEATURE`.
 2. AVM codec configuration options. These have the form `CONFIG_FEATURE`.

Both types of options are set at the time CMake is run. The following example
enables ccache and disables the AVM encoder:

~~~
    $ cmake path/to/avm -DENABLE_CCACHE=1 -DCONFIG_MULTITHREAD=0
    $ make
~~~

The available configuration options are too numerous to list here. Build system
configuration options can be found at the top of the CMakeLists.txt file found
in the root of the AVM repository, and AVM codec configuration options can
currently be found in the file `cmake/avm_config_defaults.cmake`.

### Dylib builds

A dylib (shared object) build of the AVM codec library can be enabled via the
CMake built in variable `BUILD_SHARED_LIBS`:

~~~
    $ cmake path/to/avm -DBUILD_SHARED_LIBS=1
    $ make
~~~

This is currently only supported on non-Windows targets.

### Debugging

Depending on the generator used there are multiple ways of going about
debugging AVM components. For single configuration generators like the Unix
Makefiles generator, setting `CMAKE_BUILD_TYPE` to Debug is sufficient:

~~~
    $ cmake path/to/avm -DCMAKE_BUILD_TYPE=Debug
~~~

For Xcode, mainly because configuration controls for Xcode builds are buried two
configuration windows deep and must be set for each subproject within the Xcode
IDE individually, `CMAKE_CONFIGURATION_TYPES` should be set to Debug:

~~~
    $ cmake path/to/avm -G Xcode -DCMAKE_CONFIGURATION_TYPES=Debug
~~~

For Visual Studio the in-IDE configuration controls should be used. Simply set
the IDE project configuration to Debug to allow for stepping through the code.

In addition to the above it can sometimes be useful to debug only C and C++
code. To disable all assembly code and intrinsics set `AVM_TARGET_CPU` to
generic at generation time:

~~~
    $ cmake path/to/avm -DAVM_TARGET_CPU=generic
~~~

### Cross compiling

For the purposes of building the AVM codec and applications, relative to the scope of this guide,
all builds for architectures differing from the native host architecture will be considered cross compiles.
The AVM CMake build handles cross compiling via the use of toolchain files included in the AVM repository.
The available toolchain files can be found at cmake folder in the AVM repository.
The following example demonstrates use of the x86-linux.cmake toolchain file on a x86_64 linux host:

~~~
    $ cmake path/to/avm \
      -DCMAKE_TOOLCHAIN_FILE=path/to/avm/cmake/toolchains/x86-linux.cmake
    $ make
~~~

### Sanitizers

Sanitizer integration is built-in to the CMake build system. To enable a
sanitizer, add `-DSANITIZE=<type>` to the CMake command line. For example, to
enable address sanitizer:

~~~
    $ cmake path/to/avm -DSANITIZE=address
    $ make
~~~

Sanitizers available vary by platform, target, and compiler. Consult your
compiler documentation to determine which, if any, are available.

### Microsoft Visual Studio builds

Building the AVM codec library in Microsoft Visual Studio is supported. Visual
Studio 2019 (16.7) or later is required. The following example demonstrates
generating projects and a solution for the Microsoft IDE:

~~~
    # This does not require a bash shell; Command Prompt (cmd.exe) is fine.
    # This assumes the build host is a Windows x64 computer.

    # To build with Visual Studio 2019 for the x64 target:
    $ cmake path/to/avm -G "Visual Studio 16 2019"
    $ cmake --build .

    # To build with Visual Studio 2019 for the 32-bit x86 target:
    $ cmake path/to/avm -G "Visual Studio 16 2019" -A Win32
    $ cmake --build .
~~~

NOTE: The build system targets Windows 7 or later by compiling files with
`-D_WIN32_WINNT=0x0601`.

### Xcode builds

Building the AVM codec library in Xcode is supported. The following example
demonstrates generating an Xcode project:

~~~
    $ cmake path/to/avm -G Xcode
~~~

### Build with VMAF support

After installing
[libvmaf.a](https://github.com/Netflix/vmaf/blob/master/libvmaf/README.md),
you can use it with the encoder:

~~~
    $ cmake path/to/avm -DCONFIG_TUNE_VMAF=1
~~~

Please note that the default VMAF model
will be used unless you set the following flag when running the encoder:

~~~
    # --vmaf-model-path=path/to/model
~~~

## Testing

### Testing basics

There are several methods of testing the AVM codec. All of these methods require
the presence of the AVM source code and a working build of the AVM library and
applications.

#### 1. Unit tests:

The unit tests can be run at build time:

~~~
    # Before running the make command the LIBAVM_TEST_DATA_PATH environment
    # variable should be set to avoid downloading the test files to the
    # cmake build configuration directory.
    $ cmake path/to/avm
    # Note: The AVM CMake build creates many test targets. Running make
    # with multiple jobs will speed up the test run significantly.
    $ make runtests
~~~

#### 2. Example tests:

The example tests require a bash shell and can be run in the following manner:

~~~
    # See the note above about LIBAVM_TEST_DATA_PATH above.
    $ cmake path/to/avm
    $ make
    # It's best to build the testdata target using many make jobs.
    # Running it like this will verify and download (if necessary)
    # one at a time, which takes a while.
    $ make testdata
    $ path/to/avm/test/examples.sh --bin-path examples
~~~

### Downloading the test data

The fastest and easiest way to obtain the test data is to use CMake to generate
a build using the Unix Makefiles generator, and then to build only the testdata
rule:

~~~
    $ cmake path/to/avm -G "Unix Makefiles"
    # 28 is used because there are 28 test files as of this writing.
    $ make -j28 testdata
~~~

The above make command will only download and verify the test data.

### Sharded testing

The AVM codec library unit tests are built upon gtest which supports sharding of test jobs.
Sharded tests can be achieved as follows for example:

~~~
   # Set the environment variable GTEST_TOTAL_SHARDS to control the number of
   # shards.
   $ export GTEST_TOTAL_SHARDS=10
   # (GTEST shard indexing is 0 based).
   $ seq 0 $(( $GTEST_TOTAL_SHARDS - 1 )) \
       | xargs -n 1 -P 0 -I{} env GTEST_SHARD_INDEX={} ./test_libavm
~~~

To create a test shard for each CPU core available on the current system set
`GTEST_TOTAL_SHARDS` to the number of CPU cores on your system minus one.
The maximum number of test targets that can run concurrently is determined by
the number of CPUs on the system where the build is configured as detected by
CMake. A system with 24 cores can run 24 test shards using a value of 24 with
the `-j` parameter. When CMake is unable to detect the number of cores 10 shards
is the default maximum value.

### Common Test Conditions (CTC)

CTC document can be found [here](https://aomedia.org/docs/CWG-G082_AV2_CTC_v9.pdf) and
CTC sequences can be obtained from [here](https://media.xiph.org/video/aomctc/test_set/).

## Coding style

We are using the Google C Coding Style defined by the
[Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html).

The coding style used by this project is enforced with `clang-format` and
`cmake-format`.

- `clang-format` can be installed with your system's package manager, or directly
from [llvm.org](http://llvm.org/releases/download.html). For best results, your
version should match the one used by Github Actions, noted as a comment in
[.clang-format](https://github.com/AOMediaCodec/avm/blob/main/.clang-format).

- `cmake-format` can be obtained by installing
[cmakelang](https://pypi.org/project/cmakelang/). Again, for best results, your
version should match the one used by Github Actions, noted as a comment in
[.cmake-format.py](https://github.com/AOMediaCodec/avm/blob/main/.cmake-format.py)


Before pushing changes for review, format your code using the tools above.

We recommend automating the formatting by adding a
[pre-commit hook](https://git-scm.com/docs/githooks#_pre_commit) at
`.git/hooks/pre-commit`. An example pre-commit hook is provided below:

~~~
#!/bin/bash
# Replace 'VERSION' below to match clang-format version in `.clang-format` file.
CLANG_FORMAT_PATH=/usr/lib/llvm-VERSION/bin
CMAKE_FORMAT_PATH=${HOME}/.local/bin/

echo "Applying clang-format ..."
for file in $(git diff-index --cached --name-only HEAD -- "*.[hc]pp" "*.cc" "*.[ch]") ; do
  ${CLANG_FORMAT_PATH}/clang-format -i --style=file ${file}
  git add ${file}
  echo "Formatted file: $file"
done
echo "Done."

echo "Applying cmake-format ..."
for file in $(git diff-index --cached --name-only HEAD -- '*.cmake' CMakeLists.txt) ; do
  ${CMAKE_FORMAT_PATH}/cmake-format -i ${file}
  git add ${file}
  echo "Formatted file: $file"
done
echo "Done."
~~~

## Submitting patches

We manage the submission of patches using Github's
[pull request](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/about-pull-requests) process.
This tool implements a workflow on top of the Git version control system to ensure that
all changes get peer reviewed and tested prior to their distribution.
If you are not able to submit an PR, please contact SW coordinators to make sure necessary
contributor agreements are signed for the AOMedia Project.

- Follow the one-time set-up steps as detailed [here](https://github.com/AOMediaCodec/avm/wiki/AVM:-Software-Development-Workflow#1-one-time-setup).
- For pushing your code modifications, follow the steps detailed [here](https://github.com/AOMediaCodec/avm/wiki/AVM:-Software-Development-Workflow#2-develop-a-tool--feature--bugfix-in-your-fork).
- Once the code is pushed into a branch, create a pull request as detailed [here](https://github.com/AOMediaCodec/avm/wiki/AVM:-Software-Development-Workflow#3-create-a-pull-request-pr).
    - The code review, approval and Github Actions will be initiated after the PR is created.
    - Once the PR is approved, the software co-ordinators will merge the PR to the main branch.

Follow the pull request page to check the status of the changes, review comments etc.

## Branches

- `main` branch is the default and stable branch.
- `av2-enc` is an active development branch for encoder optimization work. It
  is generally ahead of main branch containing more recent optimizations but
  maybe less stable.

Changes are brought in from `av2-enc` branch to `main` branch periodicaly after
more thorough testing.

## Support

This library is an open source project supported by its community.
Please email https://aomedia.org/contact/ for help.

## Bug reports

Bug reports can be filed in the Alliance for Open Media
[Github issue tracker](https://github.com/AOMediaCodec/avm/issues).
