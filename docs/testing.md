# Testing

## Running a Vortex application

The framework provides a utility script: blackbox.sh under the /ci/ folder for executing applications in the tests tree. It gets copied into the `build` directory with all the environment variables resolved, so you should run it from the `build` directory as follows:
You can query the commandline options of the tool using:

    $ ./ci/blackbox.sh --help

To execute sgemm test program on the simx driver and passing "-n10" as argument to sgemm:

    $ ./ci/blackbox.sh --driver=simx --app=sgemm --args="-n10"

You can execute the same application of a GPU architecture with 2 cores:

    $ ./ci/blackbox.sh --core=2 --driver=simx --app=sgemm --args="-n10"

Blackbox makes the driver on every run; make rebuilds it when a source or a flag changed.

One build tree runs one configuration at a time: a second blackbox.sh in the same tree waits
until the first has ended. To run side by side, pass `--nohup` (builds in a temporary folder) or
configure one build tree per run. For the same reason `pytest ci` refuses pytest-xdist workers (`-n`).

The rule is one build folder per worker; the lock does not cover everything. A direct `make -C tests/... run-simx`
(or any other driver) is locked while it builds the driver, not while it runs: a build with another configuration
that starts then replaces the libraries under it.

Time to build and run a first test on the RTL model of one H100-like SM (4 warps of 32 threads, `wgmma_h100`,
no compiler cache, AMD EPYC 9454 shared with other jobs):

| `THREADS` | seconds | revision |
|---|---|---|
| 16 | 157 | 1862c904b |
| 8 | 214 | 1862c904b |
| 8 | 204 | 8e5d81866 |

If a build takes several times longer, look for `using -j1` in its log: Verilator's C++ compile then ran one file at a time.

## Running Benchmarks

The Vortex test suite is located under the /test/ folder
You can execute the default regression suite by running the following commands at the root folder.

    $ make -C tests/regression run-simx
    $ make -C tests/regression run-rtlsim

You can execute the default opncl suite by running the following commands at the root folder.

    $ make -C tests/opencl run-simx
    $ make -C tests/opencl run-rtlsim

## Creating Your Own Regression Test

Inside `tests/regression` you will find a series of folders which are named based on what they test.
You can view the tests to see which ones have tests similar to what you are trying to create new tests for.
Once you have found a similar baseline, you can copy the folder and rename it to what you are planning to test.
A regression test typically implements the following files:
- ***kernel.cpp*** contains the GPU kernel code.
- ***main.cpp*** contains the host CPU code.
- ***Makefile*** defines the compiler build commands for the CPU and GPU binaries.

`main` returns 0 or 1, never the number of errors: an exit code keeps 8 bits, so 256 errors would read as success. A failing test also prints `FAILED!`; the test runner fails any run whose output contains it, whatever the exit code, so a passing run must not print it.

Sync your build folder: `$ ../configure`

Compile your test: `$ make -C tests/regression/<test-name>`

Run your test: `$ ./ci/blackbox.sh --driver=simx --app=<test-name> --debug`

## Testing without internet access

The `riscv`, `rvc` and `amo:isa-conformance` cases clone riscv-tests from GitHub, and its submodule riscv-test-env. On a machine without internet access, point git to local mirrors of both:

    git config --global protocol.file.allow always
    git config --global url./path/to/riscv-tests.git.insteadOf https://github.com/riscv-software-src/riscv-tests.git
    git config --global url./path/to/riscv-test-env.git.insteadOf https://github.com/riscv/riscv-test-env.git

`RISCV_TESTS_REPO=/path/to/riscv-tests.git` redirects only the main repository; the submodule still needs its `insteadOf` line.

## Old tests

`ci/testcases/retired/` holds old tests that do not run at the moment, such as address translation (`vm`). Its [README](../ci/testcases/retired/README.md) says why and what has to be true before they run again.

## Adding Your Tests to the CI Pipeline
If you are a contributor, then you will need to add tests that integrate into the continuous integration pipeline. Remember, Pull Requests cannot be merged unless new code has tests and existing tests do not regress. Furthermore, if you are contributing a new feature, it is recommended that you add the ability to enable / disable the new feature that you are adding. See more at [CONTRIBUTING.md](../CONTRIBUTING.md) and [continuous_integration.md](continuous_integration.md).