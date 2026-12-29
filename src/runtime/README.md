# Native prediction runtime

The [portable launcher](portable/README.md) selects a worker for the GPU and input. The two Linux wheels ship the workers and their runtime dependencies for each supported SM.

- `a800/native/` contains the original CUDA and C++ sources shared by the worker builds. The directory name reflects their development origin. It contains no benchmark results.
- `portable/native/` contains the materializer, architecture-specific images and build inputs.
- `portable/ode_portable/` contains the launcher and device selection logic.

The Python operator package lives in [opendde_kernel](../opendde_kernel/). See the [installation guide](../../README.md#installation) to run a prebuilt wheel.
