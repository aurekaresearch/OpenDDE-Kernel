#include "geometry.hpp"
#include "recycle.hpp"
// Isolated one-job executable. No dispatcher callbacks to Python.
// The worker family supplies the device limit and its compiled schedule.
#include "job.inc"
#include "night.hpp"
#include "b109_expand.hpp"
static constexpr auto worker_family="large";
static constexpr auto worker_min_free_bytes=65ull<<30;
#include "retire.hpp"
#include "prediction.inc"
