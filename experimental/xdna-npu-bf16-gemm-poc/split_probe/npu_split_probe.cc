// Offline split-root compile probe for Loom text models.
// Compiles a command-program root from a multi-provider model source catalog
// (without loading parameters) and prints parameter/sentinel structure.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/tooling/device_util.h"
#include "loom/runtime/command/program.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/host/host.h"
#include "loom/runtime/program/compilation.h"
#include "loom/runtime/program/jit.h"
#include "loom/runtime/program/sources.h"
#include "loom/serve/server/device_configuration.h"
#include "loomc/target/configured.h"
#include "loomc/target/cpu/iree_hal.h"
#include "loomc/target/amdgpu/iree_hal.h"

static void PrintStatus(const char* what, iree_status_t st) {
  std::fprintf(stderr, "%s: ", what);
  iree_status_fprint(stderr, st);
  std::fprintf(stderr, "\n");
  iree_status_ignore(st);
}

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr,
                 "usage: %s <model_dir> <sources_list> <root> [key=value...]\n",
                 argv[0]);
    return 2;
  }
  const std::string model_dir = argv[1];
  const std::string list_path = argv[2];
  const std::string root = argv[3];
  std::vector<std::string> paths;
  {
    std::ifstream f(list_path);
    std::string line;
    while (std::getline(f, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (!line.empty() && line[0] != '#') paths.push_back(line);
    }
  }
  std::vector<iree_string_view_t> providers;
  providers.reserve(paths.size());
  for (const auto& p : paths) {
    providers.push_back(iree_make_string_view(p.data(), p.size()));
  }
  std::fprintf(stderr, "providers=%zu root=%s\n", providers.size(),
               root.c_str());

  std::vector<std::string> keys, values;
  for (int i = 4; i < argc; ++i) {
    std::string arg = argv[i];
    size_t eq = arg.find('=');
    if (eq == std::string::npos) continue;
    keys.push_back(arg.substr(0, eq));
    values.push_back(arg.substr(eq + 1));
  }
  std::vector<loomc_config_binding_t> bindings(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    bindings[i].key = loomc_make_cstring_view(keys[i].c_str());
    bindings[i].value = loomc_make_cstring_view(values[i].c_str());
  }
  const loomc_config_options_t config = {
      bindings.data(), bindings.size(), {}, 0};

  const iree_allocator_t allocator = iree_allocator_system();
  const loomc_iree_hal_target_provider_t* target_providers[] = {
      loomc_cpu_iree_hal_target_provider(),
      loomc_amdgpu_iree_hal_target_provider(),
  };
  const loom_runtime_compiler_options_t compiler_options = {
      loomc_target_environment_create_configured,
      target_providers,
      IREE_ARRAYSIZE(target_providers),
  };
  loom_runtime_host_t* host = nullptr;
  iree_status_t st = loom_runtime_host_create(4, nullptr, &compiler_options,
                                              allocator, &host);
  if (!iree_status_is_ok(st)) {
    PrintStatus("host_create", st);
    return 1;
  }
  loom_serve_device_configuration_t dc = {};
  st = loom_serve_device_configuration_initialize_uri(IREE_SV("amdgpu"),
                                                      allocator, &dc);
  if (!iree_status_is_ok(st)) {
    PrintStatus("device_config", st);
    loom_runtime_host_release(host);
    return 1;
  }
  dc.pools[0].options.elastic = false;
  for (iree_host_size_t i = 0; i < dc.count; ++i) {
    iree_hal_driver_t* driver = nullptr;
    st = iree_hal_driver_registry_acquire_driver(
        iree_hal_available_driver_registry(), IREE_SV("amdgpu"), &driver);
    if (!iree_status_is_ok(st)) {
      PrintStatus("acquire_driver", st);
      return 1;
    }
    dc.options[i].driver = driver;
  }
  loom_runtime_device_group_t* group = nullptr;
  st = loom_runtime_device_group_allocate(host, dc.count, dc.options, allocator,
                                          &group);
  if (!iree_status_is_ok(st)) {
    PrintStatus("group_allocate", st);
    return 1;
  }
  for (iree_host_size_t i = 0; i < dc.pool_count; ++i) {
    loom_runtime_pool_t* pool = nullptr;
    st = loom_runtime_device_group_create_pool(
        group, dc.pools[i].binding, &dc.pools[i].options, &pool);
    if (!iree_status_is_ok(st)) {
      PrintStatus("create_pool", st);
      return 1;
    }
  }
  loom_runtime_device_t* device_owner = loom_runtime_device_group_at(group, 0);
  iree_hal_device_t* device = loom_runtime_device_handle(device_owner);
  iree_hal_queue_t* dispatch = loom_runtime_device_dispatch_queue(device_owner);

  const loom_runtime_sources_t sources = {
      .base_directory = iree_make_string_view(model_dir.data(),
                                              model_dir.size()),
      .count = providers.size(),
      .values = providers.data(),
  };
  loom_runtime_compilation_report_t report = {};
  loom_runtime_jit_t* jit = nullptr;
  st = loom_runtime_jit_create(device, dispatch,
                               loom_runtime_device_host(device_owner), &sources,
                               nullptr, &report, allocator, &jit);
  if (!iree_status_is_ok(st)) {
    PrintStatus("jit_create", st);
    for (iree_host_size_t i = 0; i < report.diagnostic_count; ++i) {
      const auto& d = report.diagnostics[i];
      std::fprintf(stderr, "  [%s] %s:%u:%u %s\n", d.code, d.source, d.line,
                   d.column, d.message);
    }
    return 1;
  }
  loom_runtime_jit_stage_t* stage = nullptr;
  st = loom_runtime_jit_compile(jit, iree_make_string_view(root.data(), root.size()),
                                &config, &stage);
  if (!iree_status_is_ok(st)) {
    PrintStatus("jit_compile", st);
    for (iree_host_size_t i = 0; i < report.diagnostic_count; ++i) {
      const auto& d = report.diagnostics[i];
      std::fprintf(stderr, "  [%s] %s:%u:%u %s\n", d.code, d.source, d.line,
                   d.column, d.message);
    }
    return 1;
  }
  const loom_cmd_program_t* prog = loom_runtime_jit_stage_program(stage);
  if (!prog) {
    std::fprintf(stderr, "compiled stage is not a command program\n");
    return 1;
  }
  std::fprintf(stderr,
               "compiled root=%s commands=%u params=%u fixed_roots=%u "
               "rebindable=%u transient_bytes=%llu executables=%u entries=%u\n",
               root.c_str(), prog->commands.count, prog->parameters.count,
               prog->requirements.fixed_buffer_count,
               prog->requirements.rebindable_binding_count,
               (unsigned long long)prog->requirements.transient.required_byte_length,
               prog->requirements.executable_count,
               prog->requirements.entry_count);
  for (uint32_t i = 0; i < prog->parameters.count; ++i) {
    const auto p = loom_cmd_program_parameter_at(prog, i);
    std::fprintf(stderr, "  param[%u] %.*s fixed=%u off=%llu len=%llu\n", i,
                 (int)p.key.size, p.key.data, p.fixed_buffer_index,
                 (unsigned long long)p.byte_offset,
                 (unsigned long long)p.byte_length);
  }
  for (uint32_t i = 0; i < prog->commands.count; ++i) {
    const auto cmd = loom_cmd_program_command_at(prog, i);
    if (loom_cmd_program_command_kind_base(cmd.kind) !=
        LOOM_CMD_PROGRAM_COMMAND_KIND_TIMESTAMP) {
      continue;
    }
    const auto ref =
        loom_cmd_program_buffer_ref_at(prog, cmd.payload.timestamp.target_buffer_ref);
    std::fprintf(stderr,
                 "  timestamp cmd=%u role=%u root=%u off=%llu len=%llu\n", i,
                 (unsigned)ref.role, ref.root_index,
                 (unsigned long long)ref.byte_offset,
                 (unsigned long long)ref.byte_length);
  }
  loom_runtime_jit_stage_free(stage);
  loom_runtime_jit_release(jit);
  loom_runtime_device_group_free(group);
  loom_runtime_host_release(host);
  return 0;
}
