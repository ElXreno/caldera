#![forbid(unsafe_code)]

pub mod commands;
pub mod registry;
pub mod service_adapter;

pub use commands::{
    captured_to_golden, cmd_bench, cmd_diff, cmd_inspect, cmd_inspect_args, cmd_oracle, cmd_serve,
    help_text_for, parse_kv_dtype, parse_loop_breaker, parse_thresholds, run_bench_engine,
    run_oracle_verify_engine, top_level_help, version_string,
};
pub use registry::{
    ModelRegistryService, ModelSlotState, RegistryConfig, RegistryModelConfig, ServeConfig,
};
pub use service_adapter::{AuxModelsHost, AuxOnlyService, DeferredEngineService, EngineService};
