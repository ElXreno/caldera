#![forbid(unsafe_code)]

use caldera_cli::{
    cmd_bench, cmd_diff, cmd_inspect_args, cmd_oracle, cmd_serve, help_text_for, top_level_help,
    version_string,
};
use std::env;
use std::process::ExitCode;

#[global_allocator]
static GLOBAL_ALLOCATOR: caldera_hal::HostAllocator = caldera_hal::HostAllocator;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None => cmd_inspect_args(&[]),
        Some("-h" | "--help") => {
            println!("{}", top_level_help());
            ExitCode::SUCCESS
        }
        Some("-V" | "--version") => {
            println!("{}", version_string());
            ExitCode::SUCCESS
        }
        Some("help") => {
            if let Some(sub) = args.get(1).map(String::as_str) {
                match help_text_for(sub) {
                    Some(text) => {
                        println!("{text}");
                        ExitCode::SUCCESS
                    }
                    None => {
                        eprintln!(
                            "caldera: unknown subcommand '{sub}' (available: serve, bench, diff, oracle, inspect)"
                        );
                        ExitCode::from(2)
                    }
                }
            } else {
                println!("{}", top_level_help());
                ExitCode::SUCCESS
            }
        }
        Some("inspect") => cmd_inspect_args(&args[1..]),
        Some("serve") => cmd_serve(&args[1..]),
        Some("bench") => cmd_bench(&args[1..]),
        Some("diff") => cmd_diff(&args[1..]),
        Some("oracle") => cmd_oracle(&args[1..]),
        Some(other) => {
            eprintln!(
                "caldera: unknown subcommand '{other}' (available: serve, bench, diff, oracle, inspect; run 'caldera --help')"
            );
            ExitCode::from(2)
        }
    }
}
