{
  lib,
  stdenv,
  rustPlatform,
  makeBinaryWrapper,
  pkg-config,
  rust-jemalloc-sys,
  cudaPackages,
  gitHash ? "unknown",
}:
let
  cargoToml = builtins.fromTOML (builtins.readFile ../Cargo.toml);
  nvrtcLib = "${cudaPackages.cuda_nvrtc.lib}/lib";
in
rustPlatform.buildRustPackage {
  pname = "caldera";
  version = cargoToml.workspace.package.version;
  src = lib.fileset.toSource {
    root = ./..;
    fileset = lib.fileset.unions [
      ../Cargo.toml
      ../Cargo.lock
      ../LICENSE
      ../crates
    ];
  };
  cargoLock.lockFile = ../Cargo.lock;
  cargoBuildFlags = [
    "-p"
    "caldera-cli"
    "--bin"
    "caldera"
  ];
  CALDERA_GIT_HASH = gitHash;
  nativeBuildInputs = [
    makeBinaryWrapper
    pkg-config
  ];
  buildInputs = [
    rust-jemalloc-sys
  ];
  doCheck = true;
  cargoTestFlags = [
    "--workspace"
    "--lib"
  ];
  checkFlags = [
    "--test-threads=1"
  ];
  postCheck = ''
    cargo test -j "$NIX_BUILD_CORES" --target "${stdenv.hostPlatform.rust.rustcTargetSpec}" --release --offline -p caldera-cli --test host_allocator -- --test-threads=1
  '';
  postFixup = ''
    wrapProgram "$out/bin/caldera" \
      --prefix LD_LIBRARY_PATH : "${nvrtcLib}:/run/opengl-driver/lib" \
      --set-default CALDERA_NVRTC_LIB_DIR "${nvrtcLib}" \
      --set-default CALDERA_CUDA_LIB_DIR "/run/opengl-driver/lib"
  '';
  meta = {
    description = "Single-process pure-Rust LLM inference engine for NVIDIA SM120/SM89 and AVX-512 CPU";
    license = {
      fullName = "MIT + No Capture License (MITNC-1.1)";
      spdxId = "LicenseRef-MITNC-1.1";
      url = "https://github.com/the-shop/mitnc";
      free = false;
      redistributable = true;
    };
    platforms = [ "x86_64-linux" ];
    mainProgram = "caldera";
  };
}
