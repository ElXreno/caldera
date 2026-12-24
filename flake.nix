{
  description = "caldera - Rust LLM inference engine for SM120";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/39b5f66b5e5b20ccd09f8bb68dfb44126068fe94";
  };

  outputs =
    {
      nixpkgs,
      ...
    }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config = {
          allowUnfree = true;
          nvidia.acceptLicense = true;
        };
      };
      inherit (pkgs) lib;
      cargoToml = builtins.fromTOML (builtins.readFile ./Cargo.toml);
      nvrtcLib = "${pkgs.cudaPackages.cuda_nvrtc.lib}/lib";
      caldera = pkgs.rustPlatform.buildRustPackage {
        pname = "caldera";
        version = cargoToml.workspace.package.version;
        src = lib.fileset.toSource {
          root = ./.;
          fileset = lib.fileset.unions [
            ./Cargo.toml
            ./Cargo.lock
            ./LICENSE
            ./crates
          ];
        };
        cargoLock.lockFile = ./Cargo.lock;
        cargoBuildFlags = [
          "-p"
          "caldera-cli"
          "--bin"
          "caldera"
        ];
        nativeBuildInputs = [
          pkgs.makeBinaryWrapper
          pkgs.pkg-config
        ];
        doCheck = false;
        postFixup = ''
          wrapProgram "$out/bin/caldera" \
            --prefix LD_LIBRARY_PATH : "${nvrtcLib}:/run/opengl-driver/lib" \
            --set-default CALDERA_NVRTC_LIB_DIR "${nvrtcLib}" \
            --set-default CALDERA_CUDA_LIB_DIR "/run/opengl-driver/lib"
        '';
        meta = {
          description = "Single-process Rust LLM inference engine for SM120";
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
      };
    in
    {
      packages.${system} = {
        inherit caldera;
        default = caldera;
      };

      devShells.${system}.default = pkgs.mkShell {
        packages = [
          pkgs.rustc
          pkgs.cargo
          pkgs.clippy
          pkgs.rustfmt
          pkgs.pkg-config
          pkgs.cudaPackages.cuda_nvrtc.lib
          pkgs.cudaPackages.cuda_sanitizer_api
        ];

        CALDERA_CUDA_LIB_DIR = "/run/opengl-driver/lib";
        CALDERA_NVRTC_LIB_DIR = nvrtcLib;

        shellHook = ''
          export LD_LIBRARY_PATH="/run/opengl-driver/lib:${nvrtcLib}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        '';
      };
    };
}
