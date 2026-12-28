{
  description = "caldera - Single-process pure-Rust LLM inference engine for SM120, SM89, and CPU";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/39b5f66b5e5b20ccd09f8bb68dfb44126068fe94";
  };

  outputs =
    {
      self,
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
      gitHash = self.shortRev or self.dirtyShortRev or "unknown";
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
        CALDERA_GIT_HASH = gitHash;
        nativeBuildInputs = [
          pkgs.makeBinaryWrapper
          pkgs.pkg-config
        ];
        buildInputs = [
          pkgs.rust-jemalloc-sys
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
          cargo test --release --offline -p caldera-cli --test host_allocator -- --test-threads=1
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
      };
      hygieneCheck = pkgs.runCommand "caldera-hygiene" {
        nativeBuildInputs = [ pkgs.ripgrep ];
      } ''
        src=${lib.fileset.toSource {
          root = ./.;
          fileset = lib.fileset.unions [
            ./Cargo.toml
            ./flake.nix
            ./AGENTS.md
            ./README.md
            ./crates
            ./scripts
            (lib.fileset.maybeMissing ./docs)
          ];
        }}
        if rg -n "/mnt/""models|/""home/[a-zA-Z0-9_-]+/|STRAT""A_|\b(SM""OK|KUR""WA|BIM""BA|GRA""TE|smok-rtx""5090m)\b" "$src/crates" "$src/scripts" "$src/AGENTS.md" "$src/README.md" "$src/Cargo.toml" "$src/flake.nix" $(test -d "$src/docs" && echo "$src/docs"); then
          echo "privacy leak detected" >&2
          exit 1
        fi
        if rg -n '(^|[^:])//|/\*' "$src/crates" -g '*.rs'; then
          echo "code comments detected in rust sources" >&2
          exit 1
        fi
        if rg -n '^\s*#|/\*' "$src/flake.nix"; then
          echo "code comments detected in flake.nix" >&2
          exit 1
        fi
        if rg -i "cublas""lt" "$src/crates" "$src/scripts" "$src/Cargo.toml" "$src/flake.nix" "$src/AGENTS.md" "$src/README.md" $(test -d "$src/docs" && echo "$src/docs"); then
          echo "forbidden blas reference detected" >&2
          exit 1
        fi
        if rg -Pn '[\x{2014}\x{2013}\x{2026}\x{2018}\x{2019}\x{201c}\x{201d}\x{00a0}]' "$src/crates" "$src/scripts" "$src/AGENTS.md" "$src/README.md" "$src/flake.nix" $(test -d "$src/docs" && echo "$src/docs"); then
          echo "disallowed unicode typography detected" >&2
          exit 1
        fi
        if rg -n 'https?://' "$src/crates/caldera-server/web"; then
          echo "external url detected in web assets" >&2
          exit 1
        fi
        touch "$out"
      '';
      fmtCheck = pkgs.runCommand "caldera-fmt" {
        nativeBuildInputs = [
          pkgs.cargo
          pkgs.rustfmt
        ];
      } ''
        cp -r ${lib.fileset.toSource {
          root = ./.;
          fileset = lib.fileset.unions [
            ./Cargo.toml
            ./crates
          ];
        }} src
        chmod -R u+w src
        cd src
        cargo fmt --all -- --check
        touch "$out"
      '';
      clippyCheck = caldera.overrideAttrs (old: {
        pname = "caldera-clippy";
        nativeBuildInputs = (old.nativeBuildInputs or [ ]) ++ [ pkgs.clippy ];
        buildPhase = ''
          runHook preBuild
          cargo clippy --workspace --all-targets --offline -- -D warnings
          runHook postBuild
        '';
        doCheck = false;
        installPhase = ''
          touch "$out"
        '';
        postFixup = "";
      });
    in
    {
      packages.${system} = {
        inherit caldera;
        default = caldera;
      };

      checks.${system} = {
        inherit caldera;
        hygiene = hygieneCheck;
        fmt = fmtCheck;
        clippy = clippyCheck;
      };

      devShells.${system}.default = pkgs.mkShell {
        packages = [
          pkgs.rustc
          pkgs.cargo
          pkgs.clippy
          pkgs.rustfmt
          pkgs.pkg-config
          pkgs.python3
          pkgs.cudaPackages.cuda_nvrtc.lib
          pkgs.cudaPackages.cuda_cuobjdump
          pkgs.cudaPackages_13_4.cuda_sanitizer_api
        ];

        CALDERA_CUDA_LIB_DIR = "/run/opengl-driver/lib";
        CALDERA_NVRTC_LIB_DIR = nvrtcLib;

        shellHook = ''
          export LD_LIBRARY_PATH="/run/opengl-driver/lib:${nvrtcLib}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        '';
      };
    };
}
