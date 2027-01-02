{
  description = "caldera - Single-process pure-Rust LLM inference engine for SM120, SM89, and CPU";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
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
      nvrtcLib = "${pkgs.cudaPackages.cuda_nvrtc.lib}/lib";
      gitHash = self.shortRev or self.dirtyShortRev or "unknown";
      caldera = pkgs.callPackage ./nix/package.nix { inherit gitHash; };
      hygieneCheck = pkgs.runCommand "caldera-hygiene" {
        nativeBuildInputs = [ pkgs.ripgrep ];
      } ''
        src=${lib.fileset.toSource {
          root = ./.;
          fileset = lib.fileset.unions [
            ./Cargo.toml
            ./flake.nix
            ./nix
            ./AGENTS.md
            ./README.md
            ./crates
            ./scripts
            (lib.fileset.maybeMissing ./docs)
            (lib.fileset.maybeMissing ./.github)
            (lib.fileset.maybeMissing ./renovate.json)
          ];
        }}
        if rg -n "/mnt/""models|/""home/[a-zA-Z0-9_-]+/|STRAT""A_|\b(SM""OK|KUR""WA|BIM""BA|GRA""TE|smok-rtx""5090m)\b" "$src/crates" "$src/scripts" "$src/AGENTS.md" "$src/README.md" "$src/Cargo.toml" "$src/flake.nix" "$src/nix" $(test -d "$src/docs" && echo "$src/docs") $(test -d "$src/.github" && echo "$src/.github") $(test -f "$src/renovate.json" && echo "$src/renovate.json"); then
          echo "privacy leak detected" >&2
          exit 1
        fi
        if rg -n '(^|[^:])//|/\*' "$src/crates" -g '*.rs'; then
          echo "code comments detected in rust sources" >&2
          exit 1
        fi
        if rg -n '^\s*#|/\*' "$src/flake.nix" "$src/nix"; then
          echo "code comments detected in nix sources" >&2
          exit 1
        fi
        if rg -i "cublas""lt" "$src/crates" "$src/scripts" "$src/Cargo.toml" "$src/flake.nix" "$src/nix" "$src/AGENTS.md" "$src/README.md" $(test -d "$src/docs" && echo "$src/docs"); then
          echo "forbidden blas reference detected" >&2
          exit 1
        fi
        if rg -Pn '[\x{2014}\x{2013}\x{2026}\x{2018}\x{2019}\x{201c}\x{201d}\x{00a0}]' "$src/crates" "$src/scripts" "$src/AGENTS.md" "$src/README.md" "$src/flake.nix" "$src/nix" $(test -d "$src/docs" && echo "$src/docs") $(test -d "$src/.github" && echo "$src/.github") $(test -f "$src/renovate.json" && echo "$src/renovate.json"); then
          echo "disallowed unicode typography detected" >&2
          exit 1
        fi
        if rg -n 'https?://' "$src/crates/caldera-server/web"; then
          echo "external url detected in web assets" >&2
          exit 1
        fi
        if rg -n 'is_sm120\(|cc_major\s*[!=]=\s*12' "$src/crates/caldera-models/src" "$src/crates/caldera-core/src" "$src/crates/caldera-cuda/src/kernels.rs" "$src/crates/caldera-cuda/src/graph.rs" "$src/crates/caldera-cuda/src/raii.rs" "$src/crates/caldera-cuda/src/shared_runtime.rs"; then
          echo "raw SM120 architecture branch detected outside caldera-cuda cap layer; use GpuCaps instead" >&2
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
      nixosModuleCheck =
        let
          evalMode =
            moduleCfg:
            (nixpkgs.lib.nixosSystem {
              inherit system;
              modules = [
                self.nixosModules.default
                {
                  system.stateVersion = "25.05";
                  fileSystems."/" = {
                    device = "none";
                    fsType = "tmpfs";
                  };
                  boot.loader.grub.enable = false;
                  services.caldera = moduleCfg // {
                    enable = true;
                    package = pkgs.emptyDirectory;
                  };
                }
              ];
            }).config;
          directCfg = evalMode {
            host = "0.0.0.0";
            port = 8090;
            defaultModel = "demo";
            maxRunning = 2;
            models.demo = {
              id = "demo-model";
              aliases = [ "demo" ];
              model = "/var/lib/caldera/demo.basalt";
              ctxSize = 65536;
              kvDtype = "fp8";
              extraConfig.custom_flag = true;
            };
          };
          socketCfg = evalMode {
            backend = "cpu";
            host = "0.0.0.0";
            port = 8090;
            backendPort = 18091;
            idleTimeout = "30min";
            idleUnloadSecs = 0;
            cpuThreads = 8;
            memoryMax = "4G";
            embedModel = "/var/lib/caldera/embed.gguf";
            openFirewall = true;
          };
          directExec = directCfg.systemd.services.caldera.serviceConfig.ExecStart;
          socketRunner = socketCfg.systemd.services.caldera-backend.serviceConfig.ExecStart;
        in
        pkgs.runCommand "caldera-nixos-module-check" {
          nativeBuildInputs = [ pkgs.jq ];
        } ''
          directJson=$(printf '%s' ${lib.escapeShellArg directExec} | sed 's/.*--config //')
          jq -e '
            .host == "0.0.0.0"
            and .port == 8090
            and .backend == "auto"
            and .default_model == "demo"
            and .max_running == 2
            and .models[0].id == "demo-model"
            and .models[0].aliases == ["demo"]
            and .models[0].ctx_size == 65536
            and .models[0].kv_dtype == "fp8"
            and .models[0].park_dir == "/var/lib/caldera/cache/demo/park"
            and .models[0].custom_flag == true
          ' "$directJson" >/dev/null
          test ${lib.escapeShellArg (builtins.toString (builtins.elem "multi-user.target" directCfg.systemd.services.caldera.wantedBy))} = "1"
          test ${lib.escapeShellArg (builtins.toString (builtins.elem 8090 directCfg.networking.firewall.allowedTCPPorts))} = ""
          test -n ${lib.escapeShellArg (builtins.head directCfg.systemd.services.caldera-cache-dir.serviceConfig.ExecStart)}

          socketJson=$(grep -o '/nix/store/[^ ]*caldera-registry.json' ${lib.escapeShellArg (toString socketRunner)})
          jq -e '
            .host == "127.0.0.1"
            and .port == 18091
            and .backend == "cpu"
            and .idle_unload_secs == 0
            and .embed_model == "/var/lib/caldera/embed.gguf"
          ' "$socketJson" >/dev/null
          test ${lib.escapeShellArg (builtins.head socketCfg.systemd.sockets.caldera.listenStreams)} = "0.0.0.0:8090"
          test ${lib.escapeShellArg socketCfg.systemd.services.caldera-backend.environment.CALDERA_CPU_THREADS} = "8"
          test ${lib.escapeShellArg socketCfg.systemd.services.caldera-backend.serviceConfig.MemoryMax} = "4G"
          test ${lib.escapeShellArg (builtins.toString (builtins.elem 8090 socketCfg.networking.firewall.allowedTCPPorts))} = "1"
          touch "$out"
        '';
    in
    {
      packages.${system} = {
        inherit caldera;
        default = caldera;
      };

      overlays.default =
        _final: prev:
        prev.lib.optionalAttrs (prev.stdenv.hostPlatform.system == "x86_64-linux") {
          inherit (self.packages.${prev.stdenv.hostPlatform.system}) caldera;
        };

      nixosModules = {
        default = import ./nix/module.nix self;
        caldera = self.nixosModules.default;
      };

      checks.${system} = {
        inherit caldera;
        hygiene = hygieneCheck;
        fmt = fmtCheck;
        clippy = clippyCheck;
        nixos-module = nixosModuleCheck;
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
