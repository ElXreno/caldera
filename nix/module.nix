self:
{
  config,
  lib,
  pkgs,
  ...
}:

let
  inherit (lib)
    attrValues
    concatMap
    escapeShellArg
    filter
    hasPrefix
    literalExpression
    mkEnableOption
    mkIf
    mkOption
    optional
    optionalAttrs
    optionals
    recursiveUpdate
    removePrefix
    types
    unique
    ;
  cfg = config.services.caldera;
  jsonFormat = pkgs.formats.json { };

  modelOpts = types.submodule (
    { name, ... }:
    {
      options = {
        id = mkOption {
          type = types.str;
          default = name;
          description = "Public model identifier advertised on /v1/models and matched on requests.";
        };
        aliases = mkOption {
          type = types.listOf types.str;
          default = [ ];
          description = "Additional model identifiers routed to this entry.";
        };
        model = mkOption {
          type = types.str;
          description = "Path to the model file or directory.";
        };
        tokenizer = mkOption {
          type = types.nullOr types.str;
          default = null;
          description = "Optional tokenizer directory override.";
        };
        ablProj = mkOption {
          type = types.nullOr types.str;
          default = null;
          description = "Runtime refusal projection sidecar (.abl4/.abl2/.safetensors).";
        };
        lora = mkOption {
          type = types.nullOr types.str;
          default = null;
          description = "Dense LoRA adapter merged at load time.";
        };
        ctxSize = mkOption {
          type = types.ints.positive;
          default = 1048576;
          description = "Context window in tokens.";
        };
        kvDtype = mkOption {
          type = types.enum [
            "fp8"
            "nvfp4"
            "int8"
            "bf16"
            "fp16"
          ];
          default = "fp8";
          description = "KV cache element dtype.";
        };
        loopBreaker = mkOption {
          type = types.nullOr (
            types.enum [
              "off"
              "observe"
              "nudge"
              "full"
            ]
          );
          default = null;
          description = "Loop breaker mode override; null uses model default.";
        };
        specDepth = mkOption {
          type = types.nullOr (types.ints.between 0 15);
          default = null;
          description = "Speculative decoding draft depth override (0..15).";
        };
        noMtp = mkOption {
          type = types.bool;
          default = false;
          description = "Disable multi-token prediction drafting for this model.";
        };
        maxRunning = mkOption {
          type = types.nullOr types.ints.positive;
          default = null;
          description = "Per-model concurrent running request limit.";
        };
        maxRamGib = mkOption {
          type = types.nullOr types.ints.positive;
          default = null;
          description = "Per-model host RAM expert store cap in GiB.";
        };
        allowBgBatch2 = mkOption {
          type = types.bool;
          default = true;
          description = "Allow concurrent background batch-2 decoding.";
        };
        parkDir = mkOption {
          type = types.nullOr types.str;
          default = "${cfg.cacheDir}/${name}/park";
          defaultText = literalExpression ''"${cfg.cacheDir}/''${name}/park"'';
          description = "Directory of the persistent FlatCake prefix parking cache; null disables.";
        };
        idleDemoteSecs = mkOption {
          type = types.nullOr types.ints.unsigned;
          default = null;
          description = "Per-model idle demote timeout in seconds; null inherits service default.";
        };
        idleUnloadSecs = mkOption {
          type = types.nullOr types.ints.unsigned;
          default = null;
          description = "Per-model idle unload timeout in seconds; null inherits service default.";
        };
        vramHeadroomMib = mkOption {
          type = types.nullOr types.ints.unsigned;
          default = null;
          description = "Per-model NVML free VRAM headroom in MiB; null inherits service default.";
        };
        exl3Experts = mkOption {
          type = types.nullOr types.str;
          default = null;
          description = "EXL3 routed expert pack path.";
        };
        exl3Mirror = mkOption {
          type = types.nullOr types.str;
          default = null;
          description = "Optional secondary EXL3 expert mirror pack path.";
        };
        rank = mkOption {
          type = types.nullOr types.str;
          default = null;
          description = "Optional calibration expert rank file path.";
        };
        engram = mkOption {
          type = types.listOf types.str;
          default = [ ];
          description = "Optional Engram directory or GGUF sidecar paths.";
        };
        dspark = mkOption {
          type = types.nullOr types.str;
          default = null;
          description = "Optional DSpark MTP sidecar GGUF path.";
        };
        dsparkExl3 = mkOption {
          type = types.nullOr types.str;
          default = null;
          description = "Optional DSpark EXL3 expert pack path.";
        };
        mmproj = mkOption {
          type = types.nullOr types.str;
          default = null;
          description = "Optional vision projector GGUF path.";
        };
        denseRequant = mkOption {
          type = types.nullOr (
            types.enum [
              "q6_k"
              "none"
            ]
          );
          default = null;
          description = "Optional load-time dense Q8_0 requantization mode.";
        };
        routeBias = mkOption {
          type = types.nullOr types.float;
          default = null;
          description = "Optional decode VRAM router bias.";
        };
        routeBiasFile = mkOption {
          type = types.nullOr types.float;
          default = null;
          description = "Optional decode disk-tier router penalty.";
        };
        extraConfig = mkOption {
          type = types.attrsOf jsonFormat.type;
          default = { };
          description = "Additional raw JSON fields merged into this model entry.";
        };
      };
    }
  );

  modelEntryJson =
    m:
    {
      inherit (m) id aliases model;
      ctx_size = m.ctxSize;
      kv_dtype = m.kvDtype;
      allow_bg_batch_2 = m.allowBgBatch2;
    }
    // optionalAttrs (m.tokenizer != null) { inherit (m) tokenizer; }
    // optionalAttrs (m.ablProj != null) { abl_proj = m.ablProj; }
    // optionalAttrs (m.lora != null) { inherit (m) lora; }
    // optionalAttrs (m.loopBreaker != null) { loop_breaker = m.loopBreaker; }
    // optionalAttrs (m.specDepth != null) { spec_depth = m.specDepth; }
    // optionalAttrs m.noMtp { no_mtp = true; }
    // optionalAttrs (m.maxRunning != null) { max_running = m.maxRunning; }
    // optionalAttrs (m.maxRamGib != null) { max_ram_gib = m.maxRamGib; }
    // optionalAttrs (m.parkDir != null) { park_dir = m.parkDir; }
    // optionalAttrs (m.idleDemoteSecs != null) { idle_demote_secs = m.idleDemoteSecs; }
    // optionalAttrs (m.idleUnloadSecs != null) { idle_unload_secs = m.idleUnloadSecs; }
    // optionalAttrs (m.vramHeadroomMib != null) { vram_headroom_mib = m.vramHeadroomMib; }
    // optionalAttrs (m.exl3Experts != null) { exl3_experts = m.exl3Experts; }
    // optionalAttrs (m.exl3Mirror != null) { exl3_mirror = m.exl3Mirror; }
    // optionalAttrs (m.rank != null) { inherit (m) rank; }
    // optionalAttrs (m.engram != [ ]) { inherit (m) engram; }
    // optionalAttrs (m.dspark != null) { inherit (m) dspark; }
    // optionalAttrs (m.dsparkExl3 != null) { dspark_exl3 = m.dsparkExl3; }
    // optionalAttrs (m.mmproj != null) { inherit (m) mmproj; }
    // optionalAttrs (m.denseRequant != null) { dense_requant = m.denseRequant; }
    // optionalAttrs (m.routeBias != null) { route_bias = m.routeBias; }
    // optionalAttrs (m.routeBiasFile != null) { route_bias_file = m.routeBiasFile; }
    // m.extraConfig;

  socketActivated = cfg.idleTimeout != null;
  listenHost = if socketActivated then "127.0.0.1" else cfg.host;
  listenPort = if socketActivated then cfg.backendPort else cfg.port;

  registryJson =
    {
      host = listenHost;
      port = listenPort;
      inherit (cfg) backend;
      log_level = cfg.logLevel;
      idle_demote_secs = cfg.idleDemoteSecs;
      idle_unload_secs = cfg.idleUnloadSecs;
      ui_monitor = cfg.uiMonitor;
      models = map modelEntryJson (attrValues cfg.models);
    }
    // optionalAttrs (cfg.defaultModel != null) { default_model = cfg.defaultModel; }
    // optionalAttrs (cfg.preload != null) { inherit (cfg) preload; }
    // optionalAttrs (cfg.embedModel != null) { embed_model = toString cfg.embedModel; }
    // optionalAttrs (cfg.rerankModel != null) { rerank_model = toString cfg.rerankModel; }
    // optionalAttrs (cfg.vramHeadroomMib != null) { vram_headroom_mib = cfg.vramHeadroomMib; }
    // optionalAttrs (cfg.maxRunning != null) { max_running = cfg.maxRunning; }
    // cfg.extraSettings;

  configFile = jsonFormat.generate "caldera-registry.json" registryJson;

  parkDirs = unique (concatMap (m: optional (m.parkDir != null) m.parkDir) (attrValues cfg.models));

  mountPaths = filter (p: !hasPrefix "/nix/store/" p) (
    unique (
      parkDirs
      ++ map (m: m.model) (attrValues cfg.models)
      ++ concatMap (m: optional (m.tokenizer != null) m.tokenizer) (attrValues cfg.models)
      ++ concatMap (m: optional (m.ablProj != null) m.ablProj) (attrValues cfg.models)
      ++ concatMap (m: optional (m.lora != null) m.lora) (attrValues cfg.models)
      ++ concatMap (m: optional (m.exl3Experts != null) m.exl3Experts) (attrValues cfg.models)
      ++ concatMap (m: optional (m.exl3Mirror != null) m.exl3Mirror) (attrValues cfg.models)
      ++ concatMap (m: optional (m.rank != null) m.rank) (attrValues cfg.models)
      ++ concatMap (m: m.engram) (attrValues cfg.models)
      ++ concatMap (m: optional (m.dspark != null) m.dspark) (attrValues cfg.models)
      ++ concatMap (m: optional (m.dsparkExl3 != null) m.dsparkExl3) (attrValues cfg.models)
      ++ concatMap (m: optional (m.mmproj != null) m.mmproj) (attrValues cfg.models)
      ++ optional (cfg.embedModel != null) (toString cfg.embedModel)
      ++ optional (cfg.rerankModel != null) (toString cfg.rerankModel)
    )
  );

  nvidiaEnabled =
    cfg.backend != "cpu"
    && (
      (config.hardware.nvidia.enabled or false)
      || builtins.elem "nvidia" (config.services.xserver.videoDrivers or [ ])
    );
  nvidiaPkg = if nvidiaEnabled then (config.hardware.nvidia.package or null) else null;

  calderaNotifyRunner = pkgs.writeShellScript "caldera-backend-run" ''
    ${cfg.package}/bin/caldera serve --config ${configFile} &
    pid=$!
    trap 'kill -TERM "$pid" 2>/dev/null; wait "$pid"; exit 0' TERM INT
    until ${pkgs.curl}/bin/curl -sf -m 2 "http://127.0.0.1:${toString cfg.backendPort}/health" >/dev/null 2>&1; do
      kill -0 "$pid" 2>/dev/null || exit 1
      sleep 0.1
    done
    ${config.systemd.package}/bin/systemd-notify --ready
    wait "$pid"
  '';

  backendServiceBase = {
    description = "Caldera multi-model inference daemon";
    after = [
      "local-fs.target"
      "network.target"
    ]
    ++ optional (parkDirs != [ ]) "caldera-cache-dir.service";
    requires = optional (parkDirs != [ ]) "caldera-cache-dir.service";
    unitConfig = optionalAttrs (mountPaths != [ ]) {
      RequiresMountsFor = mountPaths;
    };
    path =
      (with pkgs; [
        coreutils
        util-linux
      ])
      ++ optionals (nvidiaPkg != null) [ nvidiaPkg.bin ];
    environment = {
      HOME = cfg.stateDir;
      XDG_CACHE_HOME = "${cfg.stateDir}/.cache";
    }
    // optionalAttrs (cfg.cpuThreads != null) {
      CALDERA_CPU_THREADS = toString cfg.cpuThreads;
    }
    // cfg.environment;
    serviceConfig = {
      User = cfg.user;
      Group = cfg.group;
      ReadWritePaths = [ cfg.stateDir ] ++ parkDirs ++ cfg.extraReadWritePaths;
      PrivateTmp = true;
      ProtectSystem = "strict";
      NoNewPrivileges = true;
      ProtectHome = true;
      ProtectKernelTunables = true;
      ProtectKernelModules = true;
      ProtectControlGroups = true;
      ProtectKernelLogs = true;
      RestrictNamespaces = true;
      RestrictSUIDSGID = true;
      SystemCallArchitectures = "native";
      TimeoutStartSec = "10min";
      TimeoutStopSec = 120;
      KillMode = "mixed";
      Restart = "on-failure";
      RestartSec = 5;
      LimitMEMLOCK = "infinity";
      MemorySwapMax = 0;
      OOMScoreAdjust = 500;
    }
    // optionalAttrs (cfg.memoryMax != null) {
      MemoryMax = cfg.memoryMax;
    }
    // optionalAttrs (cfg.extraReadOnlyPaths != [ ]) {
      ReadOnlyPaths = cfg.extraReadOnlyPaths;
    }
    // optionalAttrs (hasPrefix "/var/lib/" cfg.stateDir) {
      StateDirectory = removePrefix "/var/lib/" cfg.stateDir;
      StateDirectoryMode = "0750";
    }
    // optionalAttrs (cfg.cpuAffinity != null) {
      CPUAffinity = cfg.cpuAffinity;
    };
  };
in
{
  options.services.caldera = {
    enable = mkEnableOption "the Caldera multi-model inference daemon";

    package = mkOption {
      type = types.package;
      default = self.packages.${pkgs.stdenv.hostPlatform.system}.caldera;
      defaultText = literalExpression "inputs.caldera.packages.\${pkgs.stdenv.hostPlatform.system}.caldera";
      description = "Caldera package to run.";
    };

    user = mkOption {
      type = types.str;
      default = "caldera";
      description = "System user under which the Caldera daemon runs.";
    };

    group = mkOption {
      type = types.str;
      default = "caldera";
      description = "System group under which the Caldera daemon runs.";
    };

    backend = mkOption {
      type = types.enum [
        "auto"
        "cuda"
        "cpu"
      ];
      default = "auto";
      description = "Execution backend for Caldera inference (auto, cuda, or cpu).";
    };

    host = mkOption {
      type = types.str;
      default = "127.0.0.1";
      description = "Listen address for the Caldera HTTP server.";
    };

    port = mkOption {
      type = types.port;
      default = 8090;
      description = "Listen port for the unified Caldera API server.";
    };

    openFirewall = mkEnableOption "opening the Caldera port in the firewall";

    backendPort = mkOption {
      type = types.port;
      default = 18090;
      description = "Internal loopback port bound by caldera-backend when idleTimeout socket activation is enabled.";
    };

    idleTimeout = mkOption {
      type = types.nullOr types.str;
      default = null;
      description = "Stop the backend process via systemd-socket-proxyd after this idle period so the GPU can enter D3cold; null keeps the daemon running directly.";
    };

    stateDir = mkOption {
      type = types.str;
      default = "/var/lib/caldera";
      description = "State directory holding Caldera runtime data and NVRTC cubin cache.";
    };

    cacheDir = mkOption {
      type = types.str;
      default = "${cfg.stateDir}/cache";
      defaultText = literalExpression ''"''${config.services.caldera.stateDir}/cache"'';
      description = "Parent directory of per-model persistent prefix parking caches.";
    };

    defaultModel = mkOption {
      type = types.nullOr types.str;
      default = null;
      description = "Default model id used when a request omits the model field.";
    };

    preload = mkOption {
      type = types.nullOr (types.either types.str (types.listOf types.str));
      default = null;
      description = "Model id or list of model ids to load eagerly at service start; null keeps VRAM empty until first request.";
    };

    embedModel = mkOption {
      type = types.nullOr (types.either types.package types.str);
      default = null;
      description = "Zero-idle-VRAM GGUF embedding model kept resident in pinned host RAM.";
    };

    rerankModel = mkOption {
      type = types.nullOr (types.either types.package types.str);
      default = null;
      description = "Zero-idle-VRAM GGUF reranker model kept resident in pinned host RAM.";
    };

    vramHeadroomMib = mkOption {
      type = types.nullOr types.ints.unsigned;
      default = null;
      description = "Default NVML free VRAM headroom in MiB.";
    };

    idleDemoteSecs = mkOption {
      type = types.ints.unsigned;
      default = 0;
      description = "Seconds of inactivity before demoting an active LLM to warm host RAM; 0 disables.";
    };

    idleUnloadSecs = mkOption {
      type = types.ints.unsigned;
      default = 3600;
      description = "Seconds of inactivity before unloading the active LLM for D3cold; 0 disables.";
    };

    maxRunning = mkOption {
      type = types.nullOr types.ints.positive;
      default = null;
      description = "Global concurrent running request limit.";
    };

    logLevel = mkOption {
      type = types.enum [
        "warn"
        "info"
        "debug"
      ];
      default = "info";
      description = "Metadata-only request and lifecycle log verbosity.";
    };

    uiMonitor = mkOption {
      type = types.bool;
      default = true;
      description = "Enable the embedded monitoring web UI and in-memory API request ring buffer under /api/ui.";
    };

    memoryMax = mkOption {
      type = types.nullOr types.str;
      default = "88G";
      description = "Hard cgroup memory cap for the Caldera process; null disables.";
    };

    cpuAffinity = mkOption {
      type = types.nullOr types.str;
      default = null;
      description = "Systemd CPUAffinity mask for the Caldera process.";
    };

    cpuThreads = mkOption {
      type = types.nullOr types.ints.positive;
      default = null;
      description = "Maximum CPU worker thread count for Caldera CPU inference; null uses all allowed CPUs.";
    };

    environment = mkOption {
      type = types.attrsOf types.str;
      default = { };
      description = "Additional environment variables passed to the Caldera daemon.";
    };

    extraReadOnlyPaths = mkOption {
      type = types.listOf types.str;
      default = [ ];
      description = "Additional read-only paths exposed to the Caldera service sandbox.";
    };

    extraReadWritePaths = mkOption {
      type = types.listOf types.str;
      default = [ ];
      description = "Additional read-write paths exposed to the Caldera service sandbox.";
    };

    extraSettings = mkOption {
      type = types.attrsOf jsonFormat.type;
      default = { };
      description = "Additional raw JSON fields merged into the top-level Caldera registry config.";
    };

    models = mkOption {
      type = types.attrsOf modelOpts;
      default = { };
      description = "LLM models served on-demand by the Caldera registry daemon.";
    };
  };

  config = mkIf cfg.enable {
    assertions = [
      {
        assertion = cfg.models != { } || cfg.embedModel != null || cfg.rerankModel != null;
        message = "services.caldera: at least one of models, embedModel, or rerankModel must be set.";
      }
    ];

    users.users = optionalAttrs (cfg.user == "caldera") {
      caldera = {
        isSystemUser = true;
        group = cfg.group;
        extraGroups = [
          "video"
          "render"
        ];
      };
    };

    users.groups = optionalAttrs (cfg.group == "caldera") {
      caldera = { };
    };

    networking.firewall.allowedTCPPorts = mkIf cfg.openFirewall [ cfg.port ];

    systemd.services.caldera-cache-dir = mkIf (parkDirs != [ ]) {
      description = "Cache directories of Caldera";
      after = [ "local-fs.target" ];
      unitConfig.RequiresMountsFor = parkDirs;
      serviceConfig = {
        Type = "oneshot";
        RemainAfterExit = true;
        ExecStart = map (
          d:
          "${pkgs.coreutils}/bin/install -d -m 0700 -o ${escapeShellArg cfg.user} -g ${escapeShellArg cfg.group} ${escapeShellArg d}"
        ) parkDirs;
      };
    };

    systemd.sockets.caldera = mkIf socketActivated {
      wantedBy = [ "sockets.target" ];
      listenStreams = [ "${cfg.host}:${toString cfg.port}" ];
    };

    systemd.services.caldera =
      if socketActivated then
        {
          description = "Caldera socket proxy";
          requires = [ "caldera-backend.service" ];
          after = [ "caldera-backend.service" ];
          serviceConfig = {
            User = cfg.user;
            Group = cfg.group;
            ExecStart = "${config.systemd.package}/lib/systemd/systemd-socket-proxyd --exit-idle-time=${cfg.idleTimeout} 127.0.0.1:${toString cfg.backendPort}";
            NoNewPrivileges = true;
            PrivateTmp = true;
            ProtectHome = true;
            ProtectSystem = "strict";
            ProtectControlGroups = true;
            ProtectKernelTunables = true;
            ProtectKernelModules = true;
            RestrictRealtime = true;
            LockPersonality = true;
          };
        }
      else
        recursiveUpdate backendServiceBase {
          wantedBy = [ "multi-user.target" ];
          serviceConfig.ExecStart = "${cfg.package}/bin/caldera serve --config ${configFile}";
        };

    systemd.services.caldera-backend = mkIf socketActivated (
      recursiveUpdate backendServiceBase {
        description = "Caldera multi-model inference backend";
        bindsTo = [ "caldera.service" ];
        serviceConfig = {
          Type = "notify";
          NotifyAccess = "all";
          ExecStart = calderaNotifyRunner;
        };
      }
    );
  };
}
