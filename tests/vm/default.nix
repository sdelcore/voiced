{ pkgs ? import <nixpkgs> {}, repoRoot ? ../.. }:
let
  source = builtins.path {
    path = repoRoot;
    name = "voiced-vm-source";
    filter = path: type:
      let
        root = toString repoRoot;
        full = toString path;
        rel = if full == root then "" else builtins.substring (builtins.stringLength root + 1) (builtins.stringLength full) full;
      in rel == "" || rel == "src" || rel == "src/voiced" || pkgs.lib.hasPrefix "src/voiced/" rel || rel == "tests" || rel == "tests/vm" || pkgs.lib.hasPrefix "tests/vm/" rel;
  };
  python = pkgs.python312.withPackages (ps: with ps; [
    pygobject3 pycairo requests click numpy scipy soundfile sounddevice pillow dasbus aiortc
  ]);
  voiced = pkgs.writeShellScriptBin "voiced" ''
    export PYTHONPATH=${source}/src''${PYTHONPATH:+:$PYTHONPATH}
    export GI_TYPELIB_PATH="${pkgs.gtk3}/lib/girepository-1.0:${pkgs.gtk-layer-shell}/lib/girepository-1.0:${pkgs.pango.out}/lib/girepository-1.0:${pkgs.gdk-pixbuf}/lib/girepository-1.0:${pkgs.glib.out}/lib/girepository-1.0:${pkgs.gobject-introspection.out}/lib/girepository-1.0:${pkgs.atk}/lib/girepository-1.0:${pkgs.harfbuzz}/lib/girepository-1.0''${GI_TYPELIB_PATH:+:$GI_TYPELIB_PATH}"
    exec ${python}/bin/python -m voiced.cli "$@"
  '';
  vm = pkgs.testers.runNixOSTest ({ ... }: {
    name = "voiced-hyprland-vm";
    nodes.machine = { config, lib, pkgs, ... }: {
      system.stateVersion = "25.11";
      networking.hostName = "voiced-vm";
      networking.firewall.enable = false;
      services.displayManager.autoLogin.enable = true;
      services.displayManager.autoLogin.user = "tester";
      programs.hyprland.enable = true;
      programs.xwayland.enable = true;
      services.greetd.enable = true;
      services.greetd.settings.default_session = {
        command = "${pkgs.writeShellScript "voiced-hyprland-session" ''
          export XDG_CONFIG_HOME=/tmp/voiced-vm-artifacts/config
          export XDG_CACHE_HOME=/tmp/voiced-vm-artifacts/cache
          export LIBGL_ALWAYS_SOFTWARE=1 WLR_RENDERER=pixman WLR_NO_HARDWARE_CURSORS=1
          export VOICED_SOURCE=${source} VOICED_ARTIFACT_DIR=/tmp/voiced-vm-artifacts VM_TEST_KEY=test-key
          mkdir -p /tmp/voiced-vm-artifacts/config/hypr
          cp /etc/voiced-vm/hyprland.conf /tmp/voiced-vm-artifacts/config/hypr/hyprland.conf
          exec ${pkgs.dbus}/bin/dbus-run-session ${pkgs.hyprland}/bin/Hyprland
        ''}";
        user = "tester";
      };
      services.pipewire = {
        enable = true;
        pulse.enable = true;
        alsa.enable = true;
        alsa.support32Bit = false;
      };
      security.rtkit.enable = true;
      users.users.tester = {
        isNormalUser = true;
        extraGroups = [ "audio" "video" "wheel" ];
        initialPassword = "test";
        home = "/home/tester";
        createHome = true;
      };
      environment.systemPackages = with pkgs; [
        voiced python ffmpeg slurp wf-recorder gtk3 gtk-layer-shell
        glib gobject-introspection xwayland mesa mesa-demos xdg-utils
        dbus pulseaudio wtype ydotool sox pipewire xorg.xrandr wl-clipboard
      ];
      environment.variables = {
        LIBGL_ALWAYS_SOFTWARE = "1";
        WLR_RENDERER = "pixman";
        WLR_NO_HARDWARE_CURSORS = "1";
        GTK_USE_PORTAL = "0";
        VOICED_SOURCE = "${source}";
        VOICED_ARTIFACT_DIR = "/tmp/voiced-vm-artifacts";
        VM_TEST_KEY = "test-key";
      };
      environment.etc."voiced-vm/hyprland.conf".text = ''
        debug:disable_logs = false
        monitor = , 1280x720@60, auto, 1
        bind = SUPER, R, exec, voiced start-recording
        bindr = SUPER, R, exec, voiced stop-recording
        exec-once = /run/current-system/sw/bin/bash /etc/voiced-vm/run-scenario.sh
      '';
      environment.etc."voiced-vm/run-scenario.sh".source = builtins.path {
        path = repoRoot + "/tests/vm/run-scenario.sh";
        name = "voiced-vm-scenario";
      };
      systemd.tmpfiles.rules = [ "d /tmp/voiced-vm-artifacts 0777 tester users -" ];
      virtualisation = {
        memorySize = 4096;
        cores = 4;
        qemu.options = [ "-vga std" ];
        useBootLoader = false;
      };
      boot.kernelModules = [ "snd-dummy" ];
      boot.extraModprobeConfig = ''options snd-dummy pcm_substreams=1'';
    };
    testScript = ''
      import os
      machine.start()
      machine.wait_for_unit("multi-user.target")
      for cycle in range(1, 4):
          machine.wait_until_succeeds("test -f /tmp/voiced-vm-artifacts/key-request || test -f /tmp/voiced-vm-artifacts/result.json", timeout=90)
          machine.succeed("test -f /tmp/voiced-vm-artifacts/key-request || { cat /tmp/voiced-vm-artifacts/scenario.log /tmp/voiced-vm-artifacts/wpctl-before.txt /tmp/voiced-vm-artifacts/wpctl-error.txt 2>/dev/null; exit 1; }")
          machine.succeed("rm /tmp/voiced-vm-artifacts/key-request")
          machine.send_monitor_command("sendkey meta_l-r 10000")
          machine.wait_until_succeeds("test -f /tmp/voiced-vm-artifacts/key-release || test -f /tmp/voiced-vm-artifacts/finished", timeout=45)
          machine.succeed("test -f /tmp/voiced-vm-artifacts/key-release || { cat /tmp/voiced-vm-artifacts/scenario.log; exit 1; }; rm /tmp/voiced-vm-artifacts/key-release")
          machine.wait_until_succeeds(f"test $(grep -c 'Recording stopped' /tmp/voiced-vm-artifacts/scenario.log) -ge {cycle}", timeout=25)
          machine.succeed("touch /tmp/voiced-vm-artifacts/key-done")
      machine.wait_until_succeeds("test -f /tmp/voiced-vm-artifacts/finished || test -f /tmp/voiced-vm-artifacts/result.json", timeout=90)
      print(machine.succeed("cat /tmp/voiced-vm-artifacts/result.json /tmp/voiced-vm-artifacts/scenario.log /tmp/voiced-vm-artifacts/gateway.json 2>/dev/null || true"))
      machine.succeed("grep -q PASS /tmp/voiced-vm-artifacts/result.json")
      machine.succeed("test -s /tmp/voiced-vm-artifacts/workflow.mp4")
      machine.copy_from_vm("/tmp/voiced-vm-artifacts/workflow.mp4", os.environ["out"] + "/workflow.mp4")
      machine.copy_from_vm("/tmp/voiced-vm-artifacts/result.json", os.environ["out"] + "/result.json")
    '';
  });
in
vm