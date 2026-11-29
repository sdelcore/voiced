"""Real GTK rendering check for the desktop status overlay."""

import os
import shutil
import subprocess
import sys
import textwrap

import pytest


_RENDER_OVERLAY = textwrap.dedent(
    """
    import gi

    gi.require_version("Gtk", "3.0")
    gi.require_version("Gdk", "3.0")
    real_require_version = gi.require_version

    def require_version(namespace, version):
        if namespace == "GtkLayerShell":
            raise ValueError("GtkLayerShell is unavailable on Xvfb")
        return real_require_version(namespace, version)

    gi.require_version = require_version
    from pathlib import Path
    from voiced import desktop

    gtk, _, layer_shell, _ = desktop._gtk()
    assert layer_shell is None
    window = desktop.DesktopWindow(
        socket_path=Path("/nonexistent/isolated-voiced.sock"), start_hidden=True
    )
    window._render_status({"state": "recording", "input_level": 0.5})
    while gtk.events_pending():
        gtk.main_iteration_do(False)

    overlay = window.overlay
    width, height = overlay.get_size()
    assert width > 0 and height > 0
    import cairo
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
    context = cairo.Context(surface)
    overlay.draw(context)
    surface.flush()
    stride = surface.get_stride()
    pixels = surface.get_data()

    def pixel(x, y):
        offset = y * stride + x * 4
        return tuple(pixels[offset : offset + 4])

    corner = pixel(0, 0)
    center = pixel(width // 2, height // 2)
    assert corner[3] == 0, f"overlay corner should render transparent, got ARGB {corner}"
    assert center[3] == 255, f"overlay center should render opaque, got ARGB {center}"
    # Cairo stores native-endian ARGB32; on the supported Linux targets this is BGRA.
    assert center[1] > center[0] and center[1] > center[2], (
        f"overlay center should be green, got pixel bytes {center}"
    )
    window.window.destroy()
    window.overlay.destroy()
    """
)


def test_overlay_renders_transparent_corner_and_opaque_green_center():
    """Exercise GTK's actual widget render path under an isolated X server."""
    xvfb = shutil.which("Xvfb")
    if not xvfb:
        pytest.skip("Xvfb is unavailable")

    read_fd, write_fd = os.pipe()
    server = subprocess.Popen(
        [xvfb, "-displayfd", str(write_fd), "-screen", "0", "640x480x24", "-nolisten", "tcp"],
        pass_fds=(write_fd,),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    os.close(write_fd)
    try:
        with os.fdopen(read_fd) as display_fd:
            display_number = display_fd.readline().strip()
        if not display_number or server.poll() is not None:
            pytest.skip("Xvfb failed to allocate an isolated display")

        env = os.environ.copy()
        env["DISPLAY"] = f":{display_number}"
        env["GDK_BACKEND"] = "x11"
        env["GTK_CSD"] = "0"
        result = subprocess.run(
            [sys.executable, "-c", _RENDER_OVERLAY],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if result.returncode and (
            "No module named 'gi'" in result.stderr
            or "No module named 'cairo'" in result.stderr
            or "GTK 3 / PyGObject is required" in result.stderr
            or "Namespace Gtk not available" in result.stderr
            or "Namespace Gdk not available" in result.stderr
            or "cannot open shared object file" in result.stderr
        ):
            pytest.skip(f"GTK 3 / PyGObject runtime unavailable: {result.stderr.strip()}")
        assert result.returncode == 0, (
            f"GTK overlay rendering failed (exit {result.returncode}):\n"
            f"{result.stdout}{result.stderr}"
        )
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()

