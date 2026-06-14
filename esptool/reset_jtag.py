# SPDX-FileCopyrightText: 2014-2025 Fredrik Ahlberg, Angus Gratton,
# Espressif Systems (Shanghai) CO LTD, other contributors as noted.
#
# Portions ported (by logic, not literal copy) from openocd-esp32
# (GPL-2.0-or-later) and the pure-Python `espjtag` client (Apache-2.0, itself
# ported from openocd-esp32). See the module docstring for provenance.
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""JTAG-based full-system reset for the built-in USB-Serial/JTAG (USJ).

WHY THIS EXISTS — the ESP32-C6 post-flash reset no-op (esptool #970)
-------------------------------------------------------------------
On the ESP32-C6 (and other RISC-V parts: C3/H2/...) connected over the chip's
*built-in* USB-Serial/JTAG peripheral (USB 303a:1001), esptool's post-flash
reset is effectively a no-op: the RTS/DTR "hard reset" lines do nothing over
USJ, and the C6 specifically disables the watchdog-reset path (a USJ controller
bug, see ``targets/esp32c6.py``). So after ``write_flash`` the chip stays parked
in ROM download mode instead of booting the freshly flashed app. The user has to
power-cycle or replug.

THE FIX — pulse the RISC-V Debug Module's ndmreset over JTAG
-----------------------------------------------------------
The same physical 303a:1001 USB device that exposes the CDC serial console
*also* exposes a vendor-specific (0xFF) JTAG interface. Through it we can reach
the RISC-V Debug Module and drive a real full-system reset that re-samples the
BOOT strap, so the ROM boots from flash. ``espjtag`` (the pure-Python esp_usb_jtag
client at https://github.com/.../espjtag) does the actual JTAG/DMI work; this
module is just the esptool ``ResetStrategy`` shim that locates the right USB
device and calls into it.

IMPORTANT — post-flash ROM boot needs the DEEPER sequence, not a bare ndmreset
------------------------------------------------------------------------------
A bare ndmreset pulse (``espjtag.reset.reset_run()``) only cleanly reboots an
*already-running* core; bench testing on an ESP32-C6 (xiao-c6-b, 2026-06-10)
confirmed it does NOT boot the chip out of *post-flash* ROM-download mode — the
BOOT-strap-LOW download latch survives a core-only reset. What works, proven 3/3
on the bench, is the combination espjtag implements in
``EspUsbJtag.reset_run_from_rom()``:

    1. a USB bus reset (USBDEVFS_RESET) to re-enumerate the USJ peripheral and
       clear the download latch, then
    2. the OpenOCD-faithful reset-run handshake (esp32c6_soc_reset System-Bus
       writes + deassert/ackhavereset + halt/dcsr/resume).

So this strategy calls ``reset_run_from_rom()`` for the post-flash case. The bare
``reset_run()`` is kept available for the "reboot a running core" case.

COEXISTENCE with esptool's serial port
--------------------------------------
USB lets different host drivers claim *different interfaces of the same device*
simultaneously. esptool keeps the CDC port (interfaces 0/1) open the whole time;
espjtag claims ONLY the 0xFF JTAG interface and disposes it when done. No
release/handoff between esptool and the JTAG reset is needed — exactly how
OpenOCD coexists with an open console today. The reset re-enumerates the device,
so esptool's CDC ``/dev/ttyACM*`` drops and comes back (the same re-enumeration
esptool already tolerates for USJ resets).

DEPENDENCY — espjtag (and pyusb) are imported lazily
----------------------------------------------------
``espjtag`` (which needs ``pyusb`` + libusb + a udev rule for raw access to
303a:1001) is imported *inside* ``reset()``, so esptool still imports and runs
fine without it. If a JTAG reset is requested but espjtag isn't installed, the
strategy raises a clear, actionable ``JTAGResetUnavailable`` error.

TODO (vendor-vs-dependency decision is OPEN): for an upstream esptool PR we will
likely want the minimal transport + reset sequence VENDORED into esptool (a
self-contained ``reset_jtag`` carrying its own pyusb code + the openocd-esp32
attribution) rather than depending on an external ``espjtag`` package, since
upstream is unlikely to accept a new third-party dependency. This scaffold uses
the lazy ``import espjtag`` form; swapping to a vendored copy only changes the
body of ``_run_jtag_reset`` below — the strategy/selection surface is unchanged.

BENCH VERIFIED (2026-06-15, ESP32-C6 c6-xiao-c): ``esptool --after jtag-reset``
runs end-to-end through esptool's CLI/library flow — flash over serial, then the
serial-port -> USB-device mapping resolves the unit by stable USB serial and the
reset boots over JTAG with no OpenOCD and no button press. Console output:
``JTAG reset: targeting USB serial <MAC>.`` / ``Hard resetting via JTAG
(full-system reset, boot from flash)...``. The acceptance gate (row 1) is met.
"""

import os
import sys

from .logger import log
from .reset import ResetStrategy


class JTAGResetUnavailable(RuntimeError):
    """Raised when a JTAG reset is requested but cannot be performed (espjtag /
    pyusb not installed, or the USB device couldn't be located/claimed). The
    caller (a target's ``jtag_system_reset()``) is expected to catch this and
    fall back to a conventional reset where one exists."""


def _serial_path_to_usb(port) -> "tuple[str | None, str | None]":
    """Map an open pyserial port to the USB topology of its physical device.

    esptool talks to a *serial* path (the CDC ``/dev/ttyACM*`` /
    ``/dev/serial/by-id/...``); the JTAG reset needs the underlying *USB device*
    (to claim interface 0xFF on the SAME unit esptool just flashed — critical on
    a bench with several 303a:1001 on one hub). pyserial already knows the USB
    topology for each comport, so resolve it the same way
    ``ESPLoader.get_usb_vid_pid()`` does.

    Returns ``(usb_path, serial_number)`` where:
      * ``usb_path`` is espjtag's ``"<bus>-<port>.<port>..."`` matcher string
        (derived from pyserial's ``location`` like ``"1-1.3.1:1.0"`` by dropping
        the trailing ``":config.interface"``), or ``None`` if unknown;
      * ``serial_number`` is the device's USB ``iSerial`` (an alternative way to
        pin the exact unit), or ``None``.
    Either may be ``None``; espjtag falls back to "first 303a:1001 on the bus"
    when given ``None`` (fine for a single-device bench, ambiguous otherwise).
    """
    try:
        import serial.tools.list_ports as list_ports
    except ImportError:
        return None, None

    active_port = getattr(port, "port", None)
    if not active_port:
        return None, None
    # Resolve a by-id symlink to the real /dev/ttyACMx, matching get_usb_vid_pid.
    if active_port.startswith("/dev/") and os.path.islink(active_port):
        active_port = os.path.realpath(active_port)

    active_ports = [active_port]
    # macOS uses the "cu" call-up device for outgoing comms; match either.
    if sys.platform == "darwin" and "tty" in active_port:
        active_ports.append(active_port.replace("tty", "cu"))

    for p in list_ports.comports():
        if p.device in active_ports:
            usb_path = None
            location = getattr(p, "location", None)
            if location:
                # pyserial location on Linux is "<bus>-<ports>:<config>.<iface>";
                # espjtag wants just "<bus>-<ports>". Strip the ":..." suffix.
                usb_path = location.split(":", 1)[0]
            return usb_path, getattr(p, "serial_number", None)
    return None, None


class JTAGSystemReset(ResetStrategy):
    """Full-system reset over the built-in USB-Serial/JTAG vendor interface.

    Pulses the RISC-V Debug Module ndmreset (via the esp_usb_jtag protocol, by
    ``espjtag``) so the chip re-samples the BOOT strap and boots the app — the
    one reset that actually works on the C6 over USJ, where RTS/DTR and core-only
    resets are no-ops (esptool #970). RISC-V parts only (C3/C5/C6/H2/P4).

    Unlike its ``ResetStrategy`` siblings (``ClassicReset``/``USBJTAGSerialReset``
    /``HardReset``) it does NOT drive ``self.port``'s DTR/RTS lines — it opens a
    *separate* pyusb handle to the same physical device's 0xFF JTAG interface,
    runs the reset, and disposes it. ``self.port`` (the CDC console) stays open
    throughout; see this module's docstring on coexistence.

    Parameters
    ----------
    port:
        The open pyserial port esptool is using (the CDC console). Used only to
        locate the matching USB device; it is never written to.
    from_rom:
        ``True`` (default) for the post-flash case — use espjtag's
        ``reset_run_from_rom()`` (USB bus reset + the deeper OpenOCD-faithful
        reset-run handshake), the ONLY sequence bench-proven to boot a C6 out of
        post-flash ROM-download mode. ``False`` for the lighter "reboot a running
        core" case (bare ndmreset, ``espjtag.reset.reset_run()``).
    """

    def __init__(self, port, reset_delay=None, flow_control=False, from_rom=True):
        # ResetStrategy.__init__ stores port/reset_delay/flow_control; reuse it
        # so __call__ and friends still work, but we ignore reset_delay here.
        if reset_delay is None:
            super().__init__(port, flow_control=flow_control)
        else:
            super().__init__(port, reset_delay=reset_delay, flow_control=flow_control)
        self.from_rom = from_rom

    def __call__(self):
        """Run the JTAG reset.

        Overrides ``ResetStrategy.__call__`` because that base loop is built for
        DTR/RTS serial resets: it reopens ``self.port`` and only catches
        ``OSError`` (it would not handle a ``usb.core.USBError`` and the
        reopen-on-close dance is irrelevant to a JTAG reset that never touches the
        serial port). We do NOT reopen/close ``self.port`` here — the CDC port is
        esptool's and is left exactly as-is; the JTAG work happens on a separate
        USB handle inside ``reset()``.
        """
        self.reset()

    def reset(self):
        usb_path, serial_number = _serial_path_to_usb(self.port)
        self._run_jtag_reset(usb_path, serial_number)

    def _run_jtag_reset(self, usb_path, serial_number):
        """Lazily import espjtag and perform the reset on the matched device.

        Kept separate so the vendor-vs-dependency decision (see module docstring
        TODO) is isolated to this one method: a vendored implementation would
        replace the ``import espjtag`` here with esptool's own bundled transport,
        leaving the rest of the strategy untouched.
        """
        try:
            from espjtag.debug import EspUsbJtag
        except ImportError as e:
            raise JTAGResetUnavailable(
                "JTAG reset requested but the 'espjtag' package (and its pyusb "
                "dependency) is not available. Install it with `pip install "
                "espjtag` (and add a udev rule for raw access to USB 303a:1001), "
                "or choose a different --after reset mode."
            ) from e

        # Prefer the STABLE serial over the volatile usb_path: esptool's own
        # resets re-enumerate the USB-Serial/JTAG device, after which the bus-port
        # path can change but the serial does not — so serial is the robust pin on
        # a multi-device bus.
        if serial_number:
            log.print(f"JTAG reset: targeting USB serial {serial_number}.")
        elif usb_path:
            log.print(f"JTAG reset: targeting USB device {usb_path}.")
        else:
            log.note(
                "JTAG reset: could not resolve the exact USB device from the "
                "serial port; using the first matching USB-Serial/JTAG device on "
                "the bus. On a multi-device bus this may target the wrong unit."
            )

        try:
            # espjtag.EspUsbJtag accepts serial= (colon/case tolerant via
            # espjtag.transport.norm_serial); it wins when present. Else the
            # usb_path "<bus>-<ports>" matcher; else None -> first 303a:1001.
            if serial_number:
                jtag = EspUsbJtag(serial=serial_number)
            else:
                jtag = EspUsbJtag(usb_path)
        except TypeError:
            # Older espjtag without serial= support — fall back to usb_path.
            jtag = EspUsbJtag(usb_path)
        except Exception as e:  # noqa: BLE001 — pyusb raises a variety of types
            raise JTAGResetUnavailable(
                f"JTAG reset: could not open the USB-Serial/JTAG interface "
                f"({e}). Check the udev rule / permissions for USB 303a:1001."
            ) from e

        if self.from_rom:
            # The post-flash boot path: USB bus reset (clears the C6 download
            # latch) + the OpenOCD-faithful reset-run handshake. Bench-proven 3/3
            # on the C6; the bare ndmreset is NOT enough here (see module docs).
            log.print("Hard resetting via JTAG (full-system reset, boot from flash)...")
            jtag.reset_run_from_rom()
        else:
            # The lighter "reboot a running core" path: a bare ndmreset pulse.
            log.print("Resetting via JTAG (ndmreset, reboot running core)...")
            jtag.reset_run()
