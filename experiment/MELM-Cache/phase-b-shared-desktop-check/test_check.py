from pathlib import Path
import unittest
from unittest.mock import patch

from check import GIB, MIB, Resources, client_stops, monitor_stops, resource_stops, review


class SharedDesktopChecks(unittest.TestCase):
    def setUp(self):
        self.before = Resources(GIB, 16 * GIB, 36 * GIB, 128 * MIB)
        self.during = Resources(14 * GIB, 16 * GIB, 5 * GIB, 120 * MIB)
        self.monitor = dict(drm_clients={7: "/usr/bin/gnome-shell", 12: "/review/melm-observer"},
                            kfd_pids=[12], owned_pids={12}, elapsed_seconds=60,
                            persisted_bytes=MIB, paging_delta=0,
                            watchdog_age_seconds=3, desktop_ok=True)

    def test_display_client_alone_can_pass_classifier(self):
        self.assertFalse(client_stops({7: "/usr/bin/gnome-shell"}, []))
        self.assertFalse(monitor_stops(self.during, **self.monitor))

    def test_competing_or_invisible_clients_stop(self):
        self.assertTrue(client_stops(None, []))
        self.assertTrue(client_stops({}, None))
        self.assertTrue(client_stops({7: "/usr/bin/steam"}, []))
        self.assertTrue(client_stops({}, [10, 12], owned_pids={12}))

    def test_resource_gates(self):
        self.assertFalse(resource_stops(self.before, before_load=True))
        self.assertTrue(resource_stops(Resources(2 * GIB, 16 * GIB, 36 * GIB, 128 * MIB),
                                       before_load=True))
        self.assertTrue(resource_stops(Resources(0, 16 * GIB, 35 * GIB, 128 * MIB),
                                       before_load=True))
        self.assertTrue(resource_stops(Resources(15 * GIB, 16 * GIB, 5 * GIB, 128 * MIB),
                                       before_load=False))

    def test_watchdog_paging_and_runtime_caps_fail_closed(self):
        for changes in ({"desktop_ok": False}, {"watchdog_age_seconds": None},
                        {"watchdog_age_seconds": 30}, {"paging_delta": None},
                        {"paging_delta": 1}, {"elapsed_seconds": 900},
                        {"persisted_bytes": 16 * MIB + 1}):
            with self.subTest(changes=changes):
                self.assertTrue(monitor_stops(self.during, **(self.monitor | changes)))

    def test_review_stays_closed_on_denied_inventory(self):
        with (patch("check.verify_local_files"), patch("check.check_device"),
              patch("check.get_resources", return_value=self.before),
              patch("check.DRM_CLIENTS") as drm, patch("check.KFD_PROCESSES") as kfd):
            drm.open.side_effect = PermissionError(13, "Permission denied")
            kfd.iterdir.return_value = []
            report = review(Path("."), Path("/tmp"))
        self.assertFalse(report["launch_permitted"])
        self.assertIn("complete DRM graphics client inventory unavailable", report["stops"])
