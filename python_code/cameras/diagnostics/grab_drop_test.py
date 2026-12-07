"""Count successful vs discarded grabs per camera, with no video writing.

Usage:
    python grab_drop_test.py              # all cameras together
    python grab_drop_test.py 24908831     # only the listed serial(s)
    python grab_drop_test.py --limit 300  # throughput limit on, 300 MB/s per camera
    python grab_drop_test.py --fps 90     # cap frame rate (free run), like the recording script
    python grab_drop_test.py --trigger    # use hardware trigger on Line3
    python grab_drop_test.py --seconds 120  # test duration (default 15)
"""
import sys
import time
from collections import Counter

import pypylon.pylon as pylon

SERIALS = {"24908831", "24908832", "25000609", "25006505", "24676894", "24678651"}
NO_BINNING = {"40520488", "24676894"}  # same exclusions as multicamera_recording.py
SECONDS = 15

args = sys.argv[1:]
limit_mb = None
if "--limit" in args:
    i = args.index("--limit")
    limit_mb = float(args[i + 1])
    del args[i:i + 2]
fps = None
if "--fps" in args:
    i = args.index("--fps")
    fps = float(args[i + 1])
    del args[i:i + 2]
if "--seconds" in args:
    i = args.index("--seconds")
    SECONDS = float(args[i + 1])
    del args[i:i + 2]
use_trigger = "--trigger" in args
if use_trigger:
    args.remove("--trigger")
wanted = set(args) or SERIALS

tlf = pylon.TlFactory.GetInstance()
devices = [d for d in tlf.EnumerateDevices() if d.GetSerialNumber() in wanted]
print(f"found {len(devices)} of {len(wanted)} requested cameras: {[d.GetSerialNumber() for d in devices]}")

cams = pylon.InstantCameraArray(len(devices))
for i, cam in enumerate(cams):
    cam.Attach(tlf.CreateDevice(devices[i]))
cams.Open()

for i, cam in enumerate(cams):
    cam.SetCameraContext(i)
    sn = cam.DeviceInfo.GetSerialNumber()
    cam.MaxNumBuffer.Value = 240
    b = 1 if sn in NO_BINNING else 2
    cam.BinningHorizontal.Value = b
    cam.BinningVertical.Value = b
    if use_trigger:
        cam.TriggerMode.Value = "On"
        cam.TriggerSource.Value = "Line3"
        cam.TriggerActivation.Value = "RisingEdge"
    else:
        cam.TriggerMode.Value = "Off"
    if fps is None:
        cam.AcquisitionFrameRateEnable.Value = False
    else:
        cam.AcquisitionFrameRateEnable.Value = True
        cam.AcquisitionFrameRate.Value = fps
    if limit_mb is None:
        cam.DeviceLinkThroughputLimitMode.Value = "Off"
    else:
        cam.DeviceLinkThroughputLimitMode.Value = "On"
        cam.DeviceLinkThroughputLimit.Value = int(limit_mb * 1_000_000)
    print(
        f"[{i}] {sn} {cam.DeviceModelName.Value}: "
        f"{cam.Width.Value}x{cam.Height.Value} bin={cam.BinningHorizontal.Value} "
        f"pix={cam.PixelFormat.Value} payload={cam.PayloadSize.Value / 1e6:.2f}MB "
        f"exp={cam.ExposureTime.Value:.0f}us link={cam.DeviceLinkSpeed.Value / 1e6:.0f}MB/s "
        f"limitMode={cam.DeviceLinkThroughputLimitMode.Value} "
        f"limit={cam.DeviceLinkThroughputLimit.Value / 1e6:.0f}MB/s "
        f"fpsCap={'off' if fps is None else fps} "
        f"resultingFps={cam.ResultingFrameRate.Value:.1f}"
    )

ok, bad, errors = Counter(), Counter(), Counter()
cams.StartGrabbing()
end = time.time() + SECONDS
while time.time() < end:
    try:
        with cams.RetrieveResult(1000, pylon.TimeoutHandling_Return) as r:
            if not r.IsValid():
                continue
            c = r.GetCameraContext()
            if r.GrabSucceeded():
                ok[c] += 1
            else:
                bad[c] += 1
                errors[r.GetErrorDescription()] += 1
    except Exception as e:  # noqa: BLE001
        print("retrieve error:", e)
cams.StopGrabbing()

print(f"\nover {SECONDS}s:")
for i, cam in enumerate(cams):
    n_ok, n_bad = ok[i], bad[i]
    total = n_ok + n_bad
    pct = 100 * n_bad / total if total else 0
    print(f"[{i}] {cam.DeviceInfo.GetSerialNumber()}: {n_ok / SECONDS:.1f} good fps, "
          f"{n_bad} discarded ({pct:.1f}%), current link throughput "
          f"{cam.DeviceLinkCurrentThroughput.Value / 1e6:.0f}MB/s")
for msg, n in errors.items():
    print(f"  {n}x {msg}")
cams.Close()
