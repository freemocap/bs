from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import threading
from typing import Callable, Dict, List, Tuple, Union
import pypylon.pylon as pylon
import cv2 
import numpy as np
import matplotlib as mpl
import logging
import os
import psutil
import time
import ffmpeg
import fcntl

from diagnostics.timestamp_mapping import TimestampMapping

DEVICE_LINK_THROUGHPUT_LIMIT_MB_PER_S = 400

# "libx264" encodes on the CPU (the original setting); "h264_nvenc" encodes on the NVIDIA GPU.
VIDEO_ENCODER = "libx264"
# Size of each ffmpeg stdin pipe. None keeps the Linux default (64 KiB). The original 200 MB request (rounded up to
# 256 MiB) cut pipe throughput to ~30-40 fps per camera on the lab PC and dropped ~25% of frames; 16 MiB recorded
# 60 s at 90 fps from 5 cameras with zero drops (2026-12-06). Why the huge pipe got slow is not known.
FFMPEG_PIPE_SIZE_BYTES = 16 * 1024 * 1024

ENCODER_OPTIONS = {
    "libx264": {"preset": "ultrafast", "tune": "zerolatency"},
    "h264_nvenc": {"preset": "p1", "tune": "ll"},
}

logger = logging.getLogger(__name__)

logger.setLevel(logging.DEBUG)

file_handler = logging.FileHandler(f"/home/scholl-lab/recordings/basler_logs/{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log")
console_handler = logging.StreamHandler()

file_handler.setLevel(logging.DEBUG)
console_handler.setLevel(logging.INFO)

# Create a formatter and set it for both handlers
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
file_handler.setFormatter(formatter)
console_handler.setFormatter(formatter)

# Add handlers to the logger
logger.addHandler(file_handler)
logger.addHandler(console_handler)

@dataclass
class ImageShape:
    width: int
    height: int


def set_high_priority():
    process = psutil.Process(os.getpid())
    process.nice(-10)
    
    # process.cpu_affinity([0, 1, 2, 3])  # set which CPU cores to use - probably unnecessary? 


class MultiCameraRecording:
    def __init__(self, output_path: Path = Path(__file__).parent, nir_only: bool = True, fps: float = 30):
        self.tlf = pylon.TlFactory.GetInstance()

        self.all_devices = list(self.tlf.EnumerateDevices())
        self.nir_devices = [device for device in self.all_devices if "NIR" in device.GetModelName()]
        self.rgb_device = next(iter([device for device in self.all_devices if "150uc" in device.GetModelName()]), None)
        self.select_devices = [device for device in self.all_devices if int(device.GetSerialNumber()) in {24908831, 24908832, 25000609, 25006505, 25006505, 24676894, 24678651}]

        self.nir_only = nir_only
        if self.nir_only:
            self.devices = self.nir_devices
        else:
            # self.devices = self.all_devices
            self.devices = self.select_devices
        # self.devices = self.devices[:4]  # for debugging timing issues
        self.camera_array = self.create_camera_array()

        self.video_writer_dict = None
        self.fps = fps

        self.setup_image_format_converters()
        self.set_image_shapes()

        self.validate_output_path(output_path=output_path)

    def setup_image_format_converters(self):
        self.rgb_converter = pylon.ImageFormatConverter()
        self.nir_converter = pylon.ImageFormatConverter() 

        # converting to opencv bgr format
        self.rgb_converter.OutputPixelFormat = pylon.PixelType_BGR8packed
        self.rgb_converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned
        self.nir_converter.OutputPixelFormat = pylon.PixelType_Mono8
        self.nir_converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned

    def set_image_shapes(self):
        image_shapes = {}
        for index, camera in enumerate(self.camera_array):
            match self.devices[index].GetSerialNumber():
                case "24908831":
                    image_shapes[camera.GetCameraContext()] = ImageShape(width=2048, height=2048)
                case "24908832": 
                    image_shapes[camera.GetCameraContext()] = ImageShape(width=2048, height=2048)
                case "25000609":
                    image_shapes[camera.GetCameraContext()] = ImageShape(width=2048, height=2048)
                case "25006505": 
                    image_shapes[camera.GetCameraContext()] = ImageShape(width=2048, height=2048)
                case "40520488":
                    image_shapes[camera.GetCameraContext()] = ImageShape(width=1920, height=1200)
                case "24676894":
                    image_shapes[camera.GetCameraContext()] = ImageShape(width=1280, height=1024)
                case "24678651":
                    image_shapes[camera.GetCameraContext()] = ImageShape(width=1280, height=1024)
                case _: 
                    raise ValueError("Serial number does not match given values")
                
        self.image_shapes = image_shapes


    def validate_output_path(self, output_path: Path):
        output_path = Path(output_path)

        if output_path.exists() and not output_path.is_dir():
            raise ValueError(f"Output path {output_path} must be a directory, not a file")

        # if path exists, isn't empty, and isn't the default, make a new directory to avoid overwriting videos
        while output_path != Path(__file__).parent and output_path.exists() and next(output_path.iterdir(), None):
            stem = output_path.stem
            if len(split := stem.split("__")) > 1:
                split[-1] = "__" + str(int(split[-1]) + 1)
            else:
                split.append("__1")
            new_name = ''.join(split)
            output_path = output_path.parent / new_name

        if not output_path.stem == "raw_videos":
            output_path = output_path / "raw_videos"
        output_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Will save videos to {output_path}")
        self.output_path = output_path

    def create_camera_array(self) -> pylon.InstantCameraArray:
        # It is possible to do this with devices directly -> instant camera is a utility for making devices easier to work with
        # InstantCameraArray isn't threadsafe -> if we add this to skellycam, each device needs its own InstantCamera
        camera_array = pylon.InstantCameraArray(len(self.devices))

        for index, cam in enumerate(camera_array):
            cam.Attach(self.tlf.CreateDevice(self.devices[index]))

        return camera_array

    def open_camera_array(self):
        if not self.camera_array.IsOpen():
            self.camera_array.Open()

            index_to_serial_number_mapping = {}

            for index, camera in enumerate(self.camera_array):
                camera_serial = camera.DeviceInfo.GetSerialNumber()
                logger.info(f"set context {index} for camera {camera_serial}")
                camera.SetCameraContext(index) # this gives us an easy to enumerate camera id, but we may prefer using serial number + dictionaries
                index_to_serial_number_mapping[index] = camera_serial
            
            with open(self.output_path / "index_to_serial_number_mapping.json", mode="x") as f:
                json.dump(index_to_serial_number_mapping, f, indent=4)

    def close_camera_array(self):
        self.camera_array.Close()

    def set_hardware_triggering(self, hardware_triggering: bool = False):
        self.hardware_triggering = hardware_triggering
        if hardware_triggering:
            for camera in self.camera_array:
                camera.TriggerMode.Value = "On"
                camera.TriggerSource.Value = "Line3"
                camera.TriggerActivation.Value = "RisingEdge"
        else:
            for camera in self.camera_array:
                camera.TriggerMode.Value = "Off"
        for camera in self.camera_array:
            logger.info(f"Camera {camera.GetCameraContext()} triggering mode is {camera.TriggerMode.Value}")

    def camera_information(self):
        """See list of options for this here: https://docs.baslerweb.com/pylonapi/net/T_Basler_Pylon_PLCamera"""
        for cam in self.camera_array:
            logger.info(f"Camera information for camera {cam.GetCameraContext()}")
            logger.info(f"\tMax number of buffers: {cam.MaxNumBuffer.Value}")
            logger.info(f"\tMax buffer size: {cam.StreamGrabber.MaxBufferSize.Value}")
            logger.info(f"\tExposure time: {cam.ExposureTime.Value}")
            logger.info(f"\tFrame rate: {cam.AcquisitionFrameRate.Value}")
            # logger.info(f"\tShutter mode: {cam.ShutterMode.Value}")
            logger.info(f"\tGain: {cam.Gain.Value}")

    def set_max_num_buffer(self, num: int):
        "The maximum number of buffers that are allocated and used for grabbing."
        for cam in self.camera_array:
            cam.MaxNumBuffer.Value = num

    def set_fps(self, fps: float):
        self.fps = fps

        if self.video_writer_dict:  # Video writers need to match fps
            self.release_video_writers_ffmpeg()
            self.create_video_writers_ffmpeg()

    def set_exposure_time(self, camera, exposure_time: int):
        camera.ExposureTime.Value = exposure_time
        logger.info(f"Set exposure time for camera {camera.GetCameraContext()} to {exposure_time} {camera.ExposureTime.Unit}")

    def set_gain(self, camera, gain: float):
        camera.Gain.Value = gain
        logger.info(f"Set gain for camera {camera.GetCameraContext()} to {gain}")
    
    def set_image_resolution(self, binning_factor: int):
        if binning_factor not in (1, 2, 3, 4):
            raise RuntimeError(f"Valid binning factors are 1, 2, 3, 4 - you provided {binning_factor}")
        
        for cam in self.camera_array:
            serial_number = self.devices[cam.GetCameraContext()].GetSerialNumber()
            if serial_number == "40520488" or serial_number == "24676894":
                cam.BinningHorizontal.Value = 1
                cam.BinningVertical.Value = 1
            else:
                logger.info(f"setting binning for camera with serial number {serial_number}")
                cam.BinningHorizontal.Value = binning_factor
                cam.BinningVertical.Value = binning_factor
                updated_image_shape = ImageShape(
                    width=int(self.image_shapes[cam.GetCameraContext()].width / binning_factor),
                    height=int(self.image_shapes[cam.GetCameraContext()].height / binning_factor),
                )
                self.image_shapes[cam.GetCameraContext()] = updated_image_shape
                logger.info(f"New image shape is {updated_image_shape}")

        if self.video_writer_dict:  # Video writers need to match image height and width
            self.release_video_writers_ffmpeg()
            self.create_video_writers_ffmpeg()

    def _set_fps_during_grabbing(self):
        for cam in self.camera_array:
            cam.AcquisitionFrameRateEnable.SetValue(True)
            cam.AcquisitionFrameRate.SetValue(self.fps)
            logger.info(f"Cam {cam.GetCameraContext()} FPS set to {cam.AcquisitionFrameRate.Value}")
            logger.info(f"Cam {cam.GetCameraContext()} Actual FPS is {cam.ResultingFrameRate.Value}")

    def _turn_off_device_throughput_limit(self):
        """The original setting (throughput limit off). Not called; _grab_frames uses _set_device_throughput_limit."""
        for cam in self.camera_array:
            cam.DeviceLinkThroughputLimitMode.SetValue("Off")

    def _set_max_transfer_size(self):
        for cam in self.camera_array:
            cam.StreamGrabber.MaxBufferSize.SetValue(1280*1024)
            cam.StreamGrabber.MaxTransferSize.SetValue(4*1024*1024)
            logger.info(f"Cam {cam.GetCameraContext()} max transfer size: {cam.StreamGrabber.MaxTransferSize.Value}")

    def _device_link_info(self):
        for cam in self.camera_array:
            logger.info(f"Cam {cam.GetCameraContext()} device link current throughput {cam.DeviceLinkCurrentThroughput.Value}")
            logger.info(f"Cam {cam.GetCameraContext()} device link speed {cam.DeviceLinkSpeed.Value}")
            logger.info(f"Cam {cam.GetCameraContext()} device link throughput limit {cam.DeviceLinkThroughputLimit.Value}")

    def _set_device_throughput_limit(self, limit_mb_per_s: float = DEVICE_LINK_THROUGHPUT_LIMIT_MB_PER_S):
        """Turn the per-camera USB throughput limit on.

        With the limit off, cameras burst frames at full link speed and, with several cameras running at once,
        drop ~2% of frames with "Payload data has been discarded". With the limit on they pace transfers.
        The acA2040-90umNIR cameras budget the limit against the unbinned 2048x2048 frame (~4.2 MB) even when
        binning, so 90 fps needs ~380+ MB/s. 400 MB/s measured clean at 90 fps on 2026-12-06 (grab_drop_test.py).
        """
        for cam in self.camera_array:
            cam.DeviceLinkThroughputLimitMode.SetValue("On")
            cam.DeviceLinkThroughputLimit.SetValue(int(limit_mb_per_s * 1_000_000))
            logger.info(
                f"Cam {cam.GetCameraContext()} throughput limit {cam.DeviceLinkThroughputLimit.Value / 1e6:.0f} MB/s, "
                f"resulting frame rate {cam.ResultingFrameRate.Value:.1f}"
            )

    def _hold_free_running_cameras(self) -> bool:
        """Put free-running cameras in software-trigger mode so they take no frames while StartGrabbing runs.

        Returns True if cameras were held (and must be released with _release_held_cameras after StartGrabbing).
        With hardware triggering the cameras already wait for trigger pulses, so nothing is changed.
        """
        if getattr(self, "hardware_triggering", False):
            return False
        for cam in self.camera_array:
            cam.TriggerSelector.Value = "FrameStart"
            cam.TriggerSource.Value = "Software"
            cam.TriggerMode.Value = "On"
        return True

    def _release_held_cameras(self):
        """Switch held cameras back to free running, as close together in time as possible."""
        for cam in self.camera_array:
            cam.TriggerMode.Value = "Off"

    @staticmethod
    def _as_ranges(numbers: list[int]) -> str:
        """[1, 2, 3, 7, 9, 10] -> '1-3, 7, 9-10'"""
        ranges = []
        for number in sorted(numbers):
            if ranges and number == ranges[-1][1] + 1:
                ranges[-1][1] = number
            else:
                ranges.append([number, number])
        return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in ranges)

    def report_dropped_frames(self, dropped_frames: list[list[tuple[int, float]]], loop_duration: float):
        """Save the full per-camera dropped frame lists to dropped_frames.json in the output folder, and log a short summary.

        The full lists go only to the json: with many drops, logging them floods the terminal.
        """
        counts = [len(d) for d in dropped_frames]
        logger.info(f"recording loop ran {loop_duration:.1f} s; dropped frames per camera: {counts}")
        time_to_first_drop = {cam_id: round(drops[0][1], 3) for cam_id, drops in enumerate(dropped_frames) if drops}

        cameras = {}
        for cam_id, drops in enumerate(dropped_frames):
            image_numbers = [image_number for image_number, _ in drops]
            seconds = [round(t, 3) for _, t in drops]
            per_second = np.bincount(np.array(seconds, dtype=int)) if drops else np.array([], dtype=int)
            cameras[cam_id] = {
                "serial_number": self.devices[cam_id].GetSerialNumber(),
                "count": len(drops),
                "first_drop_s": seconds[0] if drops else None,
                "last_drop_s": seconds[-1] if drops else None,
                "image_number_ranges": self._as_ranges(image_numbers),
                "drops_per_second_since_start": {s: int(n) for s, n in enumerate(per_second) if n},
                "image_numbers": image_numbers,
                "seconds_since_start": seconds,
            }

        report = {
            "loop_duration_s": round(loop_duration, 3),
            "time_to_first_dropped_frame_s": time_to_first_drop,
            "dropped_frame_counts": counts,
            "cameras": cameras,
        }
        report_path = self.output_path / "dropped_frames.json"
        with open(report_path, mode="w") as f:
            json.dump(report, f, indent=4)

        if time_to_first_drop:
            logger.info(f"full dropped frame lists saved to {report_path}")
            for cam_id, first_drop in time_to_first_drop.items():
                logger.info(f"camera {cam_id} ({cameras[cam_id]['serial_number']}): time to first dropped frame {first_drop:.1f} s ({counts[cam_id]} dropped)")

    def pylon_internal_statistics(self):
        successful_recording = True
        for cam in self.camera_array:
            logger.info(f"pylon internal statistics for camera {cam.GetCameraContext()}")

            logger.info(f"total buffer count: {cam.StreamGrabber.Statistic_Total_Buffer_Count.GetValue()}")
            logger.info(f"failed buffer count: {cam.StreamGrabber.Statistic_Failed_Buffer_Count.GetValue()}")
            if cam.StreamGrabber.Statistic_Failed_Buffer_Count.GetValue() > 0:
                successful_recording = False
            # logger.info(f"buffer underrun count: {cam.StreamGrabber.Statistic_Buffer_Underrun_Count.GetValue()}") # these below are all allegedly supported but throw errors
            # logger.info(f"total packet count: {cam.StreamGrabber.Statistic_Total_Packet_Count.GetValue()}")
            # logger.info(f"failed packet count: {cam.StreamGrabber.Statistic_Failed_Packet_Count.GetValue()}")
            # logger.info(f"resend request count: {cam.StreamGrabber.Statistic_Resend_Request_Count.GetValue()}")
            # logger.info(f"resend packet count: {cam.StreamGrabber.Statistic_Resend_packet_Count.GetValue()}")

        if successful_recording == False:
            logger.error("FRAMES WERE DROPPED \nYou may need to lower the framerate, reduce the frame size, or increase max number of buffers")
        else:
            logger.info("No frames dropped, recording was successful")
            

    def create_video_writers(self, output_folder: Union[str, Path, None] = None) -> dict:
        if output_folder is None:
            output_folder = self.output_path
        self.video_writer_dict = {}
        for index, camera in enumerate(self.camera_array):
            file_name = f"{camera.DeviceInfo.GetSerialNumber()}.mp4"
            camera_fps = self.fps
            frame_shape = (self.image_shapes[camera.GetCameraContext()].width, self.image_shapes[camera.GetCameraContext()].height)

            writer = cv2.VideoWriter(
                str(Path(output_folder) / file_name),
                cv2.VideoWriter.fourcc(*'x265'),
                camera_fps,
                frame_shape, # width, height
                isColor=False
            )

            self.video_writer_dict[index] = writer

        return self.video_writer_dict
    
    def release_video_writers(self):
        if self.video_writer_dict:
            for video_writer in self.video_writer_dict.values():
                video_writer.release()

        self.video_writer_dict = None
        logger.info("Video writers released")

    def write_frame(self, frame: np.ndarray, cam_id: int, frame_number: int):
        if self.video_writer_dict is None:
            raise RuntimeError("Attempted to write frame before video writers were created")

        writer = self.video_writer_dict[cam_id]
        if not writer.isOpened():
            raise RuntimeWarning(f"Attmpted to write frame to unopened video writer: cam {cam_id}")
        writer.write(frame)  # Check if pylon's ImageFormatConverter is faster
        if not writer.isOpened():
            raise RuntimeWarning(f"Failed to write frame #{frame_number}")
        
    def create_video_writers_ffmpeg(self, output_folder: Union[str, Path, None] = None) -> dict:
        if output_folder is None:
            output_folder = self.output_path
        self.video_writer_dict = {}
        for index, camera in enumerate(self.camera_array):
            file_name = f"{camera.DeviceInfo.GetSerialNumber()}.mp4"
            frame_width = self.image_shapes[camera.GetCameraContext()].width
            frame_height = self.image_shapes[camera.GetCameraContext()].height

            writer = (
                ffmpeg
                .input('pipe:', framerate=str(self.fps), format='rawvideo', pix_fmt='gray', s=f'{frame_width}x{frame_height}')
                .output(str(Path(output_folder) / file_name), 
                    vcodec=VIDEO_ENCODER,
                    pix_fmt='yuv420p',
                    **ENCODER_OPTIONS[VIDEO_ENCODER],
                )
                .overwrite_output()
                .run_async(pipe_stdin=True, quiet=False)
            )
            fd = writer.stdin.fileno()
            if FFMPEG_PIPE_SIZE_BYTES is not None:
                fcntl.fcntl(fd, fcntl.F_SETPIPE_SZ, FFMPEG_PIPE_SIZE_BYTES)
            logger.info(
                f"camera {index}: {frame_width}x{frame_height}, {VIDEO_ENCODER}, "
                f"pipe size {fcntl.fcntl(fd, fcntl.F_GETPIPE_SZ) / 2**20:.2f} MiB"
            )
            self.video_writer_dict[index] = writer

        return self.video_writer_dict
    
    def release_video_writers_ffmpeg(self):
        for writer in self.video_writer_dict.values():
            writer.stdin.close()
            writer.wait()

    def write_frame_ffmpeg(self, frame: np.ndarray, cam_id: int, frame_number: int):
        if self.video_writer_dict is None:
            raise RuntimeError("Attempted to write frame before video writers were created")
        writer = self.video_writer_dict[cam_id]
        # write the array's memory directly (no .tobytes() copy); frame must be C-contiguous, which pylon buffers are
        writer.stdin.write(memoryview(frame).cast("B"))


    def get_timestamp_mapping(self) -> TimestampMapping:
        """
        Timestamps are given in ns since camera was powered on. Latching the timestamp gets the current value, which can then be pulled from the latch value.
        This allows us to calculate the timestamp values from (roughly) the same moment in time.
        Synchronization will be off by the lag between first camera latch and last camera latch.
        TODO: find if there is a method for latching an entire camera array at once
        See https://docs.baslerweb.com/timestamp for more info.
        """
        start = time.perf_counter_ns()
        [camera.TimestampLatch.Execute() for camera in self.camera_array]

        # TODO: there's a slight inaccuracy in timing here, as the timestamp mapping is created after the dictionary construction
        starting_timestamps = {camera.GetCameraContext(): camera.TimestampLatchValue.Value for camera in self.camera_array}
        timestamp_mapping = TimestampMapping(camera_timestamps=starting_timestamps)
        end = time.perf_counter_ns()
        logger.debug(f"time from before latch to after timestamp mapping: {end - start} ns")

        return timestamp_mapping

    def _grab_frames(self, condition: Callable, number_of_frames: int):
        frame_counts = [0] * len(self.devices)
        # failed grabs per camera, as (pylon image number, seconds since the loop started)
        dropped_frames: list[list[tuple[int, float]]] = [[] for _ in range(len(self.devices))]
        timestamps = np.zeros((len(self.devices), number_of_frames)) # how to handle this if we don't know number of frames in advance?
        self._set_device_throughput_limit()
        # self._set_max_transfer_size()
        total_start = time.perf_counter_ns()
        starting_timestamps = self.get_timestamp_mapping()
        self._set_fps_during_grabbing()
        # StartGrabbing allocates and queues MaxNumBuffer buffers per camera, which takes several seconds. Free-running
        # cameras (no hardware trigger) start acquiring during it, fill the queue with a backlog before the loop below
        # starts, and discard frames while it drains (2026-12-06). So hold them in software-trigger mode (no frames)
        # during StartGrabbing, then switch them all to free running right before the loop.
        cameras_held = self._hold_free_running_cameras()
        start_grabbing = time.perf_counter()
        self.camera_array.StartGrabbing()
        logger.info(f"StartGrabbing took {time.perf_counter() - start_grabbing:.2f} s")
        if cameras_held:
            self._release_held_cameras()
        # self._device_link_info()
        logger.info("Starting recording...")
        loop_start = time.perf_counter()
        while True:
            grab_start = time.perf_counter_ns()
            with self.camera_array.RetrieveResult(1000) as result:
                if result.GrabSucceeded():
                    retrieve_time = (time.perf_counter_ns()-grab_start)
                    time_retrieve_ns += retrieve_time

                    process_start = time.perf_counter_ns()
                    image_number = result.ImageNumber 
                    cam_id = result.GetCameraContext()
                    frame_counts[cam_id] = image_number
                    timestamp = result.GetTimeStamp() - starting_timestamps.camera_timestamps[cam_id]
                    logger.debug(f"cam #{cam_id}  image #{image_number} timestamp: {timestamp}")
                    try:
                        timestamps[cam_id, image_number-1] = timestamp
                        # if cam_id == 4:
                        #     frame = self.rgb_converter.Convert(result)
                        #     image = frame.Array
                        # else:
                        # Zero-copy: write straight from pylon's buffer to the ffmpeg pipe. result.Array and .tobytes()
                        # each allocate a fresh 1 MB copy per frame, and on this machine allocating memory costs ~3 ms
                        # per MB (2026-12-06), which made the loop too slow to keep up at 90 fps.
                        array_convert_start = time.perf_counter_ns()
                        with result.GetArrayZeroCopy() as frame:
                            array_convert_time = (time.perf_counter_ns() - array_convert_start)
                            write_frame_start = time.perf_counter_ns()
                            self.write_frame_ffmpeg(frame=frame, cam_id=cam_id, frame_number=frame_counts[cam_id])
                            write_frame_time = (time.perf_counter_ns() - write_frame_start)
                        time_array_ns += array_convert_time
                        time_write_ns[cam_id] += write_frame_time
                    except IndexError:
                        # TODO: dynamically resize timestamps array
                        pass  
                        
                    if condition(frame_counts):
                        break

                    process_time = (time.perf_counter_ns()-process_start)

                    # logger.info(f"""
                    #     Retrieve Result: {(retrieve_time / 1_000_000):.4f}ms
                    #     Basic Processing: {(process_time / 1_000_000):.4f}ms
                    #     Array Conversion: {(array_convert_time / 1_000_000):.4f}ms
                    #     Image Conversion: {(image_convert_time / 1_000_000):.4f}ms
                    #     Write Frame: {(write_frame_time / 1_000_000):.4f}ms
                    #     """)
                else:
                    # Only the first failure per camera goes to the console: printing every failure slows this loop,
                    # which causes more drops. All of them are summarized at the end.
                    failed_cam = result.GetCameraContext()
                    dropped_frames[failed_cam].append((result.ImageNumber, time.perf_counter() - loop_start))
                    if len(dropped_frames[failed_cam]) == 1:
                        logger.error(
                            f"first dropped frame from camera {failed_cam} (image #{result.ImageNumber}, "
                            f"{dropped_frames[failed_cam][0][1]:.1f} s in): {result.GetErrorDescription()}"
                        )
                    logger.debug(f"grab unsuccessful from camera {failed_cam}: {result.GetErrorDescription()} "
                                 f"(image #{result.ImageNumber}, timestamp {result.GetTimeStamp()})")

        loop_duration = time.perf_counter() - loop_start

        # TODO: would we get better failure handling if this were in a finally clause on the while loop?
        # Stop grabbing BEFORE closing the writers: closing waits for ffmpeg to finish encoding (seconds), and cameras
        # still grabbing meanwhile fill the buffers and get counted as dropped frames even though recording is over.
        loop_duration = time.perf_counter() - loop_start
        self.camera_array.StopGrabbing()
        self.release_video_writers_ffmpeg()
        logger.info(f"recording loop ran {loop_duration:.1f} s; failed grabs per camera: {failed_counts}")
        logger.info(
            f"loop time spent: waiting for frames {time_retrieve_ns / 1e9:.1f} s, result.Array {time_array_ns / 1e9:.1f} s, "
            f"writing to ffmpeg per camera {[round(t / 1e9, 1) for t in time_write_ns]} s"
        )
        for cam_id, times in enumerate(failure_times):
            if times:
                per_second = np.bincount(np.array(times, dtype=int))
                busiest = {int(sec): int(n) for sec, n in enumerate(per_second) if n}
                logger.info(f"camera {cam_id} failures by second since start: {busiest}")
        final_timestamps = self.get_timestamp_mapping()
        self.save_timestamps(timestamps=timestamps, starting_mapping=starting_timestamps, ending_mapping=final_timestamps)
        logger.info(f"frame counts: {frame_counts}")
        mcr.pylon_internal_statistics()
        # last, so the time to first dropped frame per camera is the final thing printed
        self.report_dropped_frames(dropped_frames=dropped_frames, loop_duration=loop_duration)

    def grab_n_frames(self, number_of_frames: int):
        self._grab_frames(condition=lambda frame_counts: min(frame_counts) >= number_of_frames, number_of_frames=number_of_frames)

    def grab_n_seconds(self, number_of_seconds: float):
        number_of_frames = int(number_of_seconds * self.fps)
        self._grab_frames(condition=lambda frame_counts: min(frame_counts) >= number_of_frames, number_of_frames=number_of_frames)

    def grab_until_input(self):
        stop_event = threading.Event()

        def stop_on_input(stop_event):
            input("Press Enter to stop...\n")
            stop_event.set()
        input_thread = threading.Thread(target=stop_on_input, args=(stop_event,))
        input_thread.start()

        self._grab_frames(condition=lambda frame_counts: stop_event.is_set(), number_of_frames=1000000)  # initialize with 1 million frames, or about 1 hour of input at 60 fps with 4 cameras

        input_thread.join()

    def trim_timestamp_zeros(self, timestamps: np.ndarray):
        nonzero = np.nonzero(timestamps)
        return timestamps[:, :nonzero[1].max() + 1]

    def save_timestamps(self, timestamps: np.ndarray, starting_mapping: TimestampMapping, ending_mapping: TimestampMapping):
        timestamps = self.trim_timestamp_zeros(timestamps)
        np.save(self.output_path / "timestamps.npy", timestamps)

        with open(self.output_path / "timestamp_mapping.json", mode="x") as f:
            combined_data = {
                "starting_mapping": starting_mapping.model_dump(),
                "ending_mapping": ending_mapping.model_dump()
            }
            json.dump(combined_data, f, indent=4)

    def grab_until_failure(self):
        self.camera_array.StartGrabbing()
        frame_list = []
        while True:
            with self.camera_array.RetrieveResult(1000) as result:
                if result.GrabSucceeded():
                    image_number = result.ImageNumber
                    cam_id = result.GetCameraContext()
                    logger.debug(f"cam #{cam_id}  image #{image_number} timestamp: {result.GetTimeStamp()}")
                    frame_list.append(result.Array)
                    
                else:
                    logger.error(f"grab unsuccessful from camera {result.GetCameraContext()}")
                    logger.error(f"error description: {result.GetErrorDescription()}")
                    break

        self.camera_array.StopGrabbing()
        logger.info(f"grabbed {len(frame_list)} frames before failure")

def make_session_folder_at_base_path(base_path: Path) -> Path:
    now = datetime.now()
    output_path_name = f"session_{now.year}-{now.month:02}-{now.day:02}"

    output_path = base_path / output_path_name

    output_path.mkdir(parents=True, exist_ok=True)

    return output_path

if __name__=="__main__":
    set_high_priority()
    base_path = Path("/home/scholl-lab/recordings")  


    
    #recording_name = "calibration" #P: postnatal day (age), EO: eyes open day (how long)
    #recording_name = "ferret_416_P51_E12" #P: postnatal day (age), EO: eyes open day (how long)
    #recording_name = "ferret_407_P47_E14" #P: postnatal day (age), EO: eyes open day (how long)
    #recording_name = "ferret_403_P51_E9" #P: postnatal day (age), EO: eyes open day (how long)
    #recording_name = "ferret_041_E17_gratings_midsf"
    recording_name = "ryan_error_yaw_keep"


    output_path = make_session_folder_at_base_path(base_path=base_path) / recording_name

    mcr = MultiCameraRecording(output_path=output_path, nir_only=False)
    mcr.open_camera_array()

    mcr.set_max_num_buffer(240)
    mcr.set_fps(90)

    mcr.set_image_resolution(binning_factor=2)
    
    mcr.set_hardware_triggering(hardware_triggering=False)  # TODO: back to True once the hardware triggers are running again

    for index, camera in enumerate(mcr.camera_array):
        match mcr.devices[index].GetSerialNumber():
            case "24908831":
                mcr.set_exposure_time(camera, exposure_time=5000)
                mcr.set_gain(camera, gain=1)
            case "24908832": 
                mcr.set_exposure_time(camera, exposure_time=5000)
                mcr.set_gain(camera, gain=0)
            case "25000609": 
                mcr.set_exposure_time(camera, exposure_time=5000)
                mcr.set_gain(camera, gain=0)
            case "25006505":  
                mcr.set_exposure_time(camera, exposure_time=5000)
                mcr.set_gain(camera, gain=0.5)
            case "40520488":
                mcr.set_exposure_time(camera, exposure_time=4500)
                mcr.set_gain(camera, gain=0)
            case "24676894":
                mcr.set_exposure_time(camera, exposure_time=4500)
                mcr.set_gain(camera, gain=0)
            case "24678651":
                mcr.set_exposure_time(camera, exposure_time=4500)
                mcr.set_gain(camera, gain=0)
            case _: 
                raise ValueError("Serial number does not match given values")
        
    mcr.camera_information()

    mcr.create_video_writers_ffmpeg()
    # mcr.grab_n_frames(1)  # Divide frames by fps to get time
    mcr.grab_n_seconds(1*60)
    # mcr.grab_until_input()  # press enter to stop recording, will run until enter is pressed


    mcr.close_camera_array()
    # TODO: this segfaults on close every time
