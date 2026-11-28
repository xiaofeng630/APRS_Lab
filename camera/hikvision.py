"""PanoSeeker 的可见光相机接口，适用于本项目的海康 Linux x86_64 SDK。"""

import ctypes as C
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import logging
import math
import os
from pathlib import Path
import runpy
import threading
import time

import cv2
import numpy as np


DEFAULT_SDK_DIR = Path(__file__).resolve().parents[2] / "HCNetSDKV6.1.11.30_build20260805_linux64"
CHANNEL = 1
GET_PTZ_ABSOLUTE, GET_GIS, SET_PTZ_POSITION = 6696, 3711, 292
I32, U32, U16, U8, Float, Ptr = C.c_int32, C.c_uint32, C.c_uint16, C.c_ubyte, C.c_float, C.c_void_p
LOG = logging.getLogger(__name__)
_SDK_LOCK = threading.Lock()


class _StdConfig(C.Structure):
    _fields_ = [
        ("condition", Ptr), ("condition_size", U32), ("input", Ptr), ("input_size", U32),
        ("output", Ptr), ("output_size", U32), ("status", Ptr), ("status_size", U32),
        ("xml", Ptr), ("xml_size", U32), ("data_type", U8), ("reserved", U8 * 23),
    ]


class _PtzInfo(C.Structure):
    _fields_ = [("pan", Float), ("tilt", Float), ("zoom", Float), ("focus", U32), ("reserved", U8 * 4)]


class _PtzAbsoluteEx(C.Structure):
    _fields_ = [
        ("size", U32), ("ptz", _PtzInfo), ("focal_length", U32),
        ("pan_speed", Float), ("tilt_speed", Float), ("zoom_type", U8), ("reserved", U8 * 123),
    ]


class _GisInfo(C.Structure):
    # Unused members keep their layout as declared in NET_DVR_GIS_INFO.
    _fields_ = [
        ("size", U32), ("azimuth", Float), ("hfov", Float), ("vfov", Float),
        ("visible_radius", Float), ("max_visible_radius", Float), ("flags", U8 * 4),
        ("latitude_longitude", U32 * 6), ("legacy_pose", U32 * 7), ("sensor", U32 * 11),
        ("pose", _PtzInfo), ("fov_limits", Float * 4), ("reserved", U8 * 220),
    ]


class _PtzPosition(C.Structure):
    _fields_ = [(name, U16) for name in ("action", "pan", "tilt", "zoom")]


class _FrameInfo(C.Structure):
    _fields_ = [(name, I32) for name in ("width", "height", "stamp", "type", "fps")] + [("number", U32)]


_RealCallback = C.CFUNCTYPE(None, I32, U32, Ptr, U32, Ptr)
_DecodeCallback = C.CFUNCTYPE(None, I32, Ptr, I32, C.POINTER(_FrameInfo), Ptr, I32)


@dataclass(frozen=True)
class Pose:
    pan: float
    tilt: float
    zoom: float


@dataclass(frozen=True)
class Observation:
    rgb: np.ndarray
    pan: float
    tilt: float
    zoom: float
    hfov: float
    vfov: float
    width: int
    height: int
    timestamp: str
    frame_id: int

    def metadata(self) -> dict:
        """字段与观测一致，省略图像数组，便于保存为 JSON。"""
        return {name: value for name, value in vars(self).items() if name != "rgb"}


@dataclass(frozen=True)
class _Frame:
    yuv: bytes
    width: int
    height: int
    received: float
    timestamp: str
    frame_id: int

    def rgb(self) -> np.ndarray:
        image = np.frombuffer(self.yuv, np.uint8).reshape(self.height * 3 // 2, self.width)
        return cv2.cvtColor(image, cv2.COLOR_YUV2RGB_YV12)


def pan_delta(value: float, reference: float) -> float:
    """有符号的最短水平角差，范围 [-180, 180)。"""
    return (value - reference + 180.0) % 360.0 - 180.0


def _position_command(pan: float, tilt: float) -> tuple[Pose, _PtzPosition]:
    if not math.isfinite(pan) or not math.isfinite(tilt) or not -90 <= tilt <= 90:
        raise ValueError("Pan 必须为有限角度，Tilt 必须在 [-90°, 90°]")
    p = int((Decimal(str(pan % 360)) * 10).to_integral_value(rounding=ROUND_HALF_UP)) % 3600
    t = int((Decimal(str(tilt)) * 10).to_integral_value(rounding=ROUND_HALF_UP))
    # wAction=5 只定位 P/T。传统接口的十进制数字按 BCD 传输，负 Tilt 先回绕。
    return Pose(p / 10, t / 10, 1.0), _PtzPosition(5, int(str(p), 16), int(str(t % 3600), 16), 0)


def _near(a: Pose, b: Pose, degrees: float) -> bool:
    return (abs(pan_delta(a.pan, b.pan)) <= degrees + 1e-9
            and abs(a.tilt - b.tilt) <= degrees + 1e-9
            and abs(a.zoom - b.zoom) <= 0.005)


def _bind(library, declarations):
    for name, args, result in declarations:
        function = getattr(library, name)
        function.argtypes = args
        function.restype = result


class HikCamera:
    """一个 SDK 会话。用 with 打开和释放，对外坐标为度，Zoom 为倍率。"""

    def __init__(self, host: str, username: str, password: str, *, port: int = 8000,
                 sdk_dir: Path | None = None):
        self._login_fields = {}
        for name, value, length in (
            ("sDeviceAddress", host, 129), ("sUserName", username, 64), ("sPassword", password, 64)
        ):
            encoded = value.encode("utf-8")
            if not encoded or b"\0" in encoded or len(encoded) >= length:
                raise ValueError(f"{name} 必须非空且小于 {length} 字节，不能包含 NUL")
            self._login_fields[name] = encoded
        if not 1 <= port <= 65535:
            raise ValueError("SDK 端口必须在 1–65535")
        self._device_port = port
        self._sdk_dir = Path(sdk_dir or os.getenv("HIK_SDK_DIR") or DEFAULT_SDK_DIR).resolve()
        self._api_lock = threading.RLock()
        self._frame_ready = threading.Condition()
        self._decoder_lock = threading.Lock()
        self._accept_stream = threading.Event()
        self._initialized = self._owns_sdk = self._stream_open = self._decoder_playing = False
        self._user = self._preview = self._decoder_port = -1
        self._frame = self._stream_error = None
        self._frame_id = self._stream_generation = 0
        self._real_cb = _RealCallback(self._on_stream)
        self._decode_cb = _DecodeCallback(self._on_frame)

    def _load_sdk(self):
        # 仅载入厂商示例的 ABI 定义，项目自身负责登录、取流和控制。
        definitions = runpy.run_path(str(self._sdk_dir / "Demo示例/3-Python开发示例/"
                                         "1-预览取流解码Demo/HCNetSDK.py"))
        self._login_type = definitions["NET_DVR_USER_LOGIN_INFO"]
        self._device_type = definitions["NET_DVR_DEVICEINFO_V40"]
        self._preview_type = definitions["NET_DVR_PREVIEWINFO"]
        self._sdk_path_type = definitions["NET_DVR_LOCAL_SDK_PATH"]
        abi = (C.sizeof(self._login_type), C.sizeof(self._device_type), C.sizeof(self._preview_type),
               self._preview_type.hPlayWnd.offset, self._preview_type.bBlocked.offset,
               C.sizeof(_StdConfig), C.sizeof(_PtzAbsoluteEx), C.sizeof(_GisInfo), C.sizeof(_PtzPosition))
        if abi != (416, 344, 280, 12, 16, 104, 160, 380, 8):
            raise RuntimeError(f"HCNetSDK Linux x86_64 ABI 不匹配：{abi}")
        lib = self._sdk_dir / "库文件"
        self._dependencies = [C.CDLL(str(lib / name), mode=C.RTLD_GLOBAL)
                              for name in ("libhpr.so", "libHCCore.so")]
        self._sdk = C.CDLL(str(lib / "libhcnetsdk.so"))
        self._play = C.CDLL(str(lib / "libPlayCtrl.so"))
        _bind(self._sdk, [
            ("NET_DVR_SetSDKInitCfg", [I32, Ptr], I32),
            ("NET_DVR_Init", [], I32),
            ("NET_DVR_SetConnectTime", [U32, U32], I32),
            ("NET_DVR_Login_V40", [Ptr, Ptr], I32),
            ("NET_DVR_GetLastError", [], U32),
            ("NET_DVR_RealPlay_V40", [I32, Ptr, _RealCallback, Ptr], I32),
            ("NET_DVR_StopRealPlay", [I32], I32),
            ("NET_DVR_GetSTDConfig", [I32, U32, C.POINTER(_StdConfig)], I32),
            ("NET_DVR_SetDVRConfig", [I32, U32, I32, Ptr, U32], I32),
            ("NET_DVR_PTZControlWithSpeed_Other", [I32, I32, U32, U32, U32], I32),
            ("NET_DVR_Logout", [I32], I32),
            ("NET_DVR_Cleanup", [], I32),
        ])
        _bind(self._play, [
            ("PlayM4_GetPort", [C.POINTER(I32)], I32),
            ("PlayM4_SetStreamOpenMode", [I32, U32], I32),
            ("PlayM4_OpenStream", [I32, Ptr, U32, U32], I32),
            ("PlayM4_SetDecCallBackExMend", [I32, _DecodeCallback, Ptr, I32, Ptr], I32),
            ("PlayM4_Play", [I32, U32], I32),
            ("PlayM4_InputData", [I32, Ptr, U32], I32),
            ("PlayM4_GetLastError", [I32], U32),
            ("PlayM4_Stop", [I32], I32),
            ("PlayM4_CloseStream", [I32], I32),
            ("PlayM4_FreePort", [I32], I32),
        ])
        path = self._sdk_path_type()
        encoded = os.fsencode(lib)
        if len(encoded) >= 256:
            raise ValueError("SDK 库路径必须小于 256 字节")
        path.sPath = encoded
        self._check(self._sdk.NET_DVR_SetSDKInitCfg(2, C.byref(path)), "设置 SDK 组件目录")
        for option, name in ((3, "libcrypto.so.3"), (4, "libssl.so.3")):
            buffer = C.create_string_buffer(os.fsencode(lib / name))
            self._check(self._sdk.NET_DVR_SetSDKInitCfg(option, buffer), f"加载 {name}")

    def _check(self, ok, operation):
        if not ok:
            raise RuntimeError(f"{operation}失败，HCNetSDK 错误码 {self._sdk.NET_DVR_GetLastError()}")

    def _check_player(self, ok, operation):
        if not ok:
            raise RuntimeError(f"{operation}失败，PlayM4 错误码 {self._play.PlayM4_GetLastError(self._decoder_port)}")

    def __enter__(self):
        with self._api_lock:
            if not _SDK_LOCK.acquire(blocking=False):
                raise RuntimeError("同一进程中已经有活动的 HCNetSDK 会话")
            self._owns_sdk = True
            try:
                self._load_sdk()
                self._check(self._sdk.NET_DVR_Init(), "SDK 初始化")
                self._initialized = True
                self._check(self._sdk.NET_DVR_SetConnectTime(2000, 1), "设置连接超时")
                login = self._login_type()
                for name, value in self._login_fields.items():
                    setattr(login, name, value)
                login.wPort = self._device_port
                info = self._device_type()
                self._user = self._sdk.NET_DVR_Login_V40(C.byref(login), C.byref(info))
                self._check(self._user >= 0, "相机登录")
            except BaseException:
                try:
                    self.close()
                except RuntimeError:
                    LOG.exception("登录失败后的资源清理也失败")
                raise
            return self

    def __exit__(self, exc_type, _value, _traceback):
        try:
            self.close()
        except RuntimeError:
            if exc_type is None:
                raise
            LOG.exception("退出时资源清理失败")

    def close(self):
        """停止预览和解码，注销并清理 SDK。可以重复调用。"""
        with self._api_lock:
            if not self._owns_sdk:
                return
            errors = []
            try:
                try:
                    self._stop_preview()
                except RuntimeError as error:
                    errors.append(str(error))
                if self._user >= 0 and not self._release(self._sdk.NET_DVR_Logout, self._user):
                    errors.append("注销失败")
                if self._initialized and not self._release(self._sdk.NET_DVR_Cleanup):
                    errors.append("SDK 清理失败")
            finally:
                self._user = self._preview = -1
                self._initialized = self._owns_sdk = False
                _SDK_LOCK.release()
            if errors:
                raise RuntimeError("；".join(errors))

    @staticmethod
    def _release(function, *args) -> bool:
        try:
            if function(*args):
                return True
            LOG.error("资源释放失败：%s", function.__name__)
        except Exception:
            LOG.exception("资源释放失败：%s", function.__name__)
        return False

    def _ensure_open(self):
        if self._user < 0:
            raise RuntimeError("请先通过 with HikCamera(...) 打开会话")

    def _get_config(self, command, output):
        self._ensure_open()
        channel = U32(CHANNEL)
        status = C.create_string_buffer(2048)
        output.size = C.sizeof(output)
        config = _StdConfig(condition=C.addressof(channel), condition_size=C.sizeof(channel),
                            output=C.addressof(output), output_size=C.sizeof(output),
                            status=C.addressof(status), status_size=len(status))
        self._check(self._sdk.NET_DVR_GetSTDConfig(self._user, command, C.byref(config)),
                    f"通道 {CHANNEL} 查询 {command}")
        return output

    def read_pose(self) -> Pose:
        """从 6696 回读三轴，Pan 归一化到 [0, 360)，Tilt 保留正负。"""
        with self._api_lock:
            raw = self._get_config(GET_PTZ_ABSOLUTE, _PtzAbsoluteEx()).ptz
            if not (0 <= raw.pan <= 360 and -90 <= raw.tilt <= 90 and raw.zoom > 0
                    and math.isfinite(raw.zoom)):
                raise RuntimeError(f"6696 返回无效 PTZ：{raw.pan}, {raw.tilt}, {raw.zoom}")
            return Pose(round(raw.pan, 3) % 360, round(raw.tilt, 3), round(raw.zoom, 3))

    def read_fov(self) -> tuple[float, float]:
        """从可见光 GIS (3711) 读取水平、垂直视场角（度）。"""
        with self._api_lock:
            data = self._get_config(GET_GIS, _GisInfo())
            if not (0 < data.hfov < 180 and 0 < data.vfov < 180):
                raise RuntimeError(f"3711 返回无效视场角：{data.hfov}, {data.vfov}")
            return round(data.hfov, 2), round(data.vfov, 2)

    @staticmethod
    def _require_one_x(pose):
        if abs(pose.zoom - 1) > 0.005:
            raise RuntimeError(f"本阶段要求可见光 1×，当前倍率为 {pose.zoom}×")

    def wait_stable(self, target: Pose | None = None, *, timeout: float = 20.0) -> Pose:
        """回读目标与连续样本，在 0.5 s 窗口内误差合格后返回。"""
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout 必须是正的有限秒数")
        with self._api_lock:
            deadline = time.monotonic() + timeout
            anchor = actual = None
            stable_since = None
            while time.monotonic() < deadline:
                actual = self.read_pose()
                self._require_one_x(actual)
                now = time.monotonic()
                if now >= deadline:
                    break
                if target is not None and not _near(actual, target, 0.3):
                    anchor = stable_since = None
                elif anchor is None or not _near(actual, anchor, 0.1):
                    anchor, stable_since = actual, now
                elif now - stable_since >= 0.5:
                    return actual
                time.sleep(min(0.2, max(0.0, deadline - now)))
            raise TimeoutError(f"PTZ 未到位或未稳定，目标 {target}，最近回读 {actual}")

    def move_absolute(self, pan: float, tilt: float, *, timeout: float = 20.0) -> Pose:
        """传统绝对 P/T 控制，角度量化到 0.1°，完成后返回稳定回读。"""
        target, packet = _position_command(pan, tilt)
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout 必须是正的有限秒数")
        with self._api_lock:
            self._require_one_x(self.read_pose())
            self._stop_preview()
            LOG.info("发送绝对 PT 目标 P=%.1f° T=%+.1f°", target.pan, target.tilt)
            self._check(self._sdk.NET_DVR_SetDVRConfig(
                self._user, SET_PTZ_POSITION, CHANNEL, C.byref(packet), C.sizeof(packet)), "绝对 PT 设置")
            actual = self.wait_stable(target, timeout=timeout)
            LOG.info("PT 已到位并稳定：%s", actual)
            return actual

    def move_relative(self, delta_pan: float, delta_tilt: float, *, timeout: float = 20.0) -> Pose:
        """从稳定的当前位置计算终点，正 Pan 向右、正 Tilt 向上。"""
        with self._api_lock:
            pose = self.wait_stable(timeout=timeout)
            return self.move_absolute(pose.pan + delta_pan, pose.tilt + delta_tilt, timeout=timeout)

    def stop_motion(self) -> Pose:
        """异常中止路径。只发停止指令，并回读确认位置稳定。"""
        with self._api_lock:
            self._ensure_open()
            errors = []
            for command in (21, 22, 23, 24):  # TILT_UP/DOWN、PAN_LEFT/RIGHT
                if not self._sdk.NET_DVR_PTZControlWithSpeed_Other(self._user, CHANNEL, command, 1, 1):
                    errors.append((command, self._sdk.NET_DVR_GetLastError()))
            if errors:
                LOG.warning("部分或全部 PT 停止指令失败：%s，继续检查回读", errors)
            return self.wait_stable()

    def _start_preview(self):
        self._ensure_open()
        port = I32(-1)
        self._check_player(self._play.PlayM4_GetPort(C.byref(port)), "申请解码端口")
        self._decoder_port = port.value
        preview = self._preview_type()
        preview.lChannel = CHANNEL
        preview.dwStreamType = 0  # 可见光主码流，TCP。
        preview.bBlocked = 1
        with self._frame_ready:
            self._frame = self._stream_error = None
            self._stream_generation += 1
        self._accept_stream.set()
        self._preview = self._sdk.NET_DVR_RealPlay_V40(
            self._user, C.byref(preview), self._real_cb, self._stream_generation)
        if self._preview < 0:
            error = self._sdk.NET_DVR_GetLastError()
            self._stop_preview()
            raise RuntimeError(f"启动可见光预览失败，HCNetSDK 错误码 {error}")

    def _stop_preview(self):
        self._accept_stream.clear()
        ok = True
        if self._preview >= 0:
            ok = self._release(self._sdk.NET_DVR_StopRealPlay, self._preview)
            if ok:
                self._preview = -1
        with self._decoder_lock:
            if self._decoder_port >= 0:
                if self._decoder_playing:
                    ok = self._release(self._play.PlayM4_Stop, self._decoder_port) and ok
                if self._stream_open:
                    ok = self._release(self._play.PlayM4_CloseStream, self._decoder_port) and ok
                ok = self._release(self._play.PlayM4_FreePort, self._decoder_port) and ok
        with self._frame_ready:
            self._frame = self._stream_error = None
        self._decoder_port = -1
        self._decoder_playing = self._stream_open = False
        if not ok:
            raise RuntimeError("停止旧预览或释放旧解码器失败")

    def _on_stream(self, _handle, data_type, buffer, size, generation):
        try:
            with self._decoder_lock:
                if generation != self._stream_generation or not self._accept_stream.is_set():
                    return
                port = self._decoder_port
                if data_type == 1 and not self._stream_open:  # NET_DVR_SYSHEAD
                    self._check_player(self._play.PlayM4_SetStreamOpenMode(port, 0), "设置实时解码模式")
                    self._check_player(self._play.PlayM4_OpenStream(port, buffer, size, 4 * 1024 * 1024),
                                       "打开解码流")
                    self._stream_open = True
                    self._check_player(self._play.PlayM4_SetDecCallBackExMend(
                        port, self._decode_cb, None, 0, generation), "注册解码回调")
                    self._check_player(self._play.PlayM4_Play(port, 0), "启动解码")
                    self._decoder_playing = True
                elif data_type == 2 and self._decoder_playing:  # NET_DVR_STREAMDATA
                    self._check_player(self._play.PlayM4_InputData(port, buffer, size), "输入码流")
        except Exception as error:
            self._report_stream_error(generation, error)

    def _on_frame(self, port, buffer, size, info_pointer, generation, _reserved):
        try:
            if (generation != self._stream_generation or not self._accept_stream.is_set()
                    or port != self._decoder_port):
                return
            info = info_pointer.contents
            if info.type != 3:  # T_YV12
                return
            width, height = info.width, info.height
            size_needed = width * height * 3 // 2
            if width <= 0 or height <= 0 or width % 2 or height % 2 or size < size_needed:
                raise RuntimeError(f"解码器返回无效 YV12 帧：{width}×{height}，{size} 字节")
            received = time.monotonic()
            timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            data = C.string_at(buffer, size_needed)
            with self._frame_ready:
                if generation != self._stream_generation or not self._accept_stream.is_set():
                    return
                self._frame_id += 1
                self._frame = _Frame(data, width, height, received, timestamp, self._frame_id)
                self._frame_ready.notify_all()
        except Exception as error:
            self._report_stream_error(generation, error)

    def _report_stream_error(self, generation, error):
        with self._frame_ready:
            if generation == self._stream_generation and self._accept_stream.is_set() and self._stream_error is None:
                self._stream_error = str(error)
            self._frame_ready.notify_all()

    def _read_frame(self, after: float, timeout: float) -> _Frame:
        with self._frame_ready:
            ready = self._frame_ready.wait_for(
                lambda: self._stream_error is not None
                or (self._frame is not None and self._frame.received >= after),
                timeout=timeout,
            )
            if self._stream_error is not None:
                raise RuntimeError(self._stream_error)
            if not ready:
                raise TimeoutError(f"{timeout:g} 秒内未收到新的可见光解码帧")
            return self._frame

    def read_rgb(self, *, timeout: float = 8.0) -> np.ndarray:
        """返回调用后接收到的最新 RGB uint8 图像。"""
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout 必须是正的有限秒数")
        with self._api_lock:
            self._require_one_x(self.read_pose())
            after = time.monotonic()
            if self._preview < 0:
                self._start_preview()
            return self._read_frame(after, timeout).rgb()

    def observe(self, *, frame_timeout: float = 8.0) -> Observation:
        """待稳定后开启全新视频会话，对帧前后的 PTZ 进行核对。"""
        if not math.isfinite(frame_timeout) or frame_timeout <= 0:
            raise ValueError("frame_timeout 必须是正的有限秒数")
        with self._api_lock:
            self._ensure_open()
            self._stop_preview()
            before = self.wait_stable()
            hfov, vfov = self.read_fov()
            self._start_preview()
            # 丢弃预览启动瞬间的帧，避免启动阶段的设备缓存进入观测。
            frame = self._read_frame(time.monotonic() + 0.35, frame_timeout)
            after = self.read_pose()
            self._require_one_x(after)
            if not _near(before, after, 0.1):
                raise RuntimeError(f"取帧前后 PTZ 发生变化，丢弃本次观测：{before} → {after}")
            return Observation(frame.rgb(), after.pan, after.tilt, after.zoom, hfov, vfov,
                               frame.width, frame.height, frame.timestamp, frame.frame_id)
