from dataclasses import dataclass
import cv2


@dataclass
class VideoInfo:
    fps: float
    frame_count: int
    width: int
    height: int
    duration: float


class VideoReader:
    """Streaming reader: never loads the video into memory; skipped frames are
    ``grab()``-ed (no colour conversion / copy) and the sampling step can change
    while iterating (adaptive sampling)."""

    def __init__(self, path: str):
        self.path = path
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        if fps != fps or fps <= 1e-3 or fps > 240:
            fps = 25.0
        count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.info = VideoInfo(fps, count, int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                              int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), count / fps if count > 0 else 0.0)

    def iter_samples(self, step_fn, extra_frames=0, start_s=0.0, end_s=None):
        """Yield (frame_no, timestamp, frame, extras).  step_fn(ts) -> seconds to next sample.
        ``extras`` are the next `extra_frames` consecutive frames (slow-motion evidence)."""
        fps = self.info.fps
        i = 0
        if start_s > 0:
            i = int(start_s * fps)
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        next_i = i
        while True:
            ts = i / fps
            if end_s is not None and ts > end_s:
                break
            if i >= next_i:
                ok, frame = self.cap.read()
                if not ok:
                    break
                extras = []
                for _ in range(extra_frames):
                    ok2, f2 = self.cap.read()
                    if not ok2:
                        break
                    extras.append(f2)
                yield i, ts, frame, extras
                i += 1 + len(extras)
                next_i = i - 1 - len(extras) + max(1, int(round(step_fn(ts) * fps)))
                if next_i < i:
                    next_i = i
            else:
                if not self.cap.grab():
                    break
                i += 1

    def frames(self, step_seconds: float):
        for i, ts, frame, _ in self.iter_samples(lambda t: step_seconds):
            yield i, ts, frame

    def get_frame(self, timestamp: float):
        self.cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self):
        self.cap.release()
