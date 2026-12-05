from .full_match_ocr import FullMatchOCR
from ..common.config import Config


def run_full_match(video, output='output', gpu=True, sample_seconds=1.0, extract_clips=True,
                   cfg: Config | None = None, start_s=0.0, end_s=None,
                   progress_callback=None):
    engine = FullMatchOCR(video, output, gpu, sample_seconds, cfg=cfg, start_s=start_s, end_s=end_s)
    return engine.run(extract_clips=extract_clips, progress_callback=progress_callback)
