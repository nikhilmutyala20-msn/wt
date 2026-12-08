"""Pure-NumPy Ultralytics `.pt` inference fallback and unified model loader."""

from __future__ import annotations

import io
import os
import pickle
import zipfile
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np
from numpy.lib.stride_tricks import as_strided


class _TensorStub:
    def __init__(
        self,
        storage: np.ndarray,
        offset: int,
        size: Tuple[int, ...],
        stride: Tuple[int, ...],
    ):
        self.storage = storage
        self.offset = offset
        self.size = size
        self.stride = stride

    def numpy(self) -> np.ndarray:
        n_elem = int(np.prod(self.size))
        return self.storage[self.offset : self.offset + n_elem].reshape(self.size).astype(np.float32)


def _rebuild_tensor_v2(
    storage,
    storage_offset,
    size,
    stride,
    requires_grad,
    backward_hooks,
    metadata=None,
):
    return _TensorStub(storage, storage_offset, size, stride).numpy()


class _ModStub:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state)


def _make_stub_cls(mod: str, name: str):
    if name == "_rebuild_parameter":
        return lambda data, rg, bh: data
    if name == "_rebuild_tensor_v2":
        return _rebuild_tensor_v2

    class _Stub(_ModStub):
        _mod = mod
        _name = name

    _Stub.__name__ = name
    return _Stub


class NumpyYOLOModel:
    """
    Loads an Ultralytics YOLOv8 / YOLO11 `.pt` checkpoint directly from its zip archive
    and executes fused-BatchNorm FP32 inference using NumPy when PyTorch/Ultralytics
    is not installed.
    """

    def __init__(self, pt_path: str):
        self.pt_path = pt_path
        self.ckpt = self._load_pt_zip(pt_path)
        self.seq = self.ckpt["model"]._modules["model"]._modules

    @staticmethod
    def _load_pt_zip(path: str) -> dict:
        with zipfile.ZipFile(path, "r") as archive:
            pkl_name = [f for f in archive.namelist() if f.endswith("data.pkl")][0]
            prefix = pkl_name[: -len("data.pkl")]

            class _CheckpointUnpickler(pickle.Unpickler):
                def find_class(self, mod, name):
                    if mod in ("builtins", "__builtin__", "collections", "datetime"):
                        return super().find_class(
                            "builtins" if mod == "__builtin__" else mod, name
                        )
                    return _make_stub_cls(mod, name)

                def persistent_load(self, pid):
                    _, stype, key, _loc, _size = pid
                    sname = stype.__name__
                    if "Half" in sname:
                        dtype = np.float16
                    elif "Float" in sname:
                        dtype = np.float32
                    elif "Long" in sname:
                        dtype = np.int64
                    else:
                        dtype = np.uint8
                    return np.frombuffer(archive.read(f"{prefix}data/{key}"), dtype=dtype)

            return _CheckpointUnpickler(io.BytesIO(archive.read(pkl_name))).load()

    @staticmethod
    def _silu(x: np.ndarray) -> np.ndarray:
        return x / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))

    @staticmethod
    def _conv2d(
        x: np.ndarray,
        w: np.ndarray,
        b: np.ndarray,
        stride: int = 1,
        pad: int = 0,
        groups: int = 1,
    ) -> np.ndarray:
        c_in, h, wi = x.shape
        c_out, _, kh, kw = w.shape
        if kh == 1 and kw == 1 and stride == 1 and pad == 0 and groups == 1:
            out = (w.reshape(c_out, c_in) @ x.reshape(c_in, -1)).reshape(c_out, h, wi)
            return out + b[:, None, None]
        if pad > 0:
            x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)), mode="constant")
        hp, wp = x.shape[1], x.shape[2]
        oh = (hp - kh) // stride + 1
        ow = (wp - kw) // stride + 1
        if groups == c_in and c_out == c_in:
            s0, s1, s2 = x.strides
            patches = as_strided(
                x,
                shape=(c_in, oh, ow, kh, kw),
                strides=(s0, s1 * stride, s2 * stride, s1, s2),
            )
            out = np.einsum("cijkl,cikl->cij", patches, w)
            return out + b[:, None, None]
        s0, s1, s2 = x.strides
        patches = as_strided(
            x,
            shape=(c_in, kh, kw, oh, ow),
            strides=(s0, s1, s2, s1 * stride, s2 * stride),
        )
        col = np.ascontiguousarray(patches).reshape(c_in * kh * kw, oh * ow)
        out = (w.reshape(c_out, -1) @ col).reshape(c_out, oh, ow)
        return out + b[:, None, None]

    @staticmethod
    def _maxpool5x5(x: np.ndarray) -> np.ndarray:
        c, h, w = x.shape
        xp = np.pad(x, ((0, 0), (2, 2), (2, 2)), mode="constant", constant_values=-np.inf)
        s0, s1, s2 = xp.strides
        patches = as_strided(xp, shape=(c, h, w, 5, 5), strides=(s0, s1, s2, s1, s2))
        return patches.max(axis=(3, 4))

    def _eval_mod(self, m: Any, x: np.ndarray) -> np.ndarray:
        t = m._name
        if t in ("Conv", "DWConv"):
            if not hasattr(m, "_fused_w"):
                conv = m._modules["conv"]
                bn = m._modules.get("bn")
                w = conv._parameters["weight"].astype(np.float32)
                b = conv._parameters.get("bias")
                b = np.zeros(w.shape[0], dtype=np.float32) if b is None else b.astype(np.float32)
                if bn is not None:
                    gw = bn._parameters["weight"].astype(np.float32)
                    gb = bn._parameters["bias"].astype(np.float32)
                    rm = bn._buffers["running_mean"].astype(np.float32)
                    rv = bn._buffers["running_var"].astype(np.float32)
                    eps = getattr(bn, "eps", 1e-3)
                    scale = gw / np.sqrt(rv + eps)
                    w = w * scale[:, None, None, None]
                    b = (b - rm) * scale + gb
                m._fused_w = np.ascontiguousarray(w)
                m._fused_b = np.ascontiguousarray(b)
                m._stride = conv.stride[0]
                m._pad = conv.padding[0]
                m._groups = conv.groups
                act = m._modules.get("act")
                m._act = act._name if act is not None else "Identity"
            out = self._conv2d(x, m._fused_w, m._fused_b, m._stride, m._pad, m._groups)
            return self._silu(out) if m._act == "SiLU" else out
        if t == "Conv2d":
            w = m._parameters["weight"].astype(np.float32)
            b = m._parameters.get("bias")
            b = np.zeros(w.shape[0], dtype=np.float32) if b is None else b.astype(np.float32)
            return self._conv2d(x, w, b, m.stride[0], m.padding[0], m.groups)
        if t == "Sequential":
            for sub in m._modules.values():
                x = self._eval_mod(sub, x)
            return x
        if t == "Bottleneck":
            y = self._eval_mod(m._modules["cv2"], self._eval_mod(m._modules["cv1"], x))
            return x + y if getattr(m, "add", False) else y
        if t == "C3k":
            y1 = self._eval_mod(m._modules["m"], self._eval_mod(m._modules["cv1"], x))
            y2 = self._eval_mod(m._modules["cv2"], x)
            return self._eval_mod(m._modules["cv3"], np.concatenate([y1, y2], axis=0))
        if t in ("C2f", "C3k2"):
            y = list(np.split(self._eval_mod(m._modules["cv1"], x), 2, axis=0))
            for sub in m._modules["m"]._modules.values():
                y.append(self._eval_mod(sub, y[-1]))
            return self._eval_mod(m._modules["cv2"], np.concatenate(y, axis=0))
        if t == "SPPF":
            y1 = self._eval_mod(m._modules["cv1"], x)
            y2 = self._maxpool5x5(y1)
            y3 = self._maxpool5x5(y2)
            y4 = self._maxpool5x5(y3)
            return self._eval_mod(m._modules["cv2"], np.concatenate([y1, y2, y3, y4], axis=0))
        if t == "Attention":
            c, h, w = x.shape
            nh, kd, hd = m.num_heads, m.key_dim, m.head_dim
            qkv = self._eval_mod(m._modules["qkv"], x).reshape(nh, 2 * kd + hd, h * w)
            q, k, v = np.split(qkv, [kd, 2 * kd], axis=1)
            attn = (q.transpose(0, 2, 1) @ k) * float(m.scale)
            attn = attn - np.max(attn, axis=-1, keepdims=True)
            attn = np.exp(attn)
            attn = attn / np.sum(attn, axis=-1, keepdims=True)
            out = (v @ attn.transpose(0, 2, 1)).reshape(c, h, w) + self._eval_mod(
                m._modules["pe"], v.reshape(c, h, w)
            )
            return self._eval_mod(m._modules["proj"], out)
        if t == "PSABlock":
            if getattr(m, "add", True):
                x = x + self._eval_mod(m._modules["attn"], x)
                x = x + self._eval_mod(m._modules["ffn"], x)
            else:
                x = self._eval_mod(m._modules["attn"], x)
                x = self._eval_mod(m._modules["ffn"], x)
            return x
        if t == "C2PSA":
            a, b = np.split(self._eval_mod(m._modules["cv1"], x), 2, axis=0)
            b = self._eval_mod(m._modules["m"], b)
            return self._eval_mod(m._modules["cv2"], np.concatenate([a, b], axis=0))
        if t == "Upsample":
            return x.repeat(2, axis=1).repeat(2, axis=2)
        raise ValueError(f"Unsupported layer type: {t}")

    def predict(
        self,
        img_bgr: np.ndarray,
        imgsz: int = 640,
        conf: float = 0.15,
        iou: float = 0.5,
        auto_rect: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        h0, w0 = img_bgr.shape[:2]
        r = min(imgsz / h0, imgsz / w0)
        nh, nw = int(round(h0 * r)), int(round(w0 * r))
        dh, dw = imgsz - nh, imgsz - nw
        if auto_rect:
            dh, dw = np.mod(dh, 32), np.mod(dw, 32)
        dh /= 2.0
        dw /= 2.0
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        x = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0

        outputs: List[np.ndarray] = []
        for k, layer in self.seq.items():
            f = layer.f
            inp = x if k == "0" else (outputs[f] if isinstance(f, int) else [outputs[i] for i in f])
            if layer._name == "Concat":
                x = np.concatenate(inp, axis=0)
            elif layer._name == "Detect":
                boxes_all, scores_all = [], []
                strides = [8.0, 16.0, 32.0]
                for s_idx, feat in enumerate(inp):
                    stride = strides[s_idx]
                    b_raw = self._eval_mod(layer._modules["cv2"]._modules[str(s_idx)], feat)
                    c_raw = self._eval_mod(layer._modules["cv3"]._modules[str(s_idx)], feat)
                    scores = 1.0 / (1.0 + np.exp(-np.clip(c_raw[0], -40.0, 40.0)))
                    ys, xs = np.where(scores >= conf)
                    if len(ys) == 0:
                        continue
                    b_sel = b_raw[:, ys, xs].reshape(4, 16, -1)
                    b_sel = b_sel - np.max(b_sel, axis=1, keepdims=True)
                    prob = np.exp(b_sel) / np.sum(np.exp(b_sel), axis=1, keepdims=True)
                    dist = np.sum(prob * np.arange(16, dtype=np.float32)[None, :, None], axis=1)
                    ax = xs.astype(np.float32) + 0.5
                    ay = ys.astype(np.float32) + 0.5
                    x1 = ((ax - dist[0]) * stride - left) / r
                    y1 = ((ay - dist[1]) * stride - top) / r
                    x2 = ((ax + dist[2]) * stride - left) / r
                    y2 = ((ay + dist[3]) * stride - top) / r
                    boxes_all.append(np.stack([x1, y1, x2, y2], axis=1))
                    scores_all.append(scores[ys, xs])
                if not boxes_all:
                    return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)
                boxes_arr = np.vstack(boxes_all)
                scores_arr = np.concatenate(scores_all)
                xywh = np.column_stack([
                    boxes_arr[:, 0],
                    boxes_arr[:, 1],
                    boxes_arr[:, 2] - boxes_arr[:, 0],
                    boxes_arr[:, 3] - boxes_arr[:, 1],
                ])
                keep = cv2.dnn.NMSBoxes(xywh.tolist(), scores_arr.tolist(), conf, iou)
                if len(keep) > 0:
                    keep_idx = np.array(keep).flatten()
                    return boxes_arr[keep_idx], scores_arr[keep_idx]
                return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)
            else:
                x = self._eval_mod(layer, inp)
            outputs.append(x)
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)


def load_yolo_backend(model_path: str) -> Tuple[Optional[Any], Optional[NumpyYOLOModel]]:
    """Load an Ultralytics YOLO model or fall back to pure-NumPy `.pt` inference."""
    if not model_path or not os.path.exists(model_path):
        return None, None
    try:
        from ultralytics import YOLO

        return YOLO(model_path), None
    except ImportError:
        return None, NumpyYOLOModel(model_path)
