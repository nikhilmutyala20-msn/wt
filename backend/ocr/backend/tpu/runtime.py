import os
from dataclasses import dataclass, asdict

@dataclass
class TPURuntime:
    available: bool = False
    device: str = "CPU"
    replicas: int = 1
    initialized: bool = False
    error: str | None = None


_TPU_ENV_KEYS = (
    "COLAB_TPU_ADDR",
    "TPU_NAME",
    "KUBE_GOOGLE_CLOUD_TPU_ENDPOINTS",
    "TF_CONFIG",
    "FORCE_TPU_INIT",
)


def initialize_tpu() -> TPURuntime:
    """Initialize a Colab TPU through TensorFlow when one is available.

    This is deliberately independent of EasyOCR. EasyOCR remains CPU-based;
    TensorFlow/Keras stages can use the returned strategy.
    Fast-fails immediately on machines without TPU environment variables to
    avoid blocking on GCE metadata server timeouts during CPU/GPU runs.
    """
    rt = TPURuntime()
    if not any(os.environ.get(k) for k in _TPU_ENV_KEYS):
        rt.error = "No TPU environment variables detected"
        return rt
    try:
        import tensorflow as tf
        try:
            resolver = tf.distribute.cluster_resolver.TPUClusterResolver(tpu="")
        except Exception:
            resolver = tf.distribute.cluster_resolver.TPUClusterResolver()
        tf.config.experimental_connect_to_cluster(resolver)
        tf.tpu.experimental.initialize_tpu_system(resolver)
        strategy = tf.distribute.TPUStrategy(resolver)
        rt.available = True
        rt.device = "TPU"
        rt.replicas = int(strategy.num_replicas_in_sync)
        rt.initialized = True
        return rt
    except Exception as e:
        rt.error = str(e)
        return rt


def status_dict(rt: TPURuntime):
    return asdict(rt)
