# TensorFlow Configuration Fix
# This file helps resolve TensorFlow threading issues on macOS

import os
import warnings


def configure_tensorflow():
    """Configure TensorFlow to avoid mutex/threading issues"""

    # Set TensorFlow environment variables before importing
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # Suppress TensorFlow logs
    os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
    os.environ["TF_GPU_THREAD_MODE"] = "gpu_private"
    os.environ["TF_USE_LEGACY_KERAS"] = "1"

    # Suppress warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    try:
        import tensorflow as tf

        # Configure TensorFlow for stability
        tf.config.threading.set_inter_op_parallelism_threads(1)
        tf.config.threading.set_intra_op_parallelism_threads(1)

        # Disable GPU if available (to avoid CUDA issues)
        tf.config.set_visible_devices([], "GPU")

        print("TensorFlow configured successfully")
        return True

    except Exception as e:
        print(f"TensorFlow configuration failed: {e}")
        return False


if __name__ == "__main__":
    configure_tensorflow()
