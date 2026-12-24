"""Validate stored observation and action arrays before replay."""
import zipfile


def _check_resume_arrays(path, steps):
    """CRC and shape checks without decoding hundreds of image frames."""
    import numpy as np
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None or len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError(f"corrupt/duplicate resume NPZ members: {path}")
    with np.load(path, allow_pickle=False) as arrays:
        for name, width in (("action", 7), ("state", 8)):
            value = arrays[name]
            if value.shape != (steps, width) or not np.isfinite(value).all():
                raise ValueError(f"resume NPZ has invalid {name}: {path}")
        for name in ("image", "wrist_image"):
            if name in arrays:
                value = arrays[name]
                if value.ndim != 4 or value.shape[0] != steps or value.shape[-1] != 3:
                    raise ValueError(f"resume NPZ has invalid {name}: {path}")
            else:
                offsets, buffer = arrays[name + "__off"], arrays[name + "__jpg"]
                if (offsets.shape != (steps + 1,) or offsets[0] != 0 or offsets[-1] != len(buffer)
                        or not np.issubdtype(offsets.dtype, np.integer) or np.any(np.diff(offsets) <= 0)):
                    raise ValueError(f"resume NPZ has invalid encoded {name}: {path}")
