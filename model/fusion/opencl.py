"""Batched OpenCL execution of the feedback recurrence for short episodes."""

from pathlib import Path

import numpy as np
import pyopencl as cl

from utils.opencl import select_opencl_device


class OpenCLFeedback:
    """Use one GPU work-group per episode. Reuse the compiled kernel across fits.

    Accept validated, zero-masked rows from Fusion. The CPU retains responsibility
    for text, alignment, direct cross terms, fitting and reading scores. Only
    the cut-by-cut feedback state is produced here. No CPU device fallback.
    """

    def __init__(self, platform_index=None, device_index=None):
        selection = select_opencl_device(platform_index, device_index)
        device = selection["device"]
        self.device_name = device.name
        if not device.type & cl.device_type.GPU or not device.double_fp_config:
            raise RuntimeError(f"Feedback requires a float64 OpenCL GPU, got {device.name}")
        self.context = selection["context"]
        self.queue = cl.CommandQueue(self.context)
        source = Path(__file__).with_name("feedback.cl").read_text(encoding="utf-8")
        self.kernel = cl.Program(self.context, source).build().feedback
        self.max_width = min(
            self.kernel.get_work_group_info(cl.kernel_work_group_info.WORK_GROUP_SIZE, device),
            device.max_work_item_sizes[0],
            device.local_mem_size // (2 * np.dtype(np.float64).itemsize),
        )

    def histories(self, feedback, batches):
        """Pack guide first, then supports in projection order. No padded cuts."""
        if not batches:
            return []
        indices = [feedback.guide, *(i for i, _ in feedback.projections)]
        widths = np.array([batches[0].rows[i].shape[1] for i in indices], dtype=np.int32)
        lanes = int(max(widths))
        if lanes > self.max_width:
            raise ValueError(f"GPU feedback supports branch widths up to {self.max_width}")
        offsets = np.cumsum([0, *(len(b.present) for b in batches)], dtype=np.int64)
        limit = np.iinfo(np.int32).max
        if max(offsets[-1], widths.sum(), feedback.rounds) > limit:
            raise ValueError("GPU feedback index exceeds int32 range")
        rows = np.vstack([np.column_stack([b.rows[i] for i in indices]) for b in batches])
        flags = np.vstack([
            np.column_stack((b.present[:, indices], b.updated[:, indices[0]], b.updated.any(1)))
            for b in batches
        ]).astype(np.uint8)
        maps = np.vstack([matrix for _, matrix in feedback.projections])
        result = np.empty((offsets[-1], widths[0]), dtype=np.float64)

        def upload(values):
            return cl.Buffer(
                self.context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                hostbuf=np.ascontiguousarray(values),
            )

        output = cl.Buffer(self.context, cl.mem_flags.WRITE_ONLY, result.nbytes)
        self.kernel(
            self.queue, (lanes * len(batches),), (lanes,),
            upload(offsets.astype(np.int32)), upload(widths), upload(rows), upload(flags),
            upload(maps), np.int32(len(indices)), np.int32(rows.shape[1]),
            np.int32(feedback.rounds), np.int32(feedback.persistent),
            cl.LocalMemory(lanes * result.itemsize), cl.LocalMemory(lanes * result.itemsize),
            output,
        )
        # The blocking copy on this in-order queue includes all kernel work.
        cl.enqueue_copy(self.queue, result, output, is_blocking=True)
        if not np.isfinite(result).all():
            raise FloatingPointError("Non-finite GPU feedback state")
        return np.split(result, offsets[1:-1])
