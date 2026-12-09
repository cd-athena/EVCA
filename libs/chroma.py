import numpy as np


class ChromaComplexity:
    """Measure spatial and temporal variation on the native U and V grids."""

    def __init__(self, depth):
        self.scale = 2 ** (depth - 8)
        self.previous = (None, None)
        self.rows = []

    def read_luma(self, stream, frame):
        y, u, v = stream.read_planes(frame)
        row = []
        current = []
        for plane, previous in zip((u, v), self.previous):
            if plane is None:
                row.extend((0.0, 0.0))
                current.append(None)
                continue
            plane = plane.astype(np.float32) / self.scale
            horizontal = np.abs(np.diff(plane, axis=1))
            vertical = np.abs(np.diff(plane, axis=0))
            neighbors = horizontal.size + vertical.size
            spatial = (horizontal.sum() + vertical.sum()) / max(1, neighbors)
            temporal = 0.0 if previous is None else np.abs(plane - previous).mean()
            row.extend((spatial, temporal))
            current.append(plane)
        self.previous = current
        self.rows.append(row)
        return y

    def add_columns(self, dataframe):
        dataframe[['ChromaSC_U', 'ChromaTC_U', 'ChromaSC_V', 'ChromaTC_V']] = self.rows
