from io import BytesIO
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from gradio.events import Dependency

class MaskCanvas(gr.ImageEditor):
    """Decode only stroke layers; background/composite are display-only."""
    is_template = True

    def preprocess(self, payload):
        if payload is None:
            return None
        data = self.blob_storage.get(payload.id) if payload.id is not None else payload
        if data is None:
            raise gr.Error('Canvas upload is not ready. Please try Apply again.')
        layers = []
        for layer in data.layers or []:
            raw = layer if isinstance(layer, (bytes, bytearray, memoryview)) else Path(layer.path).read_bytes()
            try:
                with Image.open(BytesIO(raw)) as image:
                    layers.append(np.array(image.convert('RGBA')))
            except (OSError, SyntaxError) as error:
                raise gr.Error('Stroke upload was incomplete. Your applied mask is safe; please try Apply again.') from error
        if payload.id is not None:
            self.blob_storage.pop(payload.id, None)
        return {'background': None, 'composite': None, 'layers': layers}
    from typing import Callable, Literal, Sequence, Any, TYPE_CHECKING
    from gradio.blocks import Block
    if TYPE_CHECKING:
        from gradio.components import Timer
        from gradio.components.base import Component