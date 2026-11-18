"""Open any photo the same way everywhere: phone JPEG upload, iPhone HEIC file, or a PIL image."""
import io

from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:  # HEIC support is optional; the app sends JPEGs
    pass


def load_image(source, max_side=768):
    """source: bytes, a file path, or a PIL image. Returns an upright RGB image no bigger than max_side."""
    if isinstance(source, Image.Image):
        img = source
    elif isinstance(source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(source))
    else:
        img = Image.open(source)
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((max_side, max_side))
    return img
