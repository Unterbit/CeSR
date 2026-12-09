"""Bounded, local RGB image classification baseline, with no ZIP extraction."""
import io
from pathlib import PurePosixPath
import stat
import warnings
import zipfile

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg'}
FEATURES = [f'image_rgb32_{i:04d}' for i in range(32 * 32 * 3)]
MAX_ARCHIVE = 128 * 1024 * 1024
MAX_IMAGES = 2000
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 20_000_000


def _decode(raw, name):
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError(f'Image {name!r} exceeds the 12 MiB per-image limit; resize or compress it first.')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw), formats=['PNG', 'JPEG']) as image:
                if image.width * image.height > MAX_PIXELS:
                    raise ValueError(f'Image {name!r} exceeds 20 million pixels; resize it first.')
                if getattr(image, 'n_frames', 1) != 1:
                    raise ValueError(f'Image {name!r} is animated; provide one still PNG or JPEG per example.')
                rgb = ImageOps.exif_transpose(image).convert('RGB').resize((32, 32), Image.Resampling.BILINEAR)
                return np.asarray(rgb, dtype=np.float32).reshape(-1) / 255.0
    except (UnidentifiedImageError, OSError, Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        raise ValueError(f'Image {name!r} cannot be decoded as a safe PNG or JPEG; re-export it as a still image.') from exc


def read_images(content, suffix, *, labelled):
    """Return ordered image features, labels and names. Never extracts files."""
    if len(content) > MAX_ARCHIVE:
        raise ValueError('Image input exceeds 128 MiB; split it into smaller archives.')
    if suffix in IMAGE_EXTENSIONS and not labelled:
        return pd.DataFrame([_decode(content, 'image')], columns=FEATURES), None, ['image']
    if suffix != '.zip':
        raise ValueError('For image training, put PNG/JPEG files in a ZIP with class-name folders, for example cat/one.png and dog/two.png.')
    try:
        archive = zipfile.ZipFile(io.BytesIO(content))
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError('The ZIP archive is invalid; create a new ZIP of labelled PNG/JPEG images.') from exc
    with archive:
        infos = archive.infolist()
        if len(infos) > MAX_IMAGES * 2 or sum(info.file_size for info in infos) > MAX_ARCHIVE:
            raise ValueError('The ZIP has too many entries or exceeds 128 MiB uncompressed; use a smaller archive.')
        records, seen = [], set()
        for info in infos:
            path = PurePosixPath(info.filename)
            if ('\\' in info.filename or path.is_absolute() or '..' in path.parts or
                    ':' in info.filename or stat.S_ISLNK(info.external_attr >> 16)):
                raise ValueError('The ZIP contains an unsafe file path or link; recreate it using ordinary image files.')
            if info.flag_bits & 1:
                raise ValueError('Encrypted ZIP entries are unsupported; create an unencrypted local archive.')
            if info.is_dir() or info.filename.startswith('__MACOSX/'):
                continue
            if info.filename in seen:
                raise ValueError('The ZIP contains duplicate file paths; give every image a unique name.')
            seen.add(info.filename)
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError(f'ZIP entry {info.filename!r} is not a supported PNG/JPEG image; remove other files or convert them first.')
            if info.file_size > MAX_IMAGE_BYTES:
                raise ValueError(f'Image {info.filename!r} exceeds 12 MiB; resize or compress it first.')
            if labelled and len(path.parts) != 2:
                raise ValueError('Each training image must be directly inside one class folder, such as normal/001.png or abnormal/002.png.')
            records.append((info.filename, info, path.parts[0] if labelled else None))
        if not records or len(records) > MAX_IMAGES:
            raise ValueError('Provide between 1 and 2,000 PNG/JPEG images in the ZIP.')
        records.sort(key=lambda row: row[0])
        if labelled and (len(records) < 4 or len({r[2] for r in records}) < 2):
            raise ValueError('Training needs at least four labelled images in two or more class folders.')
        values = [_decode(archive.read(info), name) for name, info, _ in records]
    return pd.DataFrame(values, columns=FEATURES), ([r[2] for r in records] if labelled else None), [r[0] for r in records]
