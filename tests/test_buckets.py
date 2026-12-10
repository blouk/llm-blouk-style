"""Unit tests for SDXL aspect-ratio bucketing and non-distorting crop geometry."""

from __future__ import annotations

import pytest
from PIL import Image

from blouk.data.buckets import get_buckets, resize_and_center_crop, select_bucket


@pytest.mark.parametrize("base_res", [768, 1024])
def test_all_buckets_divisible_by_64(base_res: int) -> None:
    for bucket in get_buckets(base_res):
        assert bucket.width % 64 == 0
        assert bucket.height % 64 == 0


def test_select_bucket_matches_orientation() -> None:
    sq = select_bucket(2000, 2000, base_resolution=1024)
    assert (sq.width, sq.height) == (1024, 1024)

    portrait = select_bucket(1200, 1800, base_resolution=1024)
    assert portrait.height > portrait.width
    assert (portrait.width, portrait.height) == (832, 1216)

    landscape = select_bucket(1920, 1080, base_resolution=1024)
    assert landscape.width > landscape.height
    assert (landscape.width, landscape.height) == (1344, 768)


def test_resize_and_center_crop_exact_dimensions_and_time_ids() -> None:
    img = Image.new("RGB", (1500, 1000), color=(255, 255, 255))
    bucket = select_bucket(1500, 1000, base_resolution=1024)
    cropped, geom = resize_and_center_crop(img, bucket)

    assert cropped.size == (bucket.width, bucket.height)
    assert geom.target_width == bucket.width
    assert geom.target_height == bucket.height
    assert geom.orig_width >= bucket.width
    assert geom.orig_height >= bucket.height
    assert geom.crop_top >= 0
    assert geom.crop_left >= 0
    assert geom.as_sdxl_time_ids() == [
        geom.orig_height,
        geom.orig_width,
        geom.crop_top,
        geom.crop_left,
        geom.target_height,
        geom.target_width,
    ]
