import os
from pathlib import Path
from pyblurry.utils import corrupt_image
from random import randint

image_prefix = "not-blurry"
data_path = Path(__file__).parent.parent.joinpath("tests", "data")
non_blurry_image_filepaths = [
    item.resolve()
    for item in data_path.joinpath(image_prefix).iterdir()
    if item.is_file() and item.name.startswith("not")
]
corrupt_dirpath = data_path.joinpath("corrupt")
if not os.path.isdir(corrupt_dirpath):
    os.mkdir(corrupt_dirpath)
image_prefix = image_prefix.replace("-", "_")
for image_filepath in non_blurry_image_filepaths:
    target_image_filepath = corrupt_dirpath.joinpath(image_filepath.name.replace(image_prefix, "corrupt"))
    corrupt_image(source_image_filepath=str(image_filepath),
                  target_image_filepath=str(target_image_filepath),
                  at_percentage=randint(57, 83))
