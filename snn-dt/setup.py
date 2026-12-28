from pathlib import Path

from setuptools import find_packages, setup

version = (Path(__file__).resolve().parents[1] / "VERSION").read_text(
    encoding="utf-8"
).strip()

setup(
    name="snn_dt",
    version=version,
    packages=find_packages(),
)