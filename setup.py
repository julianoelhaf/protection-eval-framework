"""Setuptools build hooks for the package namespace transition."""

from pathlib import Path
import shutil

from setuptools import setup
from setuptools.command.build_py import build_py


class CleanLegacyBuild(build_py):
    """Remove the old package from reusable setuptools build output."""

    def run(self):
        legacy = Path(self.build_lib) / "fcl_psp"
        if legacy.exists():
            shutil.rmtree(legacy)
        super().run()
        source = Path(__file__).resolve().parent / "config"
        destination = Path(self.build_lib) / "protection_eval" / "_config"
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(source, destination)


setup(cmdclass={"build_py": CleanLegacyBuild})
