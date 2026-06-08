from setuptools import setup, find_packages

setup(
    name="imubfm",
    version="0.1.0",
    description="Unified Pre-training for Motion Time Series",
    packages=find_packages(exclude=("tests", "scripts", "config")),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0",
        "numpy>=1.23",
        "pyyaml>=6.0",
    ],
    extras_require={
        "clip": ["open_clip_torch>=2.20"],
        "llm": ["openai>=1.0"],
        "dev": ["pytest>=7.0"],
    },
)
