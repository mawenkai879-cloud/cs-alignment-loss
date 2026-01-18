from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="cs-alignment-loss",
    version="1.0.0",
    author="MWK",
    author_email="mawenkai879@gmail.com",
    description="Cauchy-Schwarz Divergence for Image-Text Distributional Alignment",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/mawenkai879-cloud/cs-alignment-loss",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
    ],
    keywords=[
        "vision-language",
        "image-text-alignment",
        "cauchy-schwarz",
        "kernel-density-estimation",
        "deep-learning",
        "pytorch",
        "contrastive-learning",
    ],
)
