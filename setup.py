import setuptools

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setuptools.setup(
    name="yfllm",
    version="1.0.0",
    author="moshangsang24",
    author_email="liuyifan731@163.com",
    description="A lightweight stateless Python wrapper for OpenAI-compatible LLM chat APIs.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/moshangsang24/yfllm",
    packages=setuptools.find_packages(),
    include_package_data=True,
    install_requires=[
        "requests",
        "PyYAML",
        "aiohttp",
    ],
    python_requires=">=3.8",
    license="MIT",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)