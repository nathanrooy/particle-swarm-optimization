from setuptools import setup

setup(
    name="pso",
    version="0.0.1",
    author="Nathan A. Rooy",
    author_email="nathanrooy@gmail.com",
    url="https://github.com/nathanrooy/particle-swarm-optimization",
    packages=["pso"],
    package_data={"pso": ["py.typed"]},
    python_requires=">=3.10",
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
