from setuptools import setup, find_packages

setup(
    name="claim-denial",
    version="1.0.0",
    description="Insurance claim denial risk prediction pipeline",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.9",
    install_requires=[
        "pandas>=1.5",
        "numpy>=1.23",
        "scikit-learn>=1.2",
        "matplotlib>=3.6",
        "seaborn>=0.12",
    ],
    extras_require={
        "llm": ["anthropic>=0.20"],
    },
)
