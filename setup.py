from setuptools import setup, find_packages

setup(
    name="browser_analytics",
    version="1.0.0",
    description="Web Browser Analytics - Decoding Mobile Engagement Patterns",
    author="Mahesh Gadi",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "xgboost>=2.0.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "plotly>=5.15.0",
        "tqdm>=4.65.0",
        "joblib>=1.3.0",
        "implicit>=0.7.0",
        "imbalanced-learn>=0.11.0",
        "scipy>=1.11.0",
    ],
    extras_require={
        "dev": ["pytest>=7.4.0", "pytest-cov>=4.1.0", "jupyter>=1.0.0"],
    },
)
