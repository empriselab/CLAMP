# setup.py

from setuptools import setup, find_packages

setup(
    name='pyCLAMP',          # choose a name for your project
    version='0.1',
    packages=find_packages(),   # automatically find packages in your project
    install_requires=[          # list dependencies if any
        'numpy',
        'scipy',
        'matplotlib',
    ],
)
