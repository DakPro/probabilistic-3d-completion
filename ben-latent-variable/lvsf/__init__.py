"""Latent-variable SuperFlex (conditional VAE over superquadric assemblies).

Builds on the SuperFlex code in ../multi-head-superflex (imported, not copied): its point
encoder, transformer decoder, primitive heads, losses, caches and evaluation tools.
"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # ben-latent-variable/
MHP_ROOT = os.path.normpath(os.path.join(HERE, '..', 'multi-head-superflex'))
for p in (MHP_ROOT, os.path.join(MHP_ROOT, 'scripts'), os.path.join(MHP_ROOT, 'train')):
    if p not in sys.path:
        sys.path.insert(0, p)
