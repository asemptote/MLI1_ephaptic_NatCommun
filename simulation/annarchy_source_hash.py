"""source_hash(net): hash the C++ ANNarchy would generate for a net -- its recompile identity.

Invariant over runtime params (seed, dt, delays, every [pop.*] biophysic), so builds
differing only in those share one compiled .so (see sim.ensure_compiled).

ANNarchy exposes no generate-only entry point, so this drives its code generator directly:
build a Compiler and call code_generation(), skipping the g++, the .so load, and the
set_compiled flag. That flag is what makes a later compile() no-op, so leaving it unset
keeps the net compilable and one worker can hash a net and then stage it.
"""

import glob
import hashlib
import os
import shutil
import tempfile

import ANNarchy.generator.Compiler as compiler_module
from ANNarchy.intern.NetworkManager import NetworkManager


def generate_source(net, directory):
    directory = directory if directory.endswith("/") else directory + "/"
    compiler_module._folder_management(directory, False, True, net.id)
    compiler = compiler_module.Compiler(
        annarchy_dir=directory,
        clean=True,
        compiler="default",
        compiler_flags="default",
        add_sources="",
        extra_libs="",
        path_to_json="",
        silent=True,
        cuda_config={},
        debug_build=False,
        profile_enabled=False,
        populations=NetworkManager().get_populations(net_id=net.id),
        projections=NetworkManager().get_projections(net_id=net.id),
        net_id=net.id,
    )
    compiler.code_generation()


def hash_generated(directory):
    items = {}
    for path in glob.glob(directory + "/generate/**/*", recursive=True):
        if os.path.isfile(path) and not path.endswith(".log"):
            with open(path, "rb") as handle:
                items[os.path.basename(path)] = handle.read()
    digest = hashlib.sha256()
    for name in sorted(items):
        digest.update(name.encode())
        digest.update(items[name])
    return digest.hexdigest()


def source_hash(net):
    tmp = tempfile.mkdtemp(prefix="srchash_", dir=os.getcwd())
    rel = os.path.relpath(tmp)
    try:
        generate_source(net, rel)
        return hash_generated(rel)[:16]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
