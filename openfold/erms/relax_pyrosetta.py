from __future__ import print_function

import optparse    # for option sorting

from pyrosetta import *
pyrosetta.init()
from pyrosetta.rosetta import *

import os

def rosetta_relax(pdb_filename, output_path):
    pose = Pose()
    pose_from_file(pose, pdb_filename)
    relax = pyrosetta.rosetta.protocols.relax.FastRelax()
    relax.set_scorefxn(pyrosetta.rosetta.core.scoring.ScoreFunctionFactory.create_score_function("ref2015"))
    relax.max_iter(100)
    relax.apply(pose)
    pose.dump_pdb(output_path)

#if __name__ == "__main__":
#    main()
