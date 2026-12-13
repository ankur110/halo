# Google's official IFEval checker, copied unchanged (Apache-2.0, copyright The Google Research Authors) from
# https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval
# Only instructions.py, instructions_registry.py and instructions_util.py are needed. They are shipped into the Modal
# container by baseline_modal.py (`add_local_python_source`). Needs: absl-py, langdetect, immutabledict, and
# nltk==3.8.1 with the "punkt" data: newer nltk refuses the punkt .pickle this code loads.
