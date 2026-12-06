"""Async GRPO with the engcalc environment registered: launch this in place of the stock script.

PYTHONPATH=ft/engcalc:ft/engcalc/halo_env torchrun --nproc_per_node=N ft/engcalc/halo_env/train_engcalc.py <config>
"""

import engcalc_env  # noqa: F401  registers "engcalc"
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

with_distributed_teardown(main)()
