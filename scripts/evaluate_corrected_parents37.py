"""Use the original serialized-policy loader after checking the intended corrected 37.2 ABI."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import evaluate_reflector_rules37 as evaluator
import curriculum37_model as legacy

study=evaluator.study


def check_abi():
    gym=study.engine
    if (legacy.taverngym is not gym or gym.game_version()!="37.2.0.258741" or
        gym.build_info()["source_hash"]!=study.repair.NEW or not gym.build_is_current(study.repair.ROOT/"source")
        or legacy.layout.N_ACTIONS!=245 or legacy.layout.A_MOVE!=196 or legacy.layout.N_BOARD!=7):
        raise ValueError("Wrong corrected native or serialized-policy action layout")


@contextmanager
def serialized_parents():
    check_abi()
    # The original loader performs this guard before deserializing its unchanged
    # format, printed card table and all weights. Only the required native revision differs.
    with patch.object(legacy,"require_engine",check_abi):
        yield


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("register","baseline","dev","fresh"))
    cli.add_argument("family",nargs="?",default="ordinary",choices=evaluator.ROLES)
    cli.add_argument("update",type=int,nargs="?",default=768)
    args=cli.parse_args()
    folder=study.OUT/"benchmarks"
    study.torch.set_num_threads(1)
    with study.mix.research.run_lock(folder),study.base.p.replay.recover.deferred_opponent_discover(),serialized_parents():
        study.store.freeze(folder/"loader-amendment.json",dict(code=study.r.train.sha(Path(__file__)),
            original=study.r.train.sha(Path(legacy.__file__)),protocol=study.r.train.sha(folder/"protocol.json"),
            trigger="Historical serialized actor loader explicitly requires the previous binary; first invocation failed before any baseline block. All old and new weights, actor layers, scoring, keys and rules are as registered. Check the new ABI before using the unmodified loader."))
        evaluator.evaluate(args.mode,args.family,args.update)
