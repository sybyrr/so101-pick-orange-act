"""Scripts that correct a policy in the simulator. They read the positions of the oranges, which no policy ever sees.

Every expert has
  corrects_policy   True: it changes the policy's commands. False: it replaces them, and the policy is asked anew afterwards.
  kind, orange      what the last script was for
  reset()           called at the start of an episode
  watch()           called at every step the policy drives: None, or a script (generator) that yields one command per step
                    and returns None, or the reason why it gave up
"""

from experts.align import AlignExpert
from experts.recovery import RecoveryExpert
from experts.regrasp import RegraspExpert

EXPERTS = {"align": AlignExpert, "regrasp": RegraspExpert, "recovery": RecoveryExpert}
