### Success

| Condition | counterfactual_sort | two_stage_stack | occluded_retrieval | all |
| --- | --- | --- | --- | --- |
| closed_loop_dual_cam | 10/10 | 10/10 | 0/10 | 20/30 |

### Failure classes

| Condition | perception_error | ik_unreachable | grasp_slip | planning_error | max_steps |
| --- | --- | --- | --- | --- | --- |
| closed_loop_dual_cam | 10 | 0 | 0 | 0 | 0 |

### Behaviour

| Condition | subgoals reached | tool calls | said done but failed | robot time |
| --- | --- | --- | --- | --- |
| closed_loop_dual_cam | 60/70 | 10.7 | 10/30 | 23 s |

### Latency per call (s)

| Condition | vlm | detect | segment | bridge | motion |
| --- | --- | --- | --- | --- | --- |
| closed_loop_dual_cam | 0.00 | 10.64 | 2.03 | 0.45 | 0.92 |
