### Success

| Condition | counterfactual_sort | two_stage_stack | occluded_retrieval | all |
| --- | --- | --- | --- | --- |
| open_loop | 6/10 | 9/10 | 0/10 | 15/30 |
| closed_loop_head | 8/10 | 8/10 | 0/10 | 16/30 |
| closed_loop_dual_cam | 9/10 | 10/10 | 0/10 | 19/30 |

### Failure classes

| Condition | perception_error | ik_unreachable | grasp_slip | planning_error | max_steps |
| --- | --- | --- | --- | --- | --- |
| open_loop | 10 | 1 | 0 | 4 | 0 |
| closed_loop_head | 3 | 1 | 0 | 2 | 8 |
| closed_loop_dual_cam | 10 | 1 | 0 | 0 | 0 |

### Behaviour

| Condition | subgoals reached | tool calls | said done but failed | robot time |
| --- | --- | --- | --- | --- |
| open_loop | 50/70 | 5.8 | 15/30 | 12 s |
| closed_loop_head | 54/70 | 10.1 | 6/30 | 29 s |
| closed_loop_dual_cam | 58/70 | 8.7 | 11/30 | 25 s |

### Latency per call (s)

| Condition | vlm | detect | segment | bridge | motion |
| --- | --- | --- | --- | --- | --- |
| open_loop | 13.30 | 11.65 | 2.30 | 0.41 | 1.02 |
| closed_loop_head | 22.16 | 11.70 | 2.24 | 0.43 | 1.11 |
| closed_loop_dual_cam | 38.48 | 11.62 | 2.24 | 0.41 | 1.08 |
