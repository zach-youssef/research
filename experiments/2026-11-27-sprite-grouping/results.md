# Grouping Psikyo hardware sprites into game objects (X3): results

Experiment `2026-11-27-sprite-grouping`, run on 2026-11-28 at research `d352b6b` (code id `inputs.src` `580b3dc`). Plan:
[plan.md](plan.md). Machine-readable results: [results.json](results.json).

## Verdicts

No claim is tested (`claims: []`); the plan's pre-registered decision rules give these decisions.
Label-noise margin (1 - relabel_object_f1): 0.1282.

| Decision | Outcome | Evidence |
|---|---|---|
| R1 grouping rule, gunbird | no passing arm: the next step is the user's call | singleton F1 0.6194 merge 0 oversplit 1, spatial F1 0.5653 merge 0.2273 oversplit 0.5714, motion F1 0.6036 merge 0.1985 oversplit 0.5714, motion_table F1 0.6021 merge 0.1985 oversplit 0.5714 |
| R2 role tables, gunbird | role targets need more labelled frames | role_acc_motion_table_gunbird 0.0601, unseen_code_rate_gunbird 0.9148; criterion >= 0.90 and <= 0.10 |
| R3 target semantics, gunbird | visibility filter needed | hidden_rate_gunbird 0.4424, unsprited_object_rate_gunbird 0; filter needed if either >= 0.05 |
| R1 grouping rule, s1945 | no passing arm: the next step is the user's call | singleton F1 0.6605 merge 0 oversplit 1, spatial F1 0.4774 merge 0.2932 oversplit 0.1333, motion F1 0.5189 merge 0.2585 oversplit 0.1333, motion_table F1 0.4726 merge 0.2524 oversplit 0.1333 |
| R2 role tables, s1945 | role targets need more labelled frames | role_acc_motion_table_s1945 0.1706, unseen_code_rate_s1945 0.8026; criterion >= 0.90 and <= 0.10 |
| R3 target semantics, s1945 | visibility filter needed | hidden_rate_s1945 0.3925, unsprited_object_rate_s1945 0; filter needed if either >= 0.05 |
| Psikyo per-hardware rule | none (games differ, or a table/no rule) | both games' R1 rules |

## Metrics

Decision metrics (toleranced):

| Metric | Value | Unit | n | CI |
|---|---|---|---|---|
| hidden_rate_gunbird | 0.4424 | 1 | 990 | [0.2576, 0.6289] at 0.95 |
| hidden_rate_s1945 | 0.3925 | 1 | 1526 | [0.3172, 0.4806] at 0.95 |
| merge_rate_motion_gunbird | 0.1985 | 1 | 262 | [0.1417, 0.2712] at 0.95 |
| merge_rate_motion_s1945 | 0.2585 | 1 | 410 | [0.2059, 0.3237] at 0.95 |
| merge_rate_motion_table_gunbird | 0.1985 | 1 | 262 | [0.1399, 0.2687] at 0.95 |
| merge_rate_motion_table_s1945 | 0.2524 | 1 | 412 | [0.1961, 0.3163] at 0.95 |
| merge_rate_singleton_gunbird | 0 | 1 | 399 | [0, 0] at 0.95 |
| merge_rate_singleton_s1945 | 0 | 1 | 704 | [0, 0] at 0.95 |
| merge_rate_spatial_gunbird | 0.2273 | 1 | 242 | [0.1695, 0.2996] at 0.95 |
| merge_rate_spatial_s1945 | 0.2932 | 1 | 382 | [0.2388, 0.3594] at 0.95 |
| object_f1_motion_gunbird | 0.6036 | 1 | 24 | [0.4824, 0.7004] at 0.95 |
| object_f1_motion_s1945 | 0.5189 | 1 | 24 | [0.4273, 0.5997] at 0.95 |
| object_f1_motion_table_gunbird | 0.6021 | 1 | 24 | [0.4859, 0.6909] at 0.95 |
| object_f1_motion_table_s1945 | 0.4726 | 1 | 24 | [0.3795, 0.5571] at 0.95 |
| object_f1_singleton_gunbird | 0.6194 | 1 | 24 | [0.4244, 0.7847] at 0.95 |
| object_f1_singleton_s1945 | 0.6605 | 1 | 24 | [0.5421, 0.7454] at 0.95 |
| object_f1_spatial_gunbird | 0.5653 | 1 | 24 | [0.4642, 0.6519] at 0.95 |
| object_f1_spatial_s1945 | 0.4774 | 1 | 24 | [0.3964, 0.5468] at 0.95 |
| oversplit_rate_motion_gunbird | 0.5714 | 1 | 7 | [0.1667, 1] at 0.95 |
| oversplit_rate_motion_s1945 | 0.1333 | 1 | 15 | [0, 0.4286] at 0.95 |
| oversplit_rate_motion_table_gunbird | 0.5714 | 1 | 7 | [0.1667, 1] at 0.95 |
| oversplit_rate_motion_table_s1945 | 0.1333 | 1 | 15 | [0, 0.4] at 0.95 |
| oversplit_rate_singleton_gunbird | 1 | 1 | 7 | [1, 1] at 0.95 |
| oversplit_rate_singleton_s1945 | 1 | 1 | 15 | [1, 1] at 0.95 |
| oversplit_rate_spatial_gunbird | 0.5714 | 1 | 7 | [0.1667, 1] at 0.95 |
| oversplit_rate_spatial_s1945 | 0.1333 | 1 | 15 | [0, 0.4286] at 0.95 |
| relabel_object_f1 | 0.8718 | 1 | 6 |  |
| role_acc_motion_table_gunbird | 0.0601 | 1 | 233 |  |
| role_acc_motion_table_s1945 | 0.1706 | 1 | 340 |  |
| unseen_code_rate_gunbird | 0.9148 | 1 | 399 |  |
| unseen_code_rate_s1945 | 0.8026 | 1 | 704 |  |
| unsprited_object_rate_gunbird | 0 | 1 | 377 | [0, 0] at 0.95 |
| unsprited_object_rate_s1945 | 0 | 1 | 653 | [0, 0] at 0.95 |

Readouts (not decided on, not compared when reproducing), split by where they come from:

Readouts named in plan.md "Scoring" or "The user's labelling":

| Metric | Value | Unit | n | CI |
|---|---|---|---|---|
| capture_flicker_share_gunbird_attract | 0.0381 | 1 | 297149 |  |
| capture_flicker_share_gunbird_random-play | 0.0808 | 1 | 355193 |  |
| capture_flicker_share_s1945_attract | 0.0486 | 1 | 653521 |  |
| capture_flicker_share_s1945_random-play | 0.0626 | 1 | 499825 |  |
| capture_mean_motion_objects_gunbird_attract | 13.4634 | objects | 8998 |  |
| capture_mean_motion_objects_gunbird_random-play | 21.9663 | objects | 8998 |  |
| capture_mean_motion_objects_s1945_attract | 22.0179 | objects | 8998 |  |
| capture_mean_motion_objects_s1945_random-play | 27.7207 | objects | 8998 |  |
| capture_mean_visible_gunbird_attract | 33.0239 | sprites | 8998 |  |
| capture_mean_visible_gunbird_random-play | 39.4747 | sprites | 8998 |  |
| capture_mean_visible_s1945_attract | 72.6296 | sprites | 8998 |  |
| capture_mean_visible_s1945_random-play | 55.5485 | sprites | 8998 |  |
| label_seconds_median | 48.5 | s | 56 |  |
| label_seconds_total | 3228.9 | s | 56 |  |
| object_f1_motion_gunbird_attract | 0.3364 | 1 | 12 |  |
| object_f1_motion_gunbird_random-play | 0.7061 | 1 | 12 |  |
| object_f1_motion_s1945_attract | 0.3971 | 1 | 12 |  |
| object_f1_motion_s1945_random-play | 0.6086 | 1 | 12 |  |
| object_f1_motion_table_gunbird_attract | 0.3364 | 1 | 12 |  |
| object_f1_motion_table_gunbird_random-play | 0.7036 | 1 | 12 |  |
| object_f1_motion_table_s1945_attract | 0.3152 | 1 | 12 |  |
| object_f1_motion_table_s1945_random-play | 0.6208 | 1 | 12 |  |
| object_f1_singleton_gunbird_attract | 0.3148 | 1 | 12 |  |
| object_f1_singleton_gunbird_random-play | 0.8485 | 1 | 12 |  |
| object_f1_singleton_s1945_attract | 0.531 | 1 | 12 |  |
| object_f1_singleton_s1945_random-play | 0.7836 | 1 | 12 |  |
| object_f1_spatial_gunbird_attract | 0.3223 | 1 | 12 |  |
| object_f1_spatial_gunbird_random-play | 0.6605 | 1 | 12 |  |
| object_f1_spatial_s1945_attract | 0.3465 | 1 | 12 |  |
| object_f1_spatial_s1945_random-play | 0.5726 | 1 | 12 |  |
| recall_motion_gunbird_effect | 0.4386 | 1 | 114 |  |
| recall_motion_gunbird_enemy | 0.7538 | 1 | 65 |  |
| recall_motion_gunbird_enemy_bullet | 0.7403 | 1 | 77 |  |
| recall_motion_gunbird_other | 0.5 | 1 | 6 |  |
| recall_motion_gunbird_pickup | 0.7302 | 1 | 63 |  |
| recall_motion_gunbird_player | 0.9286 | 1 | 14 |  |
| recall_motion_gunbird_player_shot | 0.3947 | 1 | 38 |  |
| recall_motion_s1945_effect | 0.4571 | 1 | 105 |  |
| recall_motion_s1945_enemy | 0.325 | 1 | 160 |  |
| recall_motion_s1945_enemy_bullet | 0.5769 | 1 | 156 |  |
| recall_motion_s1945_other | 0.7 | 1 | 10 |  |
| recall_motion_s1945_pickup | 0.7018 | 1 | 57 |  |
| recall_motion_s1945_player | 0.5 | 1 | 50 |  |
| recall_motion_s1945_player_shot | 0.6435 | 1 | 115 |  |
| recall_motion_table_gunbird_effect | 0.4386 | 1 | 114 |  |
| recall_motion_table_gunbird_enemy | 0.7538 | 1 | 65 |  |
| recall_motion_table_gunbird_enemy_bullet | 0.7403 | 1 | 77 |  |
| recall_motion_table_gunbird_other | 0.5 | 1 | 6 |  |
| recall_motion_table_gunbird_pickup | 0.7302 | 1 | 63 |  |
| recall_motion_table_gunbird_player | 0.9286 | 1 | 14 |  |
| recall_motion_table_gunbird_player_shot | 0.3947 | 1 | 38 |  |
| recall_motion_table_s1945_effect | 0.4571 | 1 | 105 |  |
| recall_motion_table_s1945_enemy | 0.35 | 1 | 160 |  |
| recall_motion_table_s1945_enemy_bullet | 0.5769 | 1 | 156 |  |
| recall_motion_table_s1945_other | 0.7 | 1 | 10 |  |
| recall_motion_table_s1945_pickup | 0.7018 | 1 | 57 |  |
| recall_motion_table_s1945_player | 0.5 | 1 | 50 |  |
| recall_motion_table_s1945_player_shot | 0.6435 | 1 | 115 |  |
| recall_singleton_gunbird_effect | 1 | 1 | 114 |  |
| recall_singleton_gunbird_enemy | 0.9846 | 1 | 65 |  |
| recall_singleton_gunbird_enemy_bullet | 1 | 1 | 77 |  |
| recall_singleton_gunbird_other | 1 | 1 | 6 |  |
| recall_singleton_gunbird_pickup | 1 | 1 | 63 |  |
| recall_singleton_gunbird_player | 1 | 1 | 14 |  |
| recall_singleton_gunbird_player_shot | 1 | 1 | 38 |  |
| recall_singleton_s1945_effect | 1 | 1 | 105 |  |
| recall_singleton_s1945_enemy | 0.9875 | 1 | 160 |  |
| recall_singleton_s1945_enemy_bullet | 1 | 1 | 156 |  |
| recall_singleton_s1945_other | 0.7 | 1 | 10 |  |
| recall_singleton_s1945_pickup | 1 | 1 | 57 |  |
| recall_singleton_s1945_player | 1 | 1 | 50 |  |
| recall_singleton_s1945_player_shot | 0.9826 | 1 | 115 |  |
| recall_spatial_gunbird_effect | 0.386 | 1 | 114 |  |
| recall_spatial_gunbird_enemy | 0.7538 | 1 | 65 |  |
| recall_spatial_gunbird_enemy_bullet | 0.6494 | 1 | 77 |  |
| recall_spatial_gunbird_other | 0.5 | 1 | 6 |  |
| recall_spatial_gunbird_pickup | 0.6349 | 1 | 63 |  |
| recall_spatial_gunbird_player | 0.9286 | 1 | 14 |  |
| recall_spatial_gunbird_player_shot | 0.3421 | 1 | 38 |  |
| recall_spatial_s1945_effect | 0.4476 | 1 | 105 |  |
| recall_spatial_s1945_enemy | 0.2875 | 1 | 160 |  |
| recall_spatial_s1945_enemy_bullet | 0.5256 | 1 | 156 |  |
| recall_spatial_s1945_other | 0.7 | 1 | 10 |  |
| recall_spatial_s1945_pickup | 0.5439 | 1 | 57 |  |
| recall_spatial_s1945_player | 0.46 | 1 | 50 |  |
| recall_spatial_s1945_player_shot | 0.5652 | 1 | 115 |  |
| role_table_coverage_gunbird | 0.8721 | 1 | 613 |  |
| sweep_object_f1_motion_gunbird_gap0_vel0 | 0.6507 | 1 | 24 |  |
| sweep_object_f1_motion_gunbird_gap0_vel1 | 0.6072 | 1 | 24 |  |
| sweep_object_f1_motion_gunbird_gap0_vel2 | 0.5853 | 1 | 24 |  |
| sweep_object_f1_motion_gunbird_gap1_vel0 | 0.6456 | 1 | 24 |  |
| sweep_object_f1_motion_gunbird_gap1_vel1 | 0.6036 | 1 | 24 |  |
| sweep_object_f1_motion_gunbird_gap1_vel2 | 0.5771 | 1 | 24 |  |
| sweep_object_f1_motion_gunbird_gap2_vel0 | 0.6404 | 1 | 24 |  |
| sweep_object_f1_motion_gunbird_gap2_vel1 | 0.5938 | 1 | 24 |  |
| sweep_object_f1_motion_gunbird_gap2_vel2 | 0.5669 | 1 | 24 |  |
| sweep_object_f1_motion_gunbird_gap4_vel0 | 0.6144 | 1 | 24 |  |
| sweep_object_f1_motion_gunbird_gap4_vel1 | 0.5673 | 1 | 24 |  |
| sweep_object_f1_motion_gunbird_gap4_vel2 | 0.5369 | 1 | 24 |  |
| sweep_object_f1_motion_s1945_gap0_vel0 | 0.5937 | 1 | 24 |  |
| sweep_object_f1_motion_s1945_gap0_vel1 | 0.5368 | 1 | 24 |  |
| sweep_object_f1_motion_s1945_gap0_vel2 | 0.514 | 1 | 24 |  |
| sweep_object_f1_motion_s1945_gap1_vel0 | 0.5805 | 1 | 24 |  |
| sweep_object_f1_motion_s1945_gap1_vel1 | 0.5189 | 1 | 24 |  |
| sweep_object_f1_motion_s1945_gap1_vel2 | 0.4945 | 1 | 24 |  |
| sweep_object_f1_motion_s1945_gap2_vel0 | 0.5642 | 1 | 24 |  |
| sweep_object_f1_motion_s1945_gap2_vel1 | 0.5019 | 1 | 24 |  |
| sweep_object_f1_motion_s1945_gap2_vel2 | 0.4772 | 1 | 24 |  |
| sweep_object_f1_motion_s1945_gap4_vel0 | 0.5254 | 1 | 24 |  |
| sweep_object_f1_motion_s1945_gap4_vel1 | 0.4414 | 1 | 24 |  |
| sweep_object_f1_motion_s1945_gap4_vel2 | 0.4124 | 1 | 24 |  |

Readouts written before the first full run (adb0e62) but not named in the plan: counts, table sizes, labelling provenance:

| Metric | Value | Unit | n | CI |
|---|---|---|---|---|
| gt_multi_sprite_objects_gunbird | 7 | objects | 24 |  |
| gt_multi_sprite_objects_s1945 | 15 | objects | 24 |  |
| gt_objects_gunbird | 377 | objects | 24 |  |
| gt_objects_s1945 | 653 | objects | 24 |  |
| label_first_suggestion_order_position | 12 | position | 56 |  |
| label_forced_hidden_gunbird | 0 | sprites | 591 |  |
| label_forced_hidden_s1945 | 0 | sprites | 658 |  |
| label_forced_hidden_share_gunbird | 0 | 1 | 591 |  |
| label_forced_hidden_share_s1945 | 0 | 1 | 658 |  |
| label_frames_with_suggestions | 38 | frames | 56 |  |
| label_suggestions_accepted_with_a_share | 0.8116 | 1 | 584 |  |
| label_suggestions_offered | 584 | sprites | 1992 |  |
| label_suggestions_unchanged_share | 0.9589 | 1 | 584 |  |
| labelled_visible_sprites_gunbird | 990 | sprites | 24 |  |
| labelled_visible_sprites_s1945 | 1526 | sprites | 24 |  |
| table_merge_pairs_gunbird_attract | 4 | pairs | 12 |  |
| table_merge_pairs_gunbird_random-play | 0 | pairs | 12 |  |
| table_merge_pairs_s1945_attract | 0 | pairs | 12 |  |
| table_merge_pairs_s1945_random-play | 23 | pairs | 12 |  |
| table_split_pairs_gunbird_attract | 28 | pairs | 12 |  |
| table_split_pairs_gunbird_random-play | 140 | pairs | 12 |  |
| table_split_pairs_s1945_attract | 53 | pairs | 12 |  |
| table_split_pairs_s1945_random-play | 93 | pairs | 12 |  |

Readouts added after seeing the first full run's results (post hoc; R1 asked for failures by kind, but fail_* was written only then):

| Metric | Value | Unit | n | CI |
|---|---|---|---|---|
| codes_mixed_visibility_gunbird | 32 | codes | 387 |  |
| codes_mixed_visibility_s1945 | 35 | codes | 378 |  |
| fail_motion_gunbird_fn_multi | 0 | objects | 24 |  |
| fail_motion_gunbird_fn_single | 144 | objects | 24 |  |
| fail_motion_gunbird_fp_hidden_only | 130 | objects | 24 |  |
| fail_motion_gunbird_fp_other | 3 | objects | 24 |  |
| fail_motion_gunbird_fp_with_gt | 29 | objects | 24 |  |
| fail_motion_s1945_fn_multi | 4 | objects | 24 |  |
| fail_motion_s1945_fn_single | 313 | objects | 24 |  |
| fail_motion_s1945_fp_hidden_only | 159 | objects | 24 |  |
| fail_motion_s1945_fp_other | 73 | objects | 24 |  |
| fail_motion_s1945_fp_with_gt | 74 | objects | 24 |  |
| fail_motion_table_gunbird_fn_multi | 0 | objects | 24 |  |
| fail_motion_table_gunbird_fn_single | 144 | objects | 24 |  |
| fail_motion_table_gunbird_fp_hidden_only | 132 | objects | 24 |  |
| fail_motion_table_gunbird_fp_other | 3 | objects | 24 |  |
| fail_motion_table_gunbird_fp_with_gt | 29 | objects | 24 |  |
| fail_motion_table_s1945_fn_multi | 4 | objects | 24 |  |
| fail_motion_table_s1945_fn_single | 309 | objects | 24 |  |
| fail_motion_table_s1945_fp_hidden_only | 328 | objects | 24 |  |
| fail_motion_table_s1945_fp_other | 46 | objects | 24 |  |
| fail_motion_table_s1945_fp_with_gt | 72 | objects | 24 |  |
| fail_singleton_gunbird_fn_multi | 1 | objects | 24 |  |
| fail_singleton_gunbird_fn_single | 0 | objects | 24 |  |
| fail_singleton_gunbird_fp_hidden_only | 438 | objects | 24 |  |
| fail_singleton_gunbird_fp_other | 0 | objects | 24 |  |
| fail_singleton_gunbird_fp_with_gt | 23 | objects | 24 |  |
| fail_singleton_s1945_fn_multi | 7 | objects | 24 |  |
| fail_singleton_s1945_fn_single | 0 | objects | 24 |  |
| fail_singleton_s1945_fp_hidden_only | 599 | objects | 24 |  |
| fail_singleton_s1945_fp_other | 0 | objects | 24 |  |
| fail_singleton_s1945_fp_with_gt | 58 | objects | 24 |  |
| fail_spatial_gunbird_fn_multi | 0 | objects | 24 |  |
| fail_spatial_gunbird_fn_single | 165 | objects | 24 |  |
| fail_spatial_gunbird_fp_hidden_only | 128 | objects | 24 |  |
| fail_spatial_gunbird_fp_other | 3 | objects | 24 |  |
| fail_spatial_gunbird_fp_with_gt | 30 | objects | 24 |  |
| fail_spatial_s1945_fn_multi | 4 | objects | 24 |  |
| fail_spatial_s1945_fn_single | 348 | objects | 24 |  |
| fail_spatial_s1945_fp_hidden_only | 154 | objects | 24 |  |
| fail_spatial_s1945_fp_other | 72 | objects | 24 |  |
| fail_spatial_s1945_fp_with_gt | 81 | objects | 24 |  |
| hidden_pure_code_share_gunbird | 0.8858 | 1 | 438 |  |
| hidden_pure_code_share_s1945 | 0.1937 | 1 | 599 |  |
| hidden_top_code_share_gunbird | 0.0708 | 1 | 438 |  |
| hidden_top_code_share_s1945 | 0.6694 | 1 | 599 |  |
| legacy_hidden_only_matches_motion_gunbird | 1 | objects | 24 |  |
| legacy_hidden_only_matches_motion_s1945 | 1 | objects | 24 |  |
| legacy_hidden_only_matches_motion_table_gunbird | 1 | objects | 24 |  |
| legacy_hidden_only_matches_motion_table_s1945 | 1 | objects | 24 |  |
| legacy_hidden_only_matches_singleton_gunbird | 0 | objects | 24 |  |
| legacy_hidden_only_matches_singleton_s1945 | 1 | objects | 24 |  |
| legacy_hidden_only_matches_spatial_gunbird | 1 | objects | 24 |  |
| legacy_hidden_only_matches_spatial_s1945 | 1 | objects | 24 |  |
| oracle_vis_merge_rate_motion_gunbird | 0.1679 | 1 | 262 |  |
| oracle_vis_merge_rate_motion_s1945 | 0.2293 | 1 | 410 |  |
| oracle_vis_merge_rate_motion_table_gunbird | 0.1679 | 1 | 262 |  |
| oracle_vis_merge_rate_motion_table_s1945 | 0.2257 | 1 | 412 |  |
| oracle_vis_merge_rate_singleton_gunbird | 0 | 1 | 399 |  |
| oracle_vis_merge_rate_singleton_s1945 | 0 | 1 | 704 |  |
| oracle_vis_merge_rate_spatial_gunbird | 0.1942 | 1 | 242 |  |
| oracle_vis_merge_rate_spatial_s1945 | 0.2618 | 1 | 382 |  |
| oracle_vis_object_f1_motion_gunbird | 0.7355 | 1 | 24 | [0.6367, 0.8327] at 0.95 |
| oracle_vis_object_f1_motion_s1945 | 0.651 | 1 | 24 | [0.5413, 0.7538] at 0.95 |
| oracle_vis_object_f1_motion_table_gunbird | 0.7355 | 1 | 24 | [0.6318, 0.8315] at 0.95 |
| oracle_vis_object_f1_motion_table_s1945 | 0.6554 | 1 | 24 | [0.5498, 0.7567] at 0.95 |
| oracle_vis_object_f1_singleton_gunbird | 0.9691 | 1 | 24 | [0.9222, 0.9955] at 0.95 |
| oracle_vis_object_f1_singleton_s1945 | 0.9521 | 1 | 24 | [0.8879, 0.9868] at 0.95 |
| oracle_vis_object_f1_spatial_gunbird | 0.6914 | 1 | 24 | [0.6031, 0.7849] at 0.95 |
| oracle_vis_object_f1_spatial_s1945 | 0.6029 | 1 | 24 | [0.5058, 0.6977] at 0.95 |
| oracle_vis_oversplit_rate_motion_gunbird | 0.5714 | 1 | 7 |  |
| oracle_vis_oversplit_rate_motion_s1945 | 0.1333 | 1 | 15 |  |
| oracle_vis_oversplit_rate_motion_table_gunbird | 0.5714 | 1 | 7 |  |
| oracle_vis_oversplit_rate_motion_table_s1945 | 0.1333 | 1 | 15 |  |
| oracle_vis_oversplit_rate_singleton_gunbird | 1 | 1 | 7 |  |
| oracle_vis_oversplit_rate_singleton_s1945 | 1 | 1 | 15 |  |
| oracle_vis_oversplit_rate_spatial_gunbird | 0.5714 | 1 | 7 |  |
| oracle_vis_oversplit_rate_spatial_s1945 | 0.1333 | 1 | 15 |  |
| relabel_hidden_agreement_all | 0.9485 | 1 | 330 |  |
| relabel_hidden_agreement_before | 0.5 | 1 | 10 |  |
| relabel_hidden_agreement_on | 0.9625 | 1 | 320 |  |
| relabel_repeats_all | 6 | frames | 6 |  |
| relabel_repeats_before | 1 | frames | 1 |  |
| relabel_repeats_on | 5 | frames | 5 |  |
| relabel_role_agreement_all | 0.9038 | 1 | 104 |  |
| relabel_role_agreement_before | 0 | 1 | 0 |  |
| relabel_role_agreement_on | 0.9038 | 1 | 104 |  |
| relabel_sprite_agreement_all | 0.9182 | 1 | 330 |  |
| relabel_sprite_agreement_before | 0.5 | 1 | 10 |  |
| relabel_sprite_agreement_on | 0.9313 | 1 | 320 |  |

## Checks

- check_shard_format (format): the four shards; gunbird-20261127T211358Z-25974-0000.gthrec: 36000 lists, 1197624 records, 141 frame chunks; gunbird-20261127T211420Z-26003-0000.gthrec: 36000 lists, 1434809 records, 136 frame chunks; s1945-20261127T211442Z-26026-0000.gthrec: 36000 lists, 2620556 records, 141 frame chunks; s1945-20261127T211503Z-26059-0000.gthrec: 36000 lists, 2014070 records, 136 frame chunks
- check_alignment (data): the four shards; gunbird-20261127T211358Z-25974-0000.gthrec: offset 0 best of 50 frames (share 0.735 vs next 0.676); gunbird-20261127T211420Z-26003-0000.gthrec: offset 0 best of 50 frames (share 0.758 vs next 0.757); s1945-20261127T211442Z-26026-0000.gthrec: offset 0 best of 50 frames (share 0.888 vs next 0.879); s1945-20261127T211503Z-26059-0000.gthrec: offset 0 best of 50 frames (share 0.703 vs next 0.698)
- check_grouping (Hypothesis): arm partitions invariant to list permutation, symmetric links, singleton merge rate 0; 300 examples, 4 arms, permutation invariance, symmetric links, singleton merge 0
- check_metrics (Hypothesis): Hungarian = brute-force maximum matching (with and without a prediction mask), metrics invariant to id renaming and frame order, self-score F1 1, hidden-only predictions never match; 300 matching examples vs brute force (with and without a prediction mask), 300 invariance/self-score examples, 300 hidden-only-never-match examples
- check_labeller (Hypothesis): rotation exact both ways, labels round-trip, role map total; 300 rotation examples, role map total, suggestion rules, 56 frame labels and 0 roles files round-trip; roles files valid with recomputed coverage gunbird 0.872 (613 entries)

## Deviations from the plan

- **check_alignment compensates for background scroll.** The plan compares changed pixels (frame f vs f - 1) inside the sprite boxes at list offsets -2..2. On the real captures the scrolling background made those shares nearly flat across offsets (gunbird random-play picked -2), so the check takes, per offset, the best whole-pixel shift of f - 1 within 4 px and ignores a 4 px border. With it, offset 0 is best on all four shards, which an overlay render confirmed; the random-play margins are small (see `## Checks`). The alignment rule itself is unchanged.
- **Role suggestions were added mid-labelling** at the user's request (2026-11-27): unlabelled sprites showed their (code, palette)'s majority role from her other saved frames, accepted with A or overridden by a role key; groups were never suggested. They were on from labelling-order position 12 (0-based; positions 0-1 are the practice frames) on 38 frames; the frames before had none (`suggestions: "before"`), and the 6 blind repeats had none (all `off`). Of 584 sprites offered a suggestion, a share of 0.9589 ended with the suggested role (0.8116 accepted with A) and the rest got another role or were marked hidden. `relabel_object_f1` (0.8718 on the repeats, labelled without suggestions, against their primaries) compares object boxes only, so it measures grouping and visibility noise, not role bias. The post-hoc relabel readouts (added after review 1) split agreement by the primary's suggestions state: role agreement on matched objects all 0.9038 (n 104, 6 repeats), primary before n/a (n 0, 1 repeat), primary on 0.9038 (n 104, 5 repeats), hidden-mark agreement all 0.9485 (n 330, 6 repeats), primary before 0.5 (n 10, 1 repeat), primary on 0.9625 (n 320, 5 repeats) and per-sprite label agreement all 0.9182 (n 330, 6 repeats), primary before 0.5 (n 10, 1 repeat), primary on 0.9313 (n 320, 5 repeats). Suggestions touch roles only, so the grouping metrics (`object_f1`, `merge_rate`, `oversplit_rate`) can be affected only through which sprites she marked hidden; `role_acc_motion_table` and the role recalls rest partly on accepted suggestions.
- **Force save (Shift+Enter) was added** at the user's request (2026-11-28): it marks every still-unlabelled sprite hidden with `forced: true`, a weaker label than a manual H. Forced-hidden sprites in the scored and repeat frames: gunbird 0 (share 0 of hidden), s1945 0 (share 0 of hidden), so no sensitivity run without them is needed.
- **Changes made after seeing the first full run (adb0e62, 2026-11-28).** (1) `decide()`'s marginal flag: it had flagged a decision as marginal when any of its metrics was within the noise margin of its threshold, even one that passed comfortably, so the adb0e62 run marked R1 and R3 marginal in both games. It now flags a decision only when noise could flip it (plan: "a decision whose deciding metric is within ... of its threshold"); the decisions themselves never depended on the flag ("the decision stands"). (2) The failures by kind (`fail_*`), which R1 asks for when no arm passes, were missing and were written then. (3) Post-hoc readouts chosen after seeing the results: `oracle_vis_*`, `hidden_pure_code_share_*`, `hidden_top_code_share_*`, `codes_mixed_visibility_*`, `relabel_role_agreement_*`, `relabel_hidden_agreement_*`, `relabel_sprite_agreement_*`, `relabel_repeats_*`, `legacy_hidden_only_matches_*`. They are in their own readouts table above, and no decision uses them.
- **Scoring fix after review 1 (hidden-only predictions).** plan.md "Scoring" makes a prediction made only of user-hidden sprites a false positive; the matcher up to 63a7ea5 let such a prediction match a GT box. It now never matches (a Hypothesis property in `check_metrics` covers it). Hidden-only predictions the old matcher would match on these labels (readout `legacy_hidden_only_matches_<arm>_<g>`): singleton gunbird 0, spatial gunbird 1, motion gunbird 1, motion_table gunbird 1, singleton s1945 1, spatial s1945 1, motion s1945 1, motion_table s1945 1. This changes decision-metric code after the results were seen, to make it follow the plan; the thresholds and decision rules are unchanged.
- **Budget overrun.** About 110 min of experimenter wall clock so far (build, labeller changes during labelling, five 40 s full runs, review-1 fixes, the post-gallery export and rerun) against plan.md's `budget_wall_min` 60 (45 the run's share); the 2x stop on the run's share (90 min) was reached during the review-1 fixes the supervisor asked for and reported, and the user approved about 5-10 more minutes for the post-gallery export, roles commit and rerun. The full run itself takes under a minute, not the planned 10.
- **Labeller usability fixes during labelling** (click cycling through overlapping boxes, drag on the clipped centre, flashing the unlabelled boxes on a refused save, L to brighten dark frames): display only, no effect on what a label means.
- **The role gallery (X6's hand-off) is partial.** The user stopped it during gunbird (2026-11-28, "Yeah lets go for it", agreeing to no more labelling, X3 finishing on the saved labels; her reason: the full encoder will learn groupings unsupervised across games, so hand labels become a small fixed evaluation anchor, not training targets). Exported from what the gallery saved: `roles_gunbird.json` 613 entries, coverage 0.8721; no other game's gallery was started, so it gets no file. The coverage is of the random-play capture's visible sprite instances (readout `role_table_coverage_<g>`), against the plan's 0.90 for X6. The plan's single labels-and-roles commit became two (labels first, roles after the gallery), and the analysis was rerun on the roles commit. X3's decision metrics never read the gallery (R2's table is learned from the frame labels), so no decision depends on it.

## Figures

- none (frame overlays are ROM-derived and stay in `runs/`)

## Reproduce

```sh
X3_SHARD_DIR=~/code/.supervisor/scratch/attract-capture/shards experiments/2026-11-27-sprite-grouping/run.sh
```

Expected wall clock about 1 min on the M4 Mac (this run: 38 s). Tolerances from plan.md:

- tolerance object_f1_singleton_gunbird: 0.0005
- tolerance object_f1_singleton_s1945: 0.0005
- tolerance object_f1_spatial_gunbird: 0.0005
- tolerance object_f1_spatial_s1945: 0.0005
- tolerance object_f1_motion_gunbird: 0.0005
- tolerance object_f1_motion_s1945: 0.0005
- tolerance object_f1_motion_table_gunbird: 0.0005
- tolerance object_f1_motion_table_s1945: 0.0005
- tolerance oversplit_rate_singleton_gunbird: 0.0005
- tolerance oversplit_rate_singleton_s1945: 0.0005
- tolerance oversplit_rate_spatial_gunbird: 0.0005
- tolerance oversplit_rate_spatial_s1945: 0.0005
- tolerance oversplit_rate_motion_gunbird: 0.0005
- tolerance oversplit_rate_motion_s1945: 0.0005
- tolerance oversplit_rate_motion_table_gunbird: 0.0005
- tolerance oversplit_rate_motion_table_s1945: 0.0005
- tolerance merge_rate_singleton_gunbird: 0.0005
- tolerance merge_rate_singleton_s1945: 0.0005
- tolerance merge_rate_spatial_gunbird: 0.0005
- tolerance merge_rate_spatial_s1945: 0.0005
- tolerance merge_rate_motion_gunbird: 0.0005
- tolerance merge_rate_motion_s1945: 0.0005
- tolerance merge_rate_motion_table_gunbird: 0.0005
- tolerance merge_rate_motion_table_s1945: 0.0005
- tolerance role_acc_motion_table_gunbird: 0.0005
- tolerance role_acc_motion_table_s1945: 0.0005
- tolerance unseen_code_rate_gunbird: 0.0005
- tolerance unseen_code_rate_s1945: 0.0005
- tolerance hidden_rate_gunbird: 0.0005
- tolerance hidden_rate_s1945: 0.0005
- tolerance unsprited_object_rate_gunbird: 0.0005
- tolerance unsprited_object_rate_s1945: 0.0005
- tolerance relabel_object_f1: 0.0005

A rerun reproduces when every decision above is unchanged and each toleranced metric is within its tolerance.

## Notes

- **gunbird: singleton's misses are visibility, not grouping.** `singleton` has 438 false positives made only of sprites she marked hidden and 23 holding GT sprites (the parts of 7 multi-sprite objects), and misses 1 GT object(s). With the hidden sprites removed after grouping (post-hoc readout `oracle_vis_object_f1`, not a decision metric), `singleton` scores 0.9691 (vs 0.6194 as planned), `spatial` 0.6914, `motion` 0.7355, `motion_table` 0.7355: the linking rules merge separate same-palette objects (`spatial` leaves 165 one-sprite GT objects unmatched), which costs more than the few multi-sprite objects they join, so their misses are grouping (over-merging) errors.
- **gunbird: how code-specific the hidden marks are.** 0.8858 of the hidden sprites have a code she hid in every labelled occurrence, and the single most-hidden code holds 0.0708 of them; 32 codes were both shown and hidden. A per-code or per-tile transparency visibility filter is the obvious candidate for R3's finding; it was not planned, so it is a follow-up.
- **gunbird: role tables do not transfer between captures.** 0.9148 of the test capture's GT sprites have a code never seen in the other capture's 12 labelled frames, so `role_acc_motion_table` is 0.0601: the two captures' labelled frames share few codes.
- **s1945: singleton's misses are visibility, not grouping.** `singleton` has 599 false positives made only of sprites she marked hidden and 58 holding GT sprites (the parts of 15 multi-sprite objects), and misses 7 GT object(s). With the hidden sprites removed after grouping (post-hoc readout `oracle_vis_object_f1`, not a decision metric), `singleton` scores 0.9521 (vs 0.6605 as planned), `spatial` 0.6029, `motion` 0.651, `motion_table` 0.6554: the linking rules merge separate same-palette objects (`spatial` leaves 348 one-sprite GT objects unmatched), which costs more than the few multi-sprite objects they join, so their misses are grouping (over-merging) errors.
- **s1945: how code-specific the hidden marks are.** 0.1937 of the hidden sprites have a code she hid in every labelled occurrence, and the single most-hidden code holds 0.6694 of them; 35 codes were both shown and hidden. A per-code or per-tile transparency visibility filter is the obvious candidate for R3's finding; it was not planned, so it is a follow-up.
- **s1945: role tables do not transfer between captures.** 0.8026 of the test capture's GT sprites have a code never seen in the other capture's 12 labelled frames, so `role_acc_motion_table` is 0.1706: the two captures' labelled frames share few codes.
- **gunbird: R1 can't pick `singleton` while multi-sprite objects exist.** `singleton` puts every sprite in its own object, so `oversplit_rate_singleton_gunbird` is 1 by construction (n = 7 multi-sprite GT objects) and fails R1's oversplit <= 0.10 whatever its F1; R1's "starting with singleton" clause can't fire here. A follow-up that tries `singleton` plus a visibility filter has to pre-register a different multi-sprite criterion, for example `singleton` plus a code-pair merge table judged on the multi-sprite objects only, or an F1-only R1.
- **s1945: R1 can't pick `singleton` while multi-sprite objects exist.** `singleton` puts every sprite in its own object, so `oversplit_rate_singleton_s1945` is 1 by construction (n = 15 multi-sprite GT objects) and fails R1's oversplit <= 0.10 whatever its F1; R1's "starting with singleton" clause can't fire here. A follow-up that tries `singleton` plus a visibility filter has to pre-register a different multi-sprite criterion, for example `singleton` plus a code-pair merge table judged on the multi-sprite objects only, or an F1-only R1.
- Attract frames score below random-play ones for 8 of 8 arm-game pairs (`object_f1_<arm>_<g>_<capture>` readouts).
- Next (the user's call under R1): `singleton` plus a visibility filter, tested on these labels as a new pre-registered experiment with a multi-sprite criterion it can meet (see the R1 note above), for instance with a code-pair merge table only for the few multi-sprite objects. X4 no longer plans role targets (the user, 2026-11-28: the encoder learns groupings unsupervised, and the hand labels are an evaluation anchor only), so R2's "more labelled frames" branch is not being pursued.
